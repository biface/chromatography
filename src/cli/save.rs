//! `save` command — serialise a pending `config` builder slot to a real
//! `model.yml` / `solver.yml` / `scenario.yml` file, in exactly the shape
//! [`crate::config::model::load_model`],
//! [`crate::config::solver::load_solver`], and
//! [`crate::config::scenario::load_scenario`] already expect to read back
//! (DD-016, [#53](https://github.com/biface/chromatography/issues/53),
//! [#72](https://github.com/biface/chromatography/issues/72)).
//!
//! Every target validates its own required fields before writing anything:
//! a missing field is an explicit, named error, never a YAML file with a
//! `null` in place of a value `load_model`/`load_solver` would then reject
//! with a much less helpful message.
//!
//! # Model targets
//!
//! A pending model carries domain inputs (`porosity`, `velocity`,
//! `column_length`, `n_points`, since
//! [#81](https://github.com/biface/chromatography/issues/81)). `save`
//! validates them through [`crate::domain::Column::new`] and
//! [`crate::domain::MobilePhase::new`], builds the model with
//! [`crate::models::LangmuirSingle::from_domain`] or
//! [`crate::models::LangmuirMulti::from_domain`], and writes it through
//! the model's derived `Serialize`, under its typetag root key
//! ([#82](https://github.com/biface/chromatography/issues/82)). The
//! constructors derive `dz`/`fe`/`ue` (and `stationary_fraction`), so the
//! writer and [`crate::config::model::load_model`] share one field list.

use std::path::PathBuf;

use anyhow::anyhow;
use dynamic_cli::error::ExecutionError;
use dynamic_cli::{CommandHandler, DynamicCliError, ExecutionContext, ParsedArgs};
use serde_yaml::{Mapping, Value};

use super::builders::{
    InjectionBuilder, ModelBuilder, MultiModelBuilder, ScenarioBuilder, SingleModelBuilder,
    SolverBuilder,
};
use super::context::ChromContext;
use super::support::{path_to_str, to_cli_err};
use crate::domain::{Column, ColumnError, MobilePhase};
use crate::models::{LangmuirMulti, LangmuirSingle, SpeciesParams, TemporalInjection};
use crate::physics::PhysicalModel;

/// `save` command handler.
pub struct SaveHandler;

impl CommandHandler for SaveHandler {
    fn execute(
        &self,
        ctx: &mut dyn ExecutionContext,
        args: &ParsedArgs,
    ) -> dynamic_cli::Result<()> {
        let chrom_ctx = ctx
            .as_any_mut()
            .downcast_mut::<ChromContext>()
            .ok_or_else(|| {
                DynamicCliError::from(ExecutionError::ContextDowncastFailed {
                    expected_type: "ChromContext".to_string(),
                    suggestion: None,
                })
            })?;

        let project_dir_str = args.get_scalar("project-dir").unwrap_or(".");
        chrom_ctx
            .set_project_dir(project_dir_str)
            .map_err(|e| to_cli_err(anyhow!("{e}")))?;
        let project_dir: PathBuf = chrom_ctx.project_dir().to_path_buf();

        let target = args
            .get_scalar("target")
            .ok_or_else(|| to_cli_err(anyhow!("--target is required")))?;
        let file = args
            .get_scalar("file")
            .ok_or_else(|| to_cli_err(anyhow!("--file is required")))?;

        let content = match target {
            "model-single" => match chrom_ctx.pending_model() {
                Some(ModelBuilder::Single(single)) => {
                    build_model_single(single).map_err(to_cli_err)?
                }
                Some(ModelBuilder::Multi(_)) => {
                    return Err(to_cli_err(anyhow!(
                        "cannot save 'model-single': the pending model is currently \
                         multi-species — use --target model-multi, or start over with \
                         config --model single ..."
                    )));
                }
                None => {
                    return Err(to_cli_err(anyhow!(
                        "cannot save 'model-single': no pending model in this session \
                         (config --model single ... first)"
                    )));
                }
            },
            "model-multi" => match chrom_ctx.pending_model() {
                Some(ModelBuilder::Multi(multi)) => build_model_multi(multi).map_err(to_cli_err)?,
                Some(ModelBuilder::Single(_)) => {
                    return Err(to_cli_err(anyhow!(
                        "cannot save 'model-multi': the pending model is currently \
                         single-species — use --target model-single, or start over with \
                         config --model multi/species ..."
                    )));
                }
                None => {
                    return Err(to_cli_err(anyhow!(
                        "cannot save 'model-multi': no pending model in this session \
                         (config --model multi/species ... first)"
                    )));
                }
            },
            "solver" => {
                let solver = chrom_ctx.pending_solver().ok_or_else(|| {
                    to_cli_err(anyhow!(
                        "cannot save 'solver': no pending solver in this session \
                         (config --solver ... first)"
                    ))
                })?;
                build_solver(solver).map_err(to_cli_err)?
            }
            "scenario" => {
                // Unlike model-single/model-multi/solver, an entirely empty
                // scenario is a legitimate save: every scenario.yml field is
                // optional to load_scenario (initial_condition defaults to
                // "zero", default_injection/injections default to none) —
                // there is no required-field error path for this target.
                let scenario = chrom_ctx.pending_scenario().cloned().unwrap_or_default();
                build_scenario(&scenario).map_err(to_cli_err)?
            }
            other => {
                // Defensive only: commands.yml's `choices` list means dcli
                // itself rejects anything else before this handler runs.
                return Err(to_cli_err(anyhow!("unsupported --target '{other}'")));
            }
        };

        let file_path = project_dir.join(file);
        std::fs::write(&file_path, content).map_err(|e| {
            to_cli_err(anyhow!(
                "failed to write '{}': {e}",
                path_to_str(&file_path).unwrap_or(file)
            ))
        })?;

        Ok(())
    }
}

// ============================================================================
// YAML builders
// ============================================================================

/// Returns `value`, or a named "required field missing" error mentioning
/// both the field and the target — never lets a `None` slip through to
/// become a YAML `null`.
fn require<T>(value: Option<T>, field: &str, target: &str) -> anyhow::Result<T> {
    value.ok_or_else(|| anyhow!("cannot save '{target}': required field '{field}' is not set"))
}

/// Checks that the four domain inputs of a pending model are set and
/// physically valid, and returns them as the [`Column`] and
/// [`MobilePhase`] the Langmuir constructors are built from.
///
/// A missing input is reported by [`require`]; an invalid one names the
/// `config` option to fix (`porosity`, `velocity`, `column-length`,
/// `n-points`). Nothing is written in either case.
fn domain_inputs(
    porosity: Option<f64>,
    velocity: Option<f64>,
    column_length: Option<f64>,
    n_points: Option<usize>,
    target: &str,
) -> anyhow::Result<(Column, MobilePhase)> {
    let porosity = require(porosity, "porosity", target)?;
    let velocity = require(velocity, "velocity", target)?;
    let column_length = require(column_length, "column-length", target)?;
    let n_points = require(n_points, "n-points", target)?;

    let column = Column::new(column_length, n_points, porosity, None).map_err(|e| {
        let field = match e {
            ColumnError::InvalidLength(_) => "column-length",
            ColumnError::InvalidPoints(_) => "n-points",
            ColumnError::InvalidPorosity(_) => "porosity",
            // Not reachable: no diameter is passed above.
            ColumnError::InvalidDiameter(_) => "diameter",
        };
        anyhow!("cannot save '{target}': invalid '{field}' ({e})")
    })?;
    let mobile_phase = MobilePhase::new(velocity, None)
        .map_err(|e| anyhow!("cannot save '{target}': invalid 'velocity' ({e})"))?;

    Ok((column, mobile_phase))
}

/// Serialises a model to `model.yml`'s shape: the derived `Serialize`,
/// under the typetag root key (`LangmuirSingle:` / `LangmuirMulti:`) that
/// [`crate::config::model::load_model`] reads back.
fn serialise_model(model: &dyn PhysicalModel, target: &str) -> anyhow::Result<String> {
    serde_yaml::to_string(model).map_err(|e| anyhow!("failed to serialise {target}: {e}"))
}

/// Builds `model.yml`'s `LangmuirSingle:`-rooted shape from a
/// [`SingleModelBuilder`]. All seven inputs are required. The model is
/// built through [`LangmuirSingle::from_domain`], which cannot panic here:
/// [`domain_inputs`] has already checked, through [`Column::new`], the
/// three conditions `LangmuirSingle::new` asserts.
fn build_model_single(single: &SingleModelBuilder) -> anyhow::Result<String> {
    const TARGET: &str = "model-single";
    let lambda = require(single.lambda, "lambda", TARGET)?;
    let langmuir_k = require(single.langmuir_k, "langmuir-k", TARGET)?;
    let port_number = require(single.port_number, "port-number", TARGET)?;
    let (column, mobile_phase) = domain_inputs(
        single.porosity,
        single.velocity,
        single.column_length,
        single.n_points,
        TARGET,
    )?;

    // The injection stays `None` in model.yml: scenario.yml supplies it.
    let model = LangmuirSingle::from_domain(
        &column,
        &mobile_phase,
        lambda,
        langmuir_k,
        port_number,
        TemporalInjection::None,
    );
    serialise_model(&model, TARGET)
}

/// Builds `model.yml`'s `LangmuirMulti:`-rooted shape from a
/// [`MultiModelBuilder`]. All four scalar inputs are required, at least
/// one species is required, and every species must itself have all four
/// fields set — a species missing `name` should be unreachable in practice
/// (`commands.yml` marks it `required: true`), but is still checked here
/// defensively rather than assumed. The model is built through
/// [`LangmuirMulti::from_domain`], whose checks (species parameters,
/// duplicate names) are reported as `cannot save 'model-multi': ...`.
fn build_model_multi(multi: &MultiModelBuilder) -> anyhow::Result<String> {
    const TARGET: &str = "model-multi";
    let (column, mobile_phase) = domain_inputs(
        multi.porosity,
        multi.velocity,
        multi.column_length,
        multi.n_points,
        TARGET,
    )?;

    // Checked here rather than left to LangmuirMulti::new, so the message
    // can point at the command that adds a species.
    if multi.species.is_empty() {
        return Err(anyhow!(
            "cannot save '{TARGET}': at least one species is required \
             (config --model species name=... ...)"
        ));
    }

    let mut species = Vec::with_capacity(multi.species.len());
    for (index, builder) in multi.species.iter().enumerate() {
        let unnamed_context = format!("{TARGET} (species #{index})");
        let name = require(builder.name.clone(), "name", &unnamed_context)?;
        let named_context = format!("{TARGET} species '{name}'");
        let lambda = require(builder.lambda, "lambda", &named_context)?;
        let langmuir_k = require(builder.langmuir_k, "langmuir-k", &named_context)?;
        let port_number = require(builder.port_number, "port-number", &named_context)?;

        // The injection stays `None` in model.yml: scenario.yml supplies it.
        species.push(SpeciesParams::new(
            name,
            lambda,
            langmuir_k,
            port_number,
            TemporalInjection::None,
        ));
    }

    let model = LangmuirMulti::from_domain(&column, &mobile_phase, species)
        .map_err(|e| anyhow!("cannot save '{TARGET}': {e}"))?;
    serialise_model(&model, TARGET)
}

/// Builds `solver.yml`'s flat (no root wrapper key) shape from a
/// [`SolverBuilder`]. `type`/`total_time`/`time_steps` are required; `step`
/// is written only when set — an absent key means the same "full
/// trajectory" default as an explicit `null` to `load_solver`, so omitting
/// it is preferred over writing a literal `null`.
fn build_solver(solver: &SolverBuilder) -> anyhow::Result<String> {
    const TARGET: &str = "solver";
    let solver_type = require(solver.solver_type.clone(), "type", TARGET)?;
    let total_time = require(solver.total_time, "total-time", TARGET)?;
    let time_steps = require(solver.time_steps, "time-steps", TARGET)?;

    let mut fields = Mapping::new();
    fields.insert("type".into(), solver_type.into());
    fields.insert("total_time".into(), total_time.into());
    fields.insert("time_steps".into(), time_steps.into());
    if let Some(step) = solver.step {
        fields.insert("step".into(), step.into());
    }

    serde_yaml::to_string(&Value::Mapping(fields))
        .map_err(|e| anyhow!("failed to serialise {TARGET}: {e}"))
}

/// Builds `scenario.yml`'s flat shape from a [`ScenarioBuilder`]. Every
/// field is optional — see the `"scenario"` match arm in
/// [`SaveHandler::execute`] for why there is no required-field error path
/// for this target.
fn build_scenario(scenario: &ScenarioBuilder) -> anyhow::Result<String> {
    let mut fields = Mapping::new();

    if let Some(initial_condition) = &scenario.initial_condition {
        fields.insert("initial_condition".into(), initial_condition.clone().into());
    }

    if let Some(default) = &scenario.default_injection {
        fields.insert(
            "default_injection".into(),
            injection_to_value(default, "scenario default_injection")?,
        );
    }

    if !scenario.species_overrides.is_empty() {
        let mut overrides = Vec::with_capacity(scenario.species_overrides.len());
        for (species, injection) in &scenario.species_overrides {
            let context = format!("scenario injection override for '{species}'");
            let mut entry = match injection_to_value(injection, &context)? {
                Value::Mapping(m) => m,
                _ => unreachable!("injection_to_value always returns a Mapping"),
            };
            entry.insert("species".into(), species.clone().into());
            overrides.push(Value::Mapping(entry));
        }
        fields.insert("injections".into(), Value::Sequence(overrides));
    }

    serde_yaml::to_string(&Value::Mapping(fields))
        .map_err(|e| anyhow!("failed to serialise scenario: {e}"))
}

/// Builds one injection block (`default_injection` or one entry of
/// `injections`). `type` is required and selects which further fields are
/// required — `Gaussian` needs `center`/`width`/`peak-concentration`,
/// `Dirac` needs `time`/`amount`, `None` needs nothing else.
fn injection_to_value(injection: &InjectionBuilder, context: &str) -> anyhow::Result<Value> {
    let injection_type = require(injection.injection_type.clone(), "type", context)?;

    let mut m = Mapping::new();
    m.insert("type".into(), injection_type.clone().into());

    match injection_type.as_str() {
        "Gaussian" => {
            m.insert(
                "center".into(),
                require(injection.center, "center", context)?.into(),
            );
            m.insert(
                "width".into(),
                require(injection.width, "width", context)?.into(),
            );
            m.insert(
                "peak_concentration".into(),
                require(injection.peak_concentration, "peak-concentration", context)?.into(),
            );
        }
        "Dirac" => {
            m.insert(
                "time".into(),
                require(injection.time, "time", context)?.into(),
            );
            m.insert(
                "amount".into(),
                require(injection.amount, "amount", context)?.into(),
            );
        }
        "None" => {}
        other => {
            return Err(anyhow!(
                "{context}: unknown injection type '{other}' (expected Gaussian, Dirac, or None)"
            ));
        }
    }

    Ok(Value::Mapping(m))
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::builders::SpeciesBuilder;
    use crate::cli::config::ConfigHandler;
    use crate::config::model::load_model;
    use crate::config::solver::load_solver;
    use dynamic_cli::parser::cli_parser::{OptionOccurrence, ParsedValue};
    use std::collections::HashMap;

    fn temp_project_dir() -> tempfile::TempDir {
        tempfile::tempdir().expect("failed to create temp dir")
    }

    fn model_occurrence(discriminant: &str, pairs: &[(&str, &str)]) -> OptionOccurrence {
        OptionOccurrence {
            discriminant: discriminant.to_string(),
            params: pairs
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
        }
    }

    fn model_args(occurrences: Vec<OptionOccurrence>) -> ParsedArgs {
        let mut map = HashMap::new();
        map.insert("model".to_string(), ParsedValue::Repeated(occurrences));
        ParsedArgs::new(map)
    }

    fn save_args(project_dir: &std::path::Path, target: &str, file: &str) -> ParsedArgs {
        ParsedArgs::from_scalars(HashMap::from([
            (
                "project-dir".to_string(),
                project_dir.to_string_lossy().into_owned(),
            ),
            ("target".to_string(), target.to_string()),
            ("file".to_string(), file.to_string()),
        ]))
    }

    // ── model-single round-trip (acceptance criterion) ──────────────────

    #[test]
    fn test_model_single_round_trips_through_load_model() {
        let dir = temp_project_dir();
        let mut ctx = ChromContext::new();

        ConfigHandler
            .execute(
                &mut ctx,
                &model_args(vec![model_occurrence(
                    "single",
                    &[
                        ("lambda", "1.2"),
                        ("langmuir-k", "0.4"),
                        ("port-number", "2.0"),
                        ("porosity", "0.4"),
                        ("velocity", "0.001"),
                        ("column-length", "0.25"),
                        ("n-points", "100"),
                    ],
                )]),
            )
            .expect("config must succeed");

        SaveHandler
            .execute(
                &mut ctx,
                &save_args(dir.path(), "model-single", "model.yml"),
            )
            .expect("save must succeed");

        let model = load_model(dir.path().join("model.yml").to_str().unwrap())
            .expect("the saved file must load back successfully");
        assert_eq!(model.points(), 100);
        assert_eq!(
            model.name(),
            "Langmuir single specie with temporal injection"
        );
    }

    #[test]
    fn test_model_multi_round_trips_through_load_model() {
        let dir = temp_project_dir();
        let mut ctx = ChromContext::new();

        ConfigHandler
            .execute(
                &mut ctx,
                &model_args(vec![
                    model_occurrence(
                        "multi",
                        &[
                            ("n-points", "50"),
                            ("porosity", "0.4"),
                            ("velocity", "0.001"),
                            ("column-length", "0.25"),
                        ],
                    ),
                    model_occurrence(
                        "species",
                        &[
                            ("name", "A"),
                            ("lambda", "1.0"),
                            ("langmuir-k", "0.5"),
                            ("port-number", "1"),
                        ],
                    ),
                    model_occurrence(
                        "species",
                        &[
                            ("name", "B"),
                            ("lambda", "1.0"),
                            ("langmuir-k", "2.0"),
                            ("port-number", "1"),
                        ],
                    ),
                ]),
            )
            .expect("config must succeed");

        SaveHandler
            .execute(&mut ctx, &save_args(dir.path(), "model-multi", "model.yml"))
            .expect("save must succeed");

        let model = load_model(dir.path().join("model.yml").to_str().unwrap())
            .expect("the saved file must load back successfully");
        assert_eq!(model.points(), 50);
        assert_eq!(model.name(), "Langmuir Multi-Species");
    }

    #[test]
    fn test_solver_round_trips_through_load_solver() {
        let dir = temp_project_dir();
        let mut ctx = ChromContext::new();
        ctx.merge_solver(SolverBuilder {
            solver_type: Some("RK4".to_string()),
            total_time: Some(600.0),
            time_steps: Some(10_000),
            step: None,
        });

        SaveHandler
            .execute(&mut ctx, &save_args(dir.path(), "solver", "solver.yml"))
            .expect("save must succeed");

        let solver_config = load_solver(dir.path().join("solver.yml").to_str().unwrap())
            .expect("the saved file must load back successfully");
        assert_eq!(solver_config.solver_name, "RK4");
        assert!(solver_config.config.step.is_none());
    }

    // ── #81: derived values come from the domain inputs ────────────────

    /// Reads back the saved file as a YAML tree, under its typetag root key.
    fn saved_fields(dir: &std::path::Path, root: &str) -> serde_yaml::Value {
        let content = std::fs::read_to_string(dir.join("model.yml")).unwrap();
        let value: serde_yaml::Value = serde_yaml::from_str(&content).unwrap();
        value[root].clone()
    }

    #[test]
    fn test_model_single_derived_values_match_the_constructor_formulas() {
        let dir = temp_project_dir();
        let mut ctx = ChromContext::new();
        ctx.merge_model_single(SingleModelBuilder {
            lambda: Some(1.2),
            langmuir_k: Some(0.4),
            port_number: Some(2.0),
            porosity: Some(0.4),
            velocity: Some(0.001),
            column_length: Some(0.25),
            n_points: Some(100),
        });

        SaveHandler
            .execute(
                &mut ctx,
                &save_args(dir.path(), "model-single", "model.yml"),
            )
            .expect("save must succeed");

        // Exact equality on purpose: same expressions, same order of
        // operations as LangmuirSingle::new.
        let fields = saved_fields(dir.path(), "LangmuirSingle");
        assert_eq!(fields["dz"].as_f64(), Some(0.25 / 100.0));
        assert_eq!(fields["fe"].as_f64(), Some((1.0 - 0.4) / 0.4));
        assert_eq!(fields["ue"].as_f64(), Some(0.001 / 0.4));
        assert!(fields.get("porosity").is_none());
        assert!(fields.get("velocity").is_none());
    }

    #[test]
    fn test_model_multi_derived_values_match_the_constructor_formulas() {
        let dir = temp_project_dir();
        let mut ctx = ChromContext::new();
        ctx.merge_model_multi(MultiModelBuilder {
            n_points: Some(50),
            porosity: Some(0.4),
            velocity: Some(0.001),
            column_length: Some(0.25),
            species: Vec::new(),
        });
        ctx.add_species(SpeciesBuilder {
            name: Some("A".to_string()),
            lambda: Some(1.0),
            langmuir_k: Some(0.5),
            port_number: Some(1),
        });

        SaveHandler
            .execute(&mut ctx, &save_args(dir.path(), "model-multi", "model.yml"))
            .expect("save must succeed");

        // Exact equality on purpose: same expressions, same order of
        // operations as LangmuirMulti::new.
        let fields = saved_fields(dir.path(), "LangmuirMulti");
        assert_eq!(fields["porosity"].as_f64(), Some(0.4));
        assert_eq!(fields["velocity"].as_f64(), Some(0.001));
        assert_eq!(fields["dz"].as_f64(), Some(0.25 / 50.0));
        assert_eq!(fields["fe"].as_f64(), Some((1.0 - 0.4) / 0.4));
        assert_eq!(fields["ue"].as_f64(), Some(0.001 / 0.4));
        assert_eq!(fields["stationary_fraction"].as_f64(), Some(1.0 - 0.4));
    }

    #[test]
    fn test_saving_an_invalid_domain_input_names_it_and_writes_nothing() {
        let valid = SingleModelBuilder {
            lambda: Some(1.2),
            langmuir_k: Some(0.4),
            port_number: Some(2.0),
            porosity: Some(0.4),
            velocity: Some(0.001),
            column_length: Some(0.25),
            n_points: Some(100),
        };
        let cases = [
            (
                "porosity",
                SingleModelBuilder {
                    porosity: Some(1.0),
                    ..valid.clone()
                },
            ),
            (
                "velocity",
                SingleModelBuilder {
                    velocity: Some(0.0),
                    ..valid.clone()
                },
            ),
            (
                "column-length",
                SingleModelBuilder {
                    column_length: Some(-0.25),
                    ..valid.clone()
                },
            ),
            (
                "n-points",
                SingleModelBuilder {
                    n_points: Some(1),
                    ..valid.clone()
                },
            ),
        ];

        for (field, builder) in cases {
            let dir = temp_project_dir();
            let mut ctx = ChromContext::new();
            ctx.merge_model_single(builder);

            let err = SaveHandler
                .execute(
                    &mut ctx,
                    &save_args(dir.path(), "model-single", "model.yml"),
                )
                .expect_err("an invalid domain input must be rejected");
            assert!(
                err.to_string().contains(&format!("'{field}'")),
                "error should name '{field}', got: {err}"
            );
            assert!(
                !dir.path().join("model.yml").exists(),
                "no file should be written when '{field}' is invalid"
            );
        }
    }

    #[test]
    fn test_saving_model_multi_with_an_invalid_porosity_names_it() {
        let dir = temp_project_dir();
        let mut ctx = ChromContext::new();
        ctx.merge_model_multi(MultiModelBuilder {
            n_points: Some(50),
            porosity: Some(0.0),
            velocity: Some(0.001),
            column_length: Some(0.25),
            species: Vec::new(),
        });
        ctx.add_species(SpeciesBuilder {
            name: Some("A".to_string()),
            lambda: Some(1.0),
            langmuir_k: Some(0.5),
            port_number: Some(1),
        });

        let err = SaveHandler
            .execute(&mut ctx, &save_args(dir.path(), "model-multi", "model.yml"))
            .expect_err("porosity = 0 must be rejected");
        assert!(err.to_string().contains("'porosity'"));
        assert!(!dir.path().join("model.yml").exists());
    }

    // ── missing required field (acceptance criterion) ───────────────────

    #[test]
    fn test_saving_model_single_with_a_missing_field_names_it() {
        let dir = temp_project_dir();
        let mut ctx = ChromContext::new();
        ConfigHandler
            .execute(
                &mut ctx,
                &model_args(vec![model_occurrence("single", &[("lambda", "1.2")])]),
            )
            .expect("config must succeed");

        let err = SaveHandler
            .execute(
                &mut ctx,
                &save_args(dir.path(), "model-single", "model.yml"),
            )
            .expect_err("must fail — only 'lambda' was set");
        assert!(err.to_string().contains("langmuir-k"));
        assert!(
            !dir.path().join("model.yml").exists(),
            "no file should be written on failure"
        );
    }

    #[test]
    fn test_saving_model_multi_with_no_species_is_an_explicit_error() {
        let dir = temp_project_dir();
        let mut ctx = ChromContext::new();
        ConfigHandler
            .execute(
                &mut ctx,
                &model_args(vec![model_occurrence(
                    "multi",
                    &[
                        ("n-points", "50"),
                        ("porosity", "0.4"),
                        ("velocity", "0.001"),
                        ("column-length", "0.25"),
                    ],
                )]),
            )
            .expect("config must succeed");

        let err = SaveHandler
            .execute(&mut ctx, &save_args(dir.path(), "model-multi", "model.yml"))
            .expect_err("must fail — no species were added");
        assert!(err.to_string().contains("species"));
    }

    #[test]
    fn test_saving_model_multi_with_a_species_missing_a_field_names_it() {
        let dir = temp_project_dir();
        let mut ctx = ChromContext::new();
        ctx.merge_model_multi(MultiModelBuilder {
            n_points: Some(50),
            porosity: Some(0.4),
            velocity: Some(0.001),
            column_length: Some(0.25),
            species: Vec::new(),
        });
        ctx.add_species(SpeciesBuilder {
            name: Some("A".to_string()),
            lambda: Some(1.0),
            langmuir_k: None, // missing on purpose
            port_number: Some(1),
        });

        let err = SaveHandler
            .execute(&mut ctx, &save_args(dir.path(), "model-multi", "model.yml"))
            .expect_err("must fail — species 'A' is missing langmuir-k");
        assert!(err.to_string().contains("langmuir-k"));
        assert!(err.to_string().contains('A'));
    }

    // ── #82: LangmuirMulti::new checks, reported at save time ────────────

    /// A two-species pending model, each species valid unless overridden.
    fn ctx_with_two_species(first: SpeciesBuilder, second: SpeciesBuilder) -> ChromContext {
        let mut ctx = ChromContext::new();
        ctx.merge_model_multi(MultiModelBuilder {
            n_points: Some(50),
            porosity: Some(0.4),
            velocity: Some(0.001),
            column_length: Some(0.25),
            species: Vec::new(),
        });
        ctx.add_species(first);
        ctx.add_species(second);
        ctx
    }

    fn species(name: &str, langmuir_k: f64) -> SpeciesBuilder {
        SpeciesBuilder {
            name: Some(name.to_string()),
            lambda: Some(1.0),
            langmuir_k: Some(langmuir_k),
            port_number: Some(1),
        }
    }

    #[test]
    fn test_saving_model_multi_with_duplicate_species_names_is_an_explicit_error() {
        let dir = temp_project_dir();
        let mut ctx = ctx_with_two_species(species("A", 0.5), species("A", 2.0));

        let err = SaveHandler
            .execute(&mut ctx, &save_args(dir.path(), "model-multi", "model.yml"))
            .expect_err("two species named 'A' must be rejected at save");
        let message = err.to_string();
        assert!(
            message.contains("cannot save 'model-multi'"),
            "got: {message}"
        );
        assert!(
            message.contains("Duplicate species name 'A'"),
            "got: {message}"
        );
        assert!(!dir.path().join("model.yml").exists());
    }

    #[test]
    fn test_saving_model_multi_with_an_invalid_species_parameter_names_the_species() {
        let dir = temp_project_dir();
        let mut ctx = ctx_with_two_species(species("A", 0.5), species("B", 0.0));

        let err = SaveHandler
            .execute(&mut ctx, &save_args(dir.path(), "model-multi", "model.yml"))
            .expect_err("K̃ = 0 must be rejected at save");
        let message = err.to_string();
        assert!(
            message.contains("cannot save 'model-multi'"),
            "got: {message}"
        );
        assert!(message.contains("'B'"), "got: {message}");
        assert!(!dir.path().join("model.yml").exists());
    }

    #[test]
    fn test_saving_solver_with_a_missing_field_names_it() {
        let dir = temp_project_dir();
        let mut ctx = ChromContext::new();
        ctx.merge_solver(SolverBuilder {
            solver_type: Some("RK4".to_string()),
            total_time: None, // missing on purpose
            time_steps: Some(10_000),
            step: None,
        });

        let err = SaveHandler
            .execute(&mut ctx, &save_args(dir.path(), "solver", "solver.yml"))
            .expect_err("must fail — 'total-time' was never set");
        assert!(err.to_string().contains("total-time"));
    }

    // ── other explicit errors ────────────────────────────────────────────

    #[test]
    fn test_saving_without_any_pending_model_is_an_explicit_error() {
        let dir = temp_project_dir();
        let mut ctx = ChromContext::new();

        let err = SaveHandler
            .execute(
                &mut ctx,
                &save_args(dir.path(), "model-single", "model.yml"),
            )
            .expect_err("must fail — no pending model at all");
        assert!(err.to_string().contains("no pending model"));
    }

    #[test]
    fn test_saving_wrong_shape_target_is_an_explicit_error() {
        let dir = temp_project_dir();
        let mut ctx = ChromContext::new();
        ctx.merge_model_single(SingleModelBuilder {
            lambda: Some(1.2),
            ..Default::default()
        });

        let err = SaveHandler
            .execute(&mut ctx, &save_args(dir.path(), "model-multi", "model.yml"))
            .expect_err("must fail — the pending model is single, not multi");
        assert!(err.to_string().contains("single-species"));
    }

    // ── scenario: empty is legitimate ────────────────────────────────────

    #[test]
    fn test_saving_an_empty_scenario_succeeds() {
        let dir = temp_project_dir();
        let mut ctx = ChromContext::new();

        SaveHandler
            .execute(&mut ctx, &save_args(dir.path(), "scenario", "scenario.yml"))
            .expect("an entirely empty scenario is a legitimate save");
        assert!(dir.path().join("scenario.yml").exists());
    }

    #[test]
    fn test_saving_scenario_with_default_injection_and_override() {
        let dir = temp_project_dir();
        let mut ctx = ChromContext::new();
        ctx.set_scenario_initial_condition("zero");
        ctx.merge_scenario_default_injection(InjectionBuilder {
            injection_type: Some("Gaussian".to_string()),
            center: Some(10.0),
            width: Some(3.0),
            peak_concentration: Some(0.1),
            ..Default::default()
        });
        ctx.merge_scenario_species_override(
            "Erythorbic",
            InjectionBuilder {
                injection_type: Some("Dirac".to_string()),
                time: Some(5.0),
                amount: Some(0.05),
                ..Default::default()
            },
        );

        SaveHandler
            .execute(&mut ctx, &save_args(dir.path(), "scenario", "scenario.yml"))
            .expect("save must succeed");

        let content = std::fs::read_to_string(dir.path().join("scenario.yml")).unwrap();
        let value: serde_yaml::Value = serde_yaml::from_str(&content).unwrap();
        assert_eq!(value["initial_condition"].as_str(), Some("zero"));
        assert_eq!(
            value["default_injection"]["type"].as_str(),
            Some("Gaussian")
        );
        assert_eq!(
            value["injections"][0]["species"].as_str(),
            Some("Erythorbic")
        );
    }
}
