//! `config` command (alias `build`) — build model/solver/scenario
//! configuration interactively, field by field, without hand-writing YAML.
//!
//! Every `--model`/`--solver`/`--scenario` occurrence is repeatable
//! (DD-016, [#53](https://github.com/biface/chromatography/issues/53)) and
//! merges into [`ChromContext`](crate::cli::context::ChromContext)'s pending-configuration slots (see
//! [`crate::cli::builders`]) — nothing here is validated against the real
//! model/solver/scenario types; that happens only at `save`/`run`.
//!
//! # Scope of this file today
//!
//! `--model single`/`multi`/`species` (#68, #69), `--solver` (#70), and
//! `--initial-condition`/`--injection` (#71) are all wired up; `save`
//! ([#72](https://github.com/biface/chromatography/issues/72)) lives in
//! [`crate::cli::save`]. Since
//! [#81](https://github.com/biface/chromatography/issues/81), `--model
//! single`/`multi` take domain inputs (`porosity`, `velocity`,
//! `column-length`, `n-points`) and never the derived `dz`/`fe`/`ue`.

use std::collections::HashMap;

use anyhow::anyhow;
use dynamic_cli::error::ExecutionError;
use dynamic_cli::{CommandHandler, DynamicCliError, ExecutionContext, ParsedArgs};

use super::builders::{
    InjectionBuilder, ModelBuilder, MultiModelBuilder, SingleModelBuilder, SolverBuilder,
    SpeciesBuilder,
};
use super::context::ChromContext;
use super::support::to_cli_err;

/// `config`/`build` command handler.
///
/// See the module-level doc comment for what is and is not wired up yet.
pub struct ConfigHandler;

impl CommandHandler for ConfigHandler {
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

        if let Some(occurrences) = args.get_repeated("model") {
            for occurrence in occurrences {
                match occurrence.discriminant.as_str() {
                    "single" => {
                        let fields = parse_single_fields(&occurrence.params).map_err(to_cli_err)?;
                        if let Some(warning) = chrom_ctx.merge_model_single(fields) {
                            eprintln!("{warning}");
                        }
                    }
                    "multi" => {
                        let fields = parse_multi_fields(&occurrence.params).map_err(to_cli_err)?;
                        if let Some(warning) = chrom_ctx.merge_model_multi(fields) {
                            eprintln!("{warning}");
                        }
                    }
                    "species" => {
                        let species =
                            parse_species_fields(&occurrence.params).map_err(to_cli_err)?;
                        if let Some(warning) = chrom_ctx.add_species(species) {
                            eprintln!("{warning}");
                        }
                    }
                    other => {
                        // Defensive only: commands.yml's `choices` list means
                        // dcli itself rejects anything else before this
                        // handler ever runs.
                        return Err(to_cli_err(anyhow!(
                            "unsupported --model discriminant '{other}'"
                        )));
                    }
                }
            }
        }

        if let Some(occurrences) = args.get_repeated("solver") {
            for occurrence in occurrences {
                // The discriminant itself ("RK4" or "Euler") *is* the
                // solver type here — commands.yml's `choices: [RK4, Euler]`
                // is the only source of truth for valid values, so nothing
                // is re-validated against it in this handler.
                let fields = parse_solver_fields(&occurrence.discriminant, &occurrence.params)
                    .map_err(to_cli_err)?;
                chrom_ctx.merge_solver(fields);
            }
        }

        let scenario_requested = args.get_scalar("initial-condition").is_some()
            || args.get_repeated("injection").is_some();
        if scenario_requested && chrom_ctx.pending_model().is_none() {
            return Err(to_cli_err(anyhow!(
                "config --initial-condition/--injection requires a pending model \
                 (config --model single/multi/species) earlier in the session — \
                 without one there is no species list to validate a \
                 species-override against"
            )));
        }

        if let Some(value) = args.get_scalar("initial-condition") {
            chrom_ctx.set_scenario_initial_condition(value);
        }

        if let Some(occurrences) = args.get_repeated("injection") {
            // Snapshot before the loop: an immutable borrow of `chrom_ctx`
            // that must end before the loop's mutable calls, not one held
            // across it. Species added by an earlier occurrence in the
            // *same* execute() call are not yet visible here — only
            // species from prior, already-applied `config` invocations
            // are, which matches the sequential nature of dcli's command
            // chaining (each chained command is a separate execute() call).
            let known_species = known_species_names(chrom_ctx);

            for occurrence in occurrences {
                match occurrence.discriminant.as_str() {
                    "default" => {
                        let injection =
                            parse_injection_fields(&occurrence.params).map_err(to_cli_err)?;
                        chrom_ctx.merge_scenario_default_injection(injection);
                    }
                    "species-override" => {
                        let species = occurrence.params.get("species").ok_or_else(|| {
                            to_cli_err(anyhow!(
                                "--injection species-override requires a 'species' sub-parameter"
                            ))
                        })?;
                        if !known_species.iter().any(|name| name == species) {
                            return Err(to_cli_err(anyhow!(
                                "--injection species-override names species '{species}', \
                                 which is not in the pending model's species list {known_species:?}"
                            )));
                        }
                        let injection =
                            parse_injection_fields(&occurrence.params).map_err(to_cli_err)?;
                        chrom_ctx.merge_scenario_species_override(species, injection);
                    }
                    other => {
                        // Defensive only: commands.yml's `choices` list
                        // means dcli itself rejects anything else before
                        // this handler ever runs.
                        return Err(to_cli_err(anyhow!(
                            "unsupported --injection discriminant '{other}'"
                        )));
                    }
                }
            }
        }

        Ok(())
    }
}

/// Species names already present in the pending model, if any — `Multi`
/// only; `Single` and an empty slot both have none. Used to validate
/// `--injection species-override species=...` before accepting it.
fn known_species_names(ctx: &ChromContext) -> Vec<String> {
    match ctx.pending_model() {
        Some(ModelBuilder::Multi(multi)) => multi
            .species
            .iter()
            .filter_map(|s| s.name.clone())
            .collect(),
        _ => Vec::new(),
    }
}

/// Reads the seven domain-input sub-parameters of a `--model single ...`
/// occurrence into a [`SingleModelBuilder`]. The derived values (`dz`,
/// `fe`, `ue`) are not accepted here; they are computed when the model is
/// built (#81).
///
/// Each value has already been type-validated by `dynamic-cli` against
/// `commands.yml`'s `option_parameters` declaration (stored as a string
/// regardless, like every other option/argument value) — the `.parse()`
/// calls here are a defensive second check, not the primary validation.
fn parse_single_fields(params: &HashMap<String, String>) -> anyhow::Result<SingleModelBuilder> {
    Ok(SingleModelBuilder {
        lambda: parse_optional_f64(params, "lambda")?,
        langmuir_k: parse_optional_f64(params, "langmuir-k")?,
        port_number: parse_optional_f64(params, "port-number")?,
        porosity: parse_optional_f64(params, "porosity")?,
        velocity: parse_optional_f64(params, "velocity")?,
        column_length: parse_optional_f64(params, "column-length")?,
        n_points: parse_optional_usize(params, "n-points")?,
    })
}

/// Reads the four domain-input scalar sub-parameters of a `--model multi
/// ...` occurrence into a [`MultiModelBuilder`]. The derived values (`dz`,
/// `fe`, `ue`, `stationary_fraction`) are not accepted here (#81). `species` is
/// always empty here — species are added exclusively through
/// [`parse_species_fields`] / [`ChromContext::add_species`], never through
/// this occurrence, so ordering across chained occurrences stays
/// predictable (see [`MultiModelBuilder::merge_scalars`]).
fn parse_multi_fields(params: &HashMap<String, String>) -> anyhow::Result<MultiModelBuilder> {
    Ok(MultiModelBuilder {
        n_points: parse_optional_usize(params, "n-points")?,
        porosity: parse_optional_f64(params, "porosity")?,
        velocity: parse_optional_f64(params, "velocity")?,
        column_length: parse_optional_f64(params, "column-length")?,
        species: Vec::new(),
    })
}

/// Reads one `--model species name=... ...` occurrence into a
/// [`SpeciesBuilder`]. `name` is required by `commands.yml` (`required:
/// true` in `option_parameters.species`), so `dynamic-cli` itself rejects
/// an occurrence missing it before this function ever runs.
fn parse_species_fields(params: &HashMap<String, String>) -> anyhow::Result<SpeciesBuilder> {
    Ok(SpeciesBuilder {
        name: params.get("name").cloned(),
        lambda: parse_optional_f64(params, "lambda")?,
        langmuir_k: parse_optional_f64(params, "langmuir-k")?,
        port_number: parse_optional_u32(params, "port-number")?,
    })
}

/// Reads one `--solver <RK4|Euler> total-time=... time-steps=... [step=...]`
/// occurrence into a [`SolverBuilder`]. `discriminant` becomes
/// `solver_type` directly — it already carries the solver name, so there is
/// no separate `type=...` sub-parameter to also read. `step` is genuinely
/// optional here: an occurrence that omits it produces `step: None`,
/// matching `solver.yml`'s own "absent means full trajectory" convention
/// rather than introducing a new one.
fn parse_solver_fields(
    discriminant: &str,
    params: &HashMap<String, String>,
) -> anyhow::Result<SolverBuilder> {
    Ok(SolverBuilder {
        solver_type: Some(discriminant.to_string()),
        total_time: parse_optional_f64(params, "total-time")?,
        time_steps: parse_optional_usize(params, "time-steps")?,
        step: parse_optional_usize(params, "step")?,
    })
}

/// Reads the shared sub-parameters of an `--injection <default|species-override>
/// ...` occurrence into an [`InjectionBuilder`]. `species` (for
/// `species-override`) is read and validated separately by the caller, not
/// here — this function only knows about the fields an injection itself
/// carries (`type`, `center`, `width`, `peak-concentration`, `time`,
/// `amount`), regardless of discriminant.
fn parse_injection_fields(params: &HashMap<String, String>) -> anyhow::Result<InjectionBuilder> {
    Ok(InjectionBuilder {
        injection_type: params.get("type").cloned(),
        center: parse_optional_f64(params, "center")?,
        width: parse_optional_f64(params, "width")?,
        peak_concentration: parse_optional_f64(params, "peak-concentration")?,
        time: parse_optional_f64(params, "time")?,
        amount: parse_optional_f64(params, "amount")?,
    })
}

fn parse_optional_f64(params: &HashMap<String, String>, key: &str) -> anyhow::Result<Option<f64>> {
    params
        .get(key)
        .map(|raw| {
            raw.parse::<f64>()
                .map_err(|e| anyhow!("invalid float for '--model ... {key}=...': '{raw}' ({e})"))
        })
        .transpose()
}

fn parse_optional_usize(
    params: &HashMap<String, String>,
    key: &str,
) -> anyhow::Result<Option<usize>> {
    params
        .get(key)
        .map(|raw| {
            raw.parse::<usize>()
                .map_err(|e| anyhow!("invalid integer for '--model ... {key}=...': '{raw}' ({e})"))
        })
        .transpose()
}

fn parse_optional_u32(params: &HashMap<String, String>, key: &str) -> anyhow::Result<Option<u32>> {
    params
        .get(key)
        .map(|raw| {
            raw.parse::<u32>().map_err(|e| {
                anyhow!("invalid integer for '--model species {key}=...': '{raw}' ({e})")
            })
        })
        .transpose()
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use dynamic_cli::parser::cli_parser::{OptionOccurrence, ParsedValue};

    /// Builds a `ParsedArgs` with a single "model" key carrying the given
    /// occurrences — mirrors the `source_args` test helper in `app.rs`.
    fn model_args(occurrences: Vec<OptionOccurrence>) -> ParsedArgs {
        let mut map = HashMap::new();
        map.insert("model".to_string(), ParsedValue::Repeated(occurrences));
        ParsedArgs::new(map)
    }

    fn single_occurrence(pairs: &[(&str, &str)]) -> OptionOccurrence {
        occurrence("single", pairs)
    }

    fn occurrence(discriminant: &str, pairs: &[(&str, &str)]) -> OptionOccurrence {
        OptionOccurrence {
            discriminant: discriminant.to_string(),
            params: pairs
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
        }
    }

    /// The seven `--model single` domain inputs, TFA reference values.
    const SINGLE_FIELDS: [(&str, &str); 7] = [
        ("lambda", "1.2"),
        ("langmuir-k", "0.4"),
        ("port-number", "2.0"),
        ("porosity", "0.4"),
        ("velocity", "0.001"),
        ("column-length", "0.25"),
        ("n-points", "100"),
    ];

    #[test]
    fn test_one_call_sets_all_seven_fields() {
        let mut ctx = ChromContext::new();
        let args = model_args(vec![single_occurrence(&SINGLE_FIELDS)]);

        ConfigHandler
            .execute(&mut ctx, &args)
            .expect("must succeed");

        match ctx.pending_model() {
            Some(ModelBuilder::Single(single)) => {
                assert_eq!(single.lambda, Some(1.2));
                assert_eq!(single.langmuir_k, Some(0.4));
                assert_eq!(single.port_number, Some(2.0));
                assert_eq!(single.porosity, Some(0.4));
                assert_eq!(single.velocity, Some(0.001));
                assert_eq!(single.column_length, Some(0.25));
                assert_eq!(single.n_points, Some(100));
            }
            other => panic!("expected Single, got {other:?}"),
        }
    }

    #[test]
    fn test_seven_chained_calls_produce_the_same_pending_state_as_one() {
        let mut ctx_one_call = ChromContext::new();
        ConfigHandler
            .execute(
                &mut ctx_one_call,
                &model_args(vec![single_occurrence(&SINGLE_FIELDS)]),
            )
            .expect("must succeed");

        let mut ctx_chained = ChromContext::new();
        for field in SINGLE_FIELDS {
            ConfigHandler
                .execute(
                    &mut ctx_chained,
                    &model_args(vec![single_occurrence(&[field])]),
                )
                .expect("must succeed");
        }

        match (ctx_one_call.pending_model(), ctx_chained.pending_model()) {
            (Some(ModelBuilder::Single(a)), Some(ModelBuilder::Single(b))) => {
                assert_eq!(a, b);
            }
            other => panic!("expected two Single builders, got {other:?}"),
        }
    }

    #[test]
    fn test_no_model_occurrence_leaves_pending_model_untouched() {
        let mut ctx = ChromContext::new();
        let args = model_args(vec![]);

        ConfigHandler
            .execute(&mut ctx, &args)
            .expect("must succeed");

        assert!(ctx.pending_model().is_none());
    }

    #[test]
    fn test_invalid_float_is_reported_with_the_offending_field() {
        let mut ctx = ChromContext::new();
        let args = model_args(vec![single_occurrence(&[("lambda", "not-a-number")])]);

        let err = ConfigHandler
            .execute(&mut ctx, &args)
            .expect_err("must fail");
        assert!(err.to_string().contains("lambda"));
    }

    // ── #69: --model multi / --model species ────────────────────────────

    #[test]
    fn test_multi_scalar_fields_are_set() {
        let mut ctx = ChromContext::new();
        let args = model_args(vec![occurrence(
            "multi",
            &[
                ("n-points", "100"),
                ("porosity", "0.4"),
                ("velocity", "0.001"),
                ("column-length", "0.25"),
            ],
        )]);

        ConfigHandler
            .execute(&mut ctx, &args)
            .expect("must succeed");

        match ctx.pending_model() {
            Some(ModelBuilder::Multi(multi)) => {
                assert_eq!(multi.n_points, Some(100));
                assert_eq!(multi.porosity, Some(0.4));
                assert_eq!(multi.velocity, Some(0.001));
                assert_eq!(multi.column_length, Some(0.25));
                assert!(multi.species.is_empty());
            }
            other => panic!("expected Multi, got {other:?}"),
        }
    }

    // ── #81: derived values are no longer accepted ──────────────────────

    /// Parses `tokens` against the real `config` definition from the
    /// embedded `commands.yml`, the way `dynamic-cli` does before any
    /// handler runs.
    fn parse_config_tokens(tokens: &[&str]) -> dynamic_cli::Result<HashMap<String, ParsedValue>> {
        let config = dynamic_cli::config::loader::load_yaml(crate::cli::COMMANDS_YML)
            .expect("embedded commands.yml must load");
        let definition = config
            .commands
            .iter()
            .find(|c| c.name == "config")
            .expect("config command must be declared");
        let args: Vec<String> = tokens.iter().map(|t| t.to_string()).collect();
        dynamic_cli::CliParser::new(definition).parse_typed(&args)
    }

    #[test]
    fn test_domain_inputs_are_accepted_by_dcli() {
        parse_config_tokens(&[
            "--model",
            "single",
            "porosity=0.4",
            "velocity=0.001",
            "--model",
            "multi",
            "porosity=0.4",
            "velocity=0.001",
        ])
        .expect("domain inputs must parse for single and multi");
    }

    #[test]
    fn test_removed_derived_values_are_rejected_by_dcli() {
        for (discriminant, key) in [
            ("single", "dz"),
            ("single", "fe"),
            ("single", "ue"),
            ("multi", "dz"),
            ("multi", "fe"),
            ("multi", "ue"),
            ("multi", "stationary-fraction"),
        ] {
            let token = format!("{key}=0.5");
            let err = parse_config_tokens(&["--model", discriminant, &token])
                .expect_err("a removed sub-parameter must be rejected");
            assert!(
                err.to_string().contains(key),
                "--model {discriminant} {token}: error should name '{key}', got: {err}"
            );
        }
    }

    #[test]
    fn test_two_chained_species_occurrences_produce_a_two_element_list_in_order() {
        let mut ctx = ChromContext::new();

        ConfigHandler
            .execute(
                &mut ctx,
                &model_args(vec![occurrence(
                    "species",
                    &[
                        ("name", "Ascorbic"),
                        ("lambda", "1.0"),
                        ("langmuir-k", "1.1"),
                        ("port-number", "2"),
                    ],
                )]),
            )
            .expect("must succeed");

        ConfigHandler
            .execute(
                &mut ctx,
                &model_args(vec![occurrence(
                    "species",
                    &[("name", "Erythorbic"), ("lambda", "0.9")],
                )]),
            )
            .expect("must succeed");

        match ctx.pending_model() {
            Some(ModelBuilder::Multi(multi)) => {
                assert_eq!(multi.species.len(), 2);
                assert_eq!(multi.species[0].name.as_deref(), Some("Ascorbic"));
                assert_eq!(multi.species[0].port_number, Some(2));
                assert_eq!(multi.species[1].name.as_deref(), Some("Erythorbic"));
            }
            other => panic!("expected Multi, got {other:?}"),
        }
    }

    #[test]
    fn test_species_occurrence_alone_locks_multi_shape_without_prior_multi_call() {
        let mut ctx = ChromContext::new();
        let args = model_args(vec![occurrence("species", &[("name", "A")])]);

        ConfigHandler
            .execute(&mut ctx, &args)
            .expect("must succeed");

        assert!(matches!(ctx.pending_model(), Some(ModelBuilder::Multi(_))));
    }

    #[test]
    fn test_duplicate_species_name_accepted_at_this_construction_stage() {
        let mut ctx = ChromContext::new();
        let args = model_args(vec![
            occurrence("species", &[("name", "A")]),
            occurrence("species", &[("name", "A")]),
        ]);

        ConfigHandler
            .execute(&mut ctx, &args)
            .expect("must succeed");

        match ctx.pending_model() {
            Some(ModelBuilder::Multi(multi)) => assert_eq!(multi.species.len(), 2),
            other => panic!("expected Multi, got {other:?}"),
        }
    }

    #[test]
    fn test_species_missing_required_name_is_rejected_by_dcli_before_the_handler() {
        // dcli validates `option_parameters.species`'s `required: true` on
        // `name` before ParsedArgs ever reaches a handler — this test only
        // documents that our own parser fills a missing name with `None`
        // rather than panicking, in case that guarantee ever changes.
        let params: HashMap<String, String> = HashMap::new();
        let species = parse_species_fields(&params).expect("parsing itself does not fail");
        assert_eq!(species.name, None);
    }

    // ── #70: --solver ────────────────────────────────────────────────────

    fn solver_args(occurrences: Vec<OptionOccurrence>) -> ParsedArgs {
        let mut map = HashMap::new();
        map.insert("solver".to_string(), ParsedValue::Repeated(occurrences));
        ParsedArgs::new(map)
    }

    #[test]
    fn test_solver_discriminant_becomes_solver_type() {
        let mut ctx = ChromContext::new();
        let args = solver_args(vec![occurrence(
            "RK4",
            &[("total-time", "600"), ("time-steps", "10000")],
        )]);

        ConfigHandler
            .execute(&mut ctx, &args)
            .expect("must succeed");

        let solver = ctx.pending_solver().expect("must be set");
        assert_eq!(solver.solver_type.as_deref(), Some("RK4"));
        assert_eq!(solver.total_time, Some(600.0));
        assert_eq!(solver.time_steps, Some(10_000));
        assert_eq!(solver.step, None);
    }

    #[test]
    fn test_omitting_step_leaves_it_unset() {
        let mut ctx = ChromContext::new();
        let args = solver_args(vec![occurrence(
            "Euler",
            &[("total-time", "600"), ("time-steps", "5000")],
        )]);

        ConfigHandler
            .execute(&mut ctx, &args)
            .expect("must succeed");

        let solver = ctx.pending_solver().expect("must be set");
        assert_eq!(
            solver.step, None,
            "omitted 'step' must stay unset, not default to 0 or 1"
        );
    }

    #[test]
    fn test_solver_step_is_set_when_given() {
        let mut ctx = ChromContext::new();
        let args = solver_args(vec![occurrence(
            "RK4",
            &[
                ("total-time", "600"),
                ("time-steps", "10000"),
                ("step", "100"),
            ],
        )]);

        ConfigHandler
            .execute(&mut ctx, &args)
            .expect("must succeed");

        assert_eq!(ctx.pending_solver().unwrap().step, Some(100));
    }

    #[test]
    fn test_solver_fields_merge_across_chained_calls() {
        let mut ctx = ChromContext::new();
        ConfigHandler
            .execute(
                &mut ctx,
                &solver_args(vec![occurrence("RK4", &[("total-time", "600")])]),
            )
            .expect("must succeed");
        ConfigHandler
            .execute(
                &mut ctx,
                &solver_args(vec![occurrence("RK4", &[("time-steps", "10000")])]),
            )
            .expect("must succeed");

        let solver = ctx.pending_solver().expect("must be set");
        assert_eq!(solver.total_time, Some(600.0));
        assert_eq!(solver.time_steps, Some(10_000));
    }

    // ── #71: --initial-condition / --injection ──────────────────────────

    fn scenario_args(
        initial_condition: Option<&str>,
        occurrences: Vec<OptionOccurrence>,
    ) -> ParsedArgs {
        let mut map = HashMap::new();
        if let Some(value) = initial_condition {
            map.insert(
                "initial-condition".to_string(),
                ParsedValue::Scalar(value.to_string()),
            );
        }
        if !occurrences.is_empty() {
            map.insert("injection".to_string(), ParsedValue::Repeated(occurrences));
        }
        ParsedArgs::new(map)
    }

    fn model_with_one_species(ctx: &mut ChromContext) {
        ConfigHandler
            .execute(
                ctx,
                &model_args(vec![occurrence("species", &[("name", "Ascorbic")])]),
            )
            .expect("must succeed");
    }

    #[test]
    fn test_scenario_before_any_model_is_an_explicit_error() {
        let mut ctx = ChromContext::new();
        let args = scenario_args(Some("zero"), vec![]);

        let err = ConfigHandler
            .execute(&mut ctx, &args)
            .expect_err("must fail without a pending model");
        assert!(err.to_string().contains("pending model"));
    }

    #[test]
    fn test_initial_condition_is_set_once_a_model_exists() {
        let mut ctx = ChromContext::new();
        model_with_one_species(&mut ctx);

        ConfigHandler
            .execute(&mut ctx, &scenario_args(Some("zero"), vec![]))
            .expect("must succeed");

        assert_eq!(
            ctx.pending_scenario().unwrap().initial_condition.as_deref(),
            Some("zero")
        );
    }

    #[test]
    fn test_default_injection_merges() {
        let mut ctx = ChromContext::new();
        model_with_one_species(&mut ctx);

        ConfigHandler
            .execute(
                &mut ctx,
                &scenario_args(
                    None,
                    vec![occurrence(
                        "default",
                        &[
                            ("type", "Gaussian"),
                            ("center", "10.0"),
                            ("width", "3.0"),
                            ("peak-concentration", "0.1"),
                        ],
                    )],
                ),
            )
            .expect("must succeed");

        let default_injection = ctx
            .pending_scenario()
            .unwrap()
            .default_injection
            .as_ref()
            .expect("must be set");
        assert_eq!(
            default_injection.injection_type.as_deref(),
            Some("Gaussian")
        );
        assert_eq!(default_injection.center, Some(10.0));
    }

    #[test]
    fn test_species_override_naming_a_known_species_succeeds() {
        let mut ctx = ChromContext::new();
        model_with_one_species(&mut ctx); // "Ascorbic"

        ConfigHandler
            .execute(
                &mut ctx,
                &scenario_args(
                    None,
                    vec![occurrence(
                        "species-override",
                        &[("species", "Ascorbic"), ("type", "Dirac"), ("time", "5.0")],
                    )],
                ),
            )
            .expect("must succeed");

        let overrides = &ctx.pending_scenario().unwrap().species_overrides;
        assert_eq!(overrides.len(), 1);
        assert_eq!(overrides[0].0, "Ascorbic");
    }

    #[test]
    fn test_species_override_naming_an_unknown_species_is_an_explicit_error() {
        let mut ctx = ChromContext::new();
        model_with_one_species(&mut ctx); // "Ascorbic" only

        let err = ConfigHandler
            .execute(
                &mut ctx,
                &scenario_args(
                    None,
                    vec![occurrence(
                        "species-override",
                        &[
                            ("species", "Erythorbic"),
                            ("type", "Dirac"),
                            ("time", "5.0"),
                        ],
                    )],
                ),
            )
            .expect_err("must fail — 'Erythorbic' is not in the pending model");
        assert!(err.to_string().contains("Erythorbic"));
    }

    #[test]
    fn test_species_override_against_a_single_species_model_is_an_explicit_error() {
        let mut ctx = ChromContext::new();
        ConfigHandler
            .execute(
                &mut ctx,
                &model_args(vec![single_occurrence(&[("lambda", "1.2")])]),
            )
            .expect("must succeed");

        let err = ConfigHandler
            .execute(
                &mut ctx,
                &scenario_args(
                    None,
                    vec![occurrence(
                        "species-override",
                        &[("species", "Anything"), ("type", "Dirac"), ("time", "5.0")],
                    )],
                ),
            )
            .expect_err("a single-species model has no species list to override against");
        assert!(err.to_string().contains("Anything"));
    }
}
