# Changelog

All notable changes to `chrom-rs` are documented here.

Format: [Keep a Changelog](https://keepachangelog.com/en/1.0.0/)  
Versioning: [SemVer](https://semver.org/)

---

## [Unreleased]

---

## [0.7.0] — 2026-12-09

### Breaking changes
- `config --model single` takes the domain inputs `porosity` and `velocity`; `dz`, `fe` and `ue` are removed. `config --model multi` drops `dz`, `fe`, `ue` and `stationary-fraction`, and keeps `n-points`, `porosity`, `velocity` and `column-length`. `--model species` is unchanged. A script that still passes a removed key fails at parse time with `dynamic-cli`'s unknown-parameter error, which lists the valid keys. Migration: replace `fe=... ue=...` with the `porosity` and `velocity` they came from (`fe = (1 − ε)/ε`, `ue = u/ε`) and drop `dz`, which follows from `column-length` and `n-points`. The `model.yml` format does not change ([#81](https://github.com/biface/chromatography/issues/81)).
- `cli::builders`: `SingleModelBuilder` loses its `dz`, `fe` and `ue` fields and gains `porosity` and `velocity`; `MultiModelBuilder` loses `dz`, `fe`, `ue` and `stationary_fraction`. Both now carry the model's domain inputs only ([#81](https://github.com/biface/chromatography/issues/81)).

### Added
- Minimum supported Rust version declared: `rust-version = "1.88"` in `Cargo.toml`, found with `cargo msrv find` (the floor comes from `home` 0.5.12, pulled in by `dynamic-cli` 0.9.0 through `rustyline`). Under DQ-017, raising it is a breaking change ([#80](https://github.com/biface/chromatography/issues/80)).
- `ci.yml`: `msrv` job, on pull requests after `test`. It reads `rust-version` from `Cargo.toml`, installs that toolchain and runs `cargo check --locked --lib` with default features and with `--all-features`. Dev-dependencies are outside the MSRV contract ([#80](https://github.com/biface/chromatography/issues/80)).
- `ci.yml`: `doc-check` job, on every push and pull request after `fmt`. It runs `cargo doc --no-deps` with `RUSTDOCFLAGS=-D warnings`, once for the public items (what docs.rs builds) and once with `--document-private-items` (what GitHub Pages deploys), and prints the toolchain version it ran with. It follows the runner's stable toolchain on purpose. The deploying `doc` job now depends on it ([#83](https://github.com/biface/chromatography/issues/83)).
- `ci.yml`: `semver-checks` job, on pull requests after `test`. `cargo semver-checks --all-features` compares the crate with the latest version published on crates.io and blocks when the version bump does not cover the API changes; a second, non-blocking run with `--release-type patch` lists every breaking change ([#86](https://github.com/biface/chromatography/issues/86)).
- `.github/workflows/audit.yml`: `cargo-audit` against the committed `Cargo.lock` on every push, on pull requests to `staging/**` and `master`, and weekly on `master`. Any RustSec vulnerability fails the check; unmaintained, unsound and yanked crates are reported as warnings ([#93](https://github.com/biface/chromatography/issues/93)).
- `.github/dependabot.yml`: one grouped pull request per week against `master` for GitHub Actions versions. Cargo dependencies are not watched: advisories are caught by the audit workflow and lockfile updates stay manual for the MSRV ([#94](https://github.com/biface/chromatography/issues/94)).

### Changed
- GitHub Actions bumped by Dependabot: `actions/checkout` 5 → 7, `actions/cache` 5 → 6, `codecov/codecov-action` 6 → 7, `actions/upload-artifact` 6 → 7, `release-drafter/release-drafter` 6 → 7 ([#96](https://github.com/biface/chromatography/pull/96)).
- Published versions older than 0.6.0 retired: 0.4.1 and 0.5.0 yanked on crates.io (0.2.0 to 0.4.0 already were), GitHub releases and tags before v0.6.0 deleted, the misplaced `v0.4.0` tag included. Their entries below are kept and marked `[YANKED]`; the 0.6.0 entry no longer claims the crate was unpublished ([#84](https://github.com/biface/chromatography/issues/84)).
- `Cargo.lock`: pin-project-lite 0.2.17 (yanked) replaced with 0.2.19; no other dependency changes.
- `Cargo.toml`: unused `num` dependency and `cargo-llvm-cov` dev-dependency removed. `cargo-llvm-cov` is a command-line tool, installed separately by `coverage.yml`; as a dev-dependency it pulled 40 crates into the lockfile, among them `quick-xml`, `ruzstd` and `tar` versions with RustSec advisories ([#93](https://github.com/biface/chromatography/issues/93)).
- `Cargo.lock`: `serde_json` 1.0.147 → 1.0.157 (RUSTSEC-2026-0649, -0650, -0659; pulls `zmij` 0.1.9 → 1.0.23), `crossbeam-epoch` 0.9.18 → 0.9.20 (RUSTSEC-2026-0204), yanked `clipboard-win` 5.4.1 → 5.4.3 and `chacha20` 0.10.0 → 0.10.2, and `anyhow` 1.0.103, `rand` 0.10.1, `rustix` 1.1.6 for unsound advisories; one `cargo update --precise` per crate ([#93](https://github.com/biface/chromatography/issues/93)).
- `mirror.yml`: skipped for runs triggered by Dependabot, which get no repository secrets ([#94](https://github.com/biface/chromatography/issues/94)).
- `save --target model-single|model-multi` derives `dz`, `fe`, `ue` (and `stationary_fraction` for multi-species) from the pending domain inputs, through `domain::Column` and `domain::MobilePhase`, with the same formulas as the Langmuir constructors. It now rejects an out-of-range `porosity`, `velocity`, `column-length` or `n-points` with an error naming the option, before writing anything; it previously checked only that fields were set. ([#81](https://github.com/biface/chromatography/issues/81)).
- `save --target model-single|model-multi` builds the model through `LangmuirSingle::from_domain` / `LangmuirMulti::from_domain` and writes it with the derived `Serialize` under its typetag root key, instead of a hand-built `serde_yaml::Value` tree. The writer and `load_model` now share one field list, kept in step by the compiler; the `model.yml` produced is unchanged, byte for byte ([#82](https://github.com/biface/chromatography/issues/82)).
- `save --target model-multi` now rejects duplicate species names and invalid species parameters (λ < 0, K̃ ≤ 0, N = 0) through `LangmuirMulti::new`'s own checks, reported as `cannot save 'model-multi': ...` with nothing written. `config` still accepts them, as planned by [#69](https://github.com/biface/chromatography/issues/69) ([#82](https://github.com/biface/chromatography/issues/82)).
- `LangmuirMulti::new`: typo fixed in the duplicate-name error message ("Duplicate species name '…' in initial species list"), now reachable from `save` ([#82](https://github.com/biface/chromatography/issues/82)).
- `config::model` rustdoc: the `LangmuirSingle` and `LangmuirMulti` examples are now `examples/config/tfa/model.yml` and `examples/config/ascorbic_erythorbic/model.yml`, included with `include_str!`, instead of hand-written blocks that no longer loaded (`porosity`/`velocity`/`nz` on `LangmuirSingle`, missing derived fields on `LangmuirMulti`). A unit test loads both files, so the documentation cannot drift from what `load_model` reads ([#83](https://github.com/biface/chromatography/issues/83)).
- rustdoc: the 18 warnings of `cargo doc --no-deps --document-private-items` (11 without the flag) are fixed. Sixteen came from `src/cli/`. 26 modules were documented twice, by `///` on its `mod` declaration and by `//!` in its file; rustdoc 1.97 then resolves the `//!` links in the parent module, and newer rustdoc (1.100) also reports redundant explicit links in such docs, without a source location. Each module is now documented once, by its `//!`: the `///` on the 26 `mod` declarations are removed (their content was already in the module docs, the module table of the crate root keeps the summaries), the first line of `physics`, `solver` and `output` takes the more precise summary, and links resolve in the module itself, with plain `[`Name`]` where the name is in scope. The public `cli` docs name the crate-private `support` module as code rather than linking to it. The other two warnings (`solver/mod.rs`, `output/export/csv.rs`) were names out of scope ([#83](https://github.com/biface/chromatography/issues/83)).
- rustdoc of `LangmuirMulti`: the `dz` field gave $L/(N_z - 1)$ while the constructor computes $L/N_z$; it now states the finite-volume convention already documented on `LangmuirSingle`. The `species` field's link to `add_species` rendered as literal brackets. In `config/mod.rs`, a stray `//!` closed the loader table and swallowed the blank line before the next heading ([#83](https://github.com/biface/chromatography/issues/83)).
- `README.md`/`README.fr.md`, `src/cli/mod.rs`, `src/main.rs`: `config --model` usage updated for the domain inputs ([#81](https://github.com/biface/chromatography/issues/81)).
- `Cargo.toml`: version `0.6.0` → `0.7.0`, so that `cargo-semver-checks` measures the breaking changes of this cycle against a minor bump.
- `README.md`/`README.fr.md`: installation snippet `chrom-rs = "0.6"` → `"0.7"`.
- `Cargo.lock` is now tracked: it was ignored by `.gitignore`. The `msrv` job runs with `--locked`, CI cache keys now hash a real lockfile, and release binaries build from pinned versions ([#80](https://github.com/biface/chromatography/issues/80)).
- `README.md`/`README.fr.md`: MSRV stated in the Installation section ([#80](https://github.com/biface/chromatography/issues/80)).
- `.github/ISSUE_TEMPLATE/`: the generic `decision.yml` form is replaced by one form per decision category — `decision-architecture.yml` (`[DA-NNN]`), `decision-design.yml` (`[DD-NNN]`), `decision-technical.yml` (`[DT-NNN]`) and `decision-quality.yml` (`[DQ-NNN]`). The category comes from the form, the identifier lives in the title only (the `DD Identifier` field is gone), and a `Summary` field is added. `Target version` accepts `None (exit criterion, no fixed milestone)` for 1.0.0 exit criteria (DQ-017, [#78](https://github.com/biface/chromatography/issues/78)). Priority, effort and ecosystem options match the repository labels; `build` joins the scopes. No FEM-invariant field: it only concerns decisions touching oxiflow, as already settled by #22 and #23 ([#79](https://github.com/biface/chromatography/issues/79)).

---

## [0.6.0] — 2026-09-09

### Added
- `src/cli/builders.rs` — pending-configuration builder types (`ModelBuilder`, `SingleModelBuilder`, `MultiModelBuilder`, `SpeciesBuilder`, `SolverBuilder`, `ScenarioBuilder`, `InjectionBuilder`) for the interactive `config`/`build` command surface (DD-016, [#53](https://github.com/biface/chromatography/issues/53), [#67](https://github.com/biface/chromatography/issues/67)). Every field is optional and unvalidated at this stage; validation is deferred to `save`/`run`.
- `ChromContext` gains three builder slots (`pending_model`, `pending_solver`, `pending_scenario`) plus accessors and merge methods (`merge_model_single`, `merge_model_multi`, `add_species`, `merge_solver`, `set_scenario_initial_condition`, `merge_scenario_default_injection`, `merge_scenario_species_override`). Repeated calls into the same target merge field by field (last-write-wins per field); a `species` occurrence alone is enough to lock the model slot into multi-species shape, no prior scalar `multi` call required ([#67](https://github.com/biface/chromatography/issues/67)).
- `ShapeSwitch` — returned by `merge_model_single`/`merge_model_multi`/`add_species` when switching the pending model between single- and multi-species shape, so a future command handler can surface a visible warning instead of resetting silently ([#67](https://github.com/biface/chromatography/issues/67)).
- `config` command (alias `build`), with `--model single lambda=... langmuir-k=... port-number=... column-length=... n-points=... dz=... fe=... ue=...` — the first target of the interactive configuration surface (DD-016). All eight fields are optional and repeatable occurrences merge field by field into `ChromContext`'s pending model, matching the semantics established in `#67` ([#68](https://github.com/biface/chromatography/issues/68)).
- `--model multi n-points=... porosity=... velocity=... column-length=... dz=... fe=... ue=... stationary-fraction=...` and `--model species name=... lambda=... langmuir-k=... port-number=...`, extending the same `--model` option's `choices`/`option_parameters` rather than adding a new option. A `species` occurrence alone locks the pending model into multi-species shape — no prior scalar `multi` call is required. Species accumulate in call order across chained occurrences; a repeated species name is accepted at this stage, name-collision checking is deferred to `save`/`run` ([#69](https://github.com/biface/chromatography/issues/69)).
- `--solver RK4 total-time=... time-steps=... [step=...]` / `--solver Euler total-time=... time-steps=... [step=...]` — the discriminant itself (`RK4`/`Euler`) is the solver type, no separate `type=...` sub-parameter. `step` genuinely optional: an occurrence omitting it leaves `pending_solver.step` unset, matching `solver.yml`'s own "absent means full trajectory" convention ([#70](https://github.com/biface/chromatography/issues/70)).
- `--initial-condition zero` and `--injection <default|species-override> type=... center=... width=... peak-concentration=... time=... amount=...`. Both require a pending model earlier in the session — `config` fails with an explicit error otherwise, since a `species-override` would have no species list to validate against. A `species-override` naming a species absent from the pending model (including any single-species model, which has none) is also an explicit error, not a silent drop ([#71](https://github.com/biface/chromatography/issues/71)).
- `save` command — serialises a pending `config`/`build` slot (`model-single`, `model-multi`, `solver`, or `scenario`) to a real `model.yml`/`solver.yml`/`scenario.yml` file, in exactly the shape `load_model`/`load_solver`/`load_scenario` already expect. Every required field is validated before anything is written — a missing field is a named error, never a YAML `null`. Built as a `serde_yaml::Value` tree rather than through `LangmuirSingle`/`LangmuirMulti` directly, since their fields are private and their public constructors take raw physical inputs (`porosity`/`velocity`) rather than the already-precomputed `dz`/`fe`/`ue` a pending model carries ([#72](https://github.com/biface/chromatography/issues/72)).
- `.github/workflows/release-binary.yml` — builds `cargo build --release --bin chrom-rs` on every pushed `vX.Y.Z` tag, verifies via `ldd` that it does not link `fontconfig`/`freetype` (see #61), packages it with `LICENSE-APACHE`, `LICENSE-DEJAVU.txt`, `README.md`/`README.fr.md`, and `examples/config/`, and attaches the tarball + `.sha256` to the GitHub Release for that tag. Deliberately decoupled from `release-drafter.yml` — reacts only to the tag, doesn't read or depend on the drafted release notes. `actions/checkout@v5`, `actions/cache@v5`, `softprops/action-gh-release@v3` — all already on the Node 24 runtime (issue #75's audit).

### Changed
- `Cargo.toml` — `version = "0.5.0"` → `"0.6.0"`; `dynamic-cli` `0.6.0` → `0.9.0` (unblocks DD-026 command chaining, shipped in dcli 0.8.0 "Chain Reaction"; 0.9.0 chosen over 0.8.0 to avoid a second migration, since #73 already assumes 0.9.0's `ReplInterface`). No breaking change identified for `CommandHandler`/`ParsedArgs`/`OptionOccurrence`, the only dcli-facing surface `chrom-rs` uses.
- `README.md`/`README.fr.md` — `chrom-rs = "0.5"` → `"0.6"`; Features bullet and Config-file interface section updated to mention `config`/`build` + `save`, kept in sync between the two languages.
- `src/main.rs` — `# Usage` doc comment updated to include `config`/`build` and `save`, which were missing (stale since #68) — no functional change, `build_app()` already loaded every command from `commands.yml` regardless of what this comment documented ([#74](https://github.com/biface/chromatography/issues/74)).
- `ci.yml`, `coverage.yml`, `mirror.yml`: `actions/checkout` v4 → v5, `actions/cache` v4 → v5 (both confirmed fully backward-compatible — Node 24 runtime only, no input changes). `coverage.yml`: `actions/upload-artifact` v4 → v6, `codecov/codecov-action` v4 → v6 (v5 of each still defaults to Node 20 per their own changelogs, so v4 → v5 alone would not have cleared the deprecation warning). `codecov-action`'s v5 breaking rename (`file:` → `files:`) does not apply here — this workflow already used the plural `files:` key. `peaceiris/actions-gh-pages@v4` and `release-drafter/release-drafter@v6` audited; no evidence found that either still targets Node 20, left unchanged ([#75](https://github.com/biface/chromatography/issues/75)).
- **`src/cli/` module consolidation**: `src/cli/app.rs` (which had grown to hold `ChromContext`, `ContextError`, `RunHandler`, and every helper shared or not) is split into `context.rs` (`ChromContext`/`ContextError`), `support.rs` (helpers shared by more than one handler: `to_cli_err`, `resolve_source_optional`, `path_to_str`), and `run.rs` (`RunHandler` plus the helpers used exclusively by it: `resolve_source`, `resolve_new_outputs`, `resolve_species_names`, `resolve_export_map`, and the private model-file readers). `config_handler.rs`/`save_handler.rs` are renamed to `config.rs`/`save.rs` for naming consistency with `run.rs`/`check.rs`. **Breaking public path change**: `chrom_rs::cli::app::ChromContext` → `chrom_rs::cli::context::ChromContext`; `chrom_rs::cli::app::RunHandler` → `chrom_rs::cli::run::RunHandler`. No behavioural change — pure move, verified test-by-test against the pre-consolidation content. No external impact yet — the crate isn't published on crates.io (issue #37 still open).

### Fixed
- **Silent data corruption**: `LangmuirMulti::compute_physics`'s parallel dispatch branch iterated `(0..n_species)` instead of `(0..self.n_points)` when building `rows` via `into_par_iter().map(&compute_row)` — `compute_row(i)` computes the physics for spatial point `i`, not species `i`. Whenever `n_points * n_species > 999` (the parallel dispatch threshold) with the default `parallel` feature enabled, only the first `n_species` rows were ever computed; every other spatial row — including the column outlet — stayed at its zero-initialized value for the rest of the simulation, with no crash and no visible sign anything was wrong. One-line fix: `(0..n_species)` → `(0..self.n_points)`, matching the sequential branch a few lines below, which was always correct ([#65](https://github.com/biface/chromatography/issues/65), merged to `master` 2026-08-22, commit `0cdafc3`, never previously recorded in this changelog). **Retroactively invalidates two benchmark findings** measured before the fix, both re-measured and corrected: the reported "5.5x speedup at n_species=9→10" was this bug (corrected: ~2.1x), and the reported `O(n^1.42)` parallel vs `O(n^2.21)` serial split was this bug too (both regimes now measure ~`O(n^2.1–2.2)`; the parallel/serial crossover at `n_species=2` now measures *slower* than serial, not faster). All 7 affected benchmark groups in `benches/langmuir_performance.rs` re-run and re-archived against the fix.

---

## [0.5.0] — 2026-08-14

### Added
- `--source <model|scenario|solver> file=...` and `--output <csv|svg|png|json> file=...`, repeatable options with sub-parameters (built on `dynamic-cli` 0.6.0's `repeatable`/`option_parameters` — see [dcli#21](https://github.com/biface/dcli/issues/21) for that feature's own rationale), alongside the existing legacy scalar options (`--model`, `--output-csv`, etc.) — both syntaxes work, can be mixed across different roles/outputs in the same invocation, never both for the *same* role (ambiguity error). `svg`/`png` discriminants require a matching file extension, checked before any file is written.
- New `check` command (aliases: none; `run` gains the alias `solve`): validates whichever `--source <role> file=...` are given, using the exact same `load_model`/`load_scenario`/`load_solver` functions `run` itself uses, plus a plain inventory of `--project-dir`'s config-like files. No file classification or cross-combination testing — only what's explicitly asked for is validated.
- `benches/langmuir_performance.rs` — group 6, `bench_reference_cases`: Euler vs RK4 end-to-end `Solver::solve` time on the two real multi-species cases validated in #43/#44 (Ascorbic/Erythorbic, Glucose/Fructose), as opposed to groups 3/5 which explore synthetic n_species scaling ([#55](https://github.com/biface/chromatography/issues/55))
- `examples/validation_report.rs` — per-solver wall-clock solve time (`solve_time_ms.euler`, `solve_time_ms.rk4`, `solve_time_ms.rk4_over_euler_ratio`) added to the JSON report and console summary, alongside the existing `rsf_euler_vs_rk4` ([#55](https://github.com/biface/chromatography/issues/55))
- `examples/config/ascorbic_erythorbic/`, `examples/config/glucose_fructose/` — CLI-ready config directories (`model.yml`, `scenario.yml`, `solver_euler.yml`, `solver_rk4.yml`) exactly mirroring the physical and solver parameters of `MultiSpeciesCase::ascorbic_erythorbic()`/`glucose_fructose_linear()` in `validation/reference.rs` — usable directly with `chrom-rs run --output-plot` to produce a chromatogram matching the literature-validated cases ([#55](https://github.com/biface/chromatography/issues/55))
- `tools/plot_reference_cases_timing.rs` (`[[bin]] plot_reference_cases_timing`) — grouped bar chart of Euler vs RK4 mean solve time on the two real reference cases, reading Criterion `estimates.json` from `bench_reference_cases` ([#55](https://github.com/biface/chromatography/issues/55))
- `tools/plot_cost_accuracy.rs` (`[[bin]] plot_cost_accuracy`) — grouped bar chart of Euler vs RK4 solve time annotated with $R_{sf}$(Euler, RK4) per case, reading `validation_report.json` ([#55](https://github.com/biface/chromatography/issues/55))
- `benches/langmuir_performance.rs` — group 7, `bench_isotherm_evaluation_cost`: isolates a single `PhysicalModel::compute_physics` call (no PDE solve) for both real reference cases at matched n_points/n_species, to test whether the group 6 RK4/Euler ratio difference is actually explained by isotherm-evaluation cost ([#55](https://github.com/biface/chromatography/issues/55))
- `examples/stiffness_convergence.rs` — Δt convergence sweep (baseline `n_steps` ×1/×2/×5/×10/×25/×50) for both real reference cases, tracking $R_{sf}$(Euler, RK4) at each resolution with injection duration held fixed, to test the adsorption-front-stiffness hypothesis from the wiki write-up's "Perspective" section ([#55](https://github.com/biface/chromatography/issues/55))
- `tools/plot_stiffness_convergence.rs` (`[[bin]] plot_stiffness_convergence`) — log-log plot of $R_{sf}$(Euler, RK4) vs Δt per case, reading `stiffness_convergence.json` ([#55](https://github.com/biface/chromatography/issues/55))

### Changed
- `Cargo.toml` — added `[profile.release]` (`strip = true`, `lto = "thin"`, `codegen-units = 1`) — not previously tuned, building with Cargo's untouched defaults; needed before packaging a distributable binary
- `Cargo.toml` — `plotters`' default `ttf` feature (→ `font-kit` → `fontconfig`/`freetype`, a real dynamic runtime dependency on Linux, confirmed via `cargo tree -e normal -i font-kit`: `chrom-rs → plotters → font-kit`, not a `criterion`/dev-only artifact) swapped for `ab_glyph`, a pure-Rust font renderer with zero system dependency — see `binary-distribution-plan.md`, Variant B (the only variant built for this release). `default-features = false` with the same feature set `plotters`' own `default` provides, minus `ttf`, plus `ab_glyph`.
- `assets/fonts/DejaVuSans.ttf` (new, Bitstream Vera Fonts license, see `assets/fonts/LICENSE-DEJAVU.txt` — named distinctly from the crate's own top-level `LICENSE-APACHE` to avoid any ambiguity about which license governs what) embedded via `include_bytes!` and registered under the `"sans-serif"` family — the name every chart in this crate uses — through the new `chrom_rs::output::register_fonts()` (`src/output/visualization/fonts.rs`). Called at the top of `main()` in `src/main.rs` and in each of the 5 `tools/plot_*.rs` binaries (font registration is process-global, not shared across binaries). Only `FontStyle::Normal` is registered; `plotters` falls back to `Normal` for any unregistered style under the same family, and no chart in this crate requests Bold/Oblique today.
- `Cargo.toml` — `dynamic-cli` `0.2.0` → `0.6.0` ([#52](https://github.com/biface/chromatography/issues/52), DD-001)
- `src/cli/mod.rs` — `register_handler` → `register_sync_handler` (renamed in dcli 0.5.0; the old name is `#[deprecated]`, which `cargo clippy -- -D warnings` turns into a build error)
- `src/cli/app.rs` — `RunHandler::execute` and the internal `resolve_input_path` helper migrated from `&HashMap<String, String>` to `&ParsedArgs` (dcli 0.6.0): `args.get("x")` → `args.get_scalar("x")` for all 4 fields read directly (`project-dir`, `output-csv`, `output-plot`, `export-json`) plus the 3 fields resolved via `resolve_input_path` (`model`, `scenario`, `solver`)
- `src/cli/commands.yml` — `model`/`scenario`/`solver` on `run` moved from schema-level `required: true` to `required: false`; the "all three roles required, exactly once each" rule is now enforced in `RunHandler::execute` (`resolve_source`) rather than by `dynamic-cli` itself, since a role can now be satisfied by either syntax.
- `tools/plot_parallelism_threshold.rs` — added a marker on the n_points=100 measured point: both real reference cases (Ascorbic/Erythorbic, Glucose/Fructose) operate there (ops=200), well inside the serial regime ([#55](https://github.com/biface/chromatography/issues/55))

### Docs
- `benches/solver_performance.rs`, `benches/langmuir_performance.rs`, `tools/plot_parallelism_threshold.rs`, `tools/plot_species_response_curve.rs` — module-level rustdoc introductions rewritten to state the run command (`cargo bench --bench <name>` and, where applicable, the companion `cargo run --bin plot_*` invocation) up front ([#54](https://github.com/biface/chromatography/issues/54))
- `benches/langmuir_performance.rs`, `tools/plot_parallelism_threshold.rs`, `tools/plot_species_response_curve.rs` — rustdoc converted from bilingual FR/EN to English only, per the project's rustdoc convention (bilingual prose belongs in `//` code comments and the wiki, not `///`/`//!` rustdoc)

### Verified
- Neither real reference case crosses the Rayon parallelism threshold: n_points × n_species = 100 × 2 = 200 for both Ascorbic/Erythorbic and Glucose/Fructose, against a threshold of 999 ([#55](https://github.com/biface/chromatography/issues/55))

---

## [0.4.1] — 2026-08-06

### Added
- `validation/reference.rs` — two multi-species reference cases for `LangmuirMulti` ([#43](https://github.com/biface/chromatography/issues/43)):
  - `MultiSpeciesCase::ascorbic_erythorbic()` — competitive Langmuir (Nicoud 2015, Figure 5): $t_{R,A} = 448$ s, $t_{R,B} = 556$ s, $\Delta t_R = 108$ s
  - `MultiSpeciesCase::glucose_fructose_linear()` — linear regime only (Nicoud 2015, §10.1.2, Eq. (10.1), linear terms): Henry constants $K_{gl} = 0.27$, $K_{fr} = 0.46$ reproduced exactly via $\lambda = 0$, $N = 1$, $\tilde K = K_H / (1-\varepsilon)$
  - `validation/main.rs` — 3 new integration tests: per-species retention time (< 1 % error) for both cases, plus retention-time-gap check for the competitive case
- `examples/validation_report.rs` — on-demand structured JSON comparison report ([#44](https://github.com/biface/chromatography/issues/44)): simulated vs. reference peak position/amplitude, $R_{sf}$(Euler, RK4), and solver parameters (Δt, Δz, CFL) for every reference case; run via `cargo run --example validation_report`

### Fixed
- `validation/reference.rs`, `validation/dissimilarity.rs` — module-level rustdoc citations corrected: Lapidus & Amundson (1952) → Aris (1959) for the analytical PD model; Felinger & Guiochon → Nicoud (2015), §7.1 for the $R_{sf}$ criterion ([#43](https://github.com/biface/chromatography/issues/43))
- `cargo clippy --all-targets -- -D warnings` cleanup: 1 deny-by-default error and ~20 warnings, none previously visible to CI (`cargo clippy` omitted `--all-targets`/`--tests` — see `.github/workflows/ci.yml` below):
  - `src/physics/traits.rs` — ambiguous `3.14` scalar in `test_outlet_data_scalar` (`clippy::approx_constant`, deny-by-default)
  - `src/models/langmuir_multi.rs` — redundant `&` in a `format!` argument
  - `src/solver/boundary.rs` — `assert_eq!(x, true)` → `assert!(x)`
  - `src/solver/mod.rs` — redundant closure around `parallel_threshold`
  - `src/physics/data.rs` — `Vec` literal never mutated → array; manual indexed loop → `zip`
  - `examples/acids_multi.rs`, `examples/acids_from_config.rs` — 9 `for s in 0..n_species` loops idiomatized to iterators (2 similar-looking loops per file left untouched: they index two/three collections independently and are not needless-range-loop candidates)
  - `examples/diffusion.rs` — `.max(0.0).min(1.0)` → `.clamp(0.0, 1.0)`
  - `benches/langmuir_performance.rs` — unused `Rng` import (superseded by `RngExt::random_range` under `rand` 0.10), unused `use super::*;` in `mod tests`, doc-list indentation (×3)
  - `benches/solver_performance.rs` — unused loop variable `label` → `_label`
  - `tools/plot_species_response_curve.rs` — compile-time assertions wrapped in `const { assert!(..) }`
  - `src/solver/methods/euler.rs`, `rk4.rs` — `EulerSolver::default()` / `RK4Solver::default()` kept as-is with a justified `#[allow(clippy::default_constructed_unit_structs)]`: these tests specifically exercise the `Default` impl
  - `tests/solver_convergence.rs` — kept the `as f64` cast clippy flagged as `unnecessary_cast` (justified `#[allow]`): removing it triggers E0689 (ambiguous numeric type) on the following `.exp()` call, since inherent-method resolution runs before the type is otherwise pinned

### CI
- `.github/workflows/ci.yml` — clippy job extended to `cargo clippy --all-targets -- -D warnings`; previously omitted `--all-targets`/`--tests`, so `#[cfg(test)]` code, `examples/`, `benches/`, `tools/`, and standalone `[[test]]` crates (including `validation/`) were never checked

### Changed
- `Cargo.toml`: version bumped from `0.4.0` to `0.4.1`

---

## [0.4.0] — 2026-06-07

### Added
- `validation/` — standalone test crate for scientific validation (DD-012, [#17](https://github.com/biface/chromatography/issues/17), [#42](https://github.com/biface/chromatography/issues/42)):
  - `validation/dissimilarity.rs` — surface resolution $R_{sf}$ (Eq. 7.1, Felinger & Guiochon): `rsf`, `normalize`, `trapezoid` functions; linear interpolation on heterogeneous time grids; 12 unit tests
  - `validation/reference.rs` — physical reference cases with analytical predictions: `ReferenceCase::linear_tfa()` (Lapidus-Amundson, $t_R = 624$ s, $\sigma = 61.4$ s) and `ReferenceCase::nonlinear_tfa()` ($C_0 = 1.0$ mol/L); `COLUMN_LENGTH`, `POROSITY`, `VELOCITY`, `N_POINTS`, `N_STEPS`, `T_TOTAL`, `T_INJ` shared constants
  - `validation/main.rs` — 7 integration tests: retention time (< 1 % error), peak width (< 10 % error), mass conservation (≥ 90 %), Langmuir peak compression (mode-based), solver consistency $R_{sf}(\text{Euler}, \text{RK4}) = 0.016 < 0.05$, plus a diagnostic test
  - Declared in `Cargo.toml` as `[[test]] name = "scientific_validation" path = "validation/main.rs"`

### Fixed
- **`LangmuirSingle::derivative_isotherm`** — the effective adsorption capacity $\bar{N} = (1-\varepsilon) \cdot N$ was incorrectly computed as raw $N$ (missing stationary phase fraction $(1-\varepsilon)$). `LangmuirMulti` stored `stationary_fraction = 1 - \varepsilon` and was unaffected. Impact: retention time under-predicted by ~46 % for the default TFA parameters. ([#42](https://github.com/biface/chromatography/issues/42))
- **`RK4Solver` — intermediate stage time evaluation** — stages k₂, k₃, k₄ all used the same `ComputeContext` at $t = n \cdot \Delta t$, making time-dependent boundary conditions (injections) incorrect at intermediate times. Each stage now receives its own context: k₁ at $t$, k₂/k₃ at $t + \Delta t/2$, k₄ at $t + \Delta t$. ([#42](https://github.com/biface/chromatography/issues/42))
- **`TemporalInjection::Dirac`** — the Gaussian approximation (fixed $\sigma = 0.1$ s) placed half its area at $t < 0$ and was incompatible with RK4 intermediate stage evaluation. Replaced by an exact discrete equality: `evaluate(t)` returns `amount` if `t == time`, `0.0` otherwise. ([#42](https://github.com/biface/chromatography/issues/42))

### Changed
- `Cargo.toml`: version bumped from `0.3.0` to `0.4.0`


---

## [0.3.0] — 2026-05-31

### Added
- `domain/` module — validated construction facade for physical equipment (DD-011, [#16](https://github.com/biface/chromatography/issues/16), [#38](https://github.com/biface/chromatography/issues/38)):
  - `Column { column_length, n_points, porosity, diameter? }` — column geometry; derived accessors `dz()`, `phase_ratio()`
  - `MobilePhase { velocity, viscosity? }` — carrier fluid; derived accessor `interstitial_velocity(porosity)`
  - `Sample { injections: HashMap<Option<String>, TemporalInjection> }` — inlet injection profiles; compatible with `PhysicalModel::set_injections`
  - `Detector { position: DetectorPosition }` — signal measurement point; `DetectorPosition::Outlet | Relative(f64) | Absolute(f64)`; accessors `absolute_position()`, `node_index()`, `validate_against_column()`
  - All types derive `Serialize + Deserialize`; validated constructors return `Result<T, XxxError>`
  - All types re-exported via `lib.rs` prelude
- `physics/context.rs` — typed compute context (DD-008, [#13](https://github.com/biface/chromatography/issues/13), [#47](https://github.com/biface/chromatography/issues/47)):
  - `ComputeContext` — infallible `time()` / `time_step()` accessors; optional `HashMap<ContextVariable, ContextValue>` for derived quantities
  - `ContextVariable` — typed enum key (`Hash + Eq`): `Time`, `TimeStep`, `SpatialGradient { dimension, component }`, `External { name }`
  - `ContextValue` — typed value enum: `Scalar(f64)`, `Boolean(bool)`, `ScalarField(DVector<f64>)`, `VectorField(DMatrix<f64>)`
  - Structurally aligned with oxiflow `ComputeContext`; convergence deferred to post-v1.0.0 (DD-014)
- `LangmuirSingle::from_domain(column, mobile_phase, lambda, k, port, injection)` — ergonomic constructor from domain objects
- `LangmuirMulti::from_domain(column, mobile_phase, species) -> Result<Self, String>` — ergonomic constructor from domain objects

### Changed
- **Breaking** — `PhysicalModel::compute_physics` signature extended with compute context:
  ```rust
  // 0.2.0 (removed)
  fn compute_physics(&self, state: &PhysicalState) -> PhysicalState;
  // 0.3.0
  fn compute_physics(&self, state: &PhysicalState, ctx: &ComputeContext) -> PhysicalState;
  ```
  Euler and RK4 solvers now build `ComputeContext::new(t, dt)` at each step; models read `ctx.time()` directly — `state.set_metadata("time", t)` removed
- **Breaking** — `LangmuirSingle` JSON/YAML keys renamed for consistency with `LangmuirMulti` and `output/`:
  - `"length"` → `"column_length"`
  - `"nz"` → `"n_points"`
- `LangmuirSingle` internal field `length` → `column_length`, `nz` → `n_points`; accessor `length()` → `column_length()`

### Fixed
- Rustdoc broken intra-doc links in `domain/mod.rs` (`Column`, `MobilePhase`, `Sample`, `Detector`) and `domain/sample.rs` (`PhysicalModel::set_injections`)
- `cargo doc --no-deps` now generates 0 warnings

---

## [0.2.0] — 2026-04-22

### Added
- GitHub Actions workflows: CI (fmt, clippy, test, doc), coverage (cargo-llvm-cov + Codecov), mirror (GitLab), release-drafter (SemVer)
- GitHub issue templates: bug, feature, maintenance, decision
- Release-drafter SemVer configuration (`release-drafter-semver-template.yml`)
- Serialize/Deserialize on all core types: `PhysicalQuantity`, `PhysicalData`, `PhysicalState`,
  `TemporalInjection`, `Scenario`, `DomainBoundaries`, `SolverType`, `SolverConfiguration`, `SimulationResult`
- `#[typetag::serde]` on `PhysicalModel` trait and all implementors
- `ndarray/serde` feature activated — `PhysicalData::Array` fully serializable
- `typetag = "0.2"`, `serde_yaml = "0.9"` added to dependencies
- `Exportable` trait (`physics/traits.rs`): `to_map` / `from_map` mapping layer between physical models and JSON
- `ExportError`: `MissingKey`, `InvalidValue`, `SpeciesCountMismatch`
- `outlet_data(quantity, trajectory, idx)`: generic outlet extractor for any `PhysicalQuantity`
- `sample_indices(total, n)`: uniform downsampling helper, first and last points always included
- `Exportable` implemented on `LangmuirSingle` and `LangmuirMulti` — named species blocks, `global` extension point
- `output/export/json.rs`: `to_json` / `from_json` — pure I/O layer, `Map<String, Value>` only, no model knowledge
- `serde_json = "1.0"` added to dependencies
- `step: Option<usize>` field on `SolverConfiguration` — trajectory subsampling for JSON export; builder `with_step(n) -> Self`
- `set_injection(&mut self, TemporalInjection)` on `LangmuirSingle`
- `set_injection_all` and `set_injection_for` on `LangmuirMulti`
- `PhysicalModel::set_injections` — single generic injection entry-point on the trait
- `config/` module: `ConfigError`, `Format`, `load_from_file<T>` generic helper
- `config/model.rs`: `load_model(path) -> Result<Box<dyn PhysicalModel>, ConfigError>`
- `config/scenario.rs`: `load_scenario(path, &mut dyn PhysicalModel) -> Result<DomainBoundaries, ConfigError>`
- `config/solver.rs`: `load_solver(path) -> Result<SolverConfig, ConfigError>`
- `cli/` module: `ChromContext` (validated `--project-dir`), `RunHandler` (full simulation pipeline), `build_app()`
- Command surface: `chrom-rs run --model --scenario --solver [--project-dir] [--output-csv] [--output-plot] [--export-json]`
- `examples/tfa_from_config.rs` — reproduces `tfa.rs` via config files; results numerically identical
- `examples/acids_from_config.rs` — reproduces `acids_multi.rs`; solo phase derives `LangmuirSingle` from `LangmuirMulti` parameters
- `examples/config/tfa/` — `model.yml`, `scenario_dirac.yml`, `scenario_gaussian.yml`, `solver_rk4.yml`, `solver_euler.yml`
- `examples/config/acids/` — `model.yml`, `scenario_gaussian.yml`, `solver_rk4.yml`, `solver_euler.yml`
- `tests/cli_integration.rs` — 8 end-to-end tests for `RunHandler::execute` (single-species, multi-species, CSV/plot/JSON, error paths)

### Fixed
- `cli/app.rs`: use `model.points()` instead of `result.time_points.len()` in `plot_chromatogram` / `plot_chromatogram_multi` — prevents matrix index out of bounds

### Changed
- Upgrade `dynamic-cli` from `0.1.1` to `0.2.0`
- Upgrade `nalgebra` from `0.33` to `0.34.2` with `serde-serialize` feature
- `PhysicalQuantity::Custom(&'static str)` → `Custom(String)`, `Copy` removed
- Fix rustdoc redirect in CI: `dynamic_cli/index.html` → `chrom_rs/index.html`
- Enable and fix all doc-tests across `models/`, `solver/`, and `output/` modules
- Add `libfontconfig1-dev` system dependency in CI jobs (required by `plotters`)
- `LangmuirMulti`: add public accessors `porosity`, `velocity`, `column_length`, `spatial_points`, `species_params`
- `LangmuirSingle` and `LangmuirMulti`: `Exportable` `to_map` / `from_map` round-trip tests added

---

## [0.1.0] — 2025-12-30

### Added
- Core physics: `LangmuirSingleModel` (scalar derivative, 10–100× faster on 1 species), `LangmuirMultiModel` (full competitive Jacobian, LU inversion, O(n³) in n_species)
- Numerical solvers: Forward Euler (order 1), Runge-Kutta 4 (order 4)
- CFL stability condition with IEEE 754 epsilon guard
- Runtime-configurable parallelism via Rayon (threshold: 999 ops, `AtomicUsize` + `ThresholdGuard` RAII)
- Benchmarks (Criterion): CFL stability, single vs multi species, multi-species scaling, parallelism threshold
- Visualization (`plotters`): chromatogram, steady-state profile, profile evolution — mono and multi-species
- CSV export (`output/` module, partial)
- KaTeX integration in rustdoc (`docs/katex-header.html`)
- Bilingual documentation convention (EN code + FR/EN examples on demand)
- Design Decisions DD-001 through DD-007 (see GitHub issues [#6](https://github.com/biface/chromatography/issues/6)–[#12](https://github.com/biface/chromatography/issues/12))
