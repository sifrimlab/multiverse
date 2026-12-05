# R0 parity checklist (APP-LAYER-REDESIGN §4)

Every capability that exists today, the test that pins its current behaviour,
and its status. A legacy implementation may be deleted (R4–R6) only when its
row is ✅ **and** the replacement passes the same test.

- ✅ pinned by a test that runs in CI
- ⚠️ pinned only partially, or only by a test that self-skips in CI
- ❌ gap — must be closed before the row's cutover

The CLI flag surface of every command is additionally pinned by
`tests/characterization/test_cli_surface.py` (golden: `cli_surface.json`).

## CLI

| Capability | Pinned by | Status |
|---|---|---|
| `run --manifest` (docker via mvd) | new path: `unit/test_run_cutover.py` (fake engine, in CI); kernel + real Docker: `integration/test_mvd_real_path.py` in the nightly Docker lane (`.github/workflows/nightly.yml`) and the Docker golden path (`RELEASING.md`) | ✅ (real Docker: nightly, not per PR) |
| `--backend` / `globals.backend` precedence | `unit/test_run_cutover.py::test_backend_precedence_cli_over_manifest_over_docker` (v1 and v2); Slurm resources from the manifest: `unit/test_local_vs_scheduler_equivalence.py::test_job_resources_*` | ✅ |
| `--seed` > `globals.random_seed` > 42 | `unit/test_run_cutover.py::test_seed_precedence_cli_over_manifest_over_42` (v1 and v2) | ✅ |
| `--strict` / `--accept-degraded` | `unit/test_accept_degraded.py` (kernel, Docker engine), `unit/test_app_runs.py::test_strict_refuses_degraded_plan_before_submitting`; Slurm (frozen jobs): `unit/test_local_vs_scheduler_equivalence.py::test_cli_hpc_submit_and_collect` | ✅ |
| `--skip-completed` | `unit/test_run_cutover.py::test_v2_execute_same_output_layout_as_legacy` (second run skips), `unit/test_app_runs.py::test_plan_runs_end_to_end_then_hide` (hidden runs re-run) | ✅ |
| `--no-build` | `unit/test_run_cutover.py::test_no_build_skips_image_auto_build` | ✅ |
| `--evaluate` | dead today (parsed, never read); new path prints a note pointing to `multiverse evaluate` | n/a |
| `--simple`, `--validators`, `--no-image-pull` | `simple/` removed in 0.3.0; `--simple` + `--validators` on the kernel path: `unit/test_run_cutover.py::test_simple_profile_matches_frozen_simple_runner_output` (against the removed runner's frozen output, `fixtures/golden/simple_demo_pca`); `--no-image-pull`: n/a — the kernel path never pulls | ✅ replaced |
| `--local`, `--input`, `--output`-only, `--models`, `--concurrent` | dead today — **drop** | n/a |
| `register-dataset --slug/--manifest/--update` | writes the catalog (0.3.0): `unit/test_registration_catalog_sync.py::test_data_register_writes_the_catalog_and_fingerprints`, `unit/test_ingestion_processed.py`, `unit/test_ingestion.py`; hardening before any write: `unit/test_registration_cutover.py`, `unit/test_registration_hardening.py` | ✅ |
| `preprocess-dataset` | `unit/test_preprocessing_config.py` | ⚠️ |
| `register-model --build/--set-sif-path`, `models register/build` | writes the catalog (0.3.0; `--set-sif-path` = degraded `sif_materialized`): `unit/test_model_reregister.py`, `unit/test_model_apptainer_field.py`, `unit/test_registration_cutover.py`, `unit/test_registration_hardening.py` | ✅ |
| `build-sif` | `unit/test_build_sif_cmd.py` (records the SIF in the catalog, degraded unless `--from-digest`) | ✅ |
| `init-db` / `init` | creates the state root, no legacy DB: `unit/test_registration_catalog_sync.py::test_init_creates_the_state_root_and_no_legacy_db` | ✅ |
| `migrate-asset-registry` | **removed in 0.3.0** (prints the pointer, exit 2: `unit/test_registration_catalog_sync.py::test_migrate_asset_registry_points_at_migrate`); replacement `multiverse migrate` (one-way, idempotent): `unit/test_catalog_log.py::test_legacy_registries_are_imported_by_migrate_only`, `unit/test_new_cli.py` | ✅ replaced |
| `migrate-state-dir` | `unit/test_migrate_state_dir.py` | ✅ |
| `slurm-submit` (experimental) | **removed in 0.3.0**; replacement `hpc submit` (one job or a manifest, manifest `slurm:` resources, v1 conversion): `unit/test_local_vs_scheduler_equivalence.py` (fake Slurm, in CI) + real-cluster `scripts/release/check_slurm_equivalence.sh` (`RELEASING.md`); `unit/test_run_cutover.py::test_run_always_takes_the_kernel_path` pins the refusal | ✅ replaced |
| `doctor` | `unit/test_doctor.py`, `unit/test_first_class_commands.py` | ✅ |
| `gc`, `rebuild-index`, `mlflow-sync` | `unit/test_first_class_commands.py`, `unit/test_gc.py`, `unit/test_rebuild_index_verify_cli.py`, `unit/test_projection_sync.py` | ✅ |
| `evaluate` / `multiverse-evaluate` | `unit/test_evaluate.py`, `unit/test_evaluation_cohort.py`, `unit/test_evaluation_docker_runner.py` | ✅ |
| `multiverse-rebuild-metrics` | entry point was broken (module missing); **dropped in 0.2.0** | n/a |
| Manifest validation errors, pre-flight refusals | new path: `unit/test_run_cutover.py::test_manifest_gate_yaml_and_stale_slug_are_structured_errors`, `::test_preflight_refuses_jobs_that_cannot_succeed` (wrong omics, missing/unreadable/empty data), `::test_preflight_cross_join_labels_and_images` (label keys, single batch: warn), `unit/test_app_manifest_plan.py::test_unknown_nouns_aggregate`; GUI: `unit/test_gui_v2.py::test_plan_tab_shows_preflight_refusals` | ✅ |
| Plan expansion (catalog + manifest) | new path: `unit/test_app_manifest_plan.py` (replicates, ids, seeds, types), `unit/test_run_cutover.py::test_job_resources_preprocessing_and_metrics_reach_the_run`, `::test_removed_dataset_and_inactive_model_are_not_planned` | ✅ |
| Optuna sweeps | `unit/test_sweep_sampling.py` (sampling, metric extraction), `unit/test_run_cutover.py::test_v2_sweep_trials_are_identified_jobs`, `unit/test_app_runs.py::test_sweep_driven_through_daemon_submits_identified_trials` (GUI/daemon), `unit/test_hpc_sweeps.py` (Slurm) | ✅ |

## GUI

GUI v1 (`multiverse/gui.py`) is retired in 0.3.0; every row is pinned on GUI v2
(`multiverse/gui_v2.py` over `multiverse.app`, `unit/test_gui_v2.py` with Streamlit
AppTest, plus `unit/test_manifest_builder.py`).

| Capability | Pinned by | Status |
|---|---|---|
| Registry: lists | `unit/test_gui_v2.py::test_catalog_tab` | ✅ v2 |
| Registry: example-dataset generator | **dropped in 0.3.0** at the maintainer's request (a synthetic dataset is not wanted in the catalog): `unit/test_gui_v2.py::test_catalog_offers_no_synthetic_example_dataset` | n/a |
| Registry: register dataset/model forms (manifest path, dataset or model from fields) | `unit/test_gui_v2.py::test_register_*`, `unit/test_gui_restored.py::test_register_model_from_fields` | ✅ v2 |
| Registry: remove dataset / model (soft, confirmed) | `unit/test_gui_restored.py::test_remove_dataset_asks_then_hides_it_from_new_plans`, `::test_remove_model_by_version` | ✅ v2 |
| Registry: preprocess raw-file datasets | `unit/test_gui_v2.py::test_catalog_tab` (offered when the processed file is missing) | ✅ v2 |
| Configure: selection, compatibility matrix, schema forms, seed, per-pair settings | `unit/test_gui_v2.py::test_builder_turns_pairs_and_schema_forms_into_a_manifest`, `unit/test_gui_restored.py::test_compatibility_matrix_rates_partial_pairs`, `::test_configure_is_its_own_view_with_visible_tuning`, `::test_per_dataset_settings`, `unit/test_manifest_builder.py` (seed-like params derive from `global_seed`, SPEC-01) | ✅ v2 |
| Configure: Optuna sweep (tuned params, ranges, log scale, choices, metric, direction, trials, storage), preprocessing overrides | `unit/test_gui_v2.py::test_builder_sweep_space_from_schema`, `::test_builder_preprocessing_overrides`, `unit/test_gui_restored.py::test_sweep_settings_reach_the_manifest_with_log_scale_and_storage`, `::test_sweep_without_a_tuned_parameter_is_refused` | ✅ v2 |
| Configure: load an existing manifest, save path, proceed to Run | `unit/test_gui_restored.py::test_load_manifest_into_the_builder_round_trips` (keeps resources, preprocessing and sweeps, which v1 dropped), `::test_generated_manifest_survives_switching_to_run_and_can_be_saved` | ✅ v2 |
| Run: memory/GPU admission preview | `unit/test_gui_v2.py::test_plan_tab_shows_broker_admission_preview` (the broker's own answer) | ✅ v2 |
| Run: resource ledger, admission-wave simulation, GPU and label pre-flight | `unit/test_gui_restored.py::test_ledger_packs_jobs_into_waves`, `::test_run_view_shows_ledger_label_warnings_and_gpu`, `::test_parse_memory_gb` | ✅ v2 |
| Run: build missing images, launch, skip-completed | `unit/test_gui_v2.py::test_plan_tab_offers_to_build_missing_images`, `::test_plan_tab_dry_runs_and_requires_daemon`; Apptainer SIFs (new in v2): `::test_build_sifs_runs_one_detached_job_sequentially_into_this_root`, `::test_sif_status_and_plan_view_offer_missing_sifs` | ✅ v2 |
| Run: live monitor, event log, cancel | `unit/test_gui_v2.py::test_results_monitor_lists_active_runs`, `unit/test_gui_restored.py::test_monitor_lists_the_latest_launch_and_cancels_after_confirming`, `::test_launch_members_reads_the_cohort_with_live_states` | ✅ v2 |
| Run: evaluate section | `unit/test_gui_v2.py::test_gui_submissions_are_evaluable`, `::test_report_tab_defaults_to_gui_launches_and_evaluates`, `unit/test_gui_restored.py::test_report_lists_launch_directories_including_slurm_workdirs`, `::test_evaluate_passes_the_report_options` | ✅ v2 |
| Results: list/filter, artifact tree, logs, downloads | `unit/test_gui_v2.py::test_results_tab_lists_index_only_and_hides_hidden`, `::test_results_artifact_tree_and_download`, `::test_bundle_file_refuses_paths_outside_the_bundle` | ✅ v2 |
| Results: drill-down (metrics table and chart, plots, log tail/filter/download, provenance), re-run, deep link | `unit/test_gui_restored.py::test_results_drilldown_tabs`, `::test_run_detail_metrics_logs_and_provenance`, `::test_rerun_submits_only_that_job`, `::test_results_deep_link_selects_the_run` | ✅ v2 |
| Results: delete run | hide (journaled tombstone, survives rebuild-index), confirmed first: `unit/test_kernel_client_contract.py::test_tombstone_is_journaled_and_survives_rebuild_index`, `unit/test_gui_v2.py::test_results_tab_*`, `unit/test_gui_restored.py::test_hide_asks_before_hiding` | ✅ v2 |
| Analysis: MLflow (experiments, runs, open/embed the UI, open a run), live metrics | `unit/test_tracking.py`, `unit/test_gui_restored.py::test_sync_to_mlflow_reports_success_and_uses_the_runs_experiment` (one MLflow run per attempt), `::test_analysis_lists_optuna_studies_and_trials` (reading never creates the store); live metrics on the Run view | ✅ v2 (live metrics: telemetry is never a result) |
| Analysis: Optuna (studies, trials, best, charts, dashboard) — new in v2 beyond v1's link | `unit/test_gui_restored.py::test_analysis_lists_optuna_studies_and_trials` | ✅ v2 |
| Sidebar: services (MLflow, Optuna: status, open, build/start/stop as containers), settings | `unit/test_gui_restored.py::test_sidebar_offers_open_and_start_for_both_services`, `::test_services_run_as_apptainer_containers`, `::test_services_run_as_docker_containers`, `::test_service_recipes_exist_for_both_runtimes`, `::test_settings_save_where_mlflow_and_optuna_live`; v2 Status tab: `unit/test_gui_v2.py::test_status_tab_*` | ✅ v2 |
| Settings: Docker data root | `Gui.docker_settings` / `set_docker_data_root` (Settings view, Docker mode); restarting the user Docker daemon is not exercised in CI | ✅ v2 (manual) |
| Legacy tab-slug redirects; a route per view | `unit/test_gui_v2.py::test_old_gui_tab_slugs_redirect`, `tests/gui/test_streamlit_app.py`, `unit/test_gui_restored.py::test_every_view_has_a_route_and_the_url_follows_the_view` | ✅ |
| Scale (GUI Strategy "500-runs test": every view < 3 s at 100 datasets × 50 models × 1000 runs) | `tests/fixtures/scale_state.py` replaces v1's `synthetic_registry.py` (seeds the catalog log, index and Slurm workdirs; `--time` renders every view in both runtimes: all < 1.1 s on a VSC wICE node); CI renders a small seed: `unit/test_gui_scale.py` | ✅ v2 (timing: manual) |
| Runtime switch (new in v2): Docker \| Apptainer, every view follows it | `unit/test_gui_runtime.py` (settings, sidebar health and daemon control, Results/Report/Status), `unit/test_gui_v2.py::test_docker_mode_catalog_*`, `::test_plan_tab_plans_for_the_runtime_*`, `::test_register_model_with_build_*`; daemon backend check: `unit/test_app_daemon.py` | ✅ v2 |
| Slurm from the GUI (new in v2, Apptainer mode) | submit: `unit/test_gui_runtime.py::test_plan_tab_submits_to_slurm_in_apptainer_mode`, `::test_hpc_submit_detached_*`; Slurm jobs view: `::test_results_lists_slurm_jobs_*`, `::test_hpc_status_*`; workdir launch + collect back-fill on the real local-batch path: `unit/test_local_vs_scheduler_equivalence.py::test_cli_hpc_submit_and_collect` | ✅ v2 |

## R4 progress
`multiverse run` is cut over (`unit/test_run_cutover.py`): v1 and v2 manifests,
manifest-less cross-join (skips completed pairs), `--dry-run`, `--seed`,
`--strict`, `--skip-completed`, sweeps, `--simple` (kernel path vs the removed simple runner's frozen output:
the prediction artifact), `--evaluate` (honest no-op), image
auto-build / `--no-build`, pre-flight label warnings, dataset lookup by slug or
display name.

The Slurm equivalence check passed (2026-12-02, `RELEASING.md`), so the previous
runner is removed (ADR 0004 Q7): `runner/` (run path, `mvd_entrypoint`,
`mvd_inprocess`, `resume`, `tuner`), the kernel Slurm executor and `multiverse/slurm/`.
`--old-runner` and Slurm via `run` are refused with a pointer to `multiverse hpc
submit`. The registration verbs moved to `multiverse/registration_cli.py`.

## Open R0 work
`tests/gui` (Streamlit AppTest) runs in the CI test lane. GUI v2 covers every row;
sweeps submit through a detached `multiverse runs submit` driver (trials run in the daemon).
