# Contributing

Contributions to Multiverse should preserve its core promise: **effortless scientific usability for bioinformaticians paired with strict, verifiable reproducibility across both Docker workstations and Apptainer / Slurm HPC clusters.**

---

## Code Contribution Checklist

- **Respect layer boundaries**: Put new user-facing behavior in `multiverse.app` services and expose thin views in `multiverse.cli` and `multiverse/gui_v2.py` (`test_import_boundaries.py` enforces this).
- **Preserve dual-runtime parity**: Keep **Docker** and **Apptainer** aligned via `multiverse.contract.layout.model_run_layout` and `multiverse.app.compose.build_kernel`.
- **Keep Zero-Path execution intact**: Containers must locate inputs and outputs via `MVR_*` environment variables (`multiverse.worker`), never hardcoded host paths.
- **Test fake-first**: Add unit tests against `InMemoryContainerEngine`, `InMemoryApptainerEngine`, and fake `SchedulerAdapter`s so CI runs fast without requiring Docker or Slurm daemons.
- **Keep docs-as-tests green**: Every `multiverse ...` CLI example in `README.md` and `docs/` is verified against `tests/characterization/cli_surface.json` by `test_docs_commands.py`.

---

## Documentation Checklist

- Serve both audiences (**Bioinformaticians** and **MLOps / HPC Engineers**) with clear explanations and native **Mermaid** schematics where data flows or system boundaries are introduced.
- Show both **Docker** and **Apptainer / Slurm** commands whenever documenting execution, image building, evaluation, or services.
- Include copy-pasteable Contract v2 (`schema_version: 2` / `contract_version: 2.0.0`) examples.
- Include a **Common Issues / Troubleshooting** table and citation/reproducibility notes where results are affected.

---

## How-To: Contribute a New Built-in Model

1. Create `store/models/<slug>/` with:
   - `model.yaml` (`contract_version: 2.0.0`, `contract_status: v2-provisional`, plus both `runtime` / `build` and `apptainer` blocks);
   - `hyperparameters.schema.json` (JSON Schema Draft 2020-12);
   - `container/environment.yml`, `container/Dockerfile`, `container/Singularity.def`, and `container/run.py` (using `multiverse.worker`).
   *(Tip: prototype rapidly from a Python script with `uv run multiverse model wrap`!)*
2. Run the offline dev-kit linter and fixture runner:
   ```bash
   uv run multiverse dev store/models/<slug> --run
   ```
3. Register the model:
   ```bash
   uv run multiverse model register --slug <slug>
   ```
4. Build and smoke-test in your available runtime(s):
   - **Docker**: `uv run multiverse model build --slug <slug>`
   - **Apptainer**: `uv run multiverse model build-sif --slug <slug>`
5. Open `make gui`, confirm the model appears in **Catalog** and renders typed controls in **Configure**, and verify a bundle passes `uv run multiverse verify <bundle-dir>`.
6. Document its scientific assumptions and hyperparameters in [Models Glossary](reference/MODELS_GLOSSARY.md).

---

## How-To: Add an Evaluation Metric or Report Feature

1. Document required `.obs` metadata keys (`batch_key`, `cell_type_key`) and update `MetricPlan` (`multiverse/evaluation/metric_plan.py`) if eligibility rules change—missing keys must produce an explicit `N/A` reason, never fabricated labels or silent crashes.
2. Ensure both `docker-env/evaluation.Dockerfile` and `docker-env/evaluation.def` include any new evaluation dependency so Docker and Apptainer cohorts score identically.
3. Update [Evaluation Metrics](reference/EVALUATION_METRICS.md) and add unit tests under `tests/unit/`.

---

## Citing Contributions

When contributing a wrapper for a published scientific method, cite the original paper in [Models Glossary](reference/MODELS_GLOSSARY.md) and `CITATION.cff` / documentation notes, and document any default preprocessing choices declared in `model.yaml`.
