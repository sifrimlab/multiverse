# Streamlit GUI

`make gui` serves `multiverse/gui_v2.py` on `http://localhost:28501` (or the
`STREAMLIT_PORT` in `.env`). The GUI is a thin view over `multiverse.app` — the
same services as the CLI — and imports nothing else from the package (enforced
in CI). Runs are submitted to the kernel daemon (`multiverse daemon start`), so
closing the browser never stops them. The previous GUI (`multiverse/gui.py`)
was retired in 0.3.0.

On a cluster node, serve it on localhost and forward the port:

```bash
uv run python -m streamlit run multiverse/gui_v2.py --server.address 127.0.0.1 --server.port 28501
ssh -J <user>@<login-node> -L 28501:127.0.0.1:28501 <user>@<compute-node>
```

## Runtime: Docker or Apptainer

The sidebar's **Runtime** switch (Docker | Apptainer) decides what every view
does. It is saved per state root (`<state root>/gui.json`) and defaults to the
running daemon's backend, then Docker if it answers, then Apptainer. Under it
the sidebar shows what that runtime needs on this host (Docker: its daemon;
Apptainer: the binary, and `sbatch`/`sacct` for the Slurm target) and the
kernel daemon: **Start <runtime> daemon** when none runs (Apptainer offers
*Accept degraded images*, on by default, for SIFs without a pinned digest), an
error when it serves the other runtime, and **Stop daemon** (disabled while
runs are active). A daemon runs one backend and refuses plans for the other.

| View | Docker | Apptainer |
|---|---|---|
| Catalog | Each model's Docker image (built / missing); **Build Docker images** (`model build`) | Each model's SIF (strict, degraded, pulled by digest, missing); **Build Apptainer SIFs** (`model build-sif`) |
| Configure | Generates manifests with `backend: docker` | Generates manifests with `backend: apptainer` |
| Run | Plans with `backend: docker`; offers missing images; submits to the daemon | Plans with `backend: apptainer`; offers missing SIFs and names degraded jobs; **Run on** this node (daemon) or **Slurm** (`hpc submit`, detached) |
| Results | Runs of this runtime (checkbox: every runtime) | Same, plus **Slurm jobs** per workdir: status, Collect, Cancel, triage, bundle verify and files |
| Report | `multiverse eval` in the evaluation container (Docker image) | `multiverse eval --backend apptainer`: the same container as a SIF (`docker-env/evaluation.def`, built on first use); a Slurm workdir is a launch directory too |
| Status | Docker, daemon, projection, MLflow | Apptainer, Slurm tools, daemon, projection, MLflow |
| Services (sidebar) | MLflow UI and Optuna dashboard as Docker containers | The same as Apptainer SIFs |

The switch overrides a manifest's `backend:` the way `--backend` does on the
CLI; Run says so and offers to rewrite the line. Pre-flight refuses an
Apptainer job whose model has neither a SIF on disk nor a pinned digest, with
how to build one.

## Views and routes

Every view has a URL: `?tab=<route>` opens it and the address bar follows the
view, so a page can be bookmarked or shared. Older links still land on their
successor view.

| View | Route (older links) | Purpose |
|---|---|---|
| Catalog | `catalog` (`registry`) | Datasets and models from the catalog log; register from a manifest path or from fields (dataset or model); preprocess raw-file datasets; fingerprint (makes a dataset strict-acceptable); build the runtime's containers (detached, log shown); remove a dataset or model from new plans (asks first; runs and files stay). |
| Configure | `configure` (`jobs`, `params`) | Pick dataset × model pairs (compatibility matrix: Compatible / Partial / Incompatible); per model, or per dataset, the schema's hyperparameters, **hyperparameter tuning** (an Optuna sweep: tuned parameters with ranges, log scale or choices; metric, direction, trials, storage), replicates, GPU, memory and preprocessing; load an existing manifest into the form; generate, save and download the manifest. |
| Run | `run` (`plan`, `execute`) | Edit or upload a manifest; dry-run plan (job ids, seeds, grades); pre-flight refusals and evaluation-label warnings; missing containers; resources (RAM ledger, admission waves, GPU check) and the broker's admission preview; submit to the daemon, or to Slurm in Apptainer mode; monitor the latest launch (states, event log, cancel) and live MLflow metrics. |
| Results | `results` (`?run=<attempt>` selects a run) | The index (live monitor, state filter, hidden runs) with dataset and model; failure triage; bundle verification; metrics (table and chart), plots, logs (tail, filter, download), provenance (job spec), files; Hide (asks first), Cancel, Re-run, **Sync to MLflow** and **Open in MLflow**; Slurm jobs in Apptainer mode. |
| Report | `report` | Evaluate the latest launch of this GUI, a Slurm workdir or any `--output` directory (re-evaluate, every member, rebuild the image); comparison tables (n=1 stamped), scIB plots, CSV / LaTeX export. |
| Analysis | `analysis` (`mlflow`, `optuna`; `?experiment=`, `?study=`) | MLflow: experiments, their runs (metrics, parameters), open or embed the MLflow UI. Optuna: studies (best value and parameters), every trial with its run, value per trial and parameter-vs-value charts, open the dashboard. |
| Status | `status` | Runtime requirements, daemon, resources, index-projection probe, MLflow and Optuna services. |
| Settings | `settings` | Where MLflow (tracking store, UI URL) and Optuna (study storage, dashboard URL) live, saved per state root; Docker's data root (Docker mode). |

The sidebar's **State root** selects which state root the views read and
which catalog registration writes. If that root still holds registries from
before 0.3.0 (`asset_registry.db`, `multiverse_state.db`) and no catalog, the
Catalog view says so: import them once with `multiverse migrate`.

## Configure and Run

**Configure** lists every omics-compatible dataset × model pair (the matrix
says why the others cannot run). Hyperparameter forms come from each model's
JSON schema; seed-like parameters (`random_state`, `*_seed`) are not set per
job — every job's seeds derive from the **global seed** (SPEC-01). Per model
(or, with *Different settings per dataset*, per pair) you set replicates, GPU,
a memory limit (defaults from `model.yaml` `resources`) and preprocessing
overrides. **Hyperparameter tuning** turns the model's jobs into an Optuna
sweep: tick *tune* on each parameter to search (integer and number ranges,
optionally on a log scale; choices for enumerations and booleans), then set
the metric to optimise (the model's known metrics are offered), the direction,
the number of trials and, optionally, the study storage. **Load an existing
manifest** fills the whole form from a manifest (resources, preprocessing and
sweeps included). **Generate manifest** writes v2 YAML (decimals as strings),
optionally saves it to a path, and **Proceed to Run** carries it over.

Submitting needs a running daemon. A plan with sweeps is handed to a detached
`multiverse runs submit` driver; every trial runs in the daemon as an
identified job. Each submission records a launch under
`<state root>/gui-launches/` so it can be evaluated from the Report view.

## Apptainer SIFs

**Catalog → Build Apptainer SIFs** (Apptainer mode) runs `multiverse model
build-sif` in the background for the chosen models (**Select all**, **Select
missing**) and records each SIF in this state root's catalog. Several models
build one after another in one job with one log; a failed build does not stop
the rest. *Auto* derives the SIF from the pinned image digest when the catalog
has one (strict-acceptable, ADR 0002); otherwise it builds from the model's
`.def` file or the local Docker daemon, and the SIF runs **degraded**. Builds
run from the checkout that holds the `.def` file, and cache base images in
`$APPTAINER_CACHEDIR` (default `<state root>/cache/apptainer`, not `$HOME`).
Run the GUI on a compute node: SIF builds are heavy (the pca SIF is about
1 GB and takes about 10 minutes; put `APPTAINER_TMPDIR` on node-local disk).
SIFs land in `<state root>/sif` unless `MULTIVERSE_SIF_DIR` names another
directory. The seven bundled models take about 20 GB, so on a small quota
start the GUI with `MULTIVERSE_SIF_DIR` (and `APPTAINER_CACHEDIR`) on scratch.
A SIF is rebuildable; a scratch purge only means building it again.

## Slurm (Apptainer mode)

**Plan & Run → Run on → Slurm** freezes every job on this host and submits one
Slurm job each (`multiverse hpc submit`, detached so it outlives the page;
sweeps drive their study from this host). Set the workdir (a filesystem the
compute nodes see), partition, account, clusters, QOS, time, memory, CPUs and
GPUs; a manifest's `slurm:` blocks override them per job. *local-batch* runs
the same frozen jobs on this node without Slurm. **Results → Slurm jobs** lists
every workdir submitted from this state root (or open one by path): finished
jobs are read from their result files without calling Slurm; **Collect**
releases finished jobs' reservations and fills the workdir's launch, which
**Report** then evaluates like any launch directory.

## Results

Listings come from the index only (a projection of the journal). A successful
run is trustworthy only when its bundle verifies; the verify report is shown
for every bundle. **Hide** means "not acceptable as my result": it is
journaled, survives `rebuild-index`, and `--skip-completed` re-runs the job.
**Re-run this job** submits the same job (its recorded manifest, planned now)
as a new attempt. **Sync to MLflow** pushes the bundle to the MLflow store
under its experiment, once per attempt, with its hyperparameters, metrics and
files; then **Open in MLflow** opens that run in the MLflow UI.

## MLflow and Optuna (Services)

Everything but the GUI runs in a container, the two UIs included. The
sidebar's **Services** shows whether the MLflow UI and the Optuna dashboard
answer, opens them, and builds, starts and stops them as containers of the
GUI's runtime: Docker images from `docker-env/mlflow.Dockerfile` and
`docker-env/optuna.Dockerfile` (the images `make services-up` uses), or SIFs
from `docker-env/mlflow.def` and `docker-env/optuna.def` (into
`$MULTIVERSE_SIF_DIR`). They serve the stores set in **Settings**: by default a
SQLite MLflow store under the state root (artifacts beside it) and the Optuna
storage sweeps write (`<state root>/kernel/optuna.db`). Both bind 127.0.0.1 on
the GUI's host (ports 25000 and 28080 by default): on a cluster, forward them
like the GUI's port. **Analysis** reads the same stores directly, so it works
with the UIs stopped.

## Report

**Evaluate the latest launch** back-fills the bundles of members that finished
since submission, then runs `multiverse eval --output <launch dir>` detached.
Evaluation writes launch-scoped artifacts under
`<launch dir>/.multiverse/launches/<launch_id>/`. Point the directory at the
`--output` of `multiverse run` to report CLI launches.

## Common issues

| Symptom | Likely cause | What to do |
|---|---|---|
| "The daemon serves Docker, not Apptainer" | One daemon runs one backend. | Stop it from the sidebar, then start the runtime's daemon. |
| Job skipped: "no Apptainer SIF and no pinned image digest" | Apptainer never runs a tag. | Catalog → Build Apptainer SIFs. |
| "No daemon is running" | Runs live in the daemon. | `multiverse daemon start` on the same state root. |
| Catalog is empty but you registered before | Pre-0.3.0 registries are not read. | `multiverse migrate --state-root <root>` (idempotent). |
| Dataset offered for preprocessing | Its processed file does not exist yet. | Click **Preprocess** (runs `multiverse data preprocess`). |
| Run is `FAILED` | Container exit, validation refusal, or backend error. | The triage panel says whose fault it is and shows the log tail. |
| Evaluation finds no ready members | Runs have not reached `ARTIFACT_SUCCESS`. | Wait, then evaluate again. |
| MLflow sync reports an outage | Projection service is offline. | Bundles stay authoritative; sync again later. |
| **Open MLflow** is disabled | The MLflow UI container is not running. | Sidebar → Services: build it (once), then Start. |
| Analysis shows no MLflow experiments | Nothing was synced to this store yet. | Results → **Sync to MLflow**, or check the store in Settings. |

## Scale check

`python -m tests.fixtures.scale_state --root <dir> --time` seeds 100 datasets,
50 models, 1000 runs and two Slurm workdirs through the platform's writers,
then renders every view in both runtimes and prints the seconds each took
(budget: 3 s per view; on a VSC wICE node every view took under 1.1 s). CI
renders a small seed of the same fixture (`tests/unit/test_gui_scale.py`)
without asserting times.
