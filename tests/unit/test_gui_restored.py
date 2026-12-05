"""GUI v1 features restored in GUI v2: every one has a view (and a route).

One test per restored feature (see tests/characterization/PARITY.md, "GUI v1
features restored"), driven through Streamlit's AppTest like the rest of
test_gui_v2, plus the app-layer functions behind them.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

from multiverse.app import gui_api, gui_settings, observability  # noqa: E402
from multiverse.catalog import CatalogLog  # noqa: E402
from multiverse.index import open_index  # noqa: E402
from multiverse.index.sqlite_index import INDEX_FILENAME  # noqa: E402
from tests.unit.test_gui_v2 import GUI, _schema_state, _state  # noqa: E402


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    monkeypatch.setenv("MULTIVERSE_GUI_TELEMETRY", "0")
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    # No real services: every UI is offline unless a test says otherwise.
    monkeypatch.setattr(observability, "answers", lambda url, timeout=1.5: False)


def _app(root: Path, view: str, **query) -> AppTest:
    at = AppTest.from_file(str(GUI), default_timeout=30)
    at.session_state["v2_state_root"] = str(root)
    if view:
        at.session_state["v2_tab"] = view
    for k, v in query.items():
        at.query_params[k] = v
    return at.run()


# --- routes ---------------------------------------------------------------


def test_every_view_has_a_route_and_the_url_follows_the_view(tmp_path) -> None:
    root = _state(tmp_path)
    for slug, view in (("catalog", "Catalog"), ("configure", "Configure"), ("run", "Run"),
                       ("results", "Results"), ("report", "Report"), ("analysis", "Analysis"),
                       ("status", "Status"), ("settings", "Settings")):
        at = _app(root, "", tab=slug)
        assert not at.exception, slug
        assert at.sidebar.radio(key="v2_tab").value == view
        assert at.query_params["tab"] == [slug] or at.query_params["tab"] == slug
    at = _app(root, "Catalog")
    at.sidebar.radio(key="v2_tab").set_value("Analysis").run()
    assert at.query_params["tab"] in ("analysis", ["analysis"])


def test_results_deep_link_selects_the_run(tmp_path) -> None:
    root = _state(tmp_path)
    with open_index(root / "kernel" / INDEX_FILENAME) as idx:
        idx.upsert_run({"physical_attempt_id": "b2", "primary_state": "FAILED",
                        "failure_reason": "boom"})
    at = _app(root, "", tab="results", run="b2")
    assert not at.exception
    assert at.selectbox(key="v2_run").value == "b2"


# --- Catalog ---------------------------------------------------------------


def test_remove_dataset_asks_then_hides_it_from_new_plans(tmp_path) -> None:
    root = _state(tmp_path)
    at = _app(root, "Catalog")
    at.selectbox(key="v2_rm_ds").set_value("pbmc").run()
    at.button(key="v2_rm_ds_btn").click().run()
    assert any("Remove dataset **pbmc**" in w.value for w in at.warning)
    assert [d.slug for d in CatalogLog(root).datasets()] == ["pbmc"]  # nothing yet
    at.button(key="v2_rm_yes").click().run()
    assert not at.exception
    assert CatalogLog(root).datasets() == []
    assert CatalogLog(root).datasets(include_removed=True)[0].status == "REMOVED"


def test_remove_model_by_version(tmp_path) -> None:
    root = _state(tmp_path)
    gui_api.Gui(root).remove_model("pca", "1.0.0")
    assert CatalogLog(root).models() == []
    with pytest.raises(ValueError):
        gui_api.Gui(root).remove_model("pca", "1.0.0")


def test_register_model_from_fields(tmp_path, monkeypatch) -> None:
    import yaml

    seen = []
    monkeypatch.setattr(gui_api.Gui, "register",
                        lambda self, kind, path, **k: seen.append((kind, path, k)) or {})
    g = gui_api.Gui(tmp_path)
    g.register_model_fields(name="My VAE", version="0.2.0", image="ghcr.io/x/vae:0.2.0",
                            omics=["rna", "atac"])
    [(kind, path, kw)] = seen
    doc = yaml.safe_load(Path(path).read_text())
    assert kind == "model" and Path(path) == tmp_path / "models" / "my-vae" / "model.yaml"
    assert doc == {"name": "My VAE", "version": "0.2.0", "supported_omics": ["rna", "atac"],
                   "runtime": {"image": "ghcr.io/x/vae:0.2.0"}}
    with pytest.raises(ValueError):
        g.register_model_fields(name="m", version="1", image="i", omics=["any", "rna"])
    with pytest.raises(ValueError):
        g.register_model_fields(name="m", version="1", image="", omics=["rna"])


# --- Configure -------------------------------------------------------------


def test_compatibility_matrix_rates_partial_pairs(tmp_path) -> None:
    root = _state(tmp_path)
    CatalogLog(root).append("model_registered", {
        "slug": "multivi", "version": "1.0.0", "image": "m", "supported_omics": ["rna", "atac"]})
    rows = {(r["dataset"], r["model"]): r for r in gui_api.Gui(root).compatibility()}
    assert rows[("pbmc", "pca")]["compatibility"] == "Compatible"
    assert rows[("pbmc", "multivi")]["compatibility"] == "Partial"
    assert rows[("pbmc", "multivi")]["missing omics"] == "atac"


def test_configure_is_its_own_view_with_visible_tuning(tmp_path) -> None:
    at = _app(_schema_state(tmp_path), "Configure")
    assert not at.exception
    at.button(key="v2_b_all").click().run()
    assert at.multiselect(key="v2_b_pairs").value == ["pbmc × pca"]
    tuning = at.checkbox(key="v2_b_pca_sweep")
    assert tuning.label.startswith("Hyperparameter tuning (Optuna")


def test_sweep_settings_reach_the_manifest_with_log_scale_and_storage(tmp_path) -> None:
    import yaml

    at = _app(_schema_state(tmp_path), "Configure")
    at.multiselect(key="v2_b_pairs").set_value(["pbmc × pca"]).run()
    at.checkbox(key="v2_b_pca_sweep").check().run()
    at.checkbox(key="v2_b_pca_learning_rate_tune").check().run()
    at.number_input(key="v2_b_pca_learning_rate_range_lo").set_value(0.0001)
    at.number_input(key="v2_b_pca_learning_rate_range_hi").set_value(0.1)
    at.checkbox(key="v2_b_pca_learning_rate_range_log").check()
    at.checkbox(key="v2_b_pca_solver_tune").check().run()
    at.text_input(key="v2_b_pca_metric").set_value("total_variance")
    at.selectbox(key="v2_b_pca_dir").set_value("minimize")
    at.number_input(key="v2_b_pca_trials").set_value(3)
    at.text_input(key="v2_b_pca_storage").set_value("sqlite:///s.db")
    at.button(key="v2_b_generate").click().run()
    assert not at.exception
    [job] = yaml.safe_load(at.text_area(key="v2_manifest").value)["jobs"]
    s = job["sweep"]
    assert (s["metric"], s["direction"], s["n_trials"], s["storage"]) == (
        "total_variance", "minimize", 3, "sqlite:///s.db")
    assert s["space"]["learning_rate"] == {"type": "float", "low": "0.0001", "high": "0.1",
                                           "log": True}
    assert s["space"]["solver"] == {"type": "categorical", "choices": ["auto", "full"]}


def test_sweep_without_a_tuned_parameter_is_refused(tmp_path) -> None:
    at = _app(_schema_state(tmp_path), "Configure")
    at.multiselect(key="v2_b_pairs").set_value(["pbmc × pca"]).run()
    at.checkbox(key="v2_b_pca_sweep").check().run()
    assert any("at least one parameter" in w.value for w in at.warning)
    at.button(key="v2_b_generate").click().run()
    assert any("needs at least one tuned parameter" in e.value for e in at.error)


def test_load_manifest_into_the_builder_round_trips(tmp_path) -> None:
    import yaml

    root = _schema_state(tmp_path)
    manifest = ("schema_version: 2\nexperiment: loaded\nglobal_seed: 9\njobs:\n"
                "  - dataset: pbmc\n    model: pca\n    params: {n_components: 7, solver: full}\n"
                "    gpu: true\n    mem_limit: 4g\n    preprocessing: {n_top_genes: 300}\n"
                "    sweep:\n      metric: total_variance\n      direction: minimize\n"
                "      n_trials: 5\n      space:\n"
                "        learning_rate: {type: float, low: '0.001', high: '0.01', log: true}\n")
    path = tmp_path / "m.yaml"
    path.write_text(manifest)
    at = _app(root, "Configure")
    at.radio(key="v2_load_src").set_value("a file on this host").run()
    at.text_input(key="v2_load_path").set_value(str(path)).run()
    at.button(key="v2_load_btn").click().run()
    assert not at.exception
    assert any("loaded (1 job(s))" in s.value for s in at.success)
    assert at.text_input(key="v2_b_exp").value == "loaded"
    assert at.number_input(key="v2_b_pca_n_components").value == 7
    assert at.checkbox(key="v2_b_pca_learning_rate_range_log").value is True
    at.button(key="v2_b_generate").click().run()
    [job] = yaml.safe_load(at.text_area(key="v2_manifest").value)["jobs"]
    assert job["params"]["n_components"] == 7 and job["params"]["solver"] == "full"
    assert (job["gpu"], job["mem_limit"], job["preprocessing"]) == (True, "4g",
                                                                     {"n_top_genes": 300})
    assert job["sweep"]["space"]["learning_rate"]["log"] is True
    assert job["sweep"]["direction"] == "minimize" and job["sweep"]["n_trials"] == 5


def test_per_dataset_settings(tmp_path) -> None:
    import yaml

    root = _schema_state(tmp_path)
    (tmp_path / "d2.h5mu").write_bytes(b"x")
    CatalogLog(root).append("dataset_registered", {"slug": "other", "name": "other",
                                                   "path": str(tmp_path / "d2.h5mu"),
                                                   "omics": ["rna"], "n_obs": 4})
    at = _app(root, "Configure")
    at.multiselect(key="v2_b_pairs").set_value(["other × pca", "pbmc × pca"]).run()
    at.checkbox(key="v2_b_pca_perpair").check().run()
    at.number_input(key="v2_b_pca@pbmc_n_components").set_value(3)
    at.number_input(key="v2_b_pca@other_n_components").set_value(30)
    at.button(key="v2_b_generate").click().run()
    assert not at.exception
    jobs = {j["dataset"]: j for j in yaml.safe_load(at.text_area(key="v2_manifest").value)["jobs"]}
    assert jobs["pbmc"]["params"]["n_components"] == 3
    assert jobs["other"]["params"]["n_components"] == 30


def test_generated_manifest_survives_switching_to_run_and_can_be_saved(tmp_path) -> None:
    root = _schema_state(tmp_path)
    at = _app(root, "Configure")
    at.multiselect(key="v2_b_pairs").set_value(["pbmc × pca"]).run()
    at.text_input(key="v2_b_save").set_value(str(tmp_path / "out" / "plan"))
    at.button(key="v2_b_generate").click().run()
    saved = tmp_path / "out" / "plan.yaml"
    assert saved.is_file() and any(str(saved) in s.value for s in at.success)
    at.button(key="v2_b_to_run").click().run()
    assert at.sidebar.radio(key="v2_tab").value == "Run"
    assert at.text_area(key="v2_manifest").value == saved.read_text()


# --- Run -------------------------------------------------------------------


def test_ledger_packs_jobs_into_waves(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(gui_api.Gui, "host_resources", staticmethod(lambda: {
        "ram_gb": {"total": 32.0, "used": 2.0, "available": 30.0}, "cpus": 4,
        "gpu": {"ok": False, "detail": "none"}}))
    g = gui_api.Gui(_schema_state(tmp_path))
    text = ("schema_version: 2\nexperiment: e\njobs:\n"
            "  - {dataset: pbmc, model: pca, mem_limit: 20g}\n"
            "  - {dataset: pbmc, model: pca, mem_limit: 12g, name: b}\n"
            "  - {dataset: pbmc, model: pca, mem_limit: 16g, name: c}\n"
            "  - {dataset: pbmc, model: pca, mem_limit: 64g, name: d}\n")
    led = g.ledger(text, cap_gb=30)
    assert [r["wave"] for r in led["rows"]] == ["wave 1", "wave 2", "wave 2", "too large"]
    assert led["waves"] == 2


def test_parse_memory_gb() -> None:
    p = gui_api.parse_memory_gb
    assert (p("16g"), p("512m"), p("1t"), p("16GiB"), p(None)) == (16.0, 0.5, 1024.0, 16.0, 16.0)


def test_run_view_shows_ledger_label_warnings_and_gpu(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(gui_api.Gui, "host_resources", staticmethod(lambda: {
        "ram_gb": {"total": 32.0, "used": 2.0, "available": 30.0}, "cpus": 4,
        "gpu": {"ok": False, "detail": "no nvidia-smi"}}))
    at = _app(_state(tmp_path), "Run")
    at.text_area(key="v2_manifest").set_value(
        "schema_version: 2\nexperiment: e\njobs:\n  - {dataset: pbmc, model: pca, gpu: true}\n").run()
    assert not at.exception
    assert any("evaluation metrics will be N/A" in w.value for w in at.warning)
    assert any("GPU jobs planned" in w.value for w in at.warning)
    assert any("wave" in str(d.value.columns.tolist()) for d in at.dataframe)


def test_monitor_lists_the_latest_launch_and_cancels_after_confirming(tmp_path, monkeypatch) -> None:
    root = _state(tmp_path)
    monkeypatch.setattr(gui_api.Gui, "launch_members", lambda self, output_dir=None: {
        "launch": "L1", "rows": [
            {"job": "pbmc_pca", "dataset": "pbmc", "model": "pca", "status": "Running",
             "state": "RUNNING", "attempt": "a9", "reason": ""}]})
    cancelled = []
    monkeypatch.setattr(gui_api.Gui, "cancel", lambda self, ids: cancelled.extend(ids) or ids)
    at = _app(root, "Run")
    assert not at.exception
    assert any("Launch `L1`" in c.value for c in at.caption)
    at.button(key="v2_cancel_launch").click().run()
    assert cancelled == []  # asks first
    at.button(key="v2_cancel_yes").click().run()
    assert cancelled == ["a9"]


def test_launch_members_reads_the_cohort_with_live_states(tmp_path, monkeypatch) -> None:
    from multiverse.evaluation import cohort as C

    g = gui_api.Gui(tmp_path)
    out = g.launches_dir
    members = [{"member_id": "m1", "job_name": "pbmc_pca", "dataset_slug": "pbmc",
                "model_slug": "pca", "submitted_attempt_id": "a1"},
               {"member_id": "m2", "job_name": "pbmc_vae", "dataset_slug": "pbmc",
                "model_slug": "vae", "submitted_attempt_id": "a2"}]
    monkeypatch.setattr(C, "load_latest_cohort", lambda o: {"launch_id": "L", "members": members})
    out.mkdir(parents=True)
    monkeypatch.setattr(gui_api.Gui, "live_states", lambda self, ids: {
        "a1": {"primary_state": "ARTIFACT_SUCCESS"},
        "a2": {"primary_state": "FAILED", "failure_reason": "oom"}})
    m = g.launch_members()
    assert m["launch"] == "L"
    assert [(r["status"], r["state"], r["reason"]) for r in m["rows"]] == [
        ("Done", "ARTIFACT_SUCCESS", ""), ("Failed", "FAILED", "oom")]


# --- Results ---------------------------------------------------------------


def _bundle_state(tmp_path: Path) -> tuple:
    root = _state(tmp_path)
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "metrics.json").write_text(json.dumps({"ari": 0.5, "nested": {"nmi": 0.25},
                                                     "note": "x"}))
    (bundle / "run.log").write_text("".join(f"line {i} {'ERROR' if i % 10 == 0 else 'ok'}\n"
                                            for i in range(100)))
    (bundle / "job_spec.json").write_text(json.dumps({"model_name": "pca", "seed": 3}))
    with open_index(root / "kernel" / INDEX_FILENAME) as idx:
        idx.upsert_run({"physical_attempt_id": "a1", "primary_state": "ARTIFACT_SUCCESS",
                        "artifact_dir": str(bundle),
                        "options": {"dataset_slug": "pbmc", "model_slug": "pca",
                                    "manifest_text": "schema_version: 2\nexperiment: exp7\n"
                                                     "jobs: []\n", "spec01_job_id": "j1"}})
    return root, bundle


def test_run_detail_metrics_logs_and_provenance(tmp_path) -> None:
    _root, bundle = _bundle_state(tmp_path)
    d = gui_api.Gui.run_detail(str(bundle))
    assert d["metrics"] == {"ari": 0.5, "nested.nmi": 0.25}
    assert d["logs"] == ["run.log"] and d["job_spec"] == {"model_name": "pca", "seed": 3}
    lines = gui_api.Gui.log_lines(str(bundle), "run.log", tail=3, pattern="error")
    assert (lines["matching"], lines["total"]) == (10, 100)
    assert lines["lines"] == ["line 70 ERROR", "line 80 ERROR", "line 90 ERROR"]


def test_results_drilldown_tabs(tmp_path) -> None:
    root, bundle = _bundle_state(tmp_path)
    at = _app(root, "Results")
    at.selectbox(key="v2_run").set_value("a1").run()
    assert not at.exception
    runs = at.dataframe[0].value
    assert list(runs.columns[:3]) == ["attempt", "dataset", "model"]
    metrics = [d for d in at.dataframe if "metric" in d.value.columns][0].value
    assert dict(zip(metrics["metric"], metrics["value"])) == {"ari": 0.5, "nested.nmi": 0.25}
    at.text_input(key="v2_grep_a1").set_value("ERROR").run()
    assert any("Showing 10 of 10 matching" in c.value for c in at.caption)
    assert any(b.label == "Hide (not acceptable as my result)" for b in at.button)
    assert any(b.label == "Re-run this job" for b in at.button)


def test_hide_asks_before_hiding(tmp_path, monkeypatch) -> None:
    root, _ = _bundle_state(tmp_path)
    hidden = []
    monkeypatch.setattr(gui_api.Gui, "hide", lambda self, a, reason=None: hidden.append(a))
    at = _app(root, "Results")
    at.selectbox(key="v2_run").set_value("a1").run()
    at.button(key="v2_hide").click().run()
    assert hidden == [] and any("Hide this run?" in w.value for w in at.warning)
    at.button(key="v2_hide_yes").click().run()
    assert hidden == ["a1"]


def test_sync_to_mlflow_reports_success_and_uses_the_runs_experiment(tmp_path, monkeypatch) -> None:
    import subprocess

    root, bundle = _bundle_state(tmp_path)
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, stdout='note: x\n{"outcome": "TRACKING_SYNCED"}',
                                           stderr="")
    monkeypatch.setattr(subprocess, "run", fake_run)
    (bundle / "artifact_manifest.json").write_text(json.dumps({"physical_attempt_id": "a1"}))
    monkeypatch.setattr(observability, "find_mlflow_run", lambda root, a: None)
    r = gui_api.Gui(root).sync_to_mlflow(str(bundle), experiment="exp7")
    assert r["ok"] is True
    cmd = seen["cmd"]
    assert cmd[cmd.index("--experiment") + 1] == "exp7"
    assert cmd[cmd.index("--tracking-uri") + 1] == observability.mlflow_tracking_uri(root)
    row = gui_api.Gui(root).runs()[0]
    assert gui_api.Gui.run_experiment(row) == "exp7"
    # Already synced: no second MLflow run for the same attempt.
    seen.clear()
    monkeypatch.setattr(observability, "find_mlflow_run",
                        lambda root, a: {"experiment_id": "4", "run_id": "r1"})
    again = gui_api.Gui(root).sync_to_mlflow(str(bundle), experiment="exp7")
    assert again["ok"] and again["already"] and again["target_run_id"] == "r1" and not seen


def test_rerun_submits_only_that_job(tmp_path, monkeypatch) -> None:
    root = _state(tmp_path)
    g = gui_api.Gui(root)
    text = ("schema_version: 2\nexperiment: e\njobs:\n  - {dataset: pbmc, model: pca}\n"
            "  - {dataset: pbmc, model: pca, name: second, params: {n_components: 3}}\n")
    plan, _ = g._plan(text)
    target = plan.jobs[1]
    seen = {}
    monkeypatch.setattr(gui_api.Gui, "submit_plan", lambda self, p, t, **kw:
                        seen.update(jobs=[j.job_id for j in p.jobs]) or ["new"])
    row = {"physical_attempt_id": "old", "options_json": json.dumps(
        {"manifest_text": text, "spec01_job_id": target.job_id})}
    assert g.rerun(row) == ["new"] and seen["jobs"] == [target.job_id]
    with pytest.raises(ValueError):
        g.rerun({"physical_attempt_id": "x", "options_json": "{}"})


# --- Analysis, Settings, services -----------------------------------------


def _study(storage: str, name: str = "e_pbmc_pca") -> None:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    s = optuna.create_study(study_name=name, storage=storage, direction="maximize")
    for v in (10, 30):
        s.enqueue_trial({"n_components": v})
        t = s.ask({"n_components": optuna.distributions.CategoricalDistribution([10, 30])})
        t.set_user_attr("physical_attempt_id", f"att-{v}")
        s.tell(t, v / 100)


def test_analysis_lists_optuna_studies_and_trials(tmp_path) -> None:
    root = _state(tmp_path)
    storage = observability.optuna_storage(root)
    Path(storage[len("sqlite:///"):]).parent.mkdir(parents=True, exist_ok=True)
    _study(storage)
    at = _app(root, "", tab="analysis", study="e_pbmc_pca")
    assert not at.exception
    assert at.selectbox(key="v2_an_study").value == "e_pbmc_pca"
    studies = [d for d in at.dataframe if "study" in d.value.columns][0].value
    assert list(studies["best value"]) == [0.3] and list(studies["trials"]) == [2]
    trials = [d for d in at.dataframe if "trial" in d.value.columns][0].value
    assert sorted(trials["param n_components"]) == [10, 30]
    assert sorted(trials["attempt"]) == ["att-10", "att-30"]
    # The MLflow store does not exist yet: nothing is created by looking.
    assert not Path(observability.mlflow_tracking_uri(root)[len("sqlite:///"):]).exists()
    assert any("No MLflow experiments yet" in c.value for c in at.caption)


def test_settings_save_where_mlflow_and_optuna_live(tmp_path) -> None:
    root = _state(tmp_path)
    at = _app(root, "Settings")
    assert not at.exception
    at.text_input(key="v2_set_mlflow_uri").set_value("sqlite:////scratch/m/mlflow.db")
    at.text_input(key="v2_set_mlflow_url").set_value("http://127.0.0.1:25999/")
    at.button(key="v2_set_save").click().run()
    assert observability.mlflow_tracking_uri(root) == "sqlite:////scratch/m/mlflow.db"
    assert observability.mlflow_ui_url(root) == "http://127.0.0.1:25999"
    assert gui_settings.get(root, "runtime") is None or gui_settings.load(root) in (None, "docker",
                                                                                    "apptainer")
    at.button(key="v2_set_reset").click().run()
    assert observability.mlflow_tracking_uri(root).endswith("/mlflow/mlflow.db")


def test_settings_keep_the_runtime_and_write_atomically(tmp_path) -> None:
    gui_settings.save(tmp_path, "apptainer")
    gui_settings.update(tmp_path, mlflow_ui_url="http://x:1")
    assert gui_settings.load(tmp_path) == "apptainer"
    assert gui_settings.get(tmp_path, "mlflow_ui_url") == "http://x:1"
    gui_settings.update(tmp_path, mlflow_ui_url=None)
    assert gui_settings.get(tmp_path, "mlflow_ui_url") is None
    assert not list(tmp_path.glob(".gui.json.*"))  # no temp file left behind


def test_service_defaults(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("MLFLOW_UI_URL", raising=False)
    assert observability.mlflow_ui_url(tmp_path).startswith("http://127.0.0.1:")
    assert observability.optuna_storage(tmp_path) == f"sqlite:///{tmp_path / 'kernel' / 'optuna.db'}"


def test_services_run_as_apptainer_containers(tmp_path, monkeypatch) -> None:
    """Everything but the GUI runs in a container: the UIs are SIFs here."""
    import subprocess

    monkeypatch.setenv("MULTIVERSE_SIF_DIR", str(tmp_path / "sifs"))
    monkeypatch.setattr(observability, "_tool", lambda runtime: f"/usr/bin/{runtime}")
    seen = []

    class P:
        pid = 4242

    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: seen.append((cmd, kw)) or P())
    monkeypatch.setattr(observability, "_alive", lambda pid: True)
    root = tmp_path / "state"
    s = observability.status(root, "apptainer")["mlflow"]
    assert s["container"] == str(tmp_path / "sifs" / "multiverse-mlflow-3.12.0.sif")
    assert not s["built"]
    with pytest.raises(ValueError, match="not built"):
        observability.start(root, "mlflow", "apptainer")
    r = observability.build(root, "mlflow", "apptainer")
    cmd, kw = seen[0]
    assert cmd == ["/usr/bin/apptainer", "build", s["container"], "docker-env/mlflow.def"]
    assert (Path(kw["cwd"]) / "docker-env" / "mlflow.def").is_file() and kw["start_new_session"]
    assert observability.status(root, "apptainer")["mlflow"]["building"] and r["pid"] == 4242
    Path(s["container"]).parent.mkdir(parents=True, exist_ok=True)
    Path(s["container"]).write_bytes(b"sif")
    gui_settings.update(root, mlflow_build=None)
    observability.start(root, "mlflow", "apptainer")
    cmd, kw = seen[1]
    assert cmd[:3] == ["/usr/bin/apptainer", "run", "--cleanenv"] and cmd[-1] == s["container"]
    envs = [cmd[i + 1] for i, c in enumerate(cmd) if c == "--env"]
    assert "HOST=127.0.0.1" in envs and "SQLITE_WAL=0" in envs
    db = Path(observability.mlflow_tracking_uri(root)[len("sqlite:///"):])
    assert f"DB_PATH={db}" in envs and f"ARTIFACT_ROOT={db.parent / 'artifacts'}" in envs
    assert str(db.parent.resolve()) in [cmd[i + 1] for i, c in enumerate(cmd) if c == "--bind"]
    assert observability.status(root, "apptainer")["mlflow"]["running"]
    with pytest.raises(ValueError):  # no second one
        observability.start(root, "mlflow", "apptainer")


def test_services_run_as_docker_containers(tmp_path, monkeypatch) -> None:
    import subprocess

    monkeypatch.setattr(observability, "_tool", lambda runtime: "/usr/bin/docker")
    monkeypatch.setattr(observability, "container_built", lambda root, name, rt: True)
    ran = []
    monkeypatch.setattr(observability, "_run", lambda cmd, timeout=30: ran.append(cmd) or
                        subprocess.CompletedProcess(cmd, 0, stdout="abc\n", stderr=""))
    root = tmp_path / "state"
    observability.configure(root, optuna_storage=f"sqlite:///{tmp_path / 'o' / 'optuna.db'}")
    r = observability.start(root, "optuna", "docker")
    run = next(c for c in ran if c[1] == "run")
    assert run[:4] == ["/usr/bin/docker", "run", "-d", "--rm"]
    assert run[run.index("-p") + 1].startswith("127.0.0.1:") and run[-1] == "multiverse-optuna:4.8.0"
    assert f"DB_PATH={tmp_path / 'o' / 'optuna.db'}" in run
    assert r["container"].startswith("mvr-optuna-")


def test_service_recipes_exist_for_both_runtimes() -> None:
    root = Path(__file__).resolve().parents[2]
    for name, spec in observability.SPECS.items():
        assert (root / spec["dockerfile"]).is_file() and (root / spec["def"]).is_file(), name
        text = (root / spec["def"]).read_text()
        assert "Bootstrap: docker" in text and "/entrypoint.sh" in text
    # The server must be the client's version: an older one refuses a newer store.
    import mlflow

    assert f'mlflow=={mlflow.__version__}' in (root / "docker-env" / "mlflow.def").read_text()


def test_sidebar_offers_open_and_start_for_both_services(tmp_path) -> None:
    at = _app(_state(tmp_path), "Status")
    assert not at.exception
    labels = [b.label for b in at.sidebar.button]
    assert any(lb.startswith("Build the MLflow UI (") for lb in labels)  # its container first
    assert any("MLflow: offline" in c.value for c in at.sidebar.caption)
    assert any("Optuna: offline" in c.value for c in at.sidebar.caption)


def test_report_lists_launch_directories_including_slurm_workdirs(tmp_path) -> None:
    from multiverse.app import hpc

    root = _state(tmp_path)
    hpc.record_workdir(root, tmp_path / "wd")
    dirs = gui_api.Gui(root).launch_dirs()
    assert dirs[0]["path"] == str(root / "gui-launches")
    assert dirs[1]["path"].endswith("wd")
    at = _app(root, "Report")
    assert not at.exception
    at.selectbox(key="v2_report_pick").set_value(dirs[1]["label"]).run()
    assert at.text_input(key="v2_report_out").value == dirs[1]["path"]


def test_evaluate_passes_the_report_options(tmp_path, monkeypatch) -> None:
    import subprocess

    from multiverse.evaluation import cohort as C

    g = gui_api.Gui(tmp_path, runtime="docker")
    monkeypatch.setattr(C, "load_latest_cohort", lambda o: {"launch_id": "L", "members": []})
    monkeypatch.setattr(C, "update_cohort_artifact_dirs", lambda **kw: None)
    seen = []

    class P:
        pid = 1

    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: seen.append(cmd) or P())
    g.evaluate_detached(str(tmp_path), force=True, all_members=True, force_build=True)
    assert {"--force", "--all-members", "--force-build"} <= set(seen[0])
    g.runtime = "apptainer"
    g.evaluate_detached(str(tmp_path), force_build=True)
    assert seen[1][seen[1].index("--backend") + 1] == "apptainer"  # a container, not the host
    assert "--force-build" in seen[1]


def test_apptainer_evaluation_runs_the_sif_with_the_docker_binds(tmp_path, monkeypatch) -> None:
    """Evaluation on an Apptainer host runs in the evaluation SIF (never the host)."""
    from multiverse.evaluation import docker_runner as R

    monkeypatch.setattr(R, "apptainer_binary", lambda: "/usr/bin/apptainer")
    monkeypatch.setattr(R, "docker_available", lambda: False)
    monkeypatch.setenv("MULTIVERSE_SIF_DIR", str(tmp_path / "sifs"))
    assert R.resolve_evaluation_backend("auto") == "apptainer"
    assert R.resolve_sif() == (tmp_path / "sifs" / "multiverse-evaluate.sif").resolve()
    mounts = [R.Mount(host_path="/out", container_path="/out", mode="rw"),
              R.Mount(host_path="/data/d.h5mu", container_path="/data/d.h5mu", mode="ro")]
    argv = R.build_apptainer_argv(tmp_path / "e.sif", mounts, Path("/out/cfg.json"), force=True)
    assert argv[:3] == ["/usr/bin/apptainer", "run", "--cleanenv"]
    assert ["--bind", "/out:/out:rw"] == argv[3:5] and "/data/d.h5mu:/data/d.h5mu:ro" in argv
    assert argv[-4:] == [str(tmp_path / "e.sif"), "--config_path", "/out/cfg.json", "--force"]
    build = R.build_sif_argv(tmp_path / "e.sif")
    assert build[1:3] == ["build", "--force"] and build[-1] == "docker-env/evaluation.def"
    assert (Path(R.__file__).resolve().parents[2] / "docker-env" / "evaluation.def").is_file()
