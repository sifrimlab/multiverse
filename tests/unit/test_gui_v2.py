"""R5: GUI v2 renders headless (Streamlit AppTest) and stays a thin client."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from multiverse.catalog import CatalogLog  # noqa: E402
from multiverse.index import open_index  # noqa: E402
from multiverse.index.sqlite_index import INDEX_FILENAME  # noqa: E402

GUI = Path(__file__).resolve().parents[2] / "multiverse" / "gui_v2.py"
pytestmark = pytest.mark.usefixtures("gui_host_docker")


def _app(root: Path, tab: str) -> AppTest:
    at = AppTest.from_file(str(GUI), default_timeout=30)
    at.session_state["v2_state_root"] = str(root)
    at.session_state["v2_tab"] = tab
    return at.run()


def _state(tmp_path: Path) -> Path:
    log = CatalogLog(tmp_path)
    log.append("dataset_registered", {"slug": "pbmc", "name": "pbmc", "path": "/d.h5mu",
                                      "omics": ["rna"], "n_obs": 4})
    log.append("model_registered", {"slug": "pca", "version": "1.0.0", "image": "img",
                                    "contract_version": "2.0.0",
                                    "contract_status": "v2-provisional"})
    with open_index(tmp_path / "kernel" / INDEX_FILENAME) as idx:
        idx.upsert_run({"physical_attempt_id": "a1", "primary_state": "ARTIFACT_SUCCESS"})
        idx.upsert_run({"physical_attempt_id": "legacy-1", "primary_state": "LEGACY_SUCCESS",
                        "options": {"legacy_import": True}})
        idx.upsert_run({"physical_attempt_id": "gone", "primary_state": "FAILED"})
        idx.hide_run("gone")
    return tmp_path


def test_catalog_tab(tmp_path) -> None:
    at = _app(_state(tmp_path), "Catalog")
    assert not at.exception
    assert at.dataframe[1].value["contract"][0] == "2.0.0 v2-provisional"
    # /d.h5mu does not exist: offered for preprocessing, not fingerprinting.
    assert at.selectbox(key="v2_prep_slug").value == "pbmc"
    assert at.button(key="v2_preprocess").label == "Preprocess"
    (tmp_path / "real.h5mu").write_bytes(b"x")
    CatalogLog(tmp_path).append("dataset_registered", {
        "slug": "real", "name": "real", "path": str(tmp_path / "real.h5mu"), "omics": ["rna"]})
    at = _app(tmp_path, "Catalog")
    assert at.button(key="fp").label == "Fingerprint"
    assert at.selectbox(key="v2_prep_slug").options == ["pbmc"]


def test_register_dataset_from_fields_writes_a_manifest(tmp_path, monkeypatch) -> None:
    import yaml

    from multiverse.app import gui_api

    seen = []
    monkeypatch.setattr(gui_api.Gui, "register",
                        lambda self, kind, path, **k: seen.append((kind, path)) or {"message": "ok"})
    g = gui_api.Gui(tmp_path)
    g.register_dataset_fields(name="N", slug="s", omics=["rna", "adt"],
                              raw={"rna": "r.h5ad", "adt": "a.h5ad"}, batch_key="b")
    [(kind, path)] = seen
    doc = yaml.safe_load(Path(path).read_text())
    assert kind == "dataset" and Path(path) == tmp_path / "datasets" / "s" / "dataset.yaml"
    assert doc["omics"] == ["rna", "adt"] and set(doc["raw_files"]) == {"rna", "adt"}
    # The loader reads batch_key / cell_type_key (ingestion.py); other names are ignored.
    assert doc["metadata_keys"] == {"batch_key": "b"} and "processed_path" not in doc
    with pytest.raises(ValueError):
        g.register_dataset_fields(name="N", slug="s", omics=["rna"])


def test_builder_preprocessing_overrides(tmp_path) -> None:
    import yaml

    at = _app(_schema_state(tmp_path), "Configure")
    at.multiselect(key="v2_b_pairs").set_value(["pbmc × pca"]).run()
    at.text_input(key="v2_b_pca_prep_ntg").set_value("500")
    at.selectbox(key="v2_b_pca_prep_log").set_value("false")
    at.button(key="v2_b_generate").click().run()
    [job] = yaml.safe_load(at.text_area(key="v2_manifest").value)["jobs"]
    assert job["preprocessing"] == {"n_top_genes": 500, "log_normalization": False}


def test_plan_tab_dry_runs_and_requires_daemon(tmp_path) -> None:
    at = _app(_state(tmp_path), "Run")
    assert not at.exception
    at.text_area[0].set_value(
        "schema_version: 2\nexperiment: e\njobs:\n  - {dataset: pbmc, model: pca}\n").run()
    assert "1 job(s)" in at.code[0].value
    assert any("No daemon is running" in w.value for w in at.warning)
    assert at.button(key="v2_submit").disabled  # submit needs the daemon


def test_results_tab_lists_index_only_and_hides_hidden(tmp_path) -> None:
    at = _app(_state(tmp_path), "Results")
    assert not at.exception
    attempts = list(at.dataframe[0].value["attempt"])
    assert attempts == ["a1", "legacy-1"]  # hidden run excluded; no third source
    at.selectbox(key="v2_run").set_value("legacy-1").run()
    assert any("pre-kernel runs table" in c.value for c in at.caption)
    assert any(b.label.startswith("Hide") for b in at.button)  # legacy imports are hideable too


def test_gui_v2_imports_only_the_app_layer() -> None:
    mods = set()
    for node in ast.walk(ast.parse(GUI.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
        elif isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
    bad = {m for m in mods if m.startswith("multiverse") and not m.startswith("multiverse.app")}
    assert not bad, bad


def test_register_writes_the_gui_state_root(tmp_path, monkeypatch) -> None:
    """Registration writes the catalog of the GUI's state root, whatever the
    process state root is (the catalog writer takes the root explicitly)."""
    from multiverse.app.gui_api import Gui
    from multiverse.catalog import CatalogLog

    monkeypatch.setenv("MULTIVERSE_STATE_DIR", str(tmp_path / "elsewhere"))
    ds = tmp_path / "src" / "tiny"
    (ds / "data").mkdir(parents=True)
    (ds / "data" / "processed.h5mu").write_bytes(b"x")
    (ds / "dataset.yaml").write_text(
        "name: tiny\nomics: [rna]\nprocessed_path: data/processed.h5mu\n")
    result = Gui(tmp_path / "gui").register("dataset", str(ds / "dataset.yaml"))
    assert result["action"] == "inserted" and "fingerprint" in result
    assert [d.slug for d in CatalogLog(tmp_path / "gui").datasets()] == ["tiny"]
    assert not (tmp_path / "elsewhere" / "catalog").exists()
    at = _app(tmp_path / "gui", "Catalog")
    assert not at.exception and at.button(key="v2_register")  # the form is always offered


def test_catalog_view_points_unimported_legacy_registries_at_migrate(tmp_path) -> None:
    (tmp_path / "asset_registry.db").write_bytes(b"")
    at = _app(tmp_path, "Catalog")
    assert any("multiverse migrate" in w.value for w in at.warning)


def test_report_tab_explains_missing_results(tmp_path) -> None:
    at = _app(_state(tmp_path), "Report")
    at.text_input(key="v2_report_out").set_value(str(tmp_path / "nowhere")).run()
    assert not at.exception
    assert any("multiverse eval" in w.value for w in at.warning)


def test_plan_tab_shows_broker_admission_preview(tmp_path) -> None:
    at = _app(_state(tmp_path), "Run")
    at.text_area[0].set_value(
        "schema_version: 2\nexperiment: e\njobs:\n  - {dataset: pbmc, model: pca}\n").run()
    assert not at.exception
    assert any("Admission preview" in c.value for c in at.caption)
    [preview] = [d for d in at.dataframe if "starts now" in d.value.columns]
    assert list(preview.value["starts now"]) == [True]


def test_results_monitor_lists_active_runs(tmp_path) -> None:
    root = _state(tmp_path)
    with open_index(root / "kernel" / INDEX_FILENAME) as idx:
        idx.upsert_run({"physical_attempt_id": "live", "primary_state": "RUNNING"})
    at = _app(root, "Results")
    assert not at.exception
    assert list(at.dataframe[0].value["attempt"]) == ["live"]
    at.checkbox(key="v2_live").check().run()
    assert not at.exception


def test_status_tab_reports_daemon_projection_and_mlflow(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    at = _app(_state(tmp_path), "Status")
    assert not at.exception
    assert any("daemon: not running" in w.value for w in at.warning)
    assert any("MLflow tracking URI: not set" in i.value for i in at.info)


@pytest.mark.parametrize("slug,tab", [("registry", "Catalog"), ("execute", "Run"),
                                      ("mlflow", "Analysis"), ("jobs", "Configure"),
                                      ("optuna", "Analysis"), ("settings", "Settings")])
def test_old_gui_tab_slugs_redirect(tmp_path, slug, tab) -> None:
    at = AppTest.from_file(str(GUI), default_timeout=30)
    at.session_state["v2_state_root"] = str(_state(tmp_path))
    at.query_params["tab"] = slug
    at.run()
    assert not at.exception and at.sidebar.radio(key="v2_tab").value == tab


def test_sweep_plan_goes_to_a_detached_driver(tmp_path, monkeypatch) -> None:
    import subprocess

    from multiverse.app.gui_api import Gui

    seen = {}

    class P:
        pid = 42

    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: seen.update(cmd=cmd, kw=kw) or P())
    d = Gui(tmp_path).submit_detached("x: 1\n", strict=True, skip_completed=False)
    assert d["pid"] == 42 and seen["kw"]["start_new_session"]
    assert seen["cmd"][2:5] == ["multiverse", "runs", "submit"] and "--strict" in seen["cmd"]
    assert seen["cmd"][5].endswith(".yaml")  # positional manifest, as `runs submit` parses it


# --- R6: the v1 capabilities GUI v2 takes over (PARITY rows) -----------------


def _schema_state(tmp_path: Path) -> Path:
    import json

    root = _state(tmp_path)
    schema = tmp_path / "pca.schema.json"
    schema.write_text(json.dumps({"properties": {
        "n_components": {"type": "integer", "default": 10, "minimum": 2, "maximum": 50},
        "learning_rate": {"type": "number", "default": 0.001},
        "solver": {"type": "string", "enum": ["auto", "full"], "default": "auto"},
        "random_state": {"type": "integer", "default": 0}}}))
    model_yaml = tmp_path / "model.yaml"
    model_yaml.write_text("resources: {memory_limit: 8g, gpu: false}\n")
    CatalogLog(root).append("model_registered", {
        "slug": "pca", "version": "1.1.0", "image": "img", "contract_version": "2.0.0",
        "hyperparameters_schema": str(schema), "manifest_path": str(model_yaml),
        "hyperparameter_types": {"n_components": "integer", "learning_rate": "number",
                                 "solver": "string"}})
    return root


def test_builder_turns_pairs_and_schema_forms_into_a_manifest(tmp_path) -> None:
    import yaml

    at = _app(_schema_state(tmp_path), "Configure")
    at.multiselect(key="v2_b_pairs").set_value(["pbmc × pca"]).run()
    assert not at.exception
    assert any("random_state" in c.value and "global seed" in c.value for c in at.caption)
    assert at.text_input(key="v2_b_pca_mem").value == "8g"  # model.yaml resources default
    at.number_input(key="v2_b_seed").set_value(7)
    at.number_input(key="v2_b_pca_n_components").set_value(12)
    at.button(key="v2_b_generate").click().run()
    assert not at.exception
    doc = yaml.safe_load(at.text_area(key="v2_manifest").value)
    assert doc["global_seed"] == 7 and doc["schema_version"] == 2
    [job] = doc["jobs"]
    assert job["params"] == {"n_components": 12, "learning_rate": "0.001", "solver": "auto"}
    assert job["mem_limit"] == "8g" and "random_state" not in job["params"]
    assert "1 job(s)" in at.code[0].value  # the generated manifest plans


def test_builder_sweep_space_from_schema(tmp_path) -> None:
    import yaml

    at = _app(_schema_state(tmp_path), "Configure")
    at.multiselect(key="v2_b_pairs").set_value(["pbmc × pca"]).run()
    at.checkbox(key="v2_b_pca_sweep").check().run()
    at.checkbox(key="v2_b_pca_n_components_tune").check().run()
    at.text_input(key="v2_b_pca_metric").set_value("model_metrics.explained")
    at.button(key="v2_b_generate").click().run()
    assert not at.exception
    [job] = yaml.safe_load(at.text_area(key="v2_manifest").value)["jobs"]
    assert job["sweep"]["metric"] == "model_metrics.explained"
    assert job["sweep"]["space"]["n_components"] == {"type": "int", "low": 2, "high": 50,
                                                     "log": False}
    assert "n_components" not in job["params"]
    assert any("sweep" in c.value for c in at.code)


def test_plan_tab_offers_to_build_missing_images(tmp_path, monkeypatch) -> None:
    import multiverse.app.preflight as preflight

    monkeypatch.setattr(preflight, "image_present", lambda image: (False, None))
    at = _app(_schema_state(tmp_path), "Run")
    at.text_area[0].set_value(
        "schema_version: 2\nexperiment: e\njobs:\n  - {dataset: pbmc, model: pca}\n").run()
    assert any("Missing Docker image" in w.value for w in at.warning)
    built = []
    monkeypatch.setattr(preflight, "ensure_images", lambda plan: built.append(plan) or [])
    at.button(key="v2_build_images").click().run()
    assert not at.exception and len(built) == 1
    assert any("images built" in s.value for s in at.success)


def test_results_artifact_tree_and_download(tmp_path) -> None:
    root = _state(tmp_path)
    bundle = tmp_path / "bundle"
    (bundle / "outputs").mkdir(parents=True)
    (bundle / "outputs" / "embeddings.h5").write_bytes(b"h5")
    (bundle / "run.log").write_text("model said hello\n")
    with open_index(root / "kernel" / INDEX_FILENAME) as idx:
        idx.upsert_run({"physical_attempt_id": "a1", "primary_state": "ARTIFACT_SUCCESS",
                        "artifact_dir": str(bundle)})
    at = _app(root, "Results")
    at.selectbox(key="v2_run").set_value("a1").run()
    assert not at.exception
    tree = [d for d in at.dataframe if "path" in d.value.columns][0]
    assert sorted(tree.value["path"]) == ["outputs/embeddings.h5", "run.log"]
    at.selectbox(key=f"v2_file_{bundle}").set_value("run.log").run()
    assert any("model said hello" in c.value for c in at.code)
    at.selectbox(key="v2_state").set_value("FAILED").run()
    assert not at.exception and any("No runs" in i.value for i in at.info)


def test_bundle_file_refuses_paths_outside_the_bundle(tmp_path) -> None:
    from multiverse.app.gui_api import Gui

    (tmp_path / "b").mkdir()
    (tmp_path / "secret").write_text("x")
    with pytest.raises(ValueError):
        Gui.bundle_file(str(tmp_path / "b"), "../secret")


def test_gui_submissions_are_evaluable(tmp_path, monkeypatch) -> None:
    """v1's Evaluate section: a GUI launch is recorded at submit, back-filled
    from the index at evaluate time, and evaluated by a detached `eval`."""
    import json
    import subprocess

    from multiverse.app import gui_api
    from multiverse.app.manifest import parse
    from multiverse.app.plan import EmptyCatalog, build_plan
    from multiverse.evaluation.cohort import load_latest_cohort

    root = _state(tmp_path)
    doc = {"schema_version": 2, "experiment": "e", "jobs": [
        {"dataset": {"slug": "d", "path": "/d.h5mu", "n_obs": 4},
         "model": {"slug": "m", "image": "i"}}]}
    plan = build_plan(parse(doc).manifest, EmptyCatalog())
    job_id = plan.jobs[0].job_id
    with open_index(root / "kernel" / INDEX_FILENAME) as idx:
        idx.upsert_run({"physical_attempt_id": "att1", "primary_state": "PENDING",
                        "options": {"spec01_job_id": job_id}})
    gui = gui_api.Gui(root)
    assert gui._record_launch(plan, "text", ["att1"])
    member = load_latest_cohort(gui.launches_dir)["members"][0]
    assert member["submitted_attempt_id"] == "att1" and not member["artifact_dir"]

    with open_index(root / "kernel" / INDEX_FILENAME) as idx:  # it finished
        idx.upsert_run({"physical_attempt_id": "att1", "primary_state": "ARTIFACT_SUCCESS",
                        "artifact_dir": str(tmp_path / "bundle"),
                        "options": {"spec01_job_id": job_id}})
    calls = []
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **k: calls.append(cmd) or
                        type("P", (), {"pid": 1})())
    d = gui.evaluate_detached()
    assert (d["ready"], d["members"]) == (1, 1)
    assert calls[0][-3:] == ["eval", "--output", str(gui.launches_dir)]
    member = load_latest_cohort(gui.launches_dir)["members"][0]
    assert member["artifact_dir"] == str(tmp_path / "bundle")
    with pytest.raises(ValueError, match="no launch"):
        gui.evaluate_detached(str(tmp_path / "nowhere"))
    json.dumps(d)


def test_report_tab_defaults_to_gui_launches_and_evaluates(tmp_path) -> None:
    at = _app(_state(tmp_path), "Report")
    assert at.text_input(key="v2_report_out").value.endswith("gui-launches")
    at.button(key="v2_evaluate").click().run()
    assert not at.exception
    assert any("no launch recorded" in w.value for w in at.warning)


def test_catalog_offers_no_synthetic_example_dataset(tmp_path) -> None:
    at = _app(tmp_path, "Catalog")  # empty catalog: point at registration, generate nothing
    assert not at.exception
    assert not [b for b in at.button if b.key == "v2_example"]
    assert any("register one below" in i.value for i in at.info)


def test_plan_tab_shows_preflight_refusals(tmp_path) -> None:
    at = _app(_state(tmp_path), "Run")
    at.text_area[0].set_value(
        "schema_version: 2\nexperiment: e\njobs:\n  - {dataset: pbmc, model: pca}\n").run()
    assert not at.exception
    assert any("Pre-flight will skip" in e.value and "file not found" in e.value for e in at.error)


def test_build_sifs_runs_one_detached_job_sequentially_into_this_root(tmp_path, monkeypatch) -> None:
    import stat
    import sys
    import time

    from multiverse.app.gui_api import Gui

    root = _state(tmp_path)
    log = CatalogLog(root)
    log.append("model_registered", {"slug": "pca", "version": "1.0.0", "image": "img",
                                    "manifest_path": "/m/pca/model.yaml"})
    log.append("model_registered", {"slug": "vae", "version": "1.0.0", "image": "img"})
    # A stand-in interpreter: records argv, fails for pca so we see the chain go on.
    fake = tmp_path / "fakepy"
    fake.write_text('#!/bin/sh\necho "ran $*"\ncase "$*" in *pca*) exit 1;; esac\n')
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(sys, "executable", str(fake))
    r = Gui(root).build_sifs(["pca", "vae"], method="def-file", force=True)
    for _ in range(100):
        out = Gui.log_tail(r["log"])
        if "ran -m multiverse model build-sif --slug vae" in out:
            break
        time.sleep(0.05)
    lines = out.splitlines()
    first = next(i for i, l in enumerate(lines) if "--slug pca" in l and l.startswith("ran"))
    second = next(i for i, l in enumerate(lines) if "--slug vae" in l and l.startswith("ran"))
    assert first < second  # one after another, in order
    assert "build-sif pca FAILED" in out  # a failure does not stop the rest
    assert f"--state-root {root} --manifest /m/pca/model.yaml --method def-file --force" in out
    with pytest.raises(ValueError):
        Gui(root).build_sifs(["nope"])
    with pytest.raises(ValueError):
        Gui(root).build_sifs([])


def test_sif_status_and_plan_view_offer_missing_sifs(tmp_path, monkeypatch) -> None:
    from multiverse.app import gui_api
    from multiverse.catalog.register import bind_sif

    root = _state(tmp_path)
    [row] = gui_api.Gui(root).sif_status()
    assert (row["model"], row["sif"], row["present"]) == ("pca", "", False)
    calls = []
    monkeypatch.setattr(gui_api.Gui, "build_sifs", lambda self, slugs, **k:
                        calls.append(list(slugs)) or {"pid": 1, "log": str(tmp_path / "x.log")})
    from multiverse.app import gui_settings

    manifest = "schema_version: 2\nexperiment: e\nbackend: apptainer\n" \
               "jobs:\n  - {dataset: pbmc, model: pca}\n"
    at = _app(root, "Run")  # Docker mode: the runtime wins over the manifest
    at.text_area(key="v2_manifest").set_value(manifest).run()
    assert not at.exception and "backend docker" in at.code[0].value
    assert not any("No Apptainer SIF" in w.value for w in at.warning)
    gui_settings.save(root, "apptainer")
    at = _app(root, "Run")
    at.text_area(key="v2_manifest").set_value(manifest).run()
    assert any("No Apptainer SIF" in w.value for w in at.warning)
    at.button(key="v2_build_sifs").click().run()
    assert calls == [["pca"]] and not at.exception

    sif = tmp_path / "pca.sif"
    sif.write_bytes(b"sif")
    bind_sif(CatalogLog(root), "pca", "1.0.0", str(sif), degraded=True)
    assert gui_api.Gui(root).sif_missing(at.text_area(key="v2_manifest").value) == []
    at = _app(root, "Catalog")
    models = at.dataframe[1].value
    assert (models["Apptainer SIF"][0], models["state"][0]) == (str(sif), "degraded")
    assert "Docker image" not in models
    assert at.button(key="v2_build").disabled  # nothing selected yet
    CatalogLog(root).append("model_registered", {"slug": "vae", "version": "1.0.0", "image": "i"})
    at = _app(root, "Catalog")
    assert at.dataframe[1].value["state"][1] == "missing"
    at.button(key="v2_build_missing_sel").click().run()
    assert at.multiselect(key="v2_build_models").value == ["vae"]
    at.button(key="v2_build_all").click().run()
    assert at.multiselect(key="v2_build_models").value == ["pca", "vae"]
    assert at.button(key="v2_build").label == "Build 2 SIFs (one after another)"
    at.button(key="v2_build").click().run()
    assert calls == [["pca"], ["pca", "vae"]] and not at.exception
    at.button(key="v2_build_none").click().run()
    assert at.multiselect(key="v2_build_models").value == []


def test_docker_mode_catalog_shows_and_builds_docker_images(tmp_path, monkeypatch) -> None:
    from multiverse.app import gui_api, preflight

    root = _state(tmp_path)
    CatalogLog(root).append("model_registered", {"slug": "vae", "version": "1.0.0",
                                                 "image": "vae:1",
                                                 "manifest_path": "/m/vae/model.yaml"})
    monkeypatch.setattr(preflight, "image_present", lambda image: (
        (True, None) if image == "img" else (False, "404 Client Error: Not Found")))
    calls = []
    monkeypatch.setattr(gui_api.Gui, "build_images_detached", lambda self, slugs:
                        calls.append(list(slugs)) or {"pid": 1, "log": str(tmp_path / "x.log")})
    at = _app(root, "Catalog")  # a Docker host: Docker mode by default
    assert not at.exception
    models = at.dataframe[1].value
    assert list(models["Docker image"]) == ["img", "vae:1"] and "Apptainer SIF" not in models
    assert list(models["state"]) == ["built", "missing"]
    assert [e.label for e in at.expander if e.label.startswith("Build ")] == ["Build Docker images"]
    assert not [s for s in at.selectbox if s.key == "v2_sif_method"]  # no SIF options
    at.button(key="v2_build_missing_sel").click().run()
    assert at.button(key="v2_build").label == "Build image"
    at.button(key="v2_build").click().run()
    assert calls == [["vae"]] and not at.exception


def test_build_images_detached_runs_model_build_per_model(tmp_path, monkeypatch) -> None:
    import stat
    import sys
    import time

    from multiverse.app.gui_api import Gui

    root = _state(tmp_path)
    CatalogLog(root).append("model_registered", {"slug": "vae", "version": "1.0.0",
                                                 "image": "vae:1",
                                                 "manifest_path": "/m/vae/model.yaml"})
    with pytest.raises(ValueError, match="no model.yaml recorded for pca"):
        Gui(root).build_images_detached(["pca", "vae"])
    fake = tmp_path / "fakepy"
    fake.write_text('#!/bin/sh\necho "ran $*"\n')
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(sys, "executable", str(fake))
    r = Gui(root).build_images_detached(["vae"])
    for _ in range(100):
        out = Gui.log_tail(r["log"])
        if "ran" in out:
            break
        time.sleep(0.05)
    assert "ran -m multiverse model build --manifest /m/vae/model.yaml" in out
    assert Path(r["log"]).name.startswith("image-vae-")


def test_register_model_with_build_builds_the_runtimes_container(tmp_path, monkeypatch) -> None:
    from multiverse.app import gui_api, gui_settings

    root = _state(tmp_path)
    seen = []
    monkeypatch.setattr(gui_api.Gui, "register", lambda self, kind, path, **k:
                        seen.append(("register", k["build"])) or {"slug": "vae"})
    monkeypatch.setattr(gui_api.Gui, "build_sifs", lambda self, slugs, **k:
                        seen.append(("sif", list(slugs))) or {"pid": 1, "log": "x.log"})
    for runtime, expected in (("docker", [("register", True)]),
                              ("apptainer", [("register", False), ("sif", ["vae"])])):
        seen.clear()
        gui_settings.save(root, runtime)
        at = _app(root, "Catalog")
        at.radio(key="v2_reg_kind").set_value("model").run()
        at.text_input(key="v2_reg_path").set_value("/m/vae/model.yaml").run()
        assert at.checkbox(key="v2_reg_build").label == (
            "Build the Docker image" if runtime == "docker"
            else "Build the Apptainer SIF (in the background)")
        at.checkbox(key="v2_reg_build").check().run()
        at.button(key="v2_register").click().run()
        assert seen == expected and not at.exception


# --- runtime switch: Configure and Run --------------------------------------------

def test_declared_backend_and_rewrite_keep_v2_formatting() -> None:
    from multiverse.app.gui_api import Gui

    v2 = "schema_version: 2\nexperiment: e  # mine\nbackend: docker\njobs: []\n"
    assert Gui.declared_backend(v2) == "docker"
    assert Gui.with_backend(v2, "apptainer") == v2.replace("docker", "apptainer")
    bare = "schema_version: 2\nexperiment: e  # mine\njobs: []\n"
    assert Gui.declared_backend(bare) is None
    assert Gui.with_backend(bare, "apptainer") == (
        "schema_version: 2\nbackend: apptainer\nexperiment: e  # mine\njobs: []\n")
    v1 = 'manifest_version: "1.0"\nglobals: {backend: slurm, seed: 3}\njobs: []\n'
    assert Gui.declared_backend(v1) is None  # v1 is not planned here: no rewrite offered
    with pytest.raises(ValueError):
        Gui.with_backend(v1, "apptainer")
    assert Gui.declared_backend(": : not yaml") is None


def test_plan_tab_plans_for_the_runtime_and_offers_to_rewrite(tmp_path, monkeypatch) -> None:
    import json as _json

    from multiverse.app import daemon, gui_api, gui_settings

    root = _state(tmp_path)
    gui_settings.save(root, "apptainer")
    at = _app(root, "Run")
    at.text_area(key="v2_manifest").set_value(
        "schema_version: 2\nexperiment: e\nbackend: docker\n"
        "jobs:\n  - {dataset: pbmc, model: pca}\n").run()
    assert not at.exception
    assert any("names `backend: docker`" in i.value and "run with Apptainer" in i.value
               for i in at.info)
    assert "backend apptainer" in at.code[0].value
    at.button(key="v2_fix_backend").click().run()
    assert "backend: apptainer" in at.text_area(key="v2_manifest").value
    assert not [b for b in at.button if b.key == "v2_fix_backend"]
    assert any("Start an Apptainer daemon from the sidebar" in w.value for w in at.warning)
    assert any(c.value.startswith("Degraded (strict mode refuses them): pbmc_pca.")
               for c in at.caption)
    # A daemon serving Docker cannot take the Apptainer plan: say so, do not submit.
    monkeypatch.setattr(gui_api.Gui, "daemon_running", lambda self: True)
    gui_api.Gui(root).kroot.mkdir(parents=True, exist_ok=True)
    (gui_api.Gui(root).kroot / daemon.INFO_NAME).write_text(
        _json.dumps({"backend": "docker", "pid": 1}))
    at = _app(root, "Run")
    at.text_area(key="v2_manifest").set_value(
        "schema_version: 2\nexperiment: e\njobs:\n  - {dataset: pbmc, model: pca}\n").run()
    assert any("The daemon serves Docker, not Apptainer" in e.value for e in at.error)
    assert at.button(key="v2_submit").disabled


def test_generated_manifest_names_the_runtime(tmp_path) -> None:
    from multiverse.app import gui_settings

    root = _state(tmp_path)
    for runtime in ("docker", "apptainer"):
        gui_settings.save(root, runtime)
        at = _app(root, "Configure")
        at.multiselect(key="v2_b_pairs").set_value(["pbmc × pca"]).run()
        at.button(key="v2_b_generate").click().run()
        assert f"backend: {runtime}" in at.text_area(key="v2_manifest").value, runtime


def test_sweep_driver_plans_for_the_runtime(tmp_path, monkeypatch) -> None:
    import subprocess

    from multiverse.app.gui_api import Gui

    seen = {}

    class P:
        pid = 42

    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: seen.update(cmd=cmd) or P())
    Gui(tmp_path, runtime="apptainer").submit_detached("x: 1\n", strict=False,
                                                       skip_completed=False)
    assert seen["cmd"][-2:] == ["--backend", "apptainer"]


def test_submit_records_the_launch_before_the_index_catches_up(tmp_path, monkeypatch) -> None:
    """Seen on a real cluster: the index is a projection the daemon refreshes
    about once a second, so right after submit it does not list the new run.
    The launch is recorded from the daemon's own answer, not the index."""
    from multiverse.app import daemon, gui_api
    from multiverse.evaluation.cohort import load_latest_cohort

    data = tmp_path / "d.h5mu"
    import h5py
    import numpy as np
    with h5py.File(data, "w") as f:
        f.create_dataset("obs/_index", data=np.arange(4).astype("S"))
    log = CatalogLog(tmp_path)
    log.append("dataset_registered", {"slug": "d", "name": "d", "path": str(data),
                                      "omics": ["rna"], "n_obs": 4})
    log.append("model_registered", {"slug": "m", "version": "1", "image": "m:1",
                                    "supported_omics": ["any"]})

    class FakeDaemon:  # submits, answers query_run; never projects into the index
        runs = {}

        async def submit_run(self, *, manifest_path, options):
            aid = f"att{len(self.runs)}"
            self.runs[aid] = {"physical_attempt_id": aid, "primary_state": "PENDING",
                              "logical_run_id": "lr", "options": dict(options)}
            return aid

        async def query_run(self, *, physical_attempt_id):
            return self.runs[physical_attempt_id]

        async def close(self):
            pass

    async def connect(root):
        return FakeDaemon()

    monkeypatch.setattr(daemon, "connect", connect)
    gui = gui_api.Gui(tmp_path, runtime="docker")
    [aid] = gui.submit("schema_version: 2\nexperiment: e\njobs:\n  - {dataset: d, model: m}\n",
                       strict=False, skip_completed=False)
    assert gui.runs() == []  # the index has not caught up
    assert gui.last_launch and not gui.last_launch_error
    [member] = load_latest_cohort(gui.launches_dir)["members"]
    assert member["submitted_attempt_id"] == aid
