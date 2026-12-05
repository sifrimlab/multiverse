"""R4 first switch: `multiverse run` for v2 manifests and --dry-run."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from multiverse import cli_entrypoints
from multiverse.app import run_cmd
from multiverse.catalog import CatalogLog
from multiverse.docker_supervisor.client import InMemoryContainerEngine

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
DIG = "sha256:" + "d" * 64


def _catalog(root: Path, data: Path) -> None:
    log = CatalogLog(root)
    log.append("dataset_registered", {"slug": "dummy_dataset", "name": "d", "path": str(data),
                                      "n_obs": 4, "content_digest": "sha256:" + "a" * 64})
    log.append("model_registered", {"slug": "pca", "version": "1.0.0", "image": "multiverse-pca:1",
                                    "image_digest": DIG, "contract_version": "2.0.0",
                                    "hyperparameter_types": {"n_components": "integer"}})


def _v2(tmp_path, extra="") -> Path:
    m = tmp_path / "v2.yaml"
    m.write_text("schema_version: 2\nexperiment: e\njobs:\n"
                 f"  - {{dataset: dummy_dataset, model: pca, params: {{n_components: 3}}{extra}}}\n")
    return m


def test_run_always_takes_the_kernel_path(tmp_path, capsys) -> None:
    """ADR 0004 Q7: the previous runner is gone. --old-runner and Slurm (v1 or
    v2, flag or manifest) are refused with a pointer, never silently dropped."""
    _catalog(tmp_path / "state", tmp_path / "d.h5mu")
    st = ["--state-root", str(tmp_path / "state"), "--output", str(tmp_path / "o"), "--no-build"]
    assert cli_entrypoints.main(["run", "--manifest", str(_v2(tmp_path)), "--old-runner"] + st) == 2
    assert "--old-runner was removed" in capsys.readouterr().err
    v1_slurm = tmp_path / "slurm.yaml"
    v1_slurm.write_text('manifest_version: "1.0"\nglobals: {backend: slurm}\n'
                        "jobs:\n  - dataset_id: dummy_dataset\n    models: [pca]\n")
    for argv in (["--manifest", str(v1_slurm)],
                 ["--manifest", str(_v2(tmp_path)), "--backend", "slurm"]):
        assert cli_entrypoints.main(["run", *argv] + st) == 2
        assert "multiverse hpc submit" in capsys.readouterr().err
    assert cli_entrypoints.main(["run", "--manifest", str(tmp_path / "missing.yaml")] + st) == 2
    assert "cannot read manifest" in capsys.readouterr().err
    assert cli_entrypoints.main(["slurm-submit", "--experimental"]) == 2
    assert "hpc submit" in capsys.readouterr().err


def test_v1_dry_run_converts_in_memory(tmp_path, capsys) -> None:
    _catalog(tmp_path / "state", tmp_path / "d.h5mu")
    rc = cli_entrypoints.main(["run", "--manifest", str(FIXTURES / "run_manifest_sweep.yaml"),
                               "--dry-run", "--state-root", str(tmp_path / "state")])
    io = capsys.readouterr()
    assert rc == 0 and "1 job(s)" in io.out and "sweep" in io.out
    assert "v1 manifest converted in memory" in io.err


def test_v2_unsupported_options_refused(tmp_path, capsys) -> None:
    _catalog(tmp_path / "state", tmp_path / "d.h5mu")
    base = ["run", "--manifest", str(_v2(tmp_path)), "--output", str(tmp_path / "out"),
            "--state-root", str(tmp_path / "state"), "--no-build"]
    assert cli_entrypoints.main(base + ["--backend", "slurm"]) == 2
    assert "hpc submit" in capsys.readouterr().err


def test_v2_execute_same_output_layout_as_legacy(tmp_path) -> None:
    data = tmp_path / "d.h5mu"
    with h5py.File(data, "w") as f:
        f.create_dataset("x", data=np.zeros((4, 2)))
    _catalog(tmp_path / "state", data)
    text = _v2(tmp_path).read_text()
    plan, notes, errors = run_cmd.plan_text(text, catalog_root=tmp_path / "state",
                                            backend=None, seed=5)
    assert not errors and plan.global_seed == 5
    engine = InMemoryContainerEngine()
    import threading

    def finish():  # the fake container exits once launched
        import time
        for _ in range(500):
            for c in list(engine.containers.values()):
                if c.state.value == "running":
                    ws = Path(next(h for h, v in c.volumes.items() if v["bind"] == "/output"))
                    with h5py.File(ws / "embeddings.h5", "w") as f:
                        f.create_dataset("latent", data=np.zeros((4, 3), dtype=np.float32))
                    engine.simulate_natural_exit(c.container_id, exit_code=0)
                    return
            time.sleep(0.01)

    t = threading.Thread(target=finish)
    t.start()
    out = run_cmd.execute(plan, output=tmp_path / "out", strict=True, skip_completed=False,
                          manifest_text=text, engine=engine)
    t.join()
    assert out.exit_code == 0, out.lines
    assert (tmp_path / "out" / ".mvd-state" / "multiverse_state.db").exists()
    line, launch_line = out.lines
    assert "ARTIFACT_SUCCESS" in line and str(tmp_path / "out") in line
    assert launch_line.startswith("launch ") and "multiverse eval --output" in launch_line

    # The cohort is the evaluator's own format, and its readiness check accepts it.
    from multiverse.app.evaluation import latest_cohort
    from multiverse.evaluation.cohort import load_latest_cohort, resolve_cohort_readiness

    cohort = load_latest_cohort(tmp_path / "out")
    [member] = resolve_cohort_readiness(cohort)
    assert member["artifact_dir"] and member["submitted_attempt_id"]
    assert member["readiness_status"] == "ready", member
    assert latest_cohort(tmp_path / "out").is_file()
    again = run_cmd.execute(plan, output=tmp_path / "out", strict=True, skip_completed=True,
                            manifest_text=text, engine=engine)
    assert again.lines == ["skipped 1 completed job(s)"]  # nothing ran: no new launch

    # ADR 0004 Q5: rerunning the identical job (no --skip-completed) must not
    # collide with the first bundle — same job folder, a new attempt folder.
    t = threading.Thread(target=finish)
    t.start()
    rerun = run_cmd.execute(plan, output=tmp_path / "out", strict=True, skip_completed=False,
                            manifest_text=text, engine=engine)
    t.join()
    assert rerun.exit_code == 0, rerun.lines
    job_dirs = [p for p in (tmp_path / "out").iterdir() if not p.name.startswith(".")]
    assert len(job_dirs) == 1 and len(list(job_dirs[0].glob("attempt-*"))) == 2

    # --failed-only: nothing failed, so nothing runs.
    none = run_cmd.execute(plan, output=tmp_path / "out", strict=True, skip_completed=False,
                           manifest_text=text, engine=engine, failed_only=True)
    assert none.lines == ["skipped 1 not-failed job(s)"]


def test_v2_sweep_trials_are_identified_jobs(tmp_path) -> None:
    import json
    import threading
    import time

    data = tmp_path / "d.h5mu"
    with h5py.File(data, "w") as f:
        f.create_dataset("x", data=np.zeros((4, 2)))
    _catalog(tmp_path / "state", data)
    text = _v2(tmp_path, extra=", sweep: {metric: model_metrics.score, n_trials: 2, space: "
                               "{n_components: {type: int, low: 2, high: 9}}}")
    plan, _, errors = run_cmd.plan_text(text.read_text(), catalog_root=tmp_path / "state",
                                        backend=None, seed=None)
    assert not errors
    engine = InMemoryContainerEngine()
    stop = threading.Event()

    def finisher():
        done = set()
        while not stop.is_set():
            for c in list(engine.containers.values()):
                if c.state.value == "running" and c.container_id not in done:
                    ws = Path(next(h for h, v in c.volumes.items() if v["bind"] == "/output"))
                    with h5py.File(ws / "embeddings.h5", "w") as f:
                        f.create_dataset("latent", data=np.zeros((4, 3), dtype=np.float32))
                    (ws / "metrics.json").write_text(json.dumps(
                        {"model_metrics": {"score": float(len(done))}}))
                    engine.simulate_natural_exit(c.container_id, exit_code=0)
                    done.add(c.container_id)
            time.sleep(0.01)

    t = threading.Thread(target=finisher, daemon=True)
    t.start()
    try:
        out = run_cmd.execute(plan, output=tmp_path / "out", strict=True, skip_completed=False,
                              manifest_text=text.read_text(), engine=engine)
    finally:
        stop.set()
    assert out.exit_code == 0, out.lines
    assert sum("ARTIFACT_SUCCESS" in line for line in out.lines) == 2
    assert any(l.startswith("[sweep] dummy_dataset_pca: best 1.0") for l in out.lines)
    assert out.lines[-1].startswith("launch ")
    trial_specs = [json.loads((Path(line.split()[3]) / "job_spec.json").read_text())
                   for line in out.lines if "ARTIFACT_SUCCESS" in line]
    # A trial's identity is exactly the job id of its own (sampled) params.
    from multiverse.app.sweeps import trial_job

    for spec in trial_specs:
        params = spec["hyperparameters"]["pca"]
        assert spec["job_id"] == trial_job(plan.jobs[0], plan, params, 0).job_id
    # Trials are cohort members, so a sweep is evaluable like any launch.
    from multiverse.evaluation.cohort import load_latest_cohort, resolve_cohort_readiness

    assert len(resolve_cohort_readiness(load_latest_cohort(tmp_path / "out"))) == 2


def test_simple_profile_matches_frozen_simple_runner_output(tmp_path) -> None:
    """Architecture §3.10: kernel-vs-simple equivalence, against the frozen
    output of the removed simple-mode runner (tests/fixtures/golden): same
    deterministic producer -> the same prediction; bytes promoted unchanged;
    simple-mode bundle naming <output>/<job-name>/."""
    import hashlib
    import threading
    import time

    import yaml as _yaml
    from multiverse.app.manifest import convert_v1, parse
    from multiverse.app.plan import EmptyCatalog, build_plan

    golden = FIXTURES / "golden" / "simple_demo_pca" / "embeddings.h5"
    with h5py.File(golden, "r") as f:
        latent = np.asarray(f["latent"])
    assert latent.dtype == np.float32 and latent.shape == (4, 3)

    def produce(ws: Path, *_):
        with h5py.File(ws / "embeddings.h5", "w", track_order=True) as f:
            f.create_dataset("latent", data=latent)

    simple_manifest = (
        'schema_version: "1"\njobs:\n  - name: "demo_pca"\n    model: {slug: pca, version: "1.0.0", '
        f'image: "multiverse-pca:1.0.0", image_digest: "{DIG}"}}\n'
        '    dataset: {slug: demo, path: /tmp/none.h5mu, n_obs: 4}\n    params: {n_components: 3}\n')
    v2, _ = convert_v1(_yaml.safe_load(simple_manifest))
    plan = run_cmd.as_simple_profile(build_plan(parse(v2).manifest, EmptyCatalog()),
                                     validators="strict")
    assert [j.validators for j in plan.jobs] == ["strict"]  # --validators reaches the job
    engine = InMemoryContainerEngine()
    produced = {}

    def finish():
        for _ in range(500):
            for c in list(engine.containers.values()):
                if c.state.value == "running":
                    ws = Path(next(h for h, v in c.volumes.items() if v["bind"] == "/output"))
                    produce(ws)
                    produced["sha"] = hashlib.sha256((ws / "embeddings.h5").read_bytes()).hexdigest()
                    engine.simulate_natural_exit(c.container_id, exit_code=0)
                    return
            time.sleep(0.01)

    t = threading.Thread(target=finish)
    t.start()
    out = run_cmd.execute(plan, output=tmp_path / "new", strict=False, skip_completed=False,
                          manifest_text="", engine=engine)
    t.join()
    assert out.exit_code == 0, out.lines
    [new_bundle] = (tmp_path / "new" / "demo_pca").glob("attempt-*")  # ADR 0004 Q5
    pred = new_bundle / "embeddings.h5"
    assert hashlib.sha256(pred.read_bytes()).hexdigest() == produced["sha"]
    with h5py.File(pred, "r") as f:
        np.testing.assert_array_equal(np.asarray(f["latent"]), latent)


def test_preflight_cross_join_labels_and_images(tmp_path) -> None:
    from multiverse.app.manifest import parse
    from multiverse.app.plan import build_plan
    from multiverse.app.catalog_reader import LogCatalogReader
    from multiverse.app.preflight import (all_compatible_manifest, compatible, ensure_images,
                                          label_warnings)

    data = tmp_path / "d.h5mu"
    with h5py.File(data, "w") as f:
        f.create_dataset("obs/_index", data=np.arange(4).astype("S"))
        f.create_dataset("obs/batch", data=np.zeros(4))
    log = CatalogLog(tmp_path / "state")
    log.append("dataset_registered", {"slug": "rna_ds", "name": "RNA set", "path": str(data),
                                      "omics": ["rna"], "batch_key": "batch",
                                      "cell_type_key": "celltype"})
    log.append("dataset_registered", {"slug": "atac_ds", "name": "a", "path": str(data),
                                      "omics": ["atac"]})
    for slug, omics in (("pca", ["any"]), ("totalvi", ["rna", "adt"]), ("rnaonly", ["rna"])):
        log.append("model_registered", {"slug": slug, "version": "1.0.0", "image": f"img-{slug}",
                                        "supported_omics": omics,
                                        "manifest_path": f"/m/{slug}.yaml"})
    assert compatible(["any"], ["x"]) and not compatible(["rna", "adt"], ["rna"])
    doc = all_compatible_manifest(log)
    assert {(j["dataset"], j["model"]) for j in doc["jobs"]} == {
        ("atac_ds", "pca"), ("rna_ds", "pca"), ("rna_ds", "rnaonly")}
    plan = build_plan(parse(doc).manifest, LogCatalogReader(log))
    assert plan.ok, plan.errors
    assert label_warnings(plan) == [
        "dataset 'rna_ds': cell_type_key 'celltype' not in obs; metrics needing it will be N/A",
        "dataset 'rna_ds': only 1 distinct value for batch key 'batch' — batch-correction "
        "metrics will be reported N/A"]
    # Display-name lookup, as the legacy planner allowed.
    assert LogCatalogReader(log).dataset("RNA set").slug == "rna_ds"

    built = []
    fails = ensure_images(plan, present=lambda img: (img == "img-pca", None),
                          build=lambda mp: built.append(mp) or (_ for _ in ()).throw(
                              RuntimeError("no daemon")) if "rnaonly" in mp else built.append(mp))
    assert built == ["/m/rnaonly.yaml"] and [f[0] for f in fails] == ["rnaonly"]


def test_eval_output_resolves_latest_launch(tmp_path, monkeypatch, capsys) -> None:
    assert cli_entrypoints.main(["eval", "--output", str(tmp_path)]) == 2
    assert "no launch recorded" in capsys.readouterr().err
    from multiverse.evaluation.cohort import write_cohort, write_latest_launch

    write_cohort(output_dir=tmp_path, launch_id="L1", cohort={"members": []})
    write_latest_launch(output_dir=tmp_path, launch_id="L1", created_at="now")
    seen = []
    monkeypatch.setattr("multiverse.evaluation.docker_runner.run_cohort_evaluation",
                        lambda cohort, **kw: seen.append(cohort) or 0)
    assert cli_entrypoints.main(["eval", "--output", str(tmp_path)]) == 0
    assert seen and seen[0].name == "cohort.json" and "L1" in str(seen[0])


def test_seed_precedence_cli_over_manifest_over_42(tmp_path) -> None:
    """PARITY `--seed` row: --seed > manifest seed (v2 global_seed, v1
    globals.random_seed) > 42, on the path that replaced the previous runner."""
    _catalog(tmp_path / "state", tmp_path / "d.h5mu")
    root = tmp_path / "state"
    seed_of = lambda text, seed: run_cmd.plan_text(  # noqa: E731
        text, catalog_root=root, backend=None, seed=seed)[0].global_seed
    v2 = _v2(tmp_path).read_text()
    v2_seeded = v2.replace("experiment: e\n", "experiment: e\nglobal_seed: 9\n")
    assert seed_of(v2, None) == 42
    assert seed_of(v2_seeded, None) == 9
    assert seed_of(v2_seeded, 5) == 5
    v1 = ('manifest_version: "1.0"\njobs:\n  - dataset_id: dummy_dataset\n'
          "    models: [pca]\n    params: {n_components: 3}\n")
    assert seed_of(v1, None) == 42
    assert seed_of("globals: {random_seed: 11}\n" + v1, None) == 11
    assert seed_of("globals: {random_seed: 11}\n" + v1, 5) == 5
    # The seed is identity: a different --seed gives different job seeds.
    p5 = run_cmd.plan_text(v2, catalog_root=root, backend=None, seed=5)[0]
    p6 = run_cmd.plan_text(v2, catalog_root=root, backend=None, seed=6)[0]
    assert p5.jobs[0].seeds != p6.jobs[0].seeds


def test_no_build_skips_image_auto_build(tmp_path, monkeypatch, capsys) -> None:
    """PARITY `--no-build` row: without it missing images are built (and a
    failed build stops the run); with it nothing is built."""
    import multiverse.app.preflight as preflight

    with h5py.File(tmp_path / "d.h5mu", "w") as f:
        f.create_dataset("obs/_index", data=np.arange(4).astype("S"))
    _catalog(tmp_path / "state", tmp_path / "d.h5mu")
    calls = []
    monkeypatch.setattr(preflight, "ensure_images",
                        lambda plan: calls.append(plan) or [("pca", "no daemon")])
    ran = []
    monkeypatch.setattr(run_cmd, "execute", lambda *a, **k: ran.append(1) or run_cmd.RunOutcome())
    base = ["run", "--manifest", str(_v2(tmp_path)), "--output", str(tmp_path / "out"),
            "--state-root", str(tmp_path / "state")]
    assert cli_entrypoints.main(base) == 2 and len(calls) == 1
    assert "Auto-build of model images failed" in capsys.readouterr().err and ran == []
    assert cli_entrypoints.main(base + ["--no-build"]) == 0
    assert len(calls) == 1 and ran == [1]


def test_backend_precedence_cli_over_manifest_over_docker(tmp_path) -> None:
    """PARITY `--backend` row: --backend > manifest backend (v2 `backend`,
    v1 `globals.backend`) > docker."""
    _catalog(tmp_path / "state", tmp_path / "d.h5mu")
    root = tmp_path / "state"
    backend_of = lambda text, b: run_cmd.plan_text(  # noqa: E731
        text, catalog_root=root, backend=b, seed=None)[0].backend
    v2 = _v2(tmp_path).read_text()
    v2_app = v2.replace("experiment: e\n", "experiment: e\nbackend: apptainer\n")
    assert backend_of(v2, None) == "docker"
    assert backend_of(v2_app, None) == "apptainer"
    assert backend_of(v2_app, "docker") == "docker"
    v1 = ('manifest_version: "1.0"\nglobals: {backend: apptainer}\njobs:\n'
          "  - dataset_id: dummy_dataset\n    models: [pca]\n")
    assert backend_of(v1, None) == "apptainer"
    assert backend_of(v1, "docker") == "docker"


def test_preflight_refuses_jobs_that_cannot_succeed(tmp_path, capsys) -> None:
    """The previous runner's pre-flight skips, on the kernel path: wrong omics,
    missing / unreadable / empty data are refused before anything launches;
    the other jobs still run, and dry-run says what will be skipped."""
    from multiverse.app.preflight import blockers

    good, empty, junk = tmp_path / "good.h5mu", tmp_path / "empty.h5mu", tmp_path / "junk.h5ad"
    with h5py.File(good, "w") as f:
        f.create_dataset("obs/_index", data=np.arange(4).astype("S"))
    with h5py.File(empty, "w") as f:
        f.create_dataset("obs/_index", data=np.zeros(0, dtype="S1"))
    junk.write_text("not hdf5")
    log = CatalogLog(tmp_path / "state")
    for slug, path, omics in (("good", good, ["rna"]), ("empty", empty, ["rna"]),
                              ("junk", junk, ["rna"]), ("gone", tmp_path / "gone.h5mu", ["rna"]),
                              ("atac", good, ["atac"])):
        log.append("dataset_registered", {"slug": slug, "name": slug, "path": str(path),
                                          "omics": omics, "n_obs": 4})
    log.append("model_registered", {"slug": "rnaonly", "version": "1", "image": "i",
                                    "image_digest": DIG, "supported_omics": ["rna"]})
    m = tmp_path / "m.yaml"
    m.write_text("schema_version: 2\nexperiment: e\njobs:\n" + "".join(
        f"  - {{dataset: {d}, model: rnaonly}}\n" for d in ("good", "empty", "junk", "gone", "atac")))
    plan = run_cmd.plan_text(m.read_text(), catalog_root=tmp_path / "state", backend=None,
                             seed=None)[0]
    why = {n.split("_")[0]: r for n, r in blockers(plan).items()}
    assert set(why) == {"empty", "junk", "gone", "atac"}
    assert why["empty"].endswith("zero cells") and "not a valid HDF5" in why["junk"]
    assert "file not found" in why["gone"] and "needs omics ['rna']" in why["atac"]

    st = ["--state-root", str(tmp_path / "state")]
    assert cli_entrypoints.main(["run", "--manifest", str(m), "--dry-run"] + st) == 0
    assert capsys.readouterr().out.count("will be skipped") == 4
    ran = []
    import multiverse.app.preflight as preflight
    orig = run_cmd.execute
    try:
        run_cmd.execute = lambda plan, **k: ran.append([j.name for j in plan.jobs]) or run_cmd.RunOutcome()
        preflight_ensure, preflight.ensure_images = preflight.ensure_images, lambda plan: []
        assert cli_entrypoints.main(["run", "--manifest", str(m), "--output",
                                     str(tmp_path / "o")] + st) == 0
    finally:
        run_cmd.execute, preflight.ensure_images = orig, preflight_ensure
    assert [n.split("_")[0] for n in ran[0]] == ["good"]
    assert capsys.readouterr().err.count("skipped ") == 4


def test_preflight_refuses_apptainer_jobs_without_a_sif_or_digest(tmp_path) -> None:
    """Apptainer runs a pinned digest or a SIF file, never a tag (ADR 0002):
    a model with neither is refused up front with what to do, instead of
    failing in the executor (seen from the GUI on a real cluster)."""
    from multiverse.app.preflight import blockers

    data = tmp_path / "d.h5mu"
    with h5py.File(data, "w") as f:
        f.create_dataset("obs/_index", data=np.arange(4).astype("S"))
    sif = tmp_path / "built.sif"
    sif.write_bytes(b"sif")
    log = CatalogLog(tmp_path / "state")
    log.append("dataset_registered", {"slug": "d", "name": "d", "path": str(data),
                                      "omics": ["rna"], "n_obs": 4})
    for slug, extra in (("tagonly", {}), ("gone", {"sif_path": str(tmp_path / "gone.sif")}),
                        ("built", {"sif_path": str(sif)}), ("pinned", {"image_digest": DIG}),
                        # the engine runs sif_path when set: an existing .sif image
                        # does not save a recorded SIF that is gone
                        ("stale", {"sif_path": str(tmp_path / "gone.sif"), "image": str(sif)})):
        log.append("model_registered", {"slug": slug, "version": "1", "image": f"{slug}:1",
                                        "supported_omics": ["any"], **extra})
    text = "schema_version: 2\nexperiment: e\njobs:\n" + "".join(
        f"  - {{dataset: d, model: {m}}}\n"
        for m in ("tagonly", "gone", "built", "pinned", "stale"))
    plan = run_cmd.plan_text(text, catalog_root=tmp_path / "state", backend="apptainer",
                             seed=None)[0]
    why = {n.split("_", 1)[1]: r for n, r in blockers(plan).items()}
    assert set(why) == {"tagonly", "gone", "stale"}
    assert "no Apptainer SIF and no pinned image digest" in why["tagonly"]
    assert "multiverse model build-sif --slug gone" in why["gone"]
    docker = run_cmd.plan_text(text, catalog_root=tmp_path / "state", backend="docker",
                               seed=None)[0]
    assert blockers(docker) == {}  # Docker runs tags


def test_manifest_gate_yaml_and_stale_slug_are_structured_errors(tmp_path, capsys) -> None:
    """PARITY "Manifest validation errors" (was test_manifest_gate on the
    previous runner): YAML syntax and unknown slugs are reported, not raised."""
    _catalog(tmp_path / "state", tmp_path / "d.h5mu")
    st = ["--state-root", str(tmp_path / "state"), "--output", str(tmp_path / "o")]
    bad = tmp_path / "bad.yaml"
    bad.write_text("schema_version: 2\njobs: [\n  - {a: 1\n")
    assert cli_entrypoints.main(["run", "--manifest", str(bad)] + st) == 2
    err = capsys.readouterr().err
    assert "YAML syntax error" in err and "Traceback" not in err
    stale = tmp_path / "stale.yaml"
    stale.write_text("schema_version: 2\nexperiment: e\njobs:\n"
                     "  - {dataset: no_such_ds, model: pca}\n  - {dataset: dummy_dataset, model: nope}\n")
    assert cli_entrypoints.main(["run", "--manifest", str(stale)] + st) == 2
    err = capsys.readouterr().err
    assert "no_such_ds" in err and "nope" in err  # aggregated, not first-error-only


def test_job_resources_preprocessing_and_metrics_reach_the_run(tmp_path) -> None:
    """PARITY "Plan expansion" (was test_manifest_planner / test_metrics_config):
    gpu, mem_limit, preprocessing and validators reach the kernel options;
    global metrics merge with per-job metrics and reach the launch cohort."""
    from multiverse.app.evaluation import record_launch
    from multiverse.app.runs import submit_options
    from multiverse.evaluation.cohort import load_latest_cohort

    _catalog(tmp_path / "state", tmp_path / "d.h5mu")
    text = ("schema_version: 2\nexperiment: e\nmetrics: {bio: [nmi], batch: [ilisi]}\njobs:\n"
            "  - dataset: dummy_dataset\n    model: pca\n    gpu: true\n    mem_limit: 8g\n"
            "    validators: strict\n    preprocessing: {n_top_genes: 500}\n"
            "    metrics: {batch: [kbet]}\n")
    plan = run_cmd.plan_text(text, catalog_root=tmp_path / "state", backend=None, seed=None)[0]
    [job] = plan.jobs
    assert job.metrics == {"bio": ["nmi"], "batch": ["kbet"]}  # per-job overrides per key
    opts = submit_options(job, plan)
    assert opts["gpu_requested"] is True and opts["mem_limit"] == "8g"
    assert opts["ram_request_bytes"] == 8 * 1024**3 and opts["validators"] == "strict"
    assert opts["preprocessing"] == {"n_top_genes": 500}
    snap = {"physical_attempt_id": "a1", "logical_run_id": "l1", "primary_state": "PENDING",
            "options": {"spec01_job_id": job.job_id}}
    assert record_launch(plan, output=tmp_path / "out", manifest_text=text, snapshots=[snap])
    [member] = load_latest_cohort(tmp_path / "out")["members"]
    assert member["metrics_requested"] == {"bio": ["nmi"], "batch": ["kbet"]}


def test_removed_dataset_and_inactive_model_are_not_planned(tmp_path) -> None:
    """Was test_registry_soft_remove on the previous runner: deactivated nouns
    are refused by name and left out of manifest-less runs."""
    log = CatalogLog(tmp_path)
    for slug in ("d", "e"):
        log.append("dataset_registered", {"slug": slug, "name": slug, "path": f"/{slug}",
                                          "omics": ["rna"], "n_obs": 4})
    for slug in ("m", "x"):
        log.append("model_registered", {"slug": slug, "version": "1", "image": "i"})
    log.append("dataset_deactivated", {"slug": "d"})
    log.append("model_deactivated", {"slug": "x", "version": "1"})
    plan_of = lambda t: run_cmd.plan_text(t, catalog_root=tmp_path, backend=None, seed=None)  # noqa: E731
    head = "schema_version: 2\nexperiment: e\njobs:\n"
    assert "unknown_dataset" in plan_of(head + "  - {dataset: d, model: m}\n")[2][0]
    assert "unknown_model" in plan_of(head + "  - {dataset: e, model: x}\n")[2][0]
    plan = plan_of(None)[0]
    assert [(j.dataset.slug, j.model.slug) for j in plan.jobs] == [("e", "m")]
