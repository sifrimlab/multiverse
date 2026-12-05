"""RunService: a v2 Plan runs end to end through the kernel client."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from multiverse.app.compose import build_kernel
from multiverse.app.manifest import parse
from multiverse.app.plan import build_plan
from multiverse.app.runs import RunService, RunServiceError, container_image, submit_options
from multiverse.client import InProcessClient
from multiverse.docker_supervisor.client import InMemoryContainerEngine
from multiverse.index.sqlite_index import INDEX_FILENAME, open_index
from multiverse.mvd import PrimaryState
from tests.unit.test_app_manifest_plan import CAT, DIG


def _plan(tmp_path, **job):
    data = tmp_path / "pbmc.h5mu"
    with h5py.File(data, "w") as f:
        f.create_dataset("x", data=np.zeros((4, 2)))
    doc = {"schema_version": 2, "experiment": "e", "global_seed": 1, "jobs": [{
        "dataset": {"slug": "pbmc", "path": str(data), "n_obs": 4,
                    "content_digest": "sha256:" + "a" * 64},
        "model": {"slug": "cobolt", "image": "ghcr.io/lab/cobolt:1.0", "image_digest": DIG,
                  "contract_version": "2.0.0", "contract_status": "v2-provisional",
                  "hyperparameter_types": {"learning_rate": "number"}},
        "params": {"learning_rate": "0.01"}, **job}]}
    return build_plan(parse(doc).manifest, CAT)


def test_submit_options_carry_spec01_identity(tmp_path) -> None:
    plan = _plan(tmp_path, replicates=2)
    a, b = (submit_options(j, plan) for j in plan.jobs)
    assert a["spec01_job_id"] != b["spec01_job_id"] and a["seed"] != b["seed"]
    assert a["params"] == {"learning_rate": 0.01}
    assert a["container_env_extra"]["PYTHONHASHSEED"] == str(plan.jobs[0].seeds["pythonhashseed"])
    assert all(isinstance(v, str) for v in a["seeds"].values())
    assert container_image(plan.jobs[0], "apptainer") == f"ghcr.io/lab/cobolt@{DIG}"


def test_plan_runs_end_to_end_then_hide(tmp_path) -> None:
    plan = _plan(tmp_path)
    state = tmp_path / "state"
    engine = InMemoryContainerEngine()
    kernel = build_kernel(backend="docker", state_root=state, accept_degraded=False, engine=engine)
    ex = kernel._executor
    ex.poll_interval_seconds = 0.0

    def producer(ws: Path, _):
        with h5py.File(ws / "embeddings.h5", "w") as f:
            f.create_dataset("latent", data=np.zeros((4, 2), dtype=np.float32))
        for c in engine.containers.values():
            if c.state.value == "running":
                engine.simulate_natural_exit(c.container_id, exit_code=0)

    ex.producer_hook = producer
    svc = RunService(InProcessClient(kernel=kernel), state)

    async def go():
        [attempt] = await svc.submit_plan(plan, strict=True)
        await kernel._execution_tasks[attempt]
        snap = await svc.show(attempt)
        assert snap["primary_state"] == PrimaryState.ARTIFACT_SUCCESS.value, snap
        assert snap["options"]["spec01_job_id"] == plan.jobs[0].job_id
        # SPEC-02: v2 layout, job spec outside the workspace, copied into the bundle.
        [launch] = [c for c in engine.containers.values()]
        targets = {v["bind"]: v["mode"] for v in launch.volumes.values()}
        assert targets == {"/input/eval/data.h5mu": "ro", "/output": "rw",
                           "/run/job_spec.json": "ro", "/output/checkpoint": "rw"}
        assert launch.env["MVR_JOB_SPEC_PATH"] == "/run/job_spec.json"
        spec = json.loads((Path(snap["artifact_dir"]) / "job_spec.json").read_text())
        assert spec["job_id"] == plan.jobs[0].job_id and spec["contract_version"] == "2.0.0"
        assert str(tmp_path) not in json.dumps(spec)  # no host paths
        with open_index(state / INDEX_FILENAME) as idx:
            idx.upsert_run(snap)
        assert [r["physical_attempt_id"] for r in svc.list()] == [attempt]
        assert svc.completed_job_ids() == {plan.jobs[0].job_id}
        assert await svc.submit_plan(plan, strict=True, skip_completed=True) == []
        await svc.hide(attempt, reason="test")
        assert svc.list() == [] and len(svc.list(include_hidden=True)) == 1
        assert svc.completed_job_ids() == set()  # hidden = not acceptable as my result
        assert svc.hidden_reruns(plan) == 1
        await kernel.shutdown()

    asyncio.run(go())


def test_strict_refuses_degraded_plan_before_submitting(tmp_path) -> None:
    doc = {"schema_version": 2, "experiment": "e", "jobs": [{"dataset": "raw", "model": "pca"}]}
    plan = build_plan(parse(doc).manifest, CAT)

    class NoClient:
        async def submit_run(self, **_):
            raise AssertionError("must not submit")

    with pytest.raises(RunServiceError) as exc:
        asyncio.run(RunService(NoClient(), tmp_path).submit_plan(plan, strict=True))
    assert exc.value.code == "strict_refused"


def test_asset_digest_is_verified_before_submit(tmp_path) -> None:
    from multiverse.canonical import blob_digest

    w = tmp_path / "w.bin"
    w.write_bytes(b"weights")
    good = _plan(tmp_path, assets={"w": {"path": str(w), "digest": blob_digest(b"weights")}})
    bad = _plan(tmp_path, assets={"w": {"path": str(w), "digest": "sha256:" + "0" * 64}})

    class Recorder:
        submitted = []

        async def submit_run(self, **kw):
            self.submitted.append(kw["options"])
            return "a1"

    rec = Recorder()
    assert asyncio.run(RunService(rec, tmp_path).submit_plan(good, strict=True)) == ["a1"]
    assert rec.submitted[0]["assets"]["w"]["path"] == str(w)
    with pytest.raises(RunServiceError) as exc:
        asyncio.run(RunService(rec, tmp_path).submit_plan(bad, strict=False))
    assert exc.value.code == "asset_digest_mismatch"


def test_failed_only_selects_jobs_whose_attempts_all_failed(tmp_path) -> None:
    from multiverse.index import open_index
    from multiverse.index.sqlite_index import INDEX_FILENAME

    plan = _plan(tmp_path, replicates=3)
    a, b, c = (j.job_id for j in plan.jobs)
    art = tmp_path / "bundle"
    art.mkdir()
    with open_index(tmp_path / INDEX_FILENAME) as idx:
        idx.upsert_run({"physical_attempt_id": "1", "primary_state": "FAILED",
                        "options": {"spec01_job_id": a}})
        idx.upsert_run({"physical_attempt_id": "2", "primary_state": "FAILED",
                        "options": {"spec01_job_id": b}})
        idx.upsert_run({"physical_attempt_id": "3", "primary_state": "ARTIFACT_SUCCESS",
                        "artifact_dir": str(art), "options": {"spec01_job_id": b}})
    svc = RunService(None, tmp_path)
    assert svc.failed_job_ids() == {a}  # b recovered; c never ran

    class Rec:
        opts = []

        async def submit_run(self, **kw):
            self.opts.append(kw["options"]["spec01_job_id"])
            return "x"

    rec = Rec()
    asyncio.run(RunService(rec, tmp_path).submit_plan(plan, strict=False, failed_only=True))
    assert rec.opts == [a]


def test_daemon_submission_refuses_sweeps_instead_of_dropping_them(tmp_path) -> None:
    plan = _plan(tmp_path, sweep={"metric": "ari", "space": {"learning_rate": {
        "type": "loguniform", "low": "0.0001", "high": "0.1"}}})

    class NoClient:
        async def submit_run(self, **_):
            raise AssertionError("must not submit a sweep as one run")

    with pytest.raises(RunServiceError) as exc:
        asyncio.run(RunService(NoClient(), tmp_path).submit_plan(plan, strict=False))
    assert exc.value.code == "sweep_needs_run" and "multiverse run" in str(exc.value)


def test_sweep_driven_through_daemon_submits_identified_trials(tmp_path) -> None:
    from multiverse.app.sweeps import run_sweeps_via_daemon, trial_job

    plan = _plan(tmp_path, sweep={"metric": "score", "n_trials": 3, "space": {"learning_rate": {
        "type": "loguniform", "low": "0.0001", "high": "0.1"}}})
    submitted = []

    class Fake:
        async def submit_run(self, **kw):
            o = kw["options"]
            submitted.append(o)
            art = tmp_path / "art" / str(len(submitted))
            art.mkdir(parents=True)
            (art / "metrics.json").write_text(json.dumps({"score": o["params"]["learning_rate"]}))
            return str(art)

        async def query_run(self, physical_attempt_id):
            return {"primary_state": "ARTIFACT_SUCCESS", "artifact_dir": physical_attempt_id,
                    "physical_attempt_id": physical_attempt_id}

        async def close(self):
            pass

    async def connect():
        return Fake()

    [best] = run_sweeps_via_daemon(plan, connect=connect, state_root=tmp_path / "s",
                                   strict=False, poll_seconds=0)
    assert best["trials"] == 3 and len(submitted) == 3 and best["job"] == plan.jobs[0].name
    for o in submitted:  # each trial is its own SPEC-01 job, not the base job
        lr = o["params"]["learning_rate"]
        assert o["spec01_job_id"] == trial_job(plan.jobs[0], plan, {"learning_rate": lr}, 0).job_id
    assert best["best_value"] == max(o["params"]["learning_rate"] for o in submitted)


def test_failed_only_rerun_resumes_from_checkpoint_and_bundle_excludes_it(tmp_path) -> None:
    plan = _plan(tmp_path)
    state = tmp_path / "state"
    engine = InMemoryContainerEngine()
    kernel = build_kernel(backend="docker", state_root=state, accept_degraded=False, engine=engine)
    ex = kernel._executor
    ex.poll_interval_seconds = 0.0
    seen = {}

    def producer(ws: Path, _):
        ckpt = state / "run" / ws.name / "checkpoint"
        running = [c for c in engine.containers.values() if c.state.value == "running"]
        if not seen:  # first attempt: checkpoint, then crash
            (ckpt / "step").write_bytes(b"5")
            seen["first"] = ws.name
            engine.simulate_natural_exit(running[0].container_id, exit_code=1)
            return
        seen["resumed_with"] = (ckpt / "step").read_bytes()
        with h5py.File(ws / "embeddings.h5", "w") as f:
            f.create_dataset("latent", data=np.zeros((4, 2), dtype=np.float32))
        engine.simulate_natural_exit(running[0].container_id, exit_code=0)

    ex.producer_hook = producer
    svc = RunService(InProcessClient(kernel=kernel), state)

    async def go():
        from multiverse.index import open_index
        from multiverse.index.sqlite_index import INDEX_FILENAME

        [a1] = await svc.submit_plan(plan, strict=True)
        await kernel._execution_tasks[a1]
        with open_index(state / INDEX_FILENAME) as idx:
            idx.upsert_run(await kernel.query_run(physical_attempt_id=a1))
        [a2] = await svc.submit_plan(plan, strict=True, failed_only=True)
        await kernel._execution_tasks[a2]
        snap = await kernel.query_run(physical_attempt_id=a2)
        await kernel.shutdown()
        return a1, snap

    a1, snap = asyncio.run(go())
    assert snap["primary_state"] == PrimaryState.ARTIFACT_SUCCESS.value, snap
    assert seen["resumed_with"] == b"5"
    bundle = Path(snap["artifact_dir"])
    assert json.loads((bundle / "job_spec.json").read_text())["resume"] == {"from_attempt": a1}
    assert not list(bundle.rglob("step")) and not (bundle / "checkpoint").exists()


def test_sdk_checkpoints_are_atomic(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MVR_CHECKPOINT_DIR", str(tmp_path / "ck"))
    import multiverse.worker.io as wio

    assert wio.load_checkpoint("model.pt") is None
    wio.save_checkpoint("model.pt", b"v1")
    wio.save_checkpoint("model.pt", b"v2")
    assert wio.load_checkpoint("model.pt") == b"v2"
    assert sorted(p.name for p in (tmp_path / "ck").iterdir()) == ["model.pt"]  # no temp files
    assert wio.resume_from({"resume": {"from_attempt": "a1"}}) == "a1"
    with pytest.raises(ValueError):
        wio.save_checkpoint("../escape", b"")
