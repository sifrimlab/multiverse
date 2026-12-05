"""Sweeps on a scheduler: the study is driven from the login node, one
frozen scheduled job per trial; reservations are released as trials finish."""

from __future__ import annotations

import json
from pathlib import Path

from multiverse.app import hpc
from multiverse.app.sweeps import trial_job
from multiverse.scheduler import ExitInfo, Handle, SchedState
from tests.unit.test_app_runs import _plan


class FakeScheduler:
    name = "local"

    def __init__(self, tmp: Path) -> None:
        self.tmp, self.jobs, self.polls = tmp, [], 0

    def submit(self, *, command, resources, workspace):
        workspace.mkdir(parents=True, exist_ok=True)
        self.jobs.append(workspace)
        return Handle("local", str(len(self.jobs)), workspace)

    def poll(self, handle):
        self.polls += 1
        if self.polls % 2:  # every trial is seen RUNNING once before it finishes
            return SchedState.RUNNING
        lr = json.loads((handle.workspace / "frozen.json").read_text())["lr"]
        art = handle.workspace / "bundle"
        art.mkdir(exist_ok=True)
        (art / "metrics.json").write_text(json.dumps({"score": lr}))
        (handle.workspace / "result.json").write_text(json.dumps(
            {"primary_state": "ARTIFACT_SUCCESS", "artifact_dir": str(art),
             "physical_attempt_id": handle.id}))
        return SchedState.DONE

    def accounting(self, handle):
        return ExitInfo(0)

    def cancel(self, handle):
        pass


def test_scheduled_sweep_runs_each_trial_as_a_frozen_job(tmp_path, monkeypatch) -> None:
    plan = _plan(tmp_path, sweep={"metric": "score", "n_trials": 3, "space": {"learning_rate": {
        "type": "loguniform", "low": "0.0001", "high": "0.1"}}})
    frozen_jobs = []

    def fake_freeze(job, plan, **_):
        frozen_jobs.append(job)
        return {"lr": job.params_runtime["learning_rate"]}

    def fake_write(frozen, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(frozen))
        return path

    monkeypatch.setattr(hpc, "freeze", fake_freeze)
    monkeypatch.setattr(hpc, "write_frozen", fake_write)
    sched, naps = FakeScheduler(tmp_path), []
    [best] = hpc.run_sweeps_scheduled(plan, adapter=sched, workdir=tmp_path / "wd",
                                      login_state=tmp_path, accept_degraded=True,
                                      sleep=naps.append, poll_seconds=5)
    assert best["trials"] == 3 and len(sched.jobs) == 3 and naps == [5, 5, 5]
    assert best["best_value"] == max(j.params_runtime["learning_rate"] for j in frozen_jobs)
    for j in frozen_jobs:  # identified trials, not the base job
        assert j.sweep is None
        assert j.job_id == trial_job(plan.jobs[0], plan, j.params_runtime, 0).job_id
    assert hpc.in_flight(tmp_path / "wd") == []  # every trial's reservation released
