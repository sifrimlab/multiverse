"""PLAN v2 §7.4 merge gate: one frozen job, local vs scheduled -> identical payload digest.

Runs the real in-allocation path (``python -m multiverse run-local``) in a
subprocess for each adapter, with a fake ``apptainer`` binary and a fake Slurm
(``sbatch`` executes the script; ``sacct`` reports from the exit file).
"""

from __future__ import annotations

import json
import stat
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pytest

from multiverse.app.frozen import collect, freeze, submit_frozen, write_frozen
from multiverse.app.manifest import parse
from multiverse.app.plan import EmptyCatalog, build_plan
from multiverse.apptainer.probe import Enforceability
from multiverse.artifact.payload import payload_digest
from multiverse.scheduler import (LocalAdapter, LocalBatchAdapter, ResourceSpec, SchedState,
                                  SlurmAdapter)

DIG = "sha256:" + "ab" * 32
CAPS = Enforceability("fake 1.3", True, True, True, False)

FAKE_APPTAINER = r"""#!/bin/sh
cmd=$1; shift
case "$cmd" in
  pull) [ "$1" = "--force" ] && shift; printf 'SIF:%s' "$2" > "$1"; exit 0 ;;
  run|exec)
    while [ $# -gt 0 ]; do
      case "$1" in
        --bind) case "$2" in *:/output:*) cd "${2%%:/output:*}" ;; esac; shift 2 ;;
        --env) export "$2"; shift 2 ;;
        *.sif) shift; break ;;
        *) shift ;;
      esac
    done
    [ $# -eq 0 ] && set -- sh -c "$FAKE_RUNSCRIPT"   # image default runscript
    exec "$@" ;;
esac
exit 2
"""

# Deterministic "model": latent derived only from the frozen PYTHONHASHSEED.
MODEL = (
    "import os, h5py, numpy as np;"
    "rng = np.random.default_rng(int(os.environ['PYTHONHASHSEED']));"
    "h5py.File('embeddings.h5','w').create_dataset('latent', data=rng.random((4, 3)).astype('float32'))"
)


@pytest.fixture
def setup(tmp_path):
    binary = tmp_path / "bin" / "apptainer"
    binary.parent.mkdir()
    binary.write_text(FAKE_APPTAINER)
    binary.chmod(binary.stat().st_mode | stat.S_IEXEC)
    data = tmp_path / "data.h5mu"
    with h5py.File(data, "w") as f:
        f.create_dataset("x", data=np.zeros((4, 2)))

    def frozen_for(seed: int, name: str) -> Path:
        doc = {"schema_version": 2, "experiment": "eq", "global_seed": seed, "jobs": [{
            "dataset": {"slug": "d", "path": str(data), "n_obs": 4},
            "model": {"slug": "m", "image": f"reg/m@{DIG}", "image_digest": DIG,
                      "contract_version": "2.0.0"}}]}
        plan = build_plan(parse(doc).manifest, EmptyCatalog())
        frozen = freeze(plan.jobs[0], plan, state_root=tmp_path / "login", accept_degraded=False,
                        binary=str(binary), prober=lambda *a, **k: CAPS)
        frozen["options"].update(container_entrypoint=sys.executable,
                                 container_command=["-c", MODEL])
        return write_frozen(frozen, tmp_path / f"{name}.json")

    return tmp_path, str(binary), frozen_for


def _wait(adapter, handle, timeout=120.0):
    deadline = time.monotonic() + timeout
    while adapter.poll(handle) in (SchedState.PENDING, SchedState.RUNNING):
        assert time.monotonic() < deadline, "job did not finish"
        time.sleep(0.1)


def _fake_slurm(workspaces: dict):
    def runner(argv, **_):
        if argv[0] == "sbatch":
            script = Path(argv[-1])
            workspaces["42"] = script.parent
            subprocess.run(["sh", str(script)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return subprocess.CompletedProcess(argv, 0, "42;cluster\n", "")
        if argv[0] == "sacct":
            rc = (workspaces["42"] / "exit_code").read_text()
            state = "COMPLETED" if rc == "0" else "FAILED"
            return subprocess.CompletedProcess(argv, 0, f"{state}|{rc}:0\n", "")
        return subprocess.CompletedProcess(argv, 0, "", "")
    return runner


def _bundle(result: dict) -> Path:
    assert result["succeeded"], (result, )
    assert result["disagreement"] is None
    return Path(result["snapshot"]["artifact_dir"])


def test_local_and_scheduled_runs_have_identical_payload(setup) -> None:
    tmp_path, binary, frozen_for = setup
    frozen = frozen_for(7, "job")
    digests = {}
    for name, adapter in [("local", LocalAdapter()), ("batch", LocalBatchAdapter()),
                          ("slurm", SlurmAdapter(runner=_fake_slurm({})))]:
        ws = tmp_path / "alloc" / name
        handle = submit_frozen(adapter, frozen, ws, binary=binary,
                               resources=ResourceSpec(partition="cpu", mem_gb=4),
                               stage_dir=str(tmp_path / "scratch" / name))
        _wait(adapter, handle)
        result = collect(adapter, handle)
        assert result["exit_code"] == 0, (ws / "run-local.log").read_text()
        digests[name] = payload_digest(_bundle(result))
    assert len(set(digests.values())) == 1, digests

    # The harness can fail: a different frozen job (other seed) differs.
    other = frozen_for(8, "other")
    batch = LocalBatchAdapter()
    h = submit_frozen(batch, other, tmp_path / "alloc" / "other", binary=binary)
    assert payload_digest(_bundle(collect(batch, h))) != digests["local"]


def test_in_allocation_refuses_a_tampered_sif(setup) -> None:
    tmp_path, binary, frozen_for = setup
    frozen = frozen_for(7, "job")
    doc = json.loads(frozen.read_text())
    Path(doc["sif"]["path"]).write_bytes(b"swapped")  # SIF changed after freezing
    batch = LocalBatchAdapter()
    h = submit_frozen(batch, frozen, tmp_path / "alloc" / "t", binary=binary)
    result = collect(batch, h)
    assert not result["succeeded"]
    assert "frozen job expects" in result["snapshot"]["failure_reason"]


def test_slurm_script_and_accounting(tmp_path) -> None:
    calls = []

    def runner(argv, **_):
        calls.append(argv)
        out = {"sbatch": "77\n", "sacct": "OUT_OF_MEMORY|0:9\n"}.get(argv[0], "")
        return subprocess.CompletedProcess(argv, 0, out, "")

    a = SlurmAdapter(runner=runner)
    h = a.submit(command=["echo", "hi"], workspace=tmp_path,
                 resources=ResourceSpec(partition="gpu", account="lab", time_minutes=30,
                                        mem_gb=16, cpus_per_task=4, gpus=1))
    script = (tmp_path / "job.sh").read_text()
    for d in ("--partition=gpu", "--account=lab", "--time=30", "--mem=16G",
              "--cpus-per-task=4", "--gpus=1"):
        assert f"#SBATCH {d}" in script
    assert h.id == "77" and a.poll(h) is SchedState.FAILED
    info = a.accounting(h)
    assert info.oom and info.disagreement == "no wrapper exit file; sacct says OUT_OF_MEMORY"
    a.cancel(h)
    assert calls[-1] == ["scancel", "77"]


def test_cli_hpc_submit_and_collect(setup, monkeypatch, capsys) -> None:
    from multiverse import cli_entrypoints

    tmp_path, binary, _ = setup
    monkeypatch.setenv("FAKE_RUNSCRIPT", f"{sys.executable} -c \"{MODEL}\"")
    data = tmp_path / "data.h5mu"
    manifest = tmp_path / "m.yaml"
    manifest.write_text(
        "schema_version: 2\nexperiment: hpc\njobs:\n"
        f"  - dataset: {{slug: d, path: {data}, n_obs: 4}}\n"
        f"    model: {{slug: m, image: 'reg/m@{DIG}', image_digest: '{DIG}', contract_version: '2.0.0'}}\n"
        "    replicates: 2\n"
    )
    work = tmp_path / "work"
    base = ["hpc", "submit", str(manifest), "--workdir", str(work), "--apptainer", binary,
            "--state-root", str(tmp_path / "login")]
    # No --experimental gate (lifted in 0.3.0): Slurm reaches the same strict
    # refusal as every scheduler; the old flag is accepted and ignored.
    assert cli_entrypoints.main(base + ["--scheduler", "slurm"]) == 2
    err = capsys.readouterr().err
    assert "strict mode refuses" in err and "experimental" not in err  # no gate any more
    assert cli_entrypoints.main(base + ["--scheduler", "slurm", "--experimental"]) == 2
    assert "--experimental is no longer needed" in capsys.readouterr().err
    # G1 on the scheduler path: strict by default, refused before anything is submitted.
    assert cli_entrypoints.main(base + ["--scheduler", "local-batch"]) == 2
    assert "strict mode refuses" in capsys.readouterr().err
    assert not (work / "handles.json").exists()
    assert cli_entrypoints.main(base + ["--scheduler", "local-batch", "--accept-degraded"]) == 0
    capsys.readouterr()
    from multiverse.app import hpc
    from multiverse.evaluation.cohort import load_latest_cohort

    # The GUI's view: the workdir is listed for the login state root, and
    # status reads results without releasing anything.
    assert [r["workdir"] for r in hpc.workdirs(tmp_path / "login")] == [str(work.resolve())]
    for _ in range(600):
        rows = hpc.status(work)
        if all(r["primary_state"] for r in rows):
            break
        time.sleep(0.1)
    assert [(r["dataset"], r["model"], r["primary_state"], r["scheduler_state"])
            for r in rows] == [("d", "m", "ARTIFACT_SUCCESS", "DONE")] * 2
    assert len(hpc.in_flight(work)) == 2  # status released nothing
    cohort = load_latest_cohort(work)
    assert cohort and all(not m.get("artifact_dir") for m in cohort["members"])
    assert cli_entrypoints.main(["hpc", "collect", "--workdir", str(work)]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 2 and all("ARTIFACT_SUCCESS" in line for line in out)
    assert hpc.in_flight(work) == []
    # collect back-fills the launch: the workdir is evaluable like `run --output`.
    members = load_latest_cohort(work)["members"]
    assert sorted(m["artifact_dir"] for m in members) == sorted(r["artifact_dir"] for r in rows)


def test_hpc_reservations_are_journaled_budgeted_and_released(setup, monkeypatch) -> None:
    from multiverse.app import hpc
    from multiverse.app.manifest import parse
    from multiverse.app.plan import EmptyCatalog, build_plan

    tmp_path, binary, _ = setup
    monkeypatch.setenv("FAKE_RUNSCRIPT", f"{sys.executable} -c \"{MODEL}\"")
    doc = {"schema_version": 2, "experiment": "b", "jobs": [{
        "dataset": {"slug": "d", "path": str(tmp_path / "data.h5mu"), "n_obs": 4},
        "model": {"slug": "m", "image": f"reg/m@{DIG}", "image_digest": DIG,
                  "contract_version": "2.0.0"}, "replicates": 2}]}
    plan = build_plan(parse(doc).manifest, EmptyCatalog())
    work = tmp_path / "work"
    kw = dict(adapter=hpc.adapter_for("local-batch"), workdir=work, login_state=tmp_path / "login",
              accept_degraded=True, binary=binary, max_inflight=1)
    with pytest.raises(hpc.BudgetExhausted):
        hpc.submit_plan(plan, **kw)
    assert len(hpc.in_flight(work)) == 1            # granted (journaled) before submit
    rows = hpc.collect_all(work)                      # finished -> released
    assert len(rows) == 1 and rows[0]["succeeded"] and hpc.in_flight(work) == []
    handles = hpc.submit_plan(plan, **kw)             # resumes: only the second job
    assert len(handles) == 1
    assert len(json.loads((work / "handles.json").read_text())) == 2
    assert all(r["succeeded"] for r in hpc.collect_all(work)) and hpc.in_flight(work) == []


def test_slurm_multi_cluster_site_carries_the_cluster_through_collect(tmp_path) -> None:
    """VSC-style sites refuse jobs without -M; sacct/scancel must then name the
    same cluster, including from a later process that rebuilds the handle."""
    from multiverse.app import hpc

    calls = []

    def runner(argv, **_):
        calls.append(argv)
        out = {"sbatch": "91;wice\n", "sacct": "COMPLETED|0:0\n"}.get(argv[0], "")
        return subprocess.CompletedProcess(argv, 0, out, "")

    a = SlurmAdapter(runner=runner)
    h = a.submit(command=["echo", "hi"], workspace=tmp_path,
                 resources=ResourceSpec(partition="p", clusters="wice"))
    assert "#SBATCH --clusters=wice" in (tmp_path / "job.sh").read_text()
    assert (h.id, h.cluster) == ("91", "wice")
    a.poll(h)
    assert calls[-1][:3] == ["sacct", "-M", "wice"]
    a.cancel(h)
    assert calls[-1] == ["scancel", "-M", "wice", "91"]

    # handles.json round trip: a fresh process polls the right cluster.
    hpc._save_handles(tmp_path, [h])
    assert json.loads((tmp_path / "handles.json").read_text())[0]["cluster"] == "wice"
    monkey = SlurmAdapter(runner=runner)
    (tmp_path / "exit_code").write_text("0")
    calls.clear()
    orig = hpc.adapter_for
    hpc.adapter_for = lambda name: monkey
    try:
        hpc.collect_all(tmp_path)
    finally:
        hpc.adapter_for = orig
    assert all(c[:3] == ["sacct", "-M", "wice"] for c in calls if c[0] == "sacct") and calls

    # Single-cluster sites: no -M anywhere.
    plain = SlurmAdapter(runner=lambda argv, **_: subprocess.CompletedProcess(
        argv, 0, "5\n" if argv[0] == "sbatch" else "", ""))
    assert plain.submit(command=["true"], workspace=tmp_path / "p",
                        resources=ResourceSpec()).cluster is None


def test_job_resources_layer_cli_then_manifest_global_then_job() -> None:
    """The previous runner's `--backend slurm` took resources from the
    manifest's slurm blocks; `hpc submit` keeps that (CLI flags = defaults)."""
    from multiverse.app.hpc import job_resources

    doc = {"schema_version": 2, "experiment": "r", "slurm": {"partition": "gpu", "time_minutes": 60},
           "jobs": [{"dataset": {"slug": "d", "path": "/d", "n_obs": 4},
                     "model": {"slug": "m", "image": "i"}, "name": "a",
                     "slurm": {"time_minutes": "240", "mem_gb": 32}},
                    {"dataset": {"slug": "d", "path": "/d", "n_obs": 4},
                     "model": {"slug": "m", "image": "i"}, "name": "b", "gpu": True}]}
    a, b = build_plan(parse(doc).manifest, EmptyCatalog()).jobs
    base = ResourceSpec(partition="batch", account="lab", clusters="wice", mem_gb=4)
    ra = job_resources(base, a)
    assert (ra.partition, ra.account, ra.clusters, ra.time_minutes, ra.mem_gb, ra.gpus) == (
        "gpu", "lab", "wice", 240, 32, 0)
    rb = job_resources(base, b)
    assert (rb.partition, rb.time_minutes, rb.mem_gb, rb.gpus) == ("gpu", 60, 4, 1)

    bad = build_plan(parse({**doc, "slurm": {"gpus": "two"}}).manifest, EmptyCatalog()).jobs[1]
    with pytest.raises(ValueError, match="slurm.gpus must be a whole number"):
        job_resources(base, bad)
    odd = build_plan(parse({**doc, "slurm": {"partiton": "x"}}).manifest, EmptyCatalog()).jobs[1]
    with pytest.raises(ValueError, match="unknown slurm key"):
        job_resources(base, odd)


def test_cli_hpc_submit_takes_v1_manifest_slurm_blocks_and_accept_degraded(
        setup, monkeypatch, capsys) -> None:
    from multiverse import cli_entrypoints
    from multiverse.app import hpc
    from multiverse.catalog import CatalogLog

    tmp_path, binary, _ = setup
    login = tmp_path / "login"
    log = CatalogLog(login)
    log.append("dataset_registered", {"slug": "d", "name": "d", "path": str(tmp_path / "data.h5mu"),
                                      "n_obs": 4})
    log.append("model_registered", {"slug": "m", "version": "1.0.0", "image": f"reg/m@{DIG}",
                                    "image_digest": DIG, "contract_version": "2.0.0"})
    manifest = tmp_path / "v1.yaml"
    manifest.write_text(
        'manifest_version: "1.0"\n'
        "globals: {backend: slurm, accept_degraded: true, slurm: {partition: gpu, time_minutes: 30}}\n"
        "jobs:\n  - dataset_id: d\n    models: [m]\n    slurm: {mem_gb: 16}\n")
    scripts = []

    def runner(argv, **_):
        if argv[0] == "sbatch":
            scripts.append(Path(argv[-1]).read_text())
            return subprocess.CompletedProcess(argv, 0, f"{len(scripts)}\n", "")
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setitem(hpc.ADAPTERS, "slurm", lambda: SlurmAdapter(runner=runner))
    rc = cli_entrypoints.main(["hpc", "submit", str(manifest), "--workdir", str(tmp_path / "w"),
                               "--scheduler", "slurm", "--experimental", "--apptainer", binary,
                               "--state-root", str(login), "--account", "lab"])
    err = capsys.readouterr().err
    assert rc == 0, err  # dataset has no digest: degraded, accepted by the manifest
    assert "v1 manifest converted in memory" in err
    [script] = scripts
    for d in ("--partition=gpu", "--account=lab", "--time=30", "--mem=16G"):
        assert f"#SBATCH {d}" in script
