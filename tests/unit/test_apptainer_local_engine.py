"""LocalApptainerEngine + registry, driven by a fake ``apptainer`` binary.

The fake binary is a shell script: ``pull`` writes deterministic SIF bytes,
``run``/``exec`` skip flags up to the ``.sif`` argument and execute the rest on
the host. That exercises the real detach / exit-file / process-group / crash
recovery machinery without needing Apptainer installed (PLAN v2 §6.2 rows:
crash resilience, lost-run, cancellation, dual-digest).
"""

from __future__ import annotations

import asyncio
import os
import stat
import time
from pathlib import Path

import h5py
import numpy as np
import pytest

from multiverse.apptainer import LocalApptainerEngine, RunEntry, RunRegistry, materialize_sif
from multiverse.apptainer.images import ImageResolutionError
from multiverse.apptainer.probe import Enforceability, EnforceabilityError
from multiverse.artifact import read_manifest
from multiverse.docker_supervisor.client import ContainerEngine, ContainerState
from multiverse.mvd import PrimaryState, build_executor_options

DIGEST = "sha256:" + "ab" * 32
IMAGE = f"registry.example/pca@{DIGEST}"

FAKE_APPTAINER = r"""#!/bin/sh
cmd=$1; shift
case "$cmd" in
  pull)
    [ "$1" = "--force" ] && shift
    printf 'SIF:%s' "$2" > "$1"; exit 0 ;;
  run|exec)
    printf '%s\n' "$@" > "$APPTAINER_CACHEDIR/../last_argv"
    while [ $# -gt 0 ]; do case "$1" in *.sif) shift; break ;; *) shift ;; esac; done
    exec "$@" ;;
esac
exit 2
"""


@pytest.fixture
def fake_bin(tmp_path) -> str:
    path = tmp_path / "bin" / "apptainer"
    path.parent.mkdir()
    path.write_text(FAKE_APPTAINER)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


NOTHING = Enforceability("fake 1.3", False, network_isolation=False, mem_limit=False, gpu=False)
ISOLATED = Enforceability("fake 1.3", True, network_isolation=True, mem_limit=True, gpu=False)


def _engine(tmp_path, fake_bin, caps=NOTHING, strict=False) -> LocalApptainerEngine:
    return LocalApptainerEngine(
        state_root=tmp_path / "state", binary=fake_bin,
        require_network_isolation=strict, prober=lambda *a, **k: caps,
    )


def _launch(engine, run_id: str, command: list[str], workspace: Path):
    workspace.mkdir(parents=True, exist_ok=True)
    return engine.launch(
        image=IMAGE, command=command, labels={"multiverse.run_id": run_id, "k": "v"},
        env={"FOO": "bar"}, volumes={str(workspace): "/output"}, mem_limit=None,
        name=None, entrypoint="sh",
    )


def _wait_exit(engine, cid: str, timeout: float = 10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        info = engine.inspect(cid)
        if info.state is ContainerState.EXITED:
            return info
        time.sleep(0.02)
    raise AssertionError(f"{cid} did not exit")


# ------------------------------------------------------------------ registry


def test_registry_atomic_write_find_tombstone(tmp_path) -> None:
    reg = RunRegistry(tmp_path)
    reg.write(RunEntry("apptainer-a", {"k": "v"}, "/w", "/e", "/l", sif_sha256="sha256:1"))
    reg.write(RunEntry("apptainer-b", {"k": "x"}, "/w", "/e", "/l"))
    assert [e.container_id for e in reg.find({"k": "v"})] == ["apptainer-a"]
    assert not list(reg.root.glob("*.tmp*"))
    reg.tombstone("apptainer-a")
    assert list(reg.find({"k": "v"})) == []
    assert reg.get("apptainer-a").sif_sha256 == "sha256:1"  # still readable for promotion
    assert reg.purge_tombstoned() == 1 and reg.get("apptainer-a") is None
    with pytest.raises(ValueError):
        reg.path("../escape")


# ------------------------------------------------------------------ images (S1)


def test_materialize_pulls_once_keyed_by_source_digest(tmp_path, fake_bin) -> None:
    a = materialize_sif(IMAGE, state_root=tmp_path, binary=fake_bin)
    assert a.path == tmp_path / "apptainer" / "sif" / f"{'ab' * 32}.sif"
    assert a.source_digest == DIGEST and a.sif_sha256.startswith("sha256:")
    os.utime(a.path, (1, 1))
    b = materialize_sif(f"docker://{IMAGE}", state_root=tmp_path, binary="/nonexistent")
    assert b == a  # cache hit, no second pull


def test_materialize_refuses_tags_and_degrades_bare_sif(tmp_path, fake_bin) -> None:
    with pytest.raises(ImageResolutionError):
        materialize_sif("registry.example/pca:latest", state_root=tmp_path, binary=fake_bin)
    sif = tmp_path / "hand.sif"
    sif.write_bytes(b"x")
    assert materialize_sif(str(sif), state_root=tmp_path).source_digest is None


# ------------------------------------------------------------------ engine


def test_satisfies_protocol(tmp_path, fake_bin) -> None:
    assert isinstance(_engine(tmp_path, fake_bin), ContainerEngine)


def test_exit_code_logs_and_sif_witness(tmp_path, fake_bin) -> None:
    eng = _engine(tmp_path, fake_bin)
    info = _launch(eng, "r1", ["-c", "echo hello; exit 7"], tmp_path / "ws")
    assert info.container_id == "apptainer-r1"
    done = _wait_exit(eng, info.container_id)
    assert done.exit_code == 7
    assert eng.logs(info.container_id) == b"hello\n"
    assert not list((tmp_path / "ws").iterdir())  # wrapper files never touch the bundle
    eng.remove(info.container_id)
    assert eng.list_by_labels(labels={"k": "v"}) == []
    assert eng.sif_digest_for(info.container_id).startswith("sha256:")
    assert eng.source_oci_digest_for(info.container_id) == DIGEST


def test_argv_encodes_isolation_properties(tmp_path, fake_bin) -> None:
    eng = _engine(tmp_path, fake_bin)
    info = _launch(eng, "r2", ["-c", "exit 0"], tmp_path / "ws")
    _wait_exit(eng, info.container_id)
    argv = (tmp_path / "state" / "apptainer" / "last_argv").read_text().split("\n")
    for flag in ("--containall", "--cleanenv", "--writable-tmpfs"):
        assert flag in argv
    assert f"{tmp_path / 'ws'}:/output:rw" in argv and "FOO=bar" in argv
    assert eng.registry.get(info.container_id).enforced == {
        "network_isolation": False, "mem_limit": False,
    }


def test_relaunch_is_idempotent(tmp_path, fake_bin) -> None:
    eng = _engine(tmp_path, fake_bin)
    a = _launch(eng, "r3", ["-c", "sleep 5"], tmp_path / "ws")
    b = _launch(eng, "r3", ["-c", "exit 0"], tmp_path / "ws")
    assert a.container_id == b.container_id and b.state is ContainerState.RUNNING
    eng.kill(a.container_id)


def test_crash_resilience_new_engine_recovers_exit_code(tmp_path, fake_bin) -> None:
    eng = _engine(tmp_path, fake_bin)
    info = _launch(eng, "r4", ["-c", "sleep 0.3; exit 3"], tmp_path / "ws")
    del eng  # "orchestrator dies"; wrapper is in its own session and keeps running
    reborn = _engine(tmp_path, fake_bin)
    [found] = reborn.list_by_labels(labels={"multiverse.run_id": "r4"})
    assert found.state is ContainerState.RUNNING
    assert _wait_exit(reborn, info.container_id).exit_code == 3


def test_lost_run_without_exit_file_is_exited_not_hang(tmp_path, fake_bin) -> None:
    eng = _engine(tmp_path, fake_bin)
    info = _launch(eng, "r5", ["-c", "sleep 30"], tmp_path / "ws")
    eng.kill(info.container_id)  # SIGKILL the whole group, wrapper included
    done = _wait_exit(eng, info.container_id)
    assert done.exit_code == 1
    assert not Path(eng.registry.get(info.container_id).exit_file).exists()
    assert b"lost_without_exit_file" in eng.logs(info.container_id)


def test_stop_delivers_sigterm_and_records_exit(tmp_path, fake_bin) -> None:
    eng = _engine(tmp_path, fake_bin)
    info = _launch(eng, "r6", ["-c", "trap 'exit 143' TERM; sleep 30 & wait"], tmp_path / "ws")
    time.sleep(0.2)
    eng.stop(info.container_id, timeout=5)
    assert _wait_exit(eng, info.container_id).exit_code == 143


def test_stop_and_kill_are_noops_on_exited_and_unknown(tmp_path, fake_bin) -> None:
    eng = _engine(tmp_path, fake_bin)
    info = _launch(eng, "r7", ["-c", "exit 0"], tmp_path / "ws")
    _wait_exit(eng, info.container_id)
    eng.stop(info.container_id, timeout=1)
    eng.kill(info.container_id)
    eng.stop("apptainer-missing", timeout=1)
    eng.kill("apptainer-missing")
    assert eng.inspect("apptainer-missing").state is ContainerState.UNKNOWN
    assert eng.inspect(info.container_id).exit_code == 0


# ------------------------------------------------------------------ end to end


def _run_kernel(tmp_path, engine, image_digest, accept_degraded=False, mem_limit=None,
                contract_version="1") -> dict:
    from multiverse.app.compose import build_kernel

    data = tmp_path / "data.h5mu"
    with h5py.File(data, "w") as f:
        f.create_dataset("x", data=np.zeros((4, 8)))
    kernel = build_kernel(backend="apptainer", state_root=tmp_path / "state",
                          accept_degraded=accept_degraded, engine=engine)
    ex = kernel._executor
    ex.poll_interval_seconds = 0.02

    def producer(ws: Path, _params) -> None:
        with h5py.File(ws / "embeddings.h5", "w") as f:
            f.create_dataset("latent", data=np.zeros((4, 4), dtype=np.float32))

    ex.producer_hook = producer
    opts = build_executor_options(
        model_slug="pca", model_image=IMAGE, image_digest=image_digest,
        dataset_slug="demo", dataset_path=str(data), dataset_n_obs=4, dataset_n_vars=8,
        params={"n_components": 4}, manifest_text="schema_version: '1'\n",
        container_command=["-c", "exit 0"], container_entrypoint="sh",
        mem_limit=mem_limit, contract_version=contract_version,
    )

    async def go() -> dict:
        attempt = await kernel.submit_run(manifest_path="/tmp/m.yaml", options=opts)
        await kernel._execution_tasks[attempt]
        snap = await kernel.query_run(physical_attempt_id=attempt)
        await kernel.shutdown()
        return snap

    return asyncio.run(go())


def test_end_to_end_promotes_sif_identity_with_built_from(tmp_path, fake_bin) -> None:
    snap = _run_kernel(tmp_path, _engine(tmp_path, fake_bin, ISOLATED, strict=True), DIGEST)
    assert snap["primary_state"] == PrimaryState.ARTIFACT_SUCCESS.value, snap
    m = read_manifest(Path(snap["artifact_dir"]))
    ids = m.to_dict()
    runtime = ids.get("runtime_image_identity") or {}
    assert runtime.get("kind") == "sif_digest", ids
    assert runtime.get("built_from") == DIGEST
    ws = Path(snap["artifact_dir"])
    assert oct(ws.stat().st_mode & 0o777) != "0o777"  # D7: no world-writable workspace


def test_strict_refuses_unpinned_source_before_any_sif_work(tmp_path, fake_bin) -> None:
    eng = _engine(tmp_path, fake_bin)
    snap = _run_kernel(tmp_path, eng, image_digest=None)
    assert snap["primary_state"] == PrimaryState.FAILED.value
    assert not (tmp_path / "state" / "apptainer" / "sif").exists()


def test_apptainer_image_ref_prefers_digest_then_sif() -> None:
    from types import SimpleNamespace

    from multiverse.app.runs import container_image

    def ref(image, digest=None, sif=None):
        job = SimpleNamespace(model=SimpleNamespace(image=image, image_digest=digest, sif_path=sif))
        return container_image(job, "apptainer")

    assert ref("ghcr.io/lab/pca:1.0", DIGEST) == f"ghcr.io/lab/pca@{DIGEST}"
    assert ref("localhost:5000/pca", DIGEST) == f"localhost:5000/pca@{DIGEST}"
    assert ref("pca:1", sif="/s/pca.sif") == "/s/pca.sif"


# ------------------------------------------------------------------ Phase 2 (§6)


def test_strict_refuses_when_network_isolation_unenforceable(tmp_path, fake_bin) -> None:
    snap = _run_kernel(tmp_path, _engine(tmp_path, fake_bin, NOTHING, strict=True), DIGEST)
    assert snap["primary_state"] == PrimaryState.FAILED.value
    assert "network isolation" in (snap.get("failure_reason") or snap.get("reason") or str(snap))


def test_degraded_runs_and_stamps_what_was_not_enforced(tmp_path, fake_bin) -> None:
    snap = _run_kernel(tmp_path, _engine(tmp_path, fake_bin, NOTHING), DIGEST,
                       accept_degraded=True, mem_limit="2g")
    assert snap["primary_state"] == PrimaryState.ARTIFACT_SUCCESS.value, snap
    env = read_manifest(Path(snap["artifact_dir"])).runtime_environment
    assert env["enforced"] == {"network_isolation": False, "mem_limit": False}
    assert env["apptainer"]["apptainer_version"] == "fake 1.3"
    assert env["hardware"]["cpu"]["isa_level"]


def test_enforced_guarantees_reach_the_command_line(tmp_path, fake_bin) -> None:
    eng = _engine(tmp_path, fake_bin, ISOLATED, strict=True)
    ws = tmp_path / "ws"
    ws.mkdir()
    info = eng.launch(image=IMAGE, command=["-c", "exit 0"],
                      labels={"multiverse.run_id": "p1"}, env={},
                      volumes={str(ws): "/output"}, mem_limit="2g", name=None,
                      entrypoint="sh")
    _wait_exit(eng, info.container_id)
    argv = (tmp_path / "state" / "apptainer" / "last_argv").read_text().split("\n")
    assert ["--net", "--network", "none"] == argv[argv.index("--net"):argv.index("--net") + 3]
    assert argv[argv.index("--memory") + 1] == "2g"
    assert eng.registry.get(info.container_id).enforced == {
        "network_isolation": True, "mem_limit": True}


def test_gpu_request_refused_without_nv(tmp_path, fake_bin) -> None:
    eng = _engine(tmp_path, fake_bin, ISOLATED)
    with pytest.raises(EnforceabilityError):
        eng.launch(image=IMAGE, command=None, labels={"multiverse.run_id": "g"},
                   env={}, volumes={}, mem_limit=None, name=None, gpu_requested=True)


def test_container_env_is_normalized_and_executor_owned(tmp_path, fake_bin) -> None:
    from multiverse.mvd.docker_executor import _ExecutorJobSpec

    opts = build_executor_options(
        model_slug="pca", model_image=IMAGE, image_digest=DIGEST, dataset_slug="d",
        dataset_path="/x.h5mu", dataset_n_obs=1, params={}, manifest_text="",
        seed=7, container_env_extra={"TZ": "Europe/Brussels", "EXTRA": "1"},
    )
    env = _ExecutorJobSpec.from_options(opts, "attempt-1").container_env
    assert env["TZ"] == "UTC" and env["LC_ALL"] == "C.UTF-8"
    assert env["PYTHONHASHSEED"] == "7" and env["EXTRA"] == "1"


def test_contract_v2_binds_reach_apptainer_read_only(tmp_path, fake_bin) -> None:
    snap = _run_kernel(tmp_path, _engine(tmp_path, fake_bin, ISOLATED, strict=True), DIGEST,
                       contract_version="2.0.0")
    assert snap["primary_state"] == PrimaryState.ARTIFACT_SUCCESS.value, snap
    argv = (tmp_path / "state" / "apptainer" / "last_argv").read_text().split("\n")
    binds = [argv[i + 1] for i, a in enumerate(argv) if a == "--bind"]
    assert any(b.endswith(":/run/job_spec.json:ro") for b in binds)
    assert any(b.endswith(":/input/eval/data.h5mu:ro") for b in binds)
    assert sorted(b.rsplit(":", 2)[1] for b in binds if b.endswith(":rw")) == \
        ["/output", "/output/checkpoint"]
    env = read_manifest(Path(snap["artifact_dir"])).runtime_environment
    assert env["contract"] == {"version": "2.0.0", "layout": "v2"}
