"""M5 reviewer mode: verify / export / import without the kernel."""

from __future__ import annotations

import asyncio
import io
import subprocess
import sys
import tarfile
from pathlib import Path

import h5py
import numpy as np
import pytest

from multiverse import cli_entrypoints
from multiverse.app.compose import build_kernel
from multiverse.app.runs import RunService
from multiverse.client import InProcessClient
from multiverse.docker_supervisor.client import InMemoryContainerEngine
from multiverse.verify import export_bundle, import_bundle, verify
from tests.unit.test_app_runs import _plan


@pytest.fixture
def bundle(tmp_path) -> Path:
    plan = _plan(tmp_path)
    engine = InMemoryContainerEngine()
    kernel = build_kernel(backend="docker", state_root=tmp_path / "state",
                          accept_degraded=False, engine=engine)
    kernel._executor.poll_interval_seconds = 0.0

    def producer(ws: Path, _):
        with h5py.File(ws / "embeddings.h5", "w") as f:
            f.create_dataset("latent", data=np.ones((4, 2), dtype=np.float32))
        for c in engine.containers.values():
            if c.state.value == "running":
                engine.simulate_natural_exit(c.container_id, exit_code=0)

    kernel._executor.producer_hook = producer

    async def go():
        [a] = await RunService(InProcessClient(kernel=kernel), tmp_path).submit_plan(plan, strict=True)
        await kernel._execution_tasks[a]
        snap = await kernel.query_run(physical_attempt_id=a)
        await kernel.shutdown()
        return Path(snap["artifact_dir"])

    return asyncio.run(go())


def test_verify_reports_grades_and_strict_boundary(bundle, capsys) -> None:
    r = verify(bundle)
    assert r.integrity_ok, r.problems
    roles = {n.role: n.grade for n in r.nouns}
    assert roles == {"image": 6, "dataset": 6} and r.strict_acceptable
    assert r.payload_digest and r.provenance["contract"] == "v2" and "job id" in r.provenance
    from multiverse.artifact import read_manifest
    assert read_manifest(bundle).runtime_environment["contract"]["status"] == "v2-provisional"
    assert cli_entrypoints.main(["verify", str(bundle), "--require-strict"]) == 0
    assert "claim boundary: grade 6 (strict-acceptable)" in capsys.readouterr().out


def test_tampered_artifact_fails(bundle) -> None:
    (bundle / "embeddings.h5").write_bytes(b"tampered")
    r = verify(bundle)
    assert not r.integrity_ok and "embeddings.h5: content does not match" in r.problems[0]
    assert cli_entrypoints.main(["verify", str(bundle)]) == 1


def test_export_is_deterministic_and_import_verifies(bundle, tmp_path) -> None:
    a, b = tmp_path / "a.tar.gz", tmp_path / "b.tar.gz"
    export_bundle(bundle, a)
    export_bundle(bundle, b)
    assert a.read_bytes() == b.read_bytes()
    r = import_bundle(a, tmp_path / "elsewhere")
    assert r.integrity_ok and r.payload_digest == verify(bundle).payload_digest
    with pytest.raises(FileExistsError):
        import_bundle(a, tmp_path / "elsewhere")


def test_import_refuses_traversal_and_removes_corrupt(bundle, tmp_path) -> None:
    evil = tmp_path / "evil.tar.gz"
    with tarfile.open(evil, "w:gz") as tar:
        data = b"x"
        info = tarfile.TarInfo("b/../../escape.txt")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    with pytest.raises(ValueError):
        import_bundle(evil, tmp_path / "dest")
    assert not (tmp_path / "escape.txt").exists()

    good = tmp_path / "good.tar.gz"
    export_bundle(bundle, good)
    (bundle / "embeddings.h5").write_bytes(b"tampered")  # export refuses now
    with pytest.raises(ValueError):
        export_bundle(bundle, tmp_path / "bad.tar.gz")


def test_verifier_needs_no_kernel() -> None:
    code = ("import sys, multiverse.verify; "
            "print(sorted(m for m in sys.modules if m.startswith(('multiverse.mvd', "
            "'multiverse.journal', 'multiverse.catalog', 'docker'))))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
