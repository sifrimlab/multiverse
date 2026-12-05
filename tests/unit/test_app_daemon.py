"""R3: daemon serves the kernel over the socket and projects the index."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest

from multiverse import cli_entrypoints
from multiverse.app import daemon
from multiverse.app.runs import RunService, RunServiceError
from multiverse.docker_supervisor.client import InMemoryContainerEngine
from multiverse.mvd import PrimaryState
from tests.unit.test_app_runs import _plan


def test_daemon_runs_projects_and_hides(tmp_path, capsys) -> None:
    import tempfile

    state = Path(tempfile.mkdtemp(prefix="mvd-", dir="/tmp"))  # short AF_UNIX path
    plan = _plan(tmp_path)
    engine = InMemoryContainerEngine()

    kstate = state / "kernel"  # what the CLI uses for --state-root (kernel_root)

    async def go():
        stop = asyncio.Event()
        server = asyncio.create_task(daemon.serve(kstate, engine=engine, stop=stop,
                                                  project_every=0.02))
        for _ in range(200):
            if daemon.socket_path(kstate).exists():
                break
            await asyncio.sleep(0.01)
        client = await daemon.connect(kstate)
        svc = RunService(client, kstate)
        assert daemon.info(kstate)["backend"] == "docker" and daemon.info(kstate)["pid"]
        # A daemon runs one backend: an apptainer plan is refused, not handed to Docker.
        with pytest.raises(RunServiceError) as exc:
            await svc.submit_plan(replace(plan, backend="apptainer"), strict=False)
        assert exc.value.code == "backend_mismatch" and "--backend apptainer" in str(exc.value)
        [attempt] = await svc.submit_plan(plan, strict=False)
        # The in-memory container never exits on its own: finish it.
        for _ in range(200):
            running = [c for c in engine.containers.values() if c.state.value == "running"]
            if running:
                engine.simulate_natural_exit(running[0].container_id, exit_code=1)
                break
            await asyncio.sleep(0.01)
        for _ in range(300):
            if (await svc.show(attempt))["primary_state"] == PrimaryState.FAILED.value:
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.1)  # one projection tick
        assert [r["physical_attempt_id"] for r in svc.list()] == [attempt]
        await svc.hide(attempt)
        await client.close()
        stop.set()
        await server
        assert daemon.info(kstate) == {}  # removed on a clean stop
        return attempt

    try:
        attempt = asyncio.run(go())
        _check_cli(state, attempt, capsys)
    finally:
        import shutil

        shutil.rmtree(state, ignore_errors=True)


def _check_cli(state, attempt, capsys) -> None:
    assert cli_entrypoints.main(["runs", "list", "--state-root", str(state)]) == 0
    assert attempt not in capsys.readouterr().out
    assert cli_entrypoints.main(["runs", "list", "--all", "--state-root", str(state)]) == 0
    assert attempt in capsys.readouterr().out
    assert cli_entrypoints.main(["daemon", "status", "--state-root", str(state)]) == 1
    assert "multiverse daemon start" in capsys.readouterr().err


def test_daemon_start_reports_its_backend_and_stops_on_sigterm(capsys) -> None:
    """`daemon start` records its backend for `daemon status` and the GUI, and
    SIGTERM (the GUI's Stop daemon) stops it cleanly."""
    import shutil
    import tempfile

    state = Path(tempfile.mkdtemp(prefix="mvd-", dir="/tmp"))  # short AF_UNIX path
    proc = subprocess.Popen([sys.executable, "-m", "multiverse", "daemon", "start",
                             "--backend", "docker", "--state-root", str(state)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        kstate = state / "kernel"
        for _ in range(300):
            if daemon.info(kstate) and daemon.socket_path(kstate).exists():
                break
            time.sleep(0.05)
        assert daemon.info(kstate)["pid"] == proc.pid
        assert cli_entrypoints.main(["daemon", "status", "--state-root", str(state)]) == 0
        assert "backend: docker" in capsys.readouterr().out
        os.kill(proc.pid, signal.SIGTERM)
        assert proc.wait(timeout=30) == 0
        assert daemon.info(kstate) == {} and not daemon.socket_path(kstate).exists()
    finally:
        if proc.poll() is None:
            proc.kill()
        shutil.rmtree(state, ignore_errors=True)


def test_a_second_daemon_on_the_same_root_is_refused(capsys) -> None:
    """Two kernels on one journal would both drive its runs (review finding:
    a second GUI click while the first daemon was still booting). The
    second refuses, both while the first holds the lock and once it answers."""
    import shutil
    import tempfile

    state = Path(tempfile.mkdtemp(prefix="mvd-", dir="/tmp"))
    kstate = state / "kernel"
    engine = InMemoryContainerEngine()

    async def go():
        stop = asyncio.Event()
        first = asyncio.create_task(daemon.serve(kstate, engine=engine, stop=stop,
                                                 project_every=0.02))
        for _ in range(200):
            if daemon.socket_path(kstate).exists():
                break
            await asyncio.sleep(0.01)
        with pytest.raises(daemon.DaemonRunning):
            await daemon.serve(kstate, engine=engine, stop=asyncio.Event())
        assert daemon.socket_path(kstate).exists()  # the first daemon's socket is intact
        client = await daemon.connect(kstate)
        await client.health()
        await client.close()
        stop.set()
        await first

    try:
        asyncio.run(go())
        # The lock alone also refuses (a daemon still booting has no socket yet).
        fh = daemon._exclusive(kstate)
        try:
            with pytest.raises(daemon.DaemonRunning, match="daemon.lock"):
                daemon._exclusive(kstate)
        finally:
            daemon._release_lock(fh)
        daemon._release_lock(daemon._exclusive(kstate))  # released: free again
    finally:
        shutil.rmtree(state, ignore_errors=True)
