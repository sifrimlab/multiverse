"""``multiverse daemon``: a long-lived kernel behind the socket (APP-LAYER-REDESIGN §3.4).

Runs no longer live inside a CLI process or a Streamlit session: closing the
terminal or browser does not orphan work, and every client sees one state.
The daemon also keeps the index (the listing projection) current.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from ..client import KernelSocketClient, serve_kernel
from ..index.sqlite_index import INDEX_FILENAME, open_index
from .compose import build_kernel

SOCKET_NAME = "kernel.sock"
INFO_NAME = "daemon.json"


def socket_path(state_root: Path) -> Path:
    return Path(state_root) / SOCKET_NAME


def info(state_root: Path) -> Dict[str, Any]:
    """What the daemon serving ``state_root`` wrote about itself (``backend``,
    ``pid``, ``accept_degraded``); empty when none was written. Pair with a
    ping: a daemon that crashed leaves its file behind."""
    try:
        doc = json.loads((Path(state_root) / INFO_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def served_backend(state_root: Path) -> Optional[str]:
    return info(state_root).get("backend")


async def serve(
    state_root: Path,
    *,
    backend: str = "docker",
    accept_degraded: bool = False,
    stop: Optional[asyncio.Event] = None,
    engine: Any = None,
    project_every: float = 1.0,
) -> None:
    """Serve until ``stop`` is set (forever when None).

    Raises :class:`DaemonRunning` if another daemon already serves
    ``state_root``: two kernels on one journal would both drive its runs."""
    state_root = Path(state_root)
    state_root.mkdir(parents=True, exist_ok=True)
    lock = _exclusive(state_root)
    if await _answers(state_root):
        _release_lock(lock)
        raise DaemonRunning(f"a daemon already serves {state_root} "
                            f"({served_backend(state_root) or 'backend unknown'})")
    try:
        await _serve(state_root, backend=backend, accept_degraded=accept_degraded, stop=stop,
                     engine=engine, project_every=project_every)
    finally:
        _release_lock(lock)


class DaemonRunning(RuntimeError):
    """Another daemon holds this state root."""


def _exclusive(state_root: Path):
    """Hold ``daemon.lock`` for the daemon's lifetime. Where the filesystem
    has no locks (some network mounts) this degrades to the ping check."""
    import fcntl

    fh = open(state_root / "daemon.lock", "a+")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        raise DaemonRunning(f"a daemon already serves {state_root} (daemon.lock is held)")
    except OSError:  # ENOLCK and friends: no locking here
        pass
    return fh


def _release_lock(fh) -> None:
    try:
        fh.close()  # closing releases the flock
    except OSError:
        pass


async def _answers(state_root: Path) -> bool:
    try:
        client = await connect(state_root)
    except (ConnectionError, OSError):
        return False
    try:
        await client.health()
        return True
    except Exception:
        return False
    finally:
        await client.close()


async def _serve(state_root: Path, *, backend: str, accept_degraded: bool,
                 stop: Optional[asyncio.Event], engine: Any, project_every: float) -> None:
    kernel = build_kernel(backend=backend, state_root=state_root,
                          accept_degraded=accept_degraded, engine=engine)
    kernel.replay_from_journal()
    # Runs a dead daemon (or killed node session) left RUNNING would
    # otherwise stay "active" forever; see Kernel.reconcile_interrupted.
    for r in await kernel.reconcile_interrupted():
        print(f"multiverse daemon: {r['physical_attempt_id']} {r['from_state']} -> "
              f"{r['to_state']} (its process, boot {r['boot_id'][:8]}, stopped)",
              file=sys.stderr, flush=True)
    stop = stop or asyncio.Event()
    seen: Dict[str, Dict[str, Any]] = {}
    info_file = state_root / INFO_NAME
    info_file.write_text(json.dumps({"backend": backend, "pid": os.getpid(),
                                     "accept_degraded": accept_degraded}), encoding="utf-8")
    try:
        await _serve_loop(kernel, state_root, stop, seen, project_every)
    finally:
        try:
            if info(state_root).get("pid") == os.getpid():
                info_file.unlink()
        except OSError:
            pass
    await kernel.shutdown()


async def _serve_loop(kernel: Any, state_root: Path, stop: asyncio.Event,
                      seen: Dict[str, Dict[str, Any]], project_every: float) -> None:
    async with serve_kernel(kernel, socket_path=socket_path(state_root)):
        while not stop.is_set():
            # ponytail: poll-and-diff projection; switch to kernel events if
            # thousands of live runs ever make a 1 s scan matter.
            snaps = await kernel.list_runs()
            changed = [s for s in snaps if seen.get(s["physical_attempt_id"]) != s]
            if changed:
                with open_index(state_root / INDEX_FILENAME) as idx:
                    for s in changed:
                        idx.upsert_run(s)
                        if s.get("hidden"):
                            idx.hide_run(s["physical_attempt_id"])
                        seen[s["physical_attempt_id"]] = s
            try:
                await asyncio.wait_for(stop.wait(), timeout=project_every)
            except asyncio.TimeoutError:
                pass


async def connect(state_root: Path) -> KernelSocketClient:
    """Connected client, or ``ConnectionError`` with a hint when no daemon runs."""
    path = socket_path(state_root)
    client = KernelSocketClient(path)
    try:
        await client.connect()
    except (FileNotFoundError, ConnectionRefusedError) as exc:
        raise ConnectionError(
            f"no multiverse daemon at {path}; start one with `multiverse daemon start`"
        ) from exc
    return client
