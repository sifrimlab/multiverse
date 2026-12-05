"""Enforceability probe (PLAN v2 §6.1, D8).

Apptainer cannot always enforce what Docker enforces. Each guarantee is
probed by actually exercising it against the run's SIF; the result is
recorded in the bundle, strict mode refuses what cannot be enforced, and
nothing is ever claimed that was not applied.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Optional

Runner = Callable[..., "subprocess.CompletedProcess[str]"]


class EnforceabilityError(RuntimeError):
    """A required guarantee cannot be enforced on this host."""


@dataclass(frozen=True)
class Enforceability:
    apptainer_version: Optional[str]
    setuid: Optional[bool]
    network_isolation: bool
    mem_limit: bool
    gpu: bool

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _ok(run: Runner, argv, env=None) -> bool:
    try:
        proc = run(argv, capture_output=True, text=True, timeout=120, env=env)
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0 and "warn" not in (proc.stderr or "").lower()


def _cgroup_memory_delegated() -> bool:
    try:
        return "memory" in Path("/sys/fs/cgroup/cgroup.controllers").read_text().split()
    except OSError:
        return False


def _setuid(binary: str, run: Runner) -> Optional[bool]:
    try:
        out = run([binary, "buildcfg"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in (out or "").splitlines():
        if line.startswith("LIBEXECDIR="):
            starter = Path(line.split("=", 1)[1].strip()) / "apptainer" / "bin" / "starter-suid"
            try:
                return bool(starter.stat().st_mode & 0o4000)
            except OSError:
                return False
    return None


def probe(sif: Path, *, binary: str = "apptainer", run: Runner = subprocess.run,
          env: Optional[dict] = None) -> Enforceability:
    """Exercise each guarantee once against ``sif`` (cached by the engine)."""
    base = [binary, "exec", "--containall"]
    try:
        version = run([binary, "version"], capture_output=True, text=True,
                      timeout=30).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        version = None
    return Enforceability(
        apptainer_version=version,
        setuid=_setuid(binary, run),
        network_isolation=_ok(run, [*base, "--net", "--network", "none", str(sif), "true"], env),
        # ponytail: "flag accepted without warning + memory controller delegated" is a
        # heuristic; a site with exotic cgroup setups may need a real allocation test.
        mem_limit=_cgroup_memory_delegated()
        and _ok(run, [*base, "--memory", "64M", str(sif), "true"], env),
        gpu=bool(shutil.which("nvidia-smi"))
        and _ok(run, [*base, "--nv", str(sif), "true"], env),
    )


ASSUME_NOTHING = Enforceability(None, None, False, False, False)
"""For tests/sites that skip probing: claims no guarantee at all."""

