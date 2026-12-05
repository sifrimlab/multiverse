"""The GUI's runtime choice (Docker | Apptainer) and what each runtime needs.

The choice is stored per state root in ``<state root>/gui.json``: the daemon,
the SIF bindings and the launches all belong to a state root, so a second
root (another project, another node) keeps its own runtime.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

RUNTIMES = ("docker", "apptainer")
SETTINGS_NAME = "gui.json"


def load(state_root: Path) -> Optional[str]:
    """The saved runtime, or None when none was saved (or the file is unreadable)."""
    try:
        doc = json.loads((Path(state_root) / SETTINGS_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    rt = doc.get("runtime") if isinstance(doc, dict) else None
    return rt if rt in RUNTIMES else None


def save(state_root: Path, runtime: str) -> None:
    if runtime not in RUNTIMES:
        raise ValueError(f"unknown runtime {runtime!r}; choose one of {', '.join(RUNTIMES)}")
    update(state_root, runtime=runtime)


def _doc(state_root: Path) -> Dict[str, Any]:
    try:
        doc = json.loads((Path(state_root) / SETTINGS_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def get(state_root: Path, key: str, default: Any = None) -> Any:
    """One saved GUI setting (e.g. ``mlflow_tracking_uri``), or ``default``."""
    value = _doc(state_root).get(key)
    return default if value in (None, "") else value


def update(state_root: Path, **values: Any) -> None:
    """Save settings for this state root; a None value removes the key. The
    file is replaced atomically, so a full disk never leaves it truncated."""
    import os

    path = Path(state_root) / SETTINGS_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = _doc(state_root)
    for key, value in values.items():
        if value is None:
            doc.pop(key, None)
        else:
            doc[key] = value
    tmp = path.with_name(f".{SETTINGS_NAME}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _run(argv: List[str], timeout: float = 5.0) -> Optional[subprocess.CompletedProcess]:
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        return None


def docker_ready() -> bool:
    """The Docker CLI is on PATH and its daemon answers (5 s budget)."""
    if shutil.which("docker") is None:
        return False
    r = _run(["docker", "info", "--format", "{{.ServerVersion}}"])
    return bool(r and r.returncode == 0)


def default_runtime(state_root: Path, daemon_backend: Optional[str] = None) -> str:
    """Saved choice, else the running daemon's backend, else Docker when it
    answers, else Apptainer."""
    saved = load(state_root)
    if saved:
        return saved
    if daemon_backend in RUNTIMES:
        return daemon_backend
    return "docker" if docker_ready() else "apptainer"


def health(runtime: str) -> List[Dict[str, Any]]:
    """What ``runtime`` needs on this host: ``[{name, ok, detail}]``.

    Docker: the CLI and its daemon. Apptainer: the binary (or its
    ``singularity`` alias) and, for the Slurm target, ``sbatch``/``sacct``."""
    if runtime not in RUNTIMES:
        raise ValueError(f"unknown runtime {runtime!r}")
    out: List[Dict[str, Any]] = []
    if runtime == "docker":
        if shutil.which("docker") is None:
            return [{"name": "docker", "ok": False, "detail": "no docker on PATH"}]
        r = _run(["docker", "info", "--format", "{{.ServerVersion}}"])
        ok = bool(r and r.returncode == 0)
        detail = (f"Docker {r.stdout.strip()}" if ok else
                  "the Docker daemon does not answer (`docker info` failed)")
        return [{"name": "docker", "ok": ok, "detail": detail}]
    binary = shutil.which("apptainer") and "apptainer" or shutil.which("singularity") and "singularity"
    if not binary:
        out.append({"name": "apptainer", "ok": False, "detail": "no apptainer/singularity on PATH"})
    else:
        r = _run([binary, "--version"])
        ok = bool(r and r.returncode == 0)
        ver = (r.stdout or r.stderr).strip().splitlines()[0] if r and (r.stdout or r.stderr) else ""
        out.append({"name": "apptainer", "ok": ok,
                    "detail": ver or f"`{binary} --version` failed"})
    missing = [b for b in ("sbatch", "sacct", "scancel") if shutil.which(b) is None]
    out.append({"name": "slurm", "ok": not missing,
                "detail": ("sbatch, sacct and scancel found" if not missing
                           else f"not on PATH: {', '.join(missing)} (Slurm target unavailable; "
                                "this node can still run Apptainer locally)")})
    return out
