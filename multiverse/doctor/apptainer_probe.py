"""Apptainer readiness for ``multiverse doctor`` (APPTAINER-ROLLOUT-PLAN-v2 §8).

Static facts need no image; with a SIF, the engine's own enforceability probe
runs too (network isolation / memory limit / GPU), so doctor reports exactly
what a run will enforce — strict mode refuses what is unenforceable.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..apptainer.probe import _cgroup_memory_delegated, _setuid, probe


def apptainer_facts(state_root: Path, *, sif: Optional[Path] = None,
                    which: Callable[[str], Optional[str]] = shutil.which,
                    prober: Callable[..., Any] = probe) -> Dict[str, Any]:
    binary = which("apptainer") or which("singularity")
    facts: Dict[str, Any] = {"binary": binary}
    if not binary:
        return facts
    import subprocess

    try:
        facts["version"] = subprocess.run([binary, "version"], capture_output=True, text=True,
                                          timeout=30).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        facts["version"] = None
    facts["setuid"] = _setuid(binary, subprocess.run)
    facts["cgroup_memory_delegated"] = _cgroup_memory_delegated()
    facts["sif_mount"] = ("loop" if Path("/dev/loop-control").exists() else
                          "squashfuse" if which("squashfuse") or which("squashfuse_ll") else None)
    cache = Path(state_root) / "apptainer" / "cache"
    try:
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache):
            pass
        facts["cache_writable"] = str(cache)
    except OSError:
        facts["cache_writable"] = None
    facts["gpu_driver"] = bool(which("nvidia-smi"))
    if sif is not None:
        caps = prober(Path(sif), binary=binary)
        facts["enforced"] = {"network_isolation": caps.network_isolation,
                             "mem_limit": caps.mem_limit, "gpu": caps.gpu}
    return facts


def apptainer_section_rows(facts: Dict[str, Any], *, required: bool) -> tuple:
    """(status, rows, summary) with status one of ok / warning / blocked."""
    rows: List[Dict[str, Any]] = [{"check": k, "value": v} for k, v in facts.items()]
    if not facts.get("binary"):
        return ("blocked" if required else "warning", rows, "apptainer/singularity not on PATH")
    problems = []
    if not facts.get("sif_mount"):
        problems.append("no loop devices or squashfuse: SIFs cannot be mounted")
    if not facts.get("cache_writable"):
        problems.append("apptainer cache dir is not writable")
    enforced = facts.get("enforced")
    if enforced is not None and not enforced["network_isolation"]:
        problems.append("network isolation unenforceable: strict runs are refused, "
                        "degraded runs are stamped")
    if enforced is not None and not enforced["mem_limit"]:
        problems.append("memory limits not enforced (no cgroup delegation): never claimed")
    if enforced is None:
        problems.append("isolation not probed: pass --apptainer-sif <image.sif>")
    blocked = not facts.get("sif_mount") or not facts.get("cache_writable")
    status = "blocked" if blocked and required else ("warning" if problems else "ok")
    return status, rows, "; ".join(problems) or f"ready ({facts.get('version')})"

