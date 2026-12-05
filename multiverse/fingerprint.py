"""Host environment fingerprint (architecture §8.2, SPEC-01 §7.3).

Records GPU model/driver/CUDA, CPU ISA level and thread pinning. The
fingerprint is *recorded* in every bundle; only the coarse
:func:`hardware_class` partitions cache/stratum keys.

Stdlib only. Every probe degrades to ``None`` rather than raising: a missing
``nvidia-smi`` means "no GPU visible", not a failed run.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")

# x86-64 micro-architecture levels by required /proc/cpuinfo flags.
_X86_LEVELS = (
    ("x86-64-v4", {"avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl"}),
    ("x86-64-v3", {"avx", "avx2", "bmi1", "bmi2", "f16c", "fma", "movbe", "xsave"}),
    ("x86-64-v2", {"cx16", "lahf_lm", "popcnt", "sse4_1", "sse4_2", "ssse3"}),
)


def cpu_isa_level(cpuinfo: Optional[str] = None) -> str:
    """ISA feature level BLAS dispatch branches on (e.g. ``x86-64-v3``)."""
    machine = platform.machine().lower()
    if machine not in {"x86_64", "amd64"}:
        return machine or "unknown"
    if cpuinfo is None:
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text(errors="replace")
        except OSError:
            return "x86-64"
    flags: set = set()
    for line in cpuinfo.splitlines():
        if line.startswith("flags"):
            flags = set(line.split(":", 1)[1].split())
            break
    for level, needed in _X86_LEVELS:
        if needed <= flags:
            return level
    return "x86-64"


def gpus() -> List[Dict[str, str]]:
    """``[{model, driver, uuid}]`` from nvidia-smi, or ``[]``."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    try:
        out = subprocess.run(
            [smi, "--query-gpu=name,driver_version,uuid", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    rows = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3:
            rows.append({"model": parts[0], "driver": parts[1], "uuid": parts[2]})
    return rows


def cuda_runtime() -> Optional[str]:
    """CUDA version the driver reports (``major.minor``), or None."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.run([smi], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    marker = "CUDA Version:"
    if marker in out:
        return out.split(marker, 1)[1].split()[0]
    return None


def host_fingerprint(gpu_requested: bool = False) -> Dict[str, Any]:
    """Full recorded fingerprint (never partitions keys by itself)."""
    devices = gpus() if gpu_requested else []
    return {
        "cpu": {
            "isa_level": cpu_isa_level(),
            "machine": platform.machine(),
            "processor": platform.processor() or None,
            "logical_cpus": os.cpu_count(),
        },
        "gpus": devices,
        "gpu_count": len(devices),
        "cuda_rt": cuda_runtime() if devices else None,
        "threads": {k: os.environ.get(k) for k in THREAD_VARS},
        "os": {"system": platform.system(), "release": platform.release()},
        "python": platform.python_version(),
    }


def hardware_class(fp: Dict[str, Any]) -> Dict[str, Any]:
    """SPEC-01 §7.3 hardware-class document derived from a fingerprint."""
    from .canonical import hardware_class as doc

    gpu = None
    if fp["gpus"] and fp.get("cuda_rt"):
        g = fp["gpus"][0]
        gpu = {"model": g["model"], "driver": g["driver"], "cuda_rt": fp["cuda_rt"]}
    return doc(
        isa_level=fp["cpu"]["isa_level"], gpu=gpu, gpu_count=fp["gpu_count"] if gpu else 0
    )
