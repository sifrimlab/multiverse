"""Platform provenance: the version and commit stamped into every bundle.

Stdlib only — the kernel, executors and simple mode all import this.
"""

from __future__ import annotations

import os
import subprocess
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import Optional


def platform_version() -> str:
    """Installed ``multiverse`` package version (``0+unknown`` if not installed)."""
    try:
        return metadata.version("multiverse")
    except metadata.PackageNotFoundError:
        return "0+unknown"


@lru_cache(maxsize=1)
def git_commit() -> Optional[str]:
    """Source commit of the running checkout.

    ``MULTIVERSE_GIT_COMMIT`` wins (set it when installing from a wheel or a
    container where no ``.git`` exists); otherwise ask git about the checkout
    this file lives in. A dirty tree is suffixed ``-dirty`` so a bundle never
    claims a clean commit it did not come from.
    """
    env = os.environ.get("MULTIVERSE_GIT_COMMIT")
    if env:
        return env
    here = Path(__file__).resolve().parent
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=here, capture_output=True,
            text=True, timeout=5, check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=here,
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    if not sha:
        return None
    return f"{sha}-dirty" if dirty else sha


PLATFORM_VERSION = platform_version()
