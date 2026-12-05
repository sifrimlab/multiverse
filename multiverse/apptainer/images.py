"""SIF materialization from a pinned OCI digest (ADR 0002 / PLAN v2 §5.1).

The SIF cache is keyed by the **source OCI digest**
(``<state_root>/apptainer/sif/<hex>.sif``): the key is deterministic even
though SIF bytes are not. The SIF's own sha256 is recorded as a runtime
witness only, never as a reproducibility key (D5).

A bare local ``.sif`` path is accepted but carries no source digest, so the
executor records it as a non-strict-acceptable identity (degraded).
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

_PINNED_RE = re.compile(r"^(?:docker://)?(?P<name>[^@\s]+)@(?P<digest>sha256:[0-9a-f]{64})$")

Runner = Callable[..., "subprocess.CompletedProcess[str]"]


@dataclass(frozen=True)
class SifRef:
    path: Path
    sif_sha256: str
    source_digest: Optional[str]  # None => degraded (no derivation evidence)


class ImageResolutionError(RuntimeError):
    pass


def compute_sif_digest(sif_path: Path) -> str:
    """``sha256:<hex>`` of a SIF file (runtime witness)."""
    h = hashlib.sha256()
    with Path(sif_path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return f"sha256:{h.hexdigest()}"


def parse_pinned(ref: str) -> Optional[tuple[str, str]]:
    """``(name, sha256:digest)`` for ``[docker://]name@sha256:<hex>``, else None."""
    m = _PINNED_RE.match(ref.strip())
    return (m.group("name"), m.group("digest")) if m else None


def apptainer_env(state_root: Path) -> dict:
    """Controlled cache/tmp dirs — never ``$HOME`` (home quota is the #1 HPC failure)."""
    base = Path(state_root) / "apptainer"
    env = dict(os.environ)
    for var, sub in (("APPTAINER_CACHEDIR", "cache"), ("APPTAINER_TMPDIR", "tmp")):
        (base / sub).mkdir(parents=True, exist_ok=True)
        env[var] = str(base / sub)
    return env


def materialize_sif(
    image: str,
    *,
    state_root: Path,
    binary: str = "apptainer",
    run: Runner = subprocess.run,
) -> SifRef:
    """Return a SIF for ``image``, pulling by digest into the cache if needed.

    ``image`` is either a pinned OCI reference (``name@sha256:...``,
    optionally ``docker://``-prefixed) or a path to an existing ``.sif``.
    Anything else (a bare tag) is refused: it is not reproducible.
    """
    pinned = parse_pinned(image)
    if pinned is None:
        local = Path(image).expanduser()
        if local.suffix == ".sif" and local.is_file():
            return SifRef(local.resolve(), compute_sif_digest(local), None)
        raise ImageResolutionError(
            f"apptainer image {image!r} is neither name@sha256:<digest> nor an "
            "existing .sif file; tags are not reproducible (ADR 0002)"
        )
    name, digest = pinned
    cache = Path(state_root) / "apptainer" / "sif"
    dest = cache / f"{digest.split(':', 1)[1]}.sif"
    if not dest.is_file():
        cache.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(f".sif.tmp.{os.getpid()}")
        cmd: Sequence[str] = [binary, "pull", "--force", str(tmp), f"docker://{name}@{digest}"]
        proc = run(list(cmd), capture_output=True, text=True, env=apptainer_env(state_root))
        if proc.returncode != 0 or not tmp.is_file():
            tmp.unlink(missing_ok=True)
            raise ImageResolutionError(
                f"apptainer pull failed ({proc.returncode}): {(proc.stderr or '').strip()[-500:]}"
            )
        os.replace(tmp, dest)
    return SifRef(dest, compute_sif_digest(dest), digest)
