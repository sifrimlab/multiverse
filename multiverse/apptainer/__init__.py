"""Apptainer execution as a ContainerEngine (APPTAINER-ROLLOUT-PLAN-v2).

* :class:`LocalApptainerEngine` — bare local Apptainer, the reproducibility
  reference implementation.
* :class:`InMemoryApptainerEngine` — deterministic fake for tests.
* :func:`materialize_sif` — SIF from a pinned OCI digest (ADR 0002).

This package MUST NOT import ``multiverse.mvd``; it is wired in only at the
composition root (``multiverse.app.compose``).
"""

from __future__ import annotations

from .engine import LocalApptainerEngine
from .fake import InMemoryApptainerEngine
from .images import SifRef, compute_sif_digest, materialize_sif
from .registry import RunEntry, RunRegistry

__all__ = [
    "InMemoryApptainerEngine",
    "LocalApptainerEngine",
    "RunEntry",
    "RunRegistry",
    "SifRef",
    "compute_sif_digest",
    "materialize_sif",
]
