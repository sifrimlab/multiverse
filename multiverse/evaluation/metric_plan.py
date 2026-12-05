"""Decide which scIB metric families apply given the available obs keys.

Issues #34 / #42: the evaluator historically fabricated *random* batch or
cell-type labels whenever the real ones were missing, purely so
``scib-metrics`` would not raise. That produces plausible-looking but
meaningless numbers — and, because the labels were random, non-reproducible
ones. The correct behaviour is to run a metric family only when the keys it
depends on are genuinely present, and to report the rest as **N/A** with a
reason the user can see.

This module holds that decision as a pure, dependency-free function so it is
unit-testable without ``anndata`` / ``scib-metrics``. :mod:`multiverse.evaluate`
consumes a :class:`MetricPlan` to configure the scIB ``Benchmarker`` and to
record why any family was skipped.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

MIN_DISTINCT_GROUPS = 2
"""A batch/label key must resolve to at least this many distinct groups for the
corresponding scIB metrics to be meaningful. A single group makes both batch
correction and label conservation degenerate."""


@dataclass(frozen=True)
class MetricPlan:
    """Which scIB metric families to run, and why any were skipped."""

    run_bio_conservation: bool
    run_batch_correction: bool
    batch_reason: Optional[str] = None
    label_reason: Optional[str] = None

    @property
    def any_runnable(self) -> bool:
        """True if at least one metric family can be computed meaningfully."""
        return self.run_bio_conservation or self.run_batch_correction

    @property
    def na_families(self) -> List[str]:
        """Names of the metric families reported N/A (skipped)."""
        out: List[str] = []
        if not self.run_bio_conservation:
            out.append("bio_conservation")
        if not self.run_batch_correction:
            out.append("batch_correction")
        return out

    @property
    def na_reason(self) -> str:
        """Human-readable summary of why families were skipped (may be empty)."""
        parts = [r for r in (self.label_reason, self.batch_reason) if r]
        return "; ".join(parts)


def _key_reason(kind: str, key: str, present: bool, n_distinct: int) -> Optional[str]:
    """Return why ``key`` is unusable for scIB, or ``None`` if it is fine."""
    if not present:
        return f"{kind} key '{key}' is not present in .obs"
    if n_distinct < MIN_DISTINCT_GROUPS:
        return (
            f"{kind} key '{key}' has fewer than {MIN_DISTINCT_GROUPS} distinct "
            f"values ({n_distinct})"
        )
    return None


def plan_scib_metrics(
    *,
    batch_key: str,
    label_key: str,
    has_batch_key: bool,
    batch_n_distinct: int,
    has_label_key: bool,
    label_n_distinct: int,
) -> MetricPlan:
    """Decide which scIB metric families are applicable.

    Bio-conservation metrics require a valid label (cell-type) key. Batch-
    correction metrics require a valid batch key *and* a valid label key,
    because several of them (e.g. kBET-per-label, graph connectivity) are
    computed per label. When a required key is absent or degenerate (fewer than
    :data:`MIN_DISTINCT_GROUPS` distinct groups) the family is marked
    non-runnable so its metrics are reported N/A rather than computed against
    fabricated labels.

    The gating is deliberately conservative — a whole family is skipped when any
    key it touches is invalid — because the exact per-metric key dependence
    varies across ``scib-metrics`` versions. Finer per-metric gating is a safe
    follow-up once validated against a pinned version.

    Args:
        batch_key: Name of the batch column expected in ``.obs``.
        label_key: Name of the cell-type/label column expected in ``.obs``.
        has_batch_key: Whether ``batch_key`` is a column of ``.obs``.
        batch_n_distinct: Distinct values in ``batch_key`` (0 if absent).
        has_label_key: Whether ``label_key`` is a column of ``.obs``.
        label_n_distinct: Distinct values in ``label_key`` (0 if absent).

    Returns:
        A :class:`MetricPlan` describing which families to run and the reason
        any were skipped.
    """
    label_reason = _key_reason(
        "cell-type", label_key, has_label_key, label_n_distinct
    )
    batch_reason = _key_reason("batch", batch_key, has_batch_key, batch_n_distinct)
    label_ok = label_reason is None
    batch_ok = batch_reason is None
    return MetricPlan(
        run_bio_conservation=label_ok,
        run_batch_correction=batch_ok and label_ok,
        batch_reason=batch_reason,
        label_reason=label_reason,
    )
