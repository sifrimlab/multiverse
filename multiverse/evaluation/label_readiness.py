"""Early, plan-time warnings about missing batch / cell-type keys (issue #34).

Many evaluation metrics need a batch key (batch-correction metrics) or a
cell-type/label key (bio-conservation metrics). When those keys are not
configured for a dataset — or are configured but absent/degenerate in the
data — the corresponding metrics cannot be computed and are reported N/A (see
:mod:`multiverse.evaluation.metric_plan`). Historically this was handled
silently (the evaluator fabricated random labels), so the user had no signal
until after evaluation.

This module turns the keys, and optionally the dataset's obs columns, into
human-readable warnings so both the CLI pre-flight and the GUI can warn
*before* launch. It is pure and dependency-free (no h5py / anndata), so callers
pass in any obs information they have already peeked and the logic stays
trivially unit-testable.
"""

from __future__ import annotations

from typing import List, Optional, Set

BIO_METRICS_LABEL = "bio-conservation (cell-type) metrics"
BATCH_METRICS_LABEL = "batch-correction metrics"


def label_key_warnings(
    *,
    dataset_name: str,
    batch_key: Optional[str],
    cell_type_key: Optional[str],
    obs_columns: Optional[Set[str]] = None,
    batch_n_distinct: Optional[int] = None,
) -> List[str]:
    """Return early warnings about the batch / cell-type keys of one dataset.

    Args:
        dataset_name: Human-readable dataset name used in the message.
        batch_key: Configured batch key, or ``None``/empty if not provided.
        cell_type_key: Configured cell-type/label key, or ``None``/empty if not
            provided.
        obs_columns: The dataset's obs column names, when already peeked. When
            supplied, a configured key absent from the columns yields a "not
            found" warning. When ``None`` (the GUI plan-time case, which does
            not open the file) only "not provided" gaps are reported.
        batch_n_distinct: Distinct batch values, when known. A value below 2
            makes batch correction degenerate and is warned about.

    Returns:
        Zero or more human-readable warning strings (cell-type first, then
        batch). Never raises.
    """
    out: List[str] = []

    # Cell-type / label key → bio-conservation metrics.
    if not cell_type_key:
        out.append(
            f"dataset '{dataset_name}': no cell-type key configured — "
            f"{BIO_METRICS_LABEL} will be reported N/A"
        )
    elif obs_columns is not None and cell_type_key not in obs_columns:
        out.append(
            f"dataset '{dataset_name}': cell-type key '{cell_type_key}' not found "
            f"in .obs — {BIO_METRICS_LABEL} will be reported N/A"
        )

    # Batch key → batch-correction metrics.
    if not batch_key:
        out.append(
            f"dataset '{dataset_name}': no batch key configured — "
            f"{BATCH_METRICS_LABEL} will be reported N/A"
        )
    elif obs_columns is not None and batch_key not in obs_columns:
        out.append(
            f"dataset '{dataset_name}': batch key '{batch_key}' not found in .obs "
            f"— {BATCH_METRICS_LABEL} will be reported N/A"
        )
    elif batch_n_distinct is not None and batch_n_distinct < 2:
        out.append(
            f"dataset '{dataset_name}': only 1 distinct value for batch key "
            f"'{batch_key}' — {BATCH_METRICS_LABEL} will be reported N/A"
        )

    return out
