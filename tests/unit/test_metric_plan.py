"""Tests for the scIB metric-family planner (issues #34 / #42).

Pure, dependency-free logic: which metric families are applicable given the
batch / cell-type keys actually present in a dataset's ``.obs``. This is the
decision that replaces the old "fabricate random labels" hack, so it is worth
pinning precisely.
"""

from __future__ import annotations

import pytest

from multiverse.evaluation.metric_plan import (MIN_DISTINCT_GROUPS,
                                               plan_scib_metrics)

pytestmark = pytest.mark.control_plane


def _plan(**kw):
    base = dict(
        batch_key="batch",
        label_key="cell_type",
        has_batch_key=True,
        batch_n_distinct=3,
        has_label_key=True,
        label_n_distinct=5,
    )
    base.update(kw)
    return plan_scib_metrics(**base)


def test_both_keys_valid_runs_everything() -> None:
    plan = _plan()
    assert plan.run_bio_conservation is True
    assert plan.run_batch_correction is True
    assert plan.any_runnable is True
    assert plan.batch_reason is None
    assert plan.label_reason is None
    assert plan.na_families == []
    assert plan.na_reason == ""


def test_missing_batch_key_skips_only_batch() -> None:
    plan = _plan(has_batch_key=False, batch_n_distinct=0)
    assert plan.run_bio_conservation is True
    assert plan.run_batch_correction is False
    assert plan.any_runnable is True
    assert "batch" in plan.batch_reason
    assert "not present" in plan.batch_reason
    assert plan.label_reason is None
    assert plan.na_families == ["batch_correction"]


def test_single_valued_batch_is_degenerate() -> None:
    plan = _plan(batch_n_distinct=1)
    assert plan.run_batch_correction is False
    assert "distinct" in plan.batch_reason
    # bio-conservation still runs on the valid label key.
    assert plan.run_bio_conservation is True


def test_missing_label_disables_all_families() -> None:
    # Bio needs a label; batch metrics here also depend on labels, so a missing
    # label makes the whole benchmark N/A.
    plan = _plan(has_label_key=False, label_n_distinct=0)
    assert plan.run_bio_conservation is False
    assert plan.run_batch_correction is False
    assert plan.any_runnable is False
    assert "cell-type" in plan.label_reason
    assert set(plan.na_families) == {"bio_conservation", "batch_correction"}
    assert plan.label_reason in plan.na_reason


def test_single_valued_label_disables_all_families() -> None:
    plan = _plan(label_n_distinct=1)
    assert plan.any_runnable is False
    assert f"{MIN_DISTINCT_GROUPS}" in plan.label_reason


def test_both_missing_reports_both_reasons() -> None:
    plan = _plan(
        has_batch_key=False, batch_n_distinct=0,
        has_label_key=False, label_n_distinct=0,
    )
    assert plan.any_runnable is False
    assert plan.batch_reason and plan.label_reason
    # na_reason concatenates label then batch, both present.
    assert plan.label_reason in plan.na_reason
    assert plan.batch_reason in plan.na_reason


def test_reasons_name_the_offending_key() -> None:
    plan = _plan(
        batch_key="donor", has_batch_key=False, batch_n_distinct=0,
        label_key="ct", has_label_key=False, label_n_distinct=0,
    )
    assert "'donor'" in plan.batch_reason
    assert "'ct'" in plan.label_reason
