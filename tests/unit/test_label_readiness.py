"""Tests for the plan-time batch/cell-type key warnings (issue #34).

Pure, dependency-free logic: given a dataset's configured keys (and optionally
its obs columns), which early warnings should the CLI pre-flight and the GUI
surface before launch. This is the signal that replaces the old silent
random-label behaviour.
"""

from __future__ import annotations

import pytest

from multiverse.evaluation.label_readiness import label_key_warnings

pytestmark = pytest.mark.control_plane


def test_both_keys_provided_no_obs_yields_nothing() -> None:
    assert label_key_warnings(
        dataset_name="ds", batch_key="batch", cell_type_key="cell_type"
    ) == []


def test_missing_batch_key_is_warned() -> None:
    out = label_key_warnings(dataset_name="ds", batch_key=None, cell_type_key="ct")
    assert len(out) == 1
    assert "no batch key configured" in out[0]
    assert "batch-correction" in out[0]
    assert "N/A" in out[0]
    assert "'ds'" in out[0]


def test_missing_cell_type_key_is_warned() -> None:
    out = label_key_warnings(dataset_name="ds", batch_key="b", cell_type_key="")
    assert len(out) == 1
    assert "no cell-type key configured" in out[0]
    assert "bio-conservation" in out[0]


def test_both_missing_reports_cell_type_first_then_batch() -> None:
    out = label_key_warnings(dataset_name="ds", batch_key=None, cell_type_key=None)
    assert len(out) == 2
    assert "cell-type" in out[0]
    assert "batch" in out[1]


def test_provided_but_absent_from_obs_when_columns_known() -> None:
    out = label_key_warnings(
        dataset_name="ds",
        batch_key="batch",
        cell_type_key="cell_type",
        obs_columns={"other"},
    )
    assert any("batch key 'batch' not found" in w for w in out)
    assert any("cell-type key 'cell_type' not found" in w for w in out)


def test_present_keys_with_columns_and_enough_batches_is_clean() -> None:
    out = label_key_warnings(
        dataset_name="ds",
        batch_key="batch",
        cell_type_key="cell_type",
        obs_columns={"batch", "cell_type"},
        batch_n_distinct=3,
    )
    assert out == []


def test_single_batch_value_is_degenerate() -> None:
    out = label_key_warnings(
        dataset_name="ds",
        batch_key="batch",
        cell_type_key="cell_type",
        obs_columns={"batch", "cell_type"},
        batch_n_distinct=1,
    )
    assert len(out) == 1
    assert "only 1 distinct value" in out[0]
    assert "batch-correction" in out[0]


def test_messages_never_contain_underscore_key_token() -> None:
    # Guards the CLI preflight test that asserts no 'cell_type_key' substring
    # leaks into warnings when the key is actually present.
    out = label_key_warnings(dataset_name="ds", batch_key=None, cell_type_key=None)
    assert not any("cell_type_key" in w for w in out)
    assert not any("batch_key" in w for w in out)
