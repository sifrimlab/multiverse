"""Evaluation aggregation / results-table tests (issue #40 cluster).

The old single-function ``multiverse.evaluate.aggregate_results`` aggregator was
replaced by the per-member cohort model (``evaluate_cohort`` writing per-member
result files, ``build_evaluation_report`` + ``report_to_table_rows`` deriving the
launch-level table). This file was left importing the removed symbol and could
no longer be collected; it is retargeted here to the current API.

The added coverage is deliberately the "only a model is passed" scenario from
issue #40: a single-member report must still produce a populated table row, so
an empty scIB *table* in the GUI is attributable to scIB's own single-embedding
ranking plot — not to the data-layer aggregation, which is exercised here.
Host-safe: no scientific stack required.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from multiverse.evaluation.result import (EVAL_STATUS_DONE,
                                          EVAL_STATUS_EVALUATION_FAILED,
                                          MemberResult,
                                          build_evaluation_report,
                                          evaluations_dir, load_member_results,
                                          report_to_table_rows,
                                          write_member_result)
from multiverse.tracking import sanitize_nan_inf

LID = "abc_docker_seed42_20260607T000000_deadbe"


def _member(mid, dataset="ds1", model="pca"):
    return {
        "member_id": mid,
        "dataset_slug": dataset,
        "dataset_name": dataset,
        "model_slug": model,
        "source": "submitted",
        "artifact_dir": f"/art/{mid}",
    }


def _cohort(members):
    return {
        "launch_id": LID,
        "manifest_hash": "abc12345",
        "backend": "docker",
        "seed": 42,
        "experiment_name": "exp",
        "created_at": "2026-06-07T00:00:00Z",
        "members": members,
    }


def _report(members, results):
    members_with_status = [
        {**m, "readiness_status": "ready", "readiness_reason": ""} for m in members
    ]
    return build_evaluation_report(
        cohort=_cohort(members),
        members_with_status=members_with_status,
        member_results=results,
    )


# --- NaN/Inf sanitization (unchanged behaviour) -----------------------------


def test_nan_sanitizer_replaces_with_none():
    assert sanitize_nan_inf({"x": float("nan"), "y": [float("inf")]}) == {
        "x": None,
        "y": [None],
    }


def test_sanitized_metrics_survive_member_result_round_trip(tmp_path):
    """A member's sanitized metrics round-trip through the result file as valid
    JSON (the modern replacement for the old aggregate-then-load NaN test)."""
    metrics = {"evaluation": sanitize_nan_inf({"ARI": float("nan"), "NMI": 0.9})}
    write_member_result(
        output_dir=tmp_path,
        launch_id=LID,
        result=MemberResult(member_id="m1", status=EVAL_STATUS_DONE, metrics=metrics),
    )
    on_disk = (evaluations_dir(tmp_path, LID) / "m1.json").read_text(encoding="utf-8")
    # NaN would be invalid JSON; sanitization made it null.
    assert json.loads(on_disk)["metrics"]["evaluation"]["ARI"] is None
    loaded = load_member_results(tmp_path, LID)
    assert loaded[0].metrics["evaluation"]["NMI"] == 0.9


# --- failure isolation (was aggregate_results; now load_member_results) ------


def test_malformed_member_result_is_isolated(tmp_path):
    """A corrupt ``<member>.json`` is skipped, not fatal — good members load.

    The current analog of the old "malformed metrics isolates failure" test.
    """
    write_member_result(
        output_dir=tmp_path,
        launch_id=LID,
        result=MemberResult(
            member_id="good",
            status=EVAL_STATUS_DONE,
            metrics={"evaluation": {"ARI": 0.7}},
        ),
    )
    (evaluations_dir(tmp_path, LID) / "bad.json").write_text("{bad", encoding="utf-8")

    loaded = load_member_results(tmp_path, LID)
    assert [m.member_id for m in loaded] == ["good"]
    assert loaded[0].metrics["evaluation"]["ARI"] == 0.7


# --- issue #40: a single model must not yield an empty data-layer table ------


def test_single_model_report_row_is_populated(tmp_path):
    """"Only a model is passed": one member with metrics → one populated row.

    Guards that the aggregation/table layer is NOT the source of the empty-table
    symptom in issue #40 (that is scIB's single-embedding ranking plot).
    """
    members = [_member("m1")]
    results = [
        MemberResult(
            member_id="m1",
            status=EVAL_STATUS_DONE,
            metrics={"evaluation": {"ARI": 0.81, "NMI": 0.77}},
        )
    ]
    rows = report_to_table_rows(_report(members, results))
    assert len(rows) == 1
    assert rows[0]["Model"] == "pca"
    assert rows[0]["Status"] == "done"
    # The metric columns are present — the table is not empty for a lone model.
    assert rows[0]["ARI"] == 0.81
    assert rows[0]["NMI"] == 0.77


def test_single_model_without_metrics_still_shows_status_row(tmp_path):
    """A lone failed member still appears (status/reason), so the table is never
    silently blank — the user sees why there are no scores."""
    members = [_member("m1")]
    results = [
        MemberResult(
            member_id="m1",
            status=EVAL_STATUS_EVALUATION_FAILED,
            reason="scIB produced no metrics for this member",
        )
    ]
    rows = report_to_table_rows(_report(members, results))
    assert len(rows) == 1
    assert rows[0]["Status"] == "evaluation_failed"
    assert "scIB produced no metrics" in rows[0]["Reason"]
    assert "ARI" not in rows[0]


# --- issue #40 root-cause guard ---------------------------------------------


def test_evaluate_uses_min_max_scale_false():
    """Regression guard for issue #40 — the actual fix for the empty scIB table.

    scib-metrics' default ``min_max_scale=True`` min-max-normalizes each metric
    across the embeddings being compared. With a single embedding ("only a model
    is passed") min == max, so every normalized value is 0/0 → NaN and the
    rendered table/plot is empty. Both the results table and the plot must be
    computed with ``min_max_scale=False`` so a lone model still shows its raw
    scores.
    """
    src = (
        Path(__file__).resolve().parents[2] / "multiverse" / "evaluate.py"
    ).read_text(encoding="utf-8")
    assert re.search(r"get_results\(\s*min_max_scale\s*=\s*False", src), (
        "evaluate_models must call get_results(min_max_scale=False) (issue #40)"
    )
    assert re.search(r"plot_results_table\(\s*min_max_scale\s*=\s*False", src), (
        "evaluate_models must call plot_results_table(min_max_scale=False) (issue #40)"
    )
