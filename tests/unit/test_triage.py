"""M3 failure triage: deterministic classes from recorded facts."""

from __future__ import annotations

import pytest

from multiverse.app.triage import classify, triage


@pytest.mark.parametrize("reason,cls", [
    ("container OOM_KILLED", "resource_kill"),
    ("container exited 137", "resource_kill"),
    ("validator refused: EMBEDDING_ROW_MISMATCH", "contract_violation"),
    ("dual-digest invariant violation: built_from mismatch", "contract_violation"),
    ("refused to launch with non-strict-acceptable image identity 'unverified_local'", "refused"),
    ("MvdDockerExecutor options error: missing option 'model_image'", "refused"),
    ("executor crashed: EnforceabilityError: strict mode requires network isolation", "infrastructure"),
    ("broker refused admission: need 8589934592 bytes RAM", "infrastructure"),
    ("container did not exit within 86400 polls", "infrastructure"),
    ("container exited 1", "model_error"),
    ("something new", "unknown"),
])
def test_classify(reason, cls) -> None:
    assert classify(reason) == cls


def test_model_error_carries_log_tail(tmp_path) -> None:
    (tmp_path / "container.log").write_text("\n".join(f"line {i}" for i in range(30)) +
                                            "\nValueError: bad n_components\n")
    t = triage({"primary_state": "FAILED", "failure_reason": "container exited 1",
                "workspace_dir": str(tmp_path)})
    assert t.failure_class == "model_error" and t.log_tail[-1] == "ValueError: bad n_components"
    assert len(t.log_tail) == 15 and "see the log tail" in t.render()


def test_successes_and_crash_recovery() -> None:
    assert triage({"primary_state": "ARTIFACT_SUCCESS"}) is None
    t = triage({"primary_state": "RECOVERY_PENDING", "failure_reason": "promotion crashed"})
    assert t.failure_class == "infrastructure"


def test_lost_apptainer_run_is_infrastructure(tmp_path) -> None:
    from multiverse.apptainer.engine import LOST_MARKER

    (tmp_path / "container.log").write_text("training...\n" + LOST_MARKER + "\n")
    t = triage({"primary_state": "FAILED", "failure_reason": "container exited 1",
                "workspace_dir": str(tmp_path)})
    assert t.failure_class == "infrastructure"
