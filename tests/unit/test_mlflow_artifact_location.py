"""New MLflow experiments never put artifacts in the current directory.

Real failure (2026-12-04): `maintain mlflow-sync` against a sqlite:/// store
wrote the bundle to ./mlruns inside the checkout (on a quota-limited disk).
"""

from __future__ import annotations

from pathlib import Path

from multiverse.mlflow_sdk import default_artifact_location, ensure_experiment


def test_sqlite_store_keeps_artifacts_next_to_the_db(tmp_path, monkeypatch):
    monkeypatch.delenv("MULTIVERSE_MLFLOW_ARTIFACTS", raising=False)
    db = tmp_path / "mlflow" / "mlflow.db"
    assert default_artifact_location(f"sqlite:///{db}") == (tmp_path / "mlflow" / "artifacts").as_uri()
    assert default_artifact_location("http://localhost:5000") is None  # the server decides


def test_env_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("MULTIVERSE_MLFLOW_ARTIFACTS", str(tmp_path / "arts"))
    assert default_artifact_location("http://x") == (tmp_path / "arts").as_uri()


class _FakeMlflow:
    def __init__(self, existing=None):
        self.existing = existing or {}
        self.created = []
        self.active = None

    def get_tracking_uri(self):
        return "sqlite:////data/m/mlflow.db"

    def get_experiment_by_name(self, name):
        eid = self.existing.get(name)
        return type("E", (), {"experiment_id": eid})() if eid else None

    def create_experiment(self, name, artifact_location=None):
        self.created.append((name, artifact_location))
        self.existing[name] = "7"
        return "7"

    def set_experiment(self, experiment_id=None):
        self.active = experiment_id


def test_ensure_experiment_creates_once_with_location(monkeypatch):
    monkeypatch.delenv("MULTIVERSE_MLFLOW_ARTIFACTS", raising=False)
    m = _FakeMlflow()
    assert ensure_experiment(m, "exp") == "7" and m.active == "7"
    assert m.created == [("exp", Path("/data/m/artifacts").as_uri())]
    assert ensure_experiment(m, "exp") == "7" and len(m.created) == 1
    old = _FakeMlflow(existing={"old": "3"})
    assert ensure_experiment(old, "old") == "3" and old.created == []
