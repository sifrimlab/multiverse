"""Thread-safe access to the MLflow Python SDK.

MLflow 3.x performs a large import graph on first load. Concurrent imports
from Streamlit worker threads (fragments, ``@st.cache_data``) can leave the
package partially initialized and raise circular-import errors. All host-side
code should obtain the module or client through this module.
"""

from __future__ import annotations

import importlib
import threading
from typing import Any, Optional

_lock = threading.Lock()
_mlflow: Optional[Any] = None


def import_mlflow() -> Any:
    """Return the fully initialized ``mlflow`` module."""
    global _mlflow
    if _mlflow is not None:
        return _mlflow
    with _lock:
        if _mlflow is None:
            _mlflow = importlib.import_module("mlflow")
        return _mlflow


def get_mlflow_client(*, tracking_uri: str | None = None) -> Any:
    """Return an ``MlflowClient``, optionally bound to *tracking_uri*."""
    mlflow = import_mlflow()
    if tracking_uri is None:
        return mlflow.tracking.MlflowClient()
    return mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)


ARTIFACTS_ENV = "MULTIVERSE_MLFLOW_ARTIFACTS"


def default_artifact_location(tracking_uri: str | None) -> Optional[str]:
    """Where a new experiment keeps its artifacts, or None for MLflow's choice.

    MLflow's own default for a database store is ``./mlruns`` in the current
    directory, which put bundles into whatever checkout ran the sync. So:
    ``$MULTIVERSE_MLFLOW_ARTIFACTS`` when set, else ``artifacts/`` next to a
    ``sqlite:///`` database. A tracking server chooses for itself (None)."""
    import os
    from pathlib import Path

    env = os.environ.get(ARTIFACTS_ENV)
    if env:
        return Path(env).expanduser().resolve().as_uri()
    if tracking_uri and tracking_uri.startswith("sqlite:///"):
        db = Path(tracking_uri[len("sqlite:///"):]).expanduser()
        return (db.resolve().parent / "artifacts").as_uri()
    return None


def ensure_experiment(mlflow: Any, name: str, tracking_uri: str | None = None) -> str:
    """Make ``name`` the active experiment, creating it (with
    :func:`default_artifact_location`) when it does not exist; its id."""
    uri = tracking_uri or mlflow.get_tracking_uri()
    experiment = mlflow.get_experiment_by_name(name)
    if experiment is None:
        experiment_id = mlflow.create_experiment(
            name, artifact_location=default_artifact_location(uri))
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(experiment_id=experiment_id)
    return experiment_id
