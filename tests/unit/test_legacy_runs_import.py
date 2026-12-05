"""R6: legacy run history imported as legacy_import, visible and clearly marked."""

from __future__ import annotations

import sqlite3

from multiverse import cli_entrypoints
from multiverse.index import open_index, rebuild_index
from multiverse.index.sqlite_index import INDEX_FILENAME
from multiverse.mvd import Kernel, KernelConfig
from multiverse.promotion import StoreLayout


def _legacy_state_db(path) -> None:
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE datasets (id INTEGER PRIMARY KEY, slug TEXT, name TEXT, path TEXT, "
                 "omics_available TEXT, batch_key TEXT, cell_type_key TEXT, manifest_path TEXT, "
                 "manifest_hash TEXT, status TEXT)")
    conn.execute("INSERT INTO datasets (id, slug, name, path, omics_available, status) "
                 "VALUES (1, 'pbmc', 'pbmc', '/d', '[\"rna\"]', 'READY')")
    conn.execute("CREATE TABLE runs (run_id INTEGER PRIMARY KEY AUTOINCREMENT, dataset_id INTEGER, "
                 "model_slug TEXT, model_version TEXT, model_name TEXT, status TEXT NOT NULL, "
                 "output_path TEXT, container_id TEXT, failure_reason TEXT, manifest_run_id TEXT, "
                 "params_hash TEXT)")
    conn.execute("CREATE TABLE run_metrics (run_id INTEGER, metric_name TEXT, metric_value REAL, "
                 "metric_kind TEXT)")
    conn.execute("INSERT INTO runs (dataset_id, model_slug, status, output_path) "
                 "VALUES (1, 'pca', 'SUCCESS', '/old/out1')")
    conn.execute("INSERT INTO runs (dataset_id, model_slug, status, failure_reason) "
                 "VALUES (1, 'mofa', 'FAILED', 'OOM')")
    conn.execute("INSERT INTO run_metrics VALUES (1, 'ari', 0.5, 'bio')")
    conn.commit()
    conn.close()


def test_migrate_imports_runs_idempotently_and_rebuild_lists_them(tmp_path, capsys) -> None:
    _legacy_state_db(tmp_path / "multiverse_state.db")
    root = ["--state-root", str(tmp_path)]
    assert cli_entrypoints.main(["migrate", "--dry-run", *root]) == 0
    assert "legacy runs: 2 would be imported" in capsys.readouterr().out
    assert cli_entrypoints.main(["migrate", *root]) == 0
    assert "legacy runs: 2 imported" in capsys.readouterr().out
    assert cli_entrypoints.main(["migrate", *root]) == 0
    assert "legacy runs: 0 imported as legacy_import (2 already imported)" in capsys.readouterr().out

    kroot = tmp_path / "kernel"  # never the legacy DB's file (same filename)
    assert sqlite3.connect(tmp_path / "multiverse_state.db").execute(
        "SELECT count(*) FROM runs").fetchone()[0] == 2  # legacy DB untouched
    index = open_index(kroot / INDEX_FILENAME)  # migrate already rebuilt it
    try:
        rows = {r["physical_attempt_id"]: r for r in index.list_runs()}
    finally:
        index.close()
    assert rows["legacy-1"]["primary_state"] == "LEGACY_SUCCESS"
    assert rows["legacy-2"]["primary_state"] == "LEGACY_FAILED"
    assert rows["legacy-2"]["failure_reason"] == "OOM"
    import json
    opts = json.loads(rows["legacy-1"]["options_json"])
    assert opts["legacy_import"] is True and opts["metrics"] == {"ari": 0.5}
    assert opts["dataset_slug"] == "pbmc" and rows["legacy-1"]["artifact_dir"] == "/old/out1"

    # The kernel's replay ignores them: they never become kernel runs.
    kernel = Kernel(KernelConfig(state_root=kroot))
    kernel.replay_from_journal()
    import asyncio
    assert asyncio.run(kernel.list_runs()) == []
