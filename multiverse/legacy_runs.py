"""Import pre-kernel run history into the journal (APP-LAYER-REDESIGN §3.6, R6).

Each row of the legacy ``runs`` table (plus its ``run_metrics``) becomes one
``LEGACY_IMPORT`` journal record with physical attempt id ``legacy-<run_id>``.
The index projects them as ``LEGACY_<status>`` — visible in Results, clearly
marked, never masquerading as kernel-produced runs. Idempotent: run ids
already imported are skipped. Reads the legacy DB read-only.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Dict, List

from .artifact import BootContext
from .journal import JournalKind, JournalLayout, JournalReader, JournalWriter
from .version import PLATFORM_VERSION


def legacy_runs(state_db: Path) -> List[Dict[str, Any]]:
    if not Path(state_db).is_file():
        return []
    conn = sqlite3.connect(f"file:{state_db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "runs" not in tables:
            return []
        runs = [dict(r) for r in conn.execute("SELECT * FROM runs ORDER BY run_id")]
        slugs = ({r["id"]: r["slug"] or r["name"] for r in conn.execute("SELECT id, slug, name FROM datasets")}
                 if "datasets" in tables else {})
        metrics: Dict[int, Dict[str, Any]] = {}
        if "run_metrics" in tables:
            for m in conn.execute("SELECT run_id, metric_name, metric_value, metric_kind FROM run_metrics"):
                metrics.setdefault(m["run_id"], {})[m["metric_name"]] = m["metric_value"]
    finally:
        conn.close()
    for r in runs:
        r["dataset_slug"] = slugs.get(r.get("dataset_id"))
        r["metrics"] = metrics.get(r["run_id"], {})
    return runs


def import_runs(state_root: Path, state_db: Path, *, dry_run: bool = False) -> Dict[str, int]:
    layout = JournalLayout.at(Path(state_root) / "journal")
    done = set()
    if layout.root.exists():
        done = {r.physical_attempt_id for r in JournalReader(layout).replay().records
                if r.kind is JournalKind.LEGACY_IMPORT}
    todo = [r for r in legacy_runs(state_db) if f"legacy-{r['run_id']}" not in done]
    if dry_run or not todo:
        return {"imported": 0, "would_import": len(todo) if dry_run else 0, "already": len(done)}
    boot = BootContext.new(mvd_version=PLATFORM_VERSION)
    writer = JournalWriter(layout.ensure(), boot_id=boot.boot_id)
    try:
        for r in todo:
            writer.append(
                JournalKind.LEGACY_IMPORT,
                physical_attempt_id=f"legacy-{r['run_id']}",
                payload={
                    "legacy_run_id": r["run_id"], "status": r.get("status"),
                    "dataset_slug": r.get("dataset_slug"),
                    "model_slug": r.get("model_slug") or r.get("model_name"),
                    "model_version": r.get("model_version"), "output_path": r.get("output_path"),
                    "failure_reason": r.get("failure_reason"), "params_hash": r.get("params_hash"),
                    "metrics": r["metrics"],
                    "provenance": "degraded: imported from the pre-kernel runs table",
                },
            )
        writer.commit()
    finally:
        writer.close()
    return {"imported": len(todo), "would_import": 0, "already": len(done)}
