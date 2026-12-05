"""One-shot, idempotent import of both legacy registries into the catalog log.

Reads ``asset_registry.db`` and ``multiverse_state.db`` directly with sqlite3
(never importing the frozen registry modules). On conflict the asset
registry — today's declared canonical store — wins, and every conflict is
reported. Re-running appends nothing when the catalog already matches.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .log import CatalogLog, CatalogState, apply

PKG_ROOT = Path(__file__).resolve().parents[2]


def _rows(db: Path, table: str) -> List[Dict[str, Any]]:
    if not db.is_file():
        return []
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone():
            return []
        return [dict(r) for r in conn.execute(f"SELECT * FROM {table}")]
    finally:
        conn.close()


def _json_list(v: Any) -> Tuple[str, ...]:
    try:
        return tuple(json.loads(v)) if v else ()
    except (TypeError, ValueError):
        return (str(v),)


def _schema_properties(schema_path: Optional[str]) -> Dict[str, Any]:
    if not schema_path:
        return {}
    for cand in (Path(schema_path), PKG_ROOT / schema_path):
        if cand.is_file():
            props = json.loads(cand.read_text()).get("properties", {})
            return props if isinstance(props, dict) else {}
    return {}


def hyperparameter_types(schema_path: Optional[str]) -> Dict[str, str]:
    """``{param: json-schema type}`` from a model's hyperparameter schema."""
    return {k: v["type"] for k, v in _schema_properties(schema_path).items()
            if isinstance(v, dict) and isinstance(v.get("type"), str)}


def hyperparameter_defaults(schema_path: Optional[str]) -> Dict[str, Any]:
    """``{param: default}`` for every parameter the schema gives a default."""
    return {k: v["default"] for k, v in _schema_properties(schema_path).items()
            if isinstance(v, dict) and "default" in v}


def _manifest_field(manifest_path: Optional[str], key: str) -> Optional[str]:
    """Read one scalar from a model.yaml (contract_version lives only there)."""
    import yaml

    for cand in (Path(manifest_path or ""), PKG_ROOT / (manifest_path or "")):
        if manifest_path and cand.is_file():
            value = (yaml.safe_load(cand.read_text()) or {}).get(key)
            return str(value) if value is not None else None
    return None


def _dataset(r: Dict[str, Any]) -> Dict[str, Any]:
    out = {
        "slug": r.get("slug") or r["name"], "name": r["name"], "path": r["path"],
        "omics": list(_json_list(r.get("omics_available"))),
        "batch_key": r.get("batch_key"), "cell_type_key": r.get("cell_type_key"),
        "manifest_path": r.get("manifest_path"), "manifest_hash": r.get("manifest_hash"),
        "status": "READY" if r.get("status") == "READY" else "REMOVED",
    }
    return {k: v for k, v in out.items() if v is not None}


def _model(r: Dict[str, Any]) -> Dict[str, Any]:
    out = {
        "slug": r["slug"], "version": r["version"], "name": r.get("name"),
        "image": r.get("docker_image"), "image_digest": r.get("image_digest"),
        "sif_path": r.get("sif_path"),
        # A SIF registered by path has no derivation evidence (ADR 0002).
        "sif_degraded": bool(r.get("sif_path")) and not r.get("image_digest"),
        "supported_omics": list(_json_list(r.get("supported_omics"))),
        "manifest_path": r.get("manifest_path"), "manifest_hash": r.get("manifest_hash"),
        "hyperparameters_schema": r.get("hyperparameters_schema"),
        "hyperparameter_types": hyperparameter_types(r.get("hyperparameters_schema")),
        "contract_version": _manifest_field(r.get("manifest_path"), "contract_version"),
        "contract_status": _manifest_field(r.get("manifest_path"), "contract_status"),
        "gpu_required": bool(r.get("gpu_required") or 0),
        "active": (r.get("status") or "ACTIVE") == "ACTIVE",
    }
    return {k: v for k, v in out.items() if v is not None}


def _merge(primary: List[Dict], secondary: List[Dict], key, label: str,
           conflicts: List[str]) -> List[Dict]:
    merged = {key(r): r for r in secondary}
    for r in primary:
        k = key(r)
        if k in merged and merged[k] != r:
            diff = sorted(f for f in set(r) | set(merged[k]) if r.get(f) != merged[k].get(f))
            conflicts.append(f"{label} {k}: asset_registry wins on {', '.join(diff)}")
        merged[k] = r
    return list(merged.values())


def import_legacy(log: CatalogLog, *, asset_db: Path, state_db: Path,
                  dry_run: bool = False) -> Dict[str, Any]:
    """Import both registries. Returns ``{"appended": [...], "conflicts": [...]}``."""
    conflicts: List[str] = []
    datasets = _merge([_dataset(r) for r in _rows(asset_db, "datasets")],
                      [_dataset(r) for r in _rows(state_db, "datasets")],
                      lambda r: r["slug"], "dataset", conflicts)
    models = _merge([_model(r) for r in _rows(asset_db, "models")],
                    [_model(r) for r in _rows(state_db, "models")],
                    lambda r: (r["slug"], r["version"]), "model", conflicts)
    current = log.state()
    sim = CatalogState(datasets=dict(current.datasets), models=dict(current.models))
    appended: List[str] = []

    def emit(kind: str, data: Dict[str, Any], label: str) -> None:
        appended.append(f"{kind} {label}")
        apply(sim, {"kind": kind, "data": data, "hash": None, "seq": -1})
        if not dry_run:
            log.append(kind, data)

    def changes(kind: str, data: Dict[str, Any]) -> bool:
        """Would folding this event change the catalog?"""
        scratch = CatalogState(datasets=dict(sim.datasets), models=dict(sim.models))
        apply(scratch, {"kind": kind, "data": data, "hash": None, "seq": -1})
        return scratch.datasets != sim.datasets or scratch.models != sim.models

    # Status/active travel inside the registration event, so one event per
    # record and a re-run over unchanged registries appends nothing.
    for d in sorted(datasets, key=lambda r: r["slug"]):
        if changes("dataset_registered", d):
            emit("dataset_registered", d, d["slug"])
    for m in sorted(models, key=lambda r: (r["slug"], r["version"])):
        if changes("model_registered", m):
            emit("model_registered", m, f"{m['slug']}@{m['version']}")
    return {"appended": appended, "conflicts": conflicts}
