"""Registration writes the catalog event log directly (the only source of truth).

``multiverse data register`` / ``model register`` / ``model build-sif`` and the
GUI's register forms all land here. Each call appends at most one event and
appends nothing when the catalog already says the same thing, so re-registering
an unchanged manifest is a no-op. ``multiverse migrate`` (``catalog.legacy``)
is the one-way importer for registries written before 0.3.0.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from .legacy import PKG_ROOT, hyperparameter_types
from .log import CatalogLog, CatalogState, apply


class RegistrationChanged(RuntimeError):
    """The slug is registered from a different manifest and no update was asked for."""


def _changes(state: CatalogState, kind: str, data: Mapping[str, Any]) -> bool:
    scratch = CatalogState(datasets=dict(state.datasets), models=dict(state.models))
    apply(scratch, {"kind": kind, "data": dict(data), "hash": None, "seq": -1})
    return scratch.datasets != state.datasets or scratch.models != state.models


def _clean(d: Mapping[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if v is not None}


def register_dataset(log: CatalogLog, record: Mapping[str, Any], *,
                     update: Optional[bool] = None) -> str:
    """Append ``dataset_registered`` for ``record``; returns the action.

    ``noop`` (same manifest, already READY), ``inserted``, ``updated``, or
    ``skipped`` (changed but ``update=False``). A changed manifest with
    ``update=None`` raises :class:`RegistrationChanged` so the caller can ask.
    """
    rec = _clean({**record, "status": "READY"})
    state = log.state()
    prev = state.datasets.get(rec["slug"])
    if prev is not None:
        same = prev.manifest_hash == rec.get("manifest_hash") and prev.path == rec.get("path")
        if same and prev.status == "READY" and not update:
            return "noop"
        if not same and update is None:
            raise RegistrationChanged(
                "Dataset already registered with changed manifest. Re-run with update=True to replace.")
        if not same and update is False:
            return "skipped"
    if not _changes(state, "dataset_registered", rec):
        return "noop"
    log.append("dataset_registered", rec)
    return "updated" if prev is not None else "inserted"


def model_record(manifest: Any, *, manifest_file: Path, manifest_hash: str,
                 slug: str) -> Dict[str, Any]:
    """The catalog record for a parsed :class:`ModelManifest`."""
    schema = manifest.hyperparameters_schema
    if schema:
        for cand in (manifest_file.parent / schema, PKG_ROOT / schema, Path(schema)):
            if cand.is_file():
                schema = str(cand.resolve())
                break
    sif = manifest.apptainer.sif_path if manifest.apptainer else None
    return _clean({
        "slug": slug, "version": manifest.version, "name": manifest.name,
        "image": manifest.runtime.image if manifest.runtime else None,
        "sif_path": sif,
        "sif_degraded": bool(sif),  # a SIF named by path has no derivation evidence (ADR 0002)
        "supported_omics": list(manifest.supported_omics),
        "manifest_path": str(manifest_file), "manifest_hash": manifest_hash,
        "hyperparameters_schema": schema,
        "hyperparameter_types": hyperparameter_types(schema),
        "contract_version": manifest.contract_version,
        "contract_status": manifest.contract_status,
        "gpu_required": bool(manifest.apptainer and manifest.apptainer.gpu_required),
        "active": True,
    })


def register_model(log: CatalogLog, record: Mapping[str, Any]) -> str:
    """Append ``model_registered``; ``noop`` when the catalog already matches
    (bindings recorded by ``build-sif`` survive: the fold keeps them)."""
    state = log.state()
    key = (record["slug"], record["version"])
    if not _changes(state, "model_registered", record):
        return "noop"
    log.append("model_registered", dict(record))
    return "updated" if key in state.models else "inserted"


def bind_sif(log: CatalogLog, slug: str, version: str, sif_path: str, *,
             degraded: bool, image_digest: Optional[str] = None) -> bool:
    """Record a SIF for ``slug@version`` (and the digest it was derived from).
    False when that model version is not in the catalog."""
    models = log.state().models
    if (slug, version) not in models:
        return False
    if image_digest and models[(slug, version)].image_digest != image_digest:
        log.append("model_image_bound", {"slug": slug, "version": version,
                                         "image_digest": image_digest})
    m = log.state().models[(slug, version)]
    if (m.sif_path, m.sif_degraded) != (sif_path, degraded):
        log.append("sif_materialized", {"slug": slug, "version": version,
                                        "sif_path": sif_path, "degraded": degraded})
    return True
