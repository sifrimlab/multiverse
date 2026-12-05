"""The catalog: an append-only, hash-chained name -> digest binding log.

Replaces the two overlapping SQLite registries (APP-LAYER-REDESIGN §3.3,
architecture §3.2). Truth is ``<state_root>/catalog/events.jsonl``; every
query folds the log. Each line is::

    {"seq": n, "prev": <hash of line n-1 | null>, "kind": ..., "data": {...},
     "at": <iso8601>, "hash": json-digest(line without "hash")}

so editing or dropping any past line breaks ``verify()``.

ponytail: queries fold the whole log in memory (cached on file size). A
deployment catalog is hundreds of events; add a SQLite projection if folding
ever shows up in a profile.
"""

from __future__ import annotations

import fcntl
import json
import os
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple

from ..canonical import json_digest

KINDS = {
    "dataset_registered",   # full record (re-registering = update)
    "dataset_deactivated",
    "model_registered",     # full record for (slug, version)
    "model_image_bound",    # OCI digest recorded for (slug, version)  — S1
    "sif_materialized",     # SIF derived from that digest (or degraded path)
    "model_deactivated",
}


class CatalogIntegrityError(RuntimeError):
    pass


@dataclass(frozen=True)
class CatalogDataset:
    slug: str
    name: str
    path: str
    omics: Tuple[str, ...] = ()
    batch_key: Optional[str] = None
    cell_type_key: Optional[str] = None
    n_obs: Optional[int] = None
    n_vars: Optional[int] = None
    content_digest: Optional[str] = None
    manifest_path: Optional[str] = None
    manifest_hash: Optional[str] = None
    status: str = "READY"


@dataclass(frozen=True)
class CatalogModel:
    slug: str
    version: str
    name: Optional[str] = None
    image: Optional[str] = None
    image_digest: Optional[str] = None
    sif_path: Optional[str] = None
    sif_degraded: bool = False
    supported_omics: Tuple[str, ...] = ()
    manifest_path: Optional[str] = None
    manifest_hash: Optional[str] = None
    hyperparameters_schema: Optional[str] = None
    hyperparameter_types: Mapping[str, str] = field(default_factory=dict)
    contract_version: Optional[str] = None
    contract_status: Optional[str] = None
    gpu_required: bool = False
    active: bool = True


@dataclass
class CatalogState:
    datasets: Dict[str, CatalogDataset] = field(default_factory=dict)
    models: Dict[Tuple[str, str], CatalogModel] = field(default_factory=dict)
    head: Optional[str] = None
    seq: int = -1


def _version_key(v: str) -> Tuple:
    return tuple((0, int(p)) if p.isdigit() else (1, p) for p in v.replace("-", ".").split("."))


def apply(state: CatalogState, event: Mapping[str, Any]) -> None:
    """Fold one event into ``state`` (pure apart from mutating ``state``)."""
    kind, d = event["kind"], event["data"]
    if kind == "dataset_registered":
        rec = CatalogDataset(**{**d, "omics": tuple(d.get("omics", ()))})
        prev = state.datasets.get(d["slug"])
        if prev is not None and (prev.path, prev.manifest_hash) == (rec.path, rec.manifest_hash):
            # Same bytes as far as we know: keep content facts the event omits
            # (a legacy re-sync must not erase a recorded fingerprint).
            rec = replace(rec, content_digest=rec.content_digest or prev.content_digest,
                          n_obs=rec.n_obs if rec.n_obs is not None else prev.n_obs,
                          n_vars=rec.n_vars if rec.n_vars is not None else prev.n_vars)
        state.datasets[d["slug"]] = rec
    elif kind == "dataset_deactivated":
        if d["slug"] in state.datasets:
            state.datasets[d["slug"]] = replace(state.datasets[d["slug"]], status="REMOVED")
    elif kind == "model_registered":
        key = (d["slug"], d["version"])
        prev = state.models.get(key)
        rec = CatalogModel(**{**d, "supported_omics": tuple(d.get("supported_omics", ()))})
        if prev is not None:  # re-registration keeps bindings it does not restate
            rec = replace(rec, image_digest=rec.image_digest or prev.image_digest,
                          sif_path=rec.sif_path or prev.sif_path,
                          sif_degraded=rec.sif_degraded if rec.sif_path else prev.sif_degraded)
        state.models[key] = rec
    elif kind == "model_image_bound":
        key = (d["slug"], d["version"])
        if key in state.models:
            state.models[key] = replace(state.models[key], image_digest=d["image_digest"])
    elif kind == "sif_materialized":
        key = (d["slug"], d["version"])
        if key in state.models:
            state.models[key] = replace(state.models[key], sif_path=d["sif_path"],
                                        sif_degraded=bool(d.get("degraded", False)))
    elif kind == "model_deactivated":
        for key, m in list(state.models.items()):
            if m.slug == d["slug"] and d.get("version") in (None, m.version):
                state.models[key] = replace(m, active=False)
    state.head, state.seq = event["hash"], event["seq"]


class CatalogLog:
    """Append-only catalog over one JSONL file."""

    def __init__(self, state_root: Path) -> None:
        self.path = Path(state_root) / "catalog" / "events.jsonl"
        self._cache: Optional[Tuple[int, CatalogState]] = None

    # ---------------------------------------------------------------- write

    def append(self, kind: str, data: Mapping[str, Any]) -> Dict[str, Any]:
        if kind not in KINDS:
            raise ValueError(f"unknown catalog event kind {kind!r}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a+", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)  # one writer at a time keeps the chain linear
            f.seek(0)
            last = None
            for line in f:
                if line.strip():
                    last = json.loads(line)
            event = {
                "seq": (last["seq"] + 1) if last else 0,
                "prev": last["hash"] if last else None,
                "kind": kind,
                "data": dict(data),
                "at": datetime.now(timezone.utc).isoformat(),
            }
            event["hash"] = json_digest(event)
            f.seek(0, os.SEEK_END)
            f.write(json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return event

    # ---------------------------------------------------------------- read

    def events(self) -> Iterator[Dict[str, Any]]:
        try:
            with self.path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)
        except FileNotFoundError:
            return

    def verify(self) -> int:
        """Check the whole chain; returns the event count."""
        prev, n = None, 0
        for n, ev in enumerate(self.events(), 1):
            body = {k: v for k, v in ev.items() if k != "hash"}
            if ev.get("seq") != n - 1 or ev.get("prev") != prev or json_digest(body) != ev.get("hash"):
                raise CatalogIntegrityError(f"catalog chain broken at seq {n - 1}")
            prev = ev["hash"]
        return n

    def state(self) -> CatalogState:
        size = self.path.stat().st_size if self.path.exists() else 0
        if self._cache is None or self._cache[0] != size:
            st = CatalogState()
            for ev in self.events():
                apply(st, ev)
            self._cache = (size, st)
        return self._cache[1]

    def datasets(self, *, include_removed: bool = False) -> List[CatalogDataset]:
        return [d for d in self.state().datasets.values()
                if include_removed or d.status != "REMOVED"]

    def models(self, *, include_inactive: bool = False) -> List[CatalogModel]:
        return [m for m in self.state().models.values() if include_inactive or m.active]

    def model_latest(self, slug: str) -> Optional[CatalogModel]:
        versions = [m for m in self.models() if m.slug == slug]
        return max(versions, key=lambda m: _version_key(m.version)) if versions else None
