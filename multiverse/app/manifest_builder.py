"""Build a v2 run manifest from selections (the GUI's Configure flow, R6).

Pure functions over catalog records and a model's hyperparameter JSON schema:
the GUI renders widgets from :func:`schema_fields` and turns the user's picks
into manifest text with :func:`build_manifest`. Decimals are written as
canonical strings (SPEC-01: decimals are never JSON numbers in identity).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import yaml

from ..canonical import canonical_decimal
from .preflight import compatible

SEED_NAMES = {"seed", "random_seed", "random_state", "rng_seed"}


def is_seed_param(name: str) -> bool:
    """Seed-like hyperparameters (``random_state``, ``*_seed``, ``*_state``).

    In a v2 plan every job's seeds derive from ``global_seed`` (SPEC-01 HKDF
    seed table), so the builder leaves these out of ``params`` by default."""
    n = name.lower()
    return n in SEED_NAMES or n.endswith("_seed") or n.endswith("_state")


@dataclass(frozen=True)
class Field:
    name: str
    type: str                     # integer | number | boolean | string
    default: Any = None
    choices: Tuple[Any, ...] = ()
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    description: str = ""

    @property
    def seed(self) -> bool:
        return is_seed_param(self.name)

    @property
    def sweepable(self) -> bool:
        return bool(self.choices) or self.type in ("integer", "number")


def load_schema(path: Optional[str]) -> Optional[Dict[str, Any]]:
    """A model's hyperparameter JSON schema, or None if missing/unreadable."""
    if not path or not Path(path).is_file():
        return None
    try:
        schema = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return schema if isinstance(schema, dict) else None


def schema_fields(schema: Optional[Mapping[str, Any]]) -> List[Field]:
    props = (schema or {}).get("properties")
    if not isinstance(props, Mapping):
        return []
    out = []
    for name, spec in props.items():
        if not isinstance(spec, Mapping):
            continue
        t = spec.get("type")
        if isinstance(t, list):
            t = next((x for x in t if x != "null"), "string")
        out.append(Field(name=name, type=t if t in ("integer", "number", "boolean") else "string",
                         default=spec.get("default"), choices=tuple(spec.get("enum") or ()),
                         minimum=spec.get("minimum"), maximum=spec.get("maximum"),
                         description=str(spec.get("description") or "")))
    return out


def compatible_pairs(datasets: Sequence[Any], models: Sequence[Any]) -> List[Tuple[str, str]]:
    """(dataset slug, model slug) for every omics-compatible active pair."""
    from ..catalog.log import _version_key

    latest: Dict[str, Any] = {}
    for m in models:
        if getattr(m, "active", True) and (
                m.slug not in latest or _version_key(m.version) > _version_key(latest[m.slug].version)):
            latest[m.slug] = m
    return [(d.slug, m.slug) for d in sorted(datasets, key=lambda d: d.slug)
            if getattr(d, "status", "READY") != "REMOVED"
            for m in sorted(latest.values(), key=lambda m: m.slug)
            if compatible(m.supported_omics, d.omics)]


def _value(v: Any) -> Any:
    if isinstance(v, bool):
        return v
    if isinstance(v, float):
        return canonical_decimal(repr(v))
    if isinstance(v, (list, tuple)):
        return [_value(x) for x in v]
    return v


def build_manifest(*, experiment: str, global_seed: int, jobs: Sequence[Mapping[str, Any]],
                   backend: Optional[str] = None) -> str:
    """v2 manifest text. Each job: ``dataset``, ``model``, optional ``params``,
    ``replicates``, ``gpu``, ``mem_limit``, ``preprocessing`` and ``sweep`` (``metric``,
    ``direction``, ``n_trials``, ``space``: ``{name: {type, low, high}|{type:
    categorical, choices}}``)."""
    doc: Dict[str, Any] = {"schema_version": 2, "experiment": experiment,
                           "global_seed": int(global_seed)}
    if backend:
        doc["backend"] = backend
    out_jobs = []
    for j in jobs:
        job: Dict[str, Any] = {"dataset": j["dataset"], "model": j["model"]}
        params = {k: _value(v) for k, v in (j.get("params") or {}).items() if v is not None}
        if params:
            job["params"] = params
        if int(j.get("replicates") or 1) > 1:
            job["replicates"] = int(j["replicates"])
        if j.get("gpu"):
            job["gpu"] = True
        if j.get("mem_limit"):
            job["mem_limit"] = str(j["mem_limit"])
        if j.get("preprocessing"):
            job["preprocessing"] = {k: _value(v) for k, v in j["preprocessing"].items()}
        sweep = j.get("sweep")
        if sweep and sweep.get("space"):
            job["sweep"] = {
                "metric": sweep["metric"], "direction": sweep.get("direction", "maximize"),
                "n_trials": int(sweep.get("n_trials", 10)),
                "space": {k: {kk: _value(vv) for kk, vv in spec.items()}
                          for k, spec in sweep["space"].items()},
            }
            if sweep.get("storage"):
                job["sweep"]["storage"] = str(sweep["storage"])
        out_jobs.append(job)
    doc["jobs"] = out_jobs
    return yaml.safe_dump(doc, sort_keys=False, default_flow_style=False)


def compatibility(model_omics: Sequence[str], dataset_omics: Sequence[str]) -> str:
    """``Compatible`` (the dataset has every omics the model needs, or the
    model takes any), ``Partial`` (some of them) or ``Incompatible`` (none).
    Only Compatible pairs plan; Partial says which omics is missing."""
    from .preflight import compatible

    if compatible(model_omics, dataset_omics):
        return "Compatible"
    need = {o.lower() for o in model_omics}
    return "Partial" if need & {o.lower() for o in dataset_omics} else "Incompatible"


def compatibility_rows(datasets: Sequence[Any], models: Sequence[Any]) -> List[Dict[str, Any]]:
    """Every active dataset x latest active model with its compatibility."""
    from ..catalog.log import _version_key

    latest: Dict[str, Any] = {}
    for m in models:
        if getattr(m, "active", True) and (
                m.slug not in latest or _version_key(m.version) > _version_key(latest[m.slug].version)):
            latest[m.slug] = m
    rows = []
    for d in sorted(datasets, key=lambda d: d.slug):
        if getattr(d, "status", "READY") == "REMOVED":
            continue
        for m in sorted(latest.values(), key=lambda m: m.slug):
            status = compatibility(m.supported_omics, d.omics)
            missing = sorted({o.lower() for o in m.supported_omics} - {o.lower() for o in d.omics}
                             - {"any"})
            rows.append({"dataset": d.slug, "model": m.slug, "compatibility": status,
                         "missing omics": ", ".join(missing) if status != "Compatible" else ""})
    return rows


def parse_for_builder(text: str) -> Dict[str, Any]:
    """A v2 manifest as builder state (load, edit, regenerate): experiment,
    seed, backend and one entry per job with params, sweep (space, metric,
    direction, trials, storage), replicates, gpu, mem_limit, preprocessing.
    v1 manifests are converted first. Raises ValueError when unparseable."""
    from .manifest import parse_text

    parsed = parse_text(text)
    if not parsed.ok:
        if any(e.code == "unsupported_schema_version" for e in parsed.errors):
            from .services import PlanService

            converted, _notes = PlanService.convert(text)
            parsed = parse_text(converted)
        if not parsed.ok:
            raise ValueError("; ".join(f"{e.field}: {e.message}" for e in parsed.errors))
    m = parsed.manifest
    jobs = []
    for j in m.jobs:
        if not isinstance(j.dataset, str) or not isinstance(j.model, str):
            continue  # inline nouns: the builder works over the catalog
        sweep = j.sweep.model_dump(exclude_none=True) if j.sweep is not None else None
        jobs.append({"dataset": j.dataset, "model": j.model.strip().lower(),
                     "params": dict(j.params), "replicates": j.replicates, "gpu": j.gpu,
                     "mem_limit": j.mem_limit, "preprocessing": dict(j.preprocessing or {}),
                     "sweep": sweep})
    return {"experiment": m.experiment, "global_seed": m.global_seed,
            "backend": m.backend, "jobs": jobs}
