"""Run manifest v2: the one manifest schema (APP-LAYER-REDESIGN §3.2).

Aligned with SPEC-01: replicates are an explicit noun, decimals are authored
as strings (§2.5), the global seed feeds the HKDF seed derivation. Datasets
and models are catalog slugs or inline objects, so the same schema serves the
kernel path and ``--profile simple`` (which has no catalog).

Example::

    schema_version: 2
    experiment: pbmc-baselines
    global_seed: 42
    jobs:
      - dataset: pbmc10k
        model: cobolt
        replicates: 3
        params: {latent_dimensions: 10, learning_rate: "0.001"}

``convert_v1`` turns either legacy schema into this one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..canonical import SpecError, canonical_decimal, json_digest, blob_digest

SCHEMA_VERSION = 2


@dataclass(frozen=True)
class ManifestError:
    """One validation problem; CLI and GUI render the same objects."""

    field: str
    message: str
    code: str

    def to_dict(self) -> Dict[str, str]:
        return {"field": self.field, "message": self.message, "code": self.code}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class InlineDataset(_Strict):
    slug: str
    path: str
    n_obs: Optional[int] = Field(default=None, ge=0)
    n_vars: Optional[int] = Field(default=None, ge=0)
    batch_key: Optional[str] = None
    cell_type_key: Optional[str] = None
    content_digest: Optional[str] = None
    fingerprint: Dict[str, Any] = Field(default_factory=dict)


class InlineModel(_Strict):
    slug: str
    image: str
    version: str = "0.0.0"
    image_digest: Optional[str] = None
    sif_path: Optional[str] = None
    contract_version: Optional[str] = None
    contract_status: Optional[str] = None
    hyperparameter_types: Dict[str, str] = Field(default_factory=dict)


class Asset(_Strict):
    """Content-addressed input mounted at ``/input/assets/<name>`` (SPEC-02)."""

    path: str
    digest: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


class Sweep(_Strict):
    metric: str
    direction: Literal["maximize", "minimize"] = "maximize"
    n_trials: int = Field(default=10, ge=1)
    storage: Optional[str] = None
    space: Dict[str, Dict[str, Any]]


class Job(_Strict):
    dataset: Union[str, InlineDataset]
    model: Union[str, InlineModel]
    name: Optional[str] = None
    params: Dict[str, Any] = Field(default_factory=dict)
    assets: Dict[str, Asset] = Field(default_factory=dict)
    replicates: int = Field(default=1, ge=1)
    sweep: Optional[Sweep] = None
    gpu: bool = False
    mem_limit: Optional[str] = None
    preprocessing: Optional[Dict[str, Any]] = None
    metrics: Optional[Dict[str, List[str]]] = None
    validators: Optional[Literal["basic", "strict", "developer"]] = None
    slurm: Optional[Dict[str, Any]] = None


class ManifestV2(_Strict):
    schema_version: Literal[2]
    experiment: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    global_seed: int = Field(default=42, ge=0, le=2**53 - 1)
    backend: Optional[Literal["docker", "apptainer", "slurm"]] = None
    skip_completed: Optional[bool] = None
    accept_degraded: Optional[bool] = None
    metrics: Optional[Dict[str, List[str]]] = None
    slurm: Optional[Dict[str, Any]] = None
    jobs: List[Job] = Field(min_length=1)

    def canonical(self) -> Dict[str, Any]:
        """Identity-bearing form: parsed, defaults applied, ``None`` dropped."""
        return self.model_dump(mode="json", exclude_none=True)

    def digest(self) -> str:
        """Canonical-form digest (SPEC-01 json-digest) — the manifest identity."""
        return json_digest(self.canonical())


@dataclass(frozen=True)
class ParsedManifest:
    manifest: Optional[ManifestV2]
    errors: Tuple[ManifestError, ...]
    source_digest: Optional[str] = None  # provenance: digest of the source text

    @property
    def ok(self) -> bool:
        return self.manifest is not None and not self.errors


def _float_errors(value: Any, where: str) -> List[ManifestError]:
    if isinstance(value, float):
        return [ManifestError(
            where,
            f"decimal {value!r} must be written as a string, e.g. \"{_lexeme(value)}\" "
            "(SPEC-01 §2.5: YAML floats lose their exact value)",
            "decimal_not_string",
        )]
    if isinstance(value, dict):
        return [e for k, v in value.items() for e in _float_errors(v, f"{where}.{k}" if where else str(k))]
    if isinstance(value, list):
        return [e for i, v in enumerate(value) for e in _float_errors(v, f"{where}[{i}]")]
    return []


def _path(loc: Tuple[Any, ...]) -> str:
    """Pydantic location -> ``jobs[0].params.x`` (the legacy field-path style)."""
    out = ""
    for part in loc:
        if isinstance(part, int):
            out += f"[{part}]"
        elif part in {"str", "InlineDataset", "InlineModel"}:
            continue  # union-branch markers
        else:
            out += f".{part}" if out else str(part)
    return out


def _lexeme(value: float) -> str:
    """Shortest round-trip decimal for a float, canonicalized (conversion only)."""
    return canonical_decimal(repr(value))


def parse(data: Any, *, source_text: Optional[str] = None) -> ParsedManifest:
    """Validate a decoded v2 manifest, aggregating every error."""
    src = blob_digest(source_text.encode("utf-8")) if source_text is not None else None
    if not isinstance(data, dict):
        return ParsedManifest(None, (ManifestError("", "manifest must be a mapping", "schema_error"),), src)
    if data.get("schema_version") != SCHEMA_VERSION:
        return ParsedManifest(None, (ManifestError(
            "schema_version",
            f"expected schema_version: 2, got {data.get('schema_version')!r}; "
            "convert legacy manifests with `multiverse manifest convert`",
            "unsupported_schema_version",
        ),), src)
    errors = _float_errors(data, "")
    try:
        manifest = ManifestV2.model_validate(data)
    except ValidationError as exc:
        errors += [
            ManifestError(_path(e["loc"]), e["msg"], "schema_error")
            for e in exc.errors()
            # A float already has its own, more useful error.
            if not (e["type"] in {"int_from_float", "string_type"} and isinstance(e.get("input"), float))
        ]
        manifest = None
    return ParsedManifest(manifest if not errors else None, tuple(errors), src)


def parse_text(text: str) -> ParsedManifest:
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        return ParsedManifest(None, (ManifestError("", f"YAML syntax error: {exc}", "yaml_syntax_error"),))
    return parse(data, source_text=text)


# --------------------------------------------------------------------------- v1


def _stringify_floats(value: Any) -> Any:
    if isinstance(value, float):
        return _lexeme(value)
    if isinstance(value, dict):
        return {k: _stringify_floats(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_stringify_floats(v) for v in value]
    return value


def convert_v1(data: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Convert a legacy manifest (mvd or simple-mode schema) to v2.

    Returns ``(v2_dict, notes)``; every lossy or behaviour-relevant decision is
    a note so the CLI can print it next to the diff.
    """
    notes: List[str] = []
    if data.get("schema_version") == SCHEMA_VERSION:
        return data, ["already schema_version 2"]
    g = dict(data.get("globals") or {})
    simple = any(isinstance(j.get("model"), dict) for j in data.get("jobs") or [])
    out: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "experiment": re.sub(r"[^A-Za-z0-9_.-]+", "_",
                             str(g.get("experiment_name") or data.get("experiment_name") or "manifest")
                             ).strip("._-") or "manifest",
        "global_seed": int(g.get("random_seed", 42)),
    }
    if "random_seed" not in g:
        notes.append("no globals.random_seed: global_seed defaults to 42 (same as v1)")
    for v1, v2 in (("backend", "backend"), ("skip_completed", "skip_completed"),
                   ("accept_degraded", "accept_degraded"), ("metrics", "metrics"), ("slurm", "slurm")):
        if g.get(v1) is not None:
            out[v2] = g[v1]
    use_params = g.get("run_user_params", True)
    if not use_params:
        notes.append("globals.run_user_params=false: job params dropped (model defaults apply)")
    for dropped in ("run_user_params", "run_gridsearch", "mv_contract_version"):
        if dropped in g:
            notes.append(f"globals.{dropped} has no v2 equivalent and was dropped")
    jobs: List[Dict[str, Any]] = []
    for i, job in enumerate(data.get("jobs") or []):
        if simple:
            m, d = dict(job.get("model") or {}), dict(job.get("dataset") or {})
            model: Any = {k: v for k, v in {
                "slug": m.get("slug"), "image": m.get("image"), "version": m.get("version"),
                "image_digest": m.get("image_digest"), "contract_version": m.get("contract_version"),
            }.items() if v is not None}
            dataset: Any = {k: v for k, v in {
                "slug": d.get("slug"), "path": d.get("path"), "n_obs": d.get("n_obs"),
                "n_vars": d.get("n_vars"), "batch_key": d.get("batch_key"),
                "cell_type_key": d.get("cell_type_key"), "fingerprint": d.get("fingerprint"),
            }.items() if v is not None}
            models = [model]
            base = {"name": job.get("name"), "params": job.get("params") or {},
                    "validators": job.get("validators"),
                    "gpu": bool(m.get("gpu", job.get("gpu", False))),
                    "preprocessing": job.get("preprocessing")}
        else:
            dataset = job.get("dataset_slug") or job.get("dataset_id")
            models = list(job["models"]) if isinstance(job.get("models"), list) else [job.get("model_name")]
            models = [str(x).strip().lower() for x in models if x]
            base = {"params": (job.get("model_params") or {}) if use_params else {},
                    "gpu": bool(job.get("gpu", False)), "mem_limit": job.get("mem_limit"),
                    "preprocessing": job.get("preprocessing"), "metrics": job.get("metrics"),
                    "slurm": job.get("slurm"), "validators": job.get("validators")}
            if job.get("mode") == "sweep":
                base["sweep"] = {k: v for k, v in {
                    "metric": job.get("optimize_metric"),
                    "direction": job.get("direction", "maximize"),
                    "n_trials": job.get("n_trials", 10),
                    "storage": job.get("study_storage"),
                    "space": job.get("search_space") or {},
                }.items() if v is not None}
            for legacy in ("image_sif", "image_digest"):
                if job.get(legacy):
                    notes.append(f"jobs[{i}].{legacy} moved to the catalog; register it on the model")
        if len(models) > 1:
            notes.append(f"jobs[{i}] listed {len(models)} models; expanded into one job each")
        for m in models:
            jobs.append({"dataset": dataset, "model": m,
                         **{k: v for k, v in base.items() if v not in (None, {}) or k == "params"}})
    out["jobs"] = jobs
    floats = _float_errors(out, "")
    if floats:
        notes.append("decimals rewritten as strings: " + ", ".join(e.field for e in floats))
    return _stringify_floats(out), notes


def convert_v1_text(text: str) -> Tuple[str, List[str]]:
    v2, notes = convert_v1(yaml.safe_load(text) or {})
    return yaml.safe_dump(v2, sort_keys=False, allow_unicode=True), notes


__all__ = [
    "InlineDataset", "InlineModel", "Job", "ManifestError", "ManifestV2",
    "ParsedManifest", "SCHEMA_VERSION", "SpecError", "Sweep", "convert_v1",
    "convert_v1_text", "parse", "parse_text",
]


TEMPLATES = {
    "embedding": '''# Run manifest v2 — multimodal embedding (the built-in task type).
schema_version: 2
experiment: my-benchmark          # letters, digits, . _ -
global_seed: 42                   # every job's seeds derive from this (SPEC-01)
# backend: docker                 # docker | apptainer | slurm (via `multiverse hpc`)

jobs:
  - dataset: pbmc10k              # a catalog slug (`multiverse catalog list`)
    model: pca
    params:
      n_components: 20            # integers as numbers
    replicates: 3                 # 3 seeds -> mean ± sd in `multiverse report`

  - dataset: pbmc10k
    model: cobolt
    gpu: true
    mem_limit: "32g"
    params:
      learning_rate: "0.001"      # decimals MUST be quoted strings (exact identity)
      num_epochs: 50
    # assets:                     # pretrained weights, mounted at /input/assets/<name>
    #   weights: {path: /data/cobolt.pt, digest: "sha256:..."}

  - dataset: pbmc10k
    model: multivi
    sweep:                        # an Optuna study; each trial is an identified job
      metric: model_metrics.elbo
      direction: minimize
      n_trials: 20
      space:
        learning_rate: {type: loguniform, low: "0.0001", high: "0.01"}
''',
}
