"""Manifest v2 -> typed Plan (APP-LAYER-REDESIGN §3.2, SPEC-01 §6–§8).

``build_plan`` is the single expansion every caller uses: run, dry-run,
resume, the GUI preview and sweeps. Each planned job carries its SPEC-01 job
id, derived seed table, and an identity grade (the min-grade fold of
architecture §8.4 over the job's nouns).

Nouns that are not content-addressed yet (a model with only a tag, a dataset
without a recorded digest) still get a *deterministic* stand-in digest, so
replicates always get distinct seeds; the job's grade drops to
``unresolved_reference`` (1) and strict mode refuses it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Protocol, Tuple

from ..canonical import (SpecError, canonical_decimal, derive_seeds, job_id as spec_job_id,
                         json_digest)
from ..contract.layout import contract_major
from .manifest import InlineDataset, InlineModel, ManifestError, ManifestV2

# ponytail: one implicit task type and no split until task-type packages exist
# (architecture §7). Both are fixed SPEC-01 documents so their digests are stable.
IMPLICIT_TASK_TYPE = json_digest({"v": 1, "task_type": "multiverse.embed-multimodal", "version": "1"})
NO_SPLIT = json_digest({"v": 1, "split_kind": "none", "partitions": {}})

GRADE_NAMES = {6: "registry_digest/content_digest", 5: "build_context_hash",
               4: "container_file_digest+built_from", 3: "container_file_digest",
               2: "local_image_id", 1: "unresolved_reference"}
STRICT_MIN_GRADE = 4


# ------------------------------------------------------------------ catalog port


@dataclass(frozen=True)
class DatasetRecord:
    slug: str
    path: str
    n_obs: Optional[int] = None
    n_vars: Optional[int] = None
    batch_key: Optional[str] = None
    cell_type_key: Optional[str] = None
    content_digest: Optional[str] = None  # SPEC-01 blob/tree digest of the bytes
    fingerprint: Mapping[str, Any] = field(default_factory=dict)
    omics: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ModelRecord:
    slug: str
    version: str
    image: str
    image_digest: Optional[str] = None
    sif_path: Optional[str] = None
    contract_version: Optional[str] = None
    hyperparameter_types: Mapping[str, str] = field(default_factory=dict)  # JSON-schema "type"
    # Schema defaults: filled into what the container receives, not into the identity.
    hyperparameter_defaults: Mapping[str, Any] = field(default_factory=dict)
    supported_omics: Tuple[str, ...] = ()
    manifest_path: Optional[str] = None  # model.yaml, for local image builds
    contract_status: Optional[str] = None  # e.g. "v2-provisional" (ADR 0004 Q2)


class CatalogReader(Protocol):
    def dataset(self, slug: str) -> Optional[DatasetRecord]: ...
    def model(self, slug: str) -> Optional[ModelRecord]: ...


class EmptyCatalog:
    """For ``--profile simple``: everything must be inline."""

    def dataset(self, slug: str) -> Optional[DatasetRecord]:
        return None

    def model(self, slug: str) -> Optional[ModelRecord]:
        return None


# ------------------------------------------------------------------ plan


@dataclass(frozen=True)
class PlannedJob:
    index: int
    name: str
    dataset: DatasetRecord
    model: ModelRecord
    params_identity: Dict[str, Any]   # SPEC-01 typed form (decimals as strings)
    params_runtime: Dict[str, Any]    # what the container receives
    replicate_index: int
    job_id: str
    seeds: Dict[str, int]
    grade: int
    assets: Dict[str, Dict[str, str]] = field(default_factory=dict)  # name -> {path, digest}
    sweep: Optional[Dict[str, Any]] = None
    gpu: bool = False
    mem_limit: Optional[str] = None
    preprocessing: Optional[Dict[str, Any]] = None
    metrics: Optional[Dict[str, List[str]]] = None
    validators: Optional[str] = None
    slurm: Optional[Dict[str, Any]] = None
    bundle_name: Optional[str] = None  # override of the default bundle dir name

    @property
    def contract_major(self) -> int:
        return contract_major(self.model.contract_version)

    @property
    def strict_acceptable(self) -> bool:
        """Content-addressed nouns AND a contract-v2 image (SPEC-02 §5)."""
        return self.grade >= STRICT_MIN_GRADE and self.contract_major >= 2


@dataclass(frozen=True)
class Plan:
    manifest_digest: str
    source_digest: Optional[str]
    experiment: str
    backend: str
    global_seed: int
    jobs: Tuple[PlannedJob, ...]
    errors: Tuple[ManifestError, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def claim_boundary(self) -> int:
        """Min grade over all jobs (architecture §8.4)."""
        return min((j.grade for j in self.jobs), default=6)


def _stand_in(kind: str, name: str) -> str:
    return json_digest({"v": 1, "unresolved": f"{kind}:{name}"})


def _model_grade(m: ModelRecord) -> Tuple[int, str]:
    if m.image_digest:
        return 6, m.image_digest
    if m.sif_path:
        return 3, _stand_in("sif", m.sif_path)
    return 1, _stand_in("image", m.image)


def _dataset_grade(d: DatasetRecord) -> Tuple[int, str]:
    if d.content_digest:
        return 6, d.content_digest
    return 1, _stand_in("dataset", d.slug)


def identify(ds: DatasetRecord, md: ModelRecord, ident: Mapping[str, Any],
             replicate_index: int, assets: Mapping[str, Mapping[str, str]]) -> Tuple[str, int]:
    """SPEC-01 job id + identity grade for one cell (raises SpecError)."""
    m_grade, m_digest = _model_grade(md)
    d_grade, d_digest = _dataset_grade(ds)
    jid = spec_job_id(
        task_type=IMPLICIT_TASK_TYPE, dataset=d_digest, split=NO_SPLIT, model=m_digest,
        hyperparameters=dict(ident), replicate_index=replicate_index,
        assets=[{"name": n, "digest": a["digest"]} for n, a in assets.items()],
    )
    return jid, min(m_grade, d_grade)


def type_params(
    params: Mapping[str, Any], types: Mapping[str, str], where: str
) -> Tuple[Dict[str, Any], Dict[str, Any], List[ManifestError]]:
    """Apply SPEC-01 §2.3 by declared type: ``(identity, runtime, errors)``."""
    ident: Dict[str, Any] = {}
    runtime: Dict[str, Any] = {}
    errors: List[ManifestError] = []
    for k, v in params.items():
        f = f"{where}.{k}"
        t = types.get(k)
        if isinstance(v, (dict, list)):
            ident[k] = runtime[k] = v
            continue
        if t == "number" and not isinstance(v, bool) and isinstance(v, (int, str)):
            try:
                ident[k] = canonical_decimal(str(v))
            except SpecError:
                errors.append(ManifestError(f, f"{v!r} is not a decimal number", "invalid_param_type"))
                continue
            runtime[k] = float(ident[k])
        elif t == "integer" and (isinstance(v, bool) or not isinstance(v, int)):
            errors.append(ManifestError(f, f"{k} must be an integer, got {v!r}", "invalid_param_type"))
        elif t == "boolean" and not isinstance(v, bool):
            errors.append(ManifestError(f, f"{k} must be true/false, got {v!r}", "invalid_param_type"))
        else:
            ident[k] = runtime[k] = v
    return ident, runtime, errors


def with_defaults(runtime: Mapping[str, Any], model: "ModelRecord") -> Dict[str, Any]:
    """The container's parameters: the schema defaults, overridden by the job's.

    Model wrappers read every parameter with ``params.get(name)`` and get None
    for one the manifest left out, so the defaults must travel with the job.
    They stay out of the SPEC-01 identity (``params_identity``): the model
    version already pins its schema, and existing job ids stay stable."""
    return {**dict(model.hyperparameter_defaults), **dict(runtime)}


def _sweep_runtime(space: Mapping[str, Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Sweep bounds are numeric by construction: decimal strings become floats."""
    out: Dict[str, Dict[str, Any]] = {}
    for p, spec in space.items():
        out[p] = {}
        for k, v in spec.items():
            if k in {"low", "high", "step"} and isinstance(v, str):
                v = float(canonical_decimal(v))
            out[p][k] = v
    return out


def build_plan(
    manifest: ManifestV2,
    catalog: CatalogReader,
    *,
    backend_override: Optional[str] = None,
    source_digest: Optional[str] = None,
) -> Plan:
    """Expand dataset × model × replicate into typed, identified jobs.

    All errors are aggregated; a plan with errors has no jobs.
    """
    errors: List[ManifestError] = []
    jobs: List[PlannedJob] = []
    for i, job in enumerate(manifest.jobs):
        where = f"jobs[{i}]"
        if isinstance(job.dataset, InlineDataset):
            ds: Optional[DatasetRecord] = DatasetRecord(**job.dataset.model_dump())
        else:
            ds = catalog.dataset(job.dataset)
            if ds is None:
                errors.append(ManifestError(f"{where}.dataset", f"dataset '{job.dataset}' is not registered",
                                            "unknown_dataset"))
        if isinstance(job.model, InlineModel):
            md: Optional[ModelRecord] = ModelRecord(**job.model.model_dump())
        else:
            md = catalog.model(job.model.strip().lower())
            if md is None:
                errors.append(ManifestError(f"{where}.model", f"model '{job.model}' is not registered",
                                            "unknown_model"))
        if ds is None or md is None:
            continue
        if ds.n_obs is None:
            errors.append(ManifestError(
                f"{where}.dataset", f"dataset '{ds.slug}': n_obs unknown (file unreadable?); "
                "run `multiverse catalog fingerprint` or give n_obs inline", "dataset_n_obs_unknown"))
            continue
        ident, runtime, perrs = type_params(job.params, md.hyperparameter_types, f"{where}.params")
        errors += perrs
        if perrs:
            continue
        assets = {n: a.model_dump() for n, a in job.assets.items()}
        metrics = {**(manifest.metrics or {}), **(job.metrics or {})} or None
        sweep = None
        if job.sweep is not None:
            sweep = job.sweep.model_dump(exclude_none=True)
            sweep["space"] = _sweep_runtime(job.sweep.space)
        for r in range(job.replicates):
            try:
                jid, grade = identify(ds, md, ident, r, assets)
            except SpecError as exc:
                errors.append(ManifestError(f"{where}.params", str(exc), "spec_violation"))
                break
            base = job.name or f"{ds.slug}_{md.slug}"
            jobs.append(PlannedJob(
                index=len(jobs),
                name=base if job.replicates == 1 else f"{base}_r{r}",
                dataset=ds, model=md, params_identity=ident, params_runtime=with_defaults(runtime, md),
                replicate_index=r, job_id=jid, seeds=derive_seeds(manifest.global_seed, jid),
                grade=grade, sweep=sweep, gpu=job.gpu, mem_limit=job.mem_limit,
                assets=assets,
                preprocessing=job.preprocessing, metrics=metrics, validators=job.validators,
                slurm={**(manifest.slurm or {}), **(job.slurm or {})} or None,
            ))
    return Plan(
        manifest_digest=manifest.digest(),
        source_digest=source_digest,
        experiment=manifest.experiment,
        backend=backend_override or manifest.backend or "docker",
        global_seed=manifest.global_seed,
        jobs=tuple(jobs) if not errors else (),
        errors=tuple(errors),
    )


def dry_run_report(plan: Plan) -> str:
    """Human-readable dry-run planner output (architecture §9.2)."""
    if not plan.ok:
        return "\n".join(f"error: {e.field}: {e.message} ({e.code})" for e in plan.errors)
    lines = [
        f"experiment {plan.experiment} · backend {plan.backend} · global_seed {plan.global_seed}",
        f"manifest {plan.manifest_digest}",
        f"{len(plan.jobs)} job(s); claim boundary: grade {plan.claim_boundary} "
        f"({GRADE_NAMES[plan.claim_boundary]})",
        "",
    ]
    for j in plan.jobs:
        flag = "" if j.strict_acceptable else (
            "  [contract v1: strict mode will refuse]" if j.grade >= STRICT_MIN_GRADE
            else "  [degraded: strict mode will refuse]")
        kind = "sweep" if j.sweep else "run"
        lines.append(
            f"  {j.index:>3} {j.name:<40} {kind:<5} grade {j.grade} "
            f"job {j.job_id[7:19]} seed(numpy)={j.seeds['numpy']}{flag}"
        )
    return "\n".join(lines)
