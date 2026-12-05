"""Run preflight: the legacy run conveniences, on the new path.

* ``all_compatible_manifest`` — manifest-less ``run``: every READY dataset ×
  ACTIVE model whose supported omics fit the dataset ("any" fits all).
* ``blockers`` — jobs that cannot succeed, refused before anything launches
  (the previous runner's pre-flight skips): the model's omics are not in the
  dataset, the dataset file is missing or unreadable, or it has zero cells.
* ``label_warnings`` — batch / cell-type keys missing from ``obs``, not
  configured, or a single batch value (they only affect evaluation metrics, so
  these warn, never refuse).
* ``ensure_images`` — build missing local Docker images from the model's
  ``model.yaml`` (``--no-build`` turns this off).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from ..catalog import CatalogLog
from .plan import Plan


def compatible(model_omics, dataset_omics) -> bool:
    model_omics = {o.lower() for o in model_omics}
    return not model_omics or "any" in model_omics or model_omics <= {o.lower() for o in dataset_omics}


def all_compatible_manifest(log: CatalogLog, *, experiment: str = "all-compatible",
                            global_seed: int = 42) -> Dict[str, Any]:
    latest = {m.slug: log.model_latest(m.slug) for m in log.models()}
    jobs = [{"dataset": d.slug, "model": m.slug}
            for d in sorted(log.datasets(), key=lambda d: d.slug)
            for m in sorted(latest.values(), key=lambda m: m.slug)
            if compatible(m.supported_omics, d.omics)]
    return {"schema_version": 2, "experiment": experiment, "global_seed": global_seed, "jobs": jobs}


def obs_columns(path: str) -> Optional[Set[str]]:
    """Top-level and per-modality obs column names; None if unreadable."""
    try:
        import h5py

        with h5py.File(path, "r") as f:
            cols: Set[str] = set(f["obs"].keys()) if "obs" in f else set()
            for mod in (f["mod"].values() if "mod" in f else []):
                if "obs" in mod:
                    cols |= set(mod["obs"].keys())
            return cols
    except (OSError, KeyError, ImportError):
        return None


def obs_count(path: str) -> Optional[int]:
    """Cells in an AnnData/MuData file without loading X (``obs/_index`` or
    the first obs column); None when the file has no ``obs`` group."""
    import h5py

    with h5py.File(path, "r") as f:
        groups = [f["obs"]] if "obs" in f else []
        groups += [m["obs"] for m in (f["mod"].values() if "mod" in f else []) if "obs" in m]
        for obs in groups:
            if "_index" in obs:
                return int(obs["_index"].shape[0])
            for node in obs.values():
                if hasattr(node, "shape"):
                    return int(node.shape[0])
                if "codes" in node:
                    return int(node["codes"].shape[0])
        return 0 if groups else None


def batch_values(path: str, key: str) -> Optional[int]:
    """Distinct values of an obs column (categorical or plain); None if absent."""
    try:
        import h5py

        with h5py.File(path, "r") as f:
            groups = [f["obs"]] if "obs" in f else []
            groups += [m["obs"] for m in (f["mod"].values() if "mod" in f else []) if "obs" in m]
            for obs in groups:
                if key in obs:
                    node = obs[key]
                    if "categories" in getattr(node, "keys", lambda: [])():
                        return int(node["categories"].shape[0])
                    return len(set(node[:]))
    except (OSError, KeyError, ValueError, ImportError):
        return None
    return None


def blockers(plan: Plan) -> Dict[str, str]:
    """``{job name: reason}`` for jobs that cannot succeed (each file opened once)."""
    out: Dict[str, str] = {}
    data: Dict[str, Optional[str]] = {}
    for job in plan.jobs:
        d, m = job.dataset, job.model
        if d.omics and m.supported_omics and not compatible(m.supported_omics, d.omics):
            out[job.name] = (f"model {m.slug} needs omics {sorted(m.supported_omics)}, "
                             f"dataset {d.slug} has {sorted(d.omics)}")
            continue
        sif = _sif_problem(plan.backend, m)
        if sif:
            out[job.name] = sif
            continue
        if d.path not in data:
            data[d.path] = _data_problem(d.path)
        if data[d.path]:
            out[job.name] = f"dataset {d.slug}: {data[d.path]}"
    return out


def _sif_problem(backend: str, m) -> Optional[str]:
    """Apptainer runs a pinned digest or a SIF file, never a tag (ADR 0002)."""
    from pathlib import Path

    if backend != "apptainer" or m.image_digest:
        return None
    ref = m.sif_path or m.image  # what runs.container_image hands the engine
    if ref and str(ref).endswith(".sif") and Path(ref).is_file():
        return None
    return (f"model {m.slug} has no Apptainer SIF and no pinned image digest: build one "
            f"(Catalog → Build Apptainer SIFs, or `multiverse model build-sif --slug {m.slug}`)")


def _data_problem(path: str) -> Optional[str]:
    from pathlib import Path

    p = Path(path)
    if not p.exists():
        return f"file not found: {path}"
    if p.is_dir() or p.suffix not in (".h5ad", ".h5mu", ".h5"):
        return None  # not an AnnData/MuData file: nothing to check here
    try:
        n = obs_count(path)
    except PermissionError:
        return "file unreadable (permission denied)"
    except (OSError, KeyError, ValueError):
        return "file unreadable (not a valid HDF5 file)"
    if n == 0:
        return "zero cells"
    return None


def without(plan: Plan, names) -> Plan:
    from dataclasses import replace

    names = set(names)
    return replace(plan, jobs=tuple(j for j in plan.jobs if j.name not in names))


def label_warnings(plan: Plan) -> List[str]:
    from ..evaluation.label_readiness import label_key_warnings

    out: List[str] = []
    seen: Set[str] = set()
    for job in plan.jobs:
        d = job.dataset
        if d.slug in seen:
            continue
        seen.add(d.slug)
        wanted = {k: v for k, v in (("batch_key", d.batch_key), ("cell_type_key", d.cell_type_key)) if v}
        if not wanted:
            continue
        cols = obs_columns(d.path)
        if cols is None:
            out.append(f"dataset '{d.slug}': could not read obs columns from {d.path}")
            continue
        for name, col in wanted.items():
            if col not in cols:
                out.append(f"dataset '{d.slug}': {name} '{col}' not in obs; "
                           "metrics needing it will be N/A")
        if d.batch_key and d.batch_key in cols:
            n = batch_values(d.path, d.batch_key)
            out += [w for w in label_key_warnings(dataset_name=d.slug, batch_key=d.batch_key,
                                                  cell_type_key=d.cell_type_key or "x",
                                                  batch_n_distinct=n)
                    if "distinct value" in w]
    for job in plan.jobs:  # keys not configured at all (catalog datasets only)
        d = job.dataset
        if d.slug in seen and (d.batch_key or d.cell_type_key) and not (d.batch_key and d.cell_type_key):
            for w in label_key_warnings(dataset_name=d.slug, batch_key=d.batch_key,
                                        cell_type_key=d.cell_type_key):
                if "configured" in w and w not in out:
                    out.append(w)
    return out


def image_present(image: str) -> Tuple[bool, Optional[str]]:
    try:
        import docker  # type: ignore

        client = docker.from_env()
        client.images.get(image)
        return True, None
    except ImportError:
        return False, "Docker SDK not installed"
    except Exception as exc:  # daemon down / image absent
        return False, str(exc)


def ensure_images(plan: Plan, *, present: Callable[[str], Tuple[bool, Optional[str]]] = image_present,
                  build: Optional[Callable[[str], Any]] = None) -> List[Tuple[str, str]]:
    """Build missing images; returns ``[(model, error)]`` for failures."""
    if plan.backend != "docker":
        return []  # apptainer pulls by digest (ADR 0002)
    if build is None:
        def build(manifest_path: str) -> Any:
            from ..builder import build_local_model
            from ..models_ingest import load_model_manifest

            return build_local_model(load_model_manifest(manifest_path))
    failures: List[Tuple[str, str]] = []
    done: Set[str] = set()
    for job in plan.jobs:
        m = job.model
        if m.image in done:
            continue
        done.add(m.image)
        ok, _ = present(m.image)
        if ok:
            continue
        if not m.manifest_path:
            failures.append((m.slug, f"image {m.image} missing and no model.yaml to build it from"))
            continue
        try:
            build(m.manifest_path)
        except Exception as exc:  # noqa: BLE001 — report every build failure
            failures.append((m.slug, f"build failed: {exc}"))
    return failures
