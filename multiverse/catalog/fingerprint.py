"""Dataset content facts for the catalog: SPEC-01 content digest and n_obs.

Hashing a dataset is a one-time cost recorded as a catalog event; reading
``n_obs`` is cheap HDF5 metadata and can be done lazily.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

from ..canonical import file_digest, tree_digest
from .log import CatalogLog


def obs_count(path: str) -> Optional[int]:
    """Rows in ``obs`` of an .h5mu/.h5ad without loading X; None if unreadable."""
    try:
        import h5py

        with h5py.File(path, "r") as f:
            obs = f.get("obs")
            if obs is None:
                return None
            if "_index" in obs:
                return int(obs["_index"].shape[0])
            for key in obs.keys():
                node = obs[key]
                if hasattr(node, "shape"):
                    return int(node.shape[0])
                if "codes" in node:
                    return int(node["codes"].shape[0])
    except (OSError, KeyError, ValueError, ImportError):
        return None
    return None


def fingerprint(log: CatalogLog, slugs: Optional[List[str]] = None) -> List[Dict[str, object]]:
    """Record content digest + n_obs for datasets (all READY ones by default)."""
    out = []
    for ds in log.datasets():
        if slugs and ds.slug not in slugs:
            continue
        path = Path(ds.path)
        if not path.exists():
            out.append({"slug": ds.slug, "error": f"missing: {path}"})
            continue
        digest = tree_digest(path) if path.is_dir() else file_digest(path)
        n_obs = obs_count(str(path))
        if (digest, n_obs) == (ds.content_digest, ds.n_obs):
            out.append({"slug": ds.slug, "digest": digest, "n_obs": n_obs, "unchanged": True})
            continue
        data = {k: v for k, v in asdict(ds).items() if v is not None}
        data.update(omics=list(ds.omics), content_digest=digest)
        if n_obs is not None:
            data["n_obs"] = n_obs
        log.append("dataset_registered", data)
        out.append({"slug": ds.slug, "digest": digest, "n_obs": n_obs})
    return out
