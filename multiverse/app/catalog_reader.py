"""Adapter: the catalog log as the Plan's CatalogReader port."""

from __future__ import annotations

from typing import Optional

from ..catalog import CatalogLog
from ..catalog.fingerprint import obs_count
from ..catalog.legacy import hyperparameter_defaults
from .plan import DatasetRecord, ModelRecord


class LogCatalogReader:
    def __init__(self, log: CatalogLog) -> None:
        self.log = log

    def dataset(self, slug: str) -> Optional[DatasetRecord]:
        datasets = self.log.state().datasets
        # Legacy planner parity: a dataset may be named by slug or display name.
        d = datasets.get(slug) or next((x for x in datasets.values() if x.name == slug), None)
        if d is None or d.status != "READY":
            return None
        return DatasetRecord(
            # Lazily read n_obs for datasets not yet fingerprinted.
            slug=d.slug, path=d.path,
            n_obs=d.n_obs if d.n_obs is not None else obs_count(d.path), n_vars=d.n_vars,
            batch_key=d.batch_key, cell_type_key=d.cell_type_key,
            content_digest=d.content_digest, omics=tuple(d.omics),
        )

    def model(self, slug: str) -> Optional[ModelRecord]:
        m = self.log.model_latest(slug)
        if m is None:
            return None
        return ModelRecord(
            slug=m.slug, version=m.version, image=m.image or "",
            image_digest=m.image_digest,
            # A degraded SIF binding is still runnable, but never as a digest.
            sif_path=m.sif_path,
            contract_version=m.contract_version,
            supported_omics=tuple(m.supported_omics), manifest_path=m.manifest_path,
            contract_status=m.contract_status,
            hyperparameter_types=dict(m.hyperparameter_types),
            # Read from the schema file each plan, like the image builds read model.yaml.
            hyperparameter_defaults=hyperparameter_defaults(m.hyperparameters_schema),
        )
