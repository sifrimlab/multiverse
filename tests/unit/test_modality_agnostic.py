"""Regression tests for issue #25 — modality-agnostic models.

A model may declare ``supported_omics: ['any']`` to indicate it works on any
dataset regardless of modality. These tests pin both halves of the contract:

* ``ModelManifest`` accepts ``['any']`` but rejects mixing ``any`` with a
  concrete modality.
* the planner's compatibility check (``multiverse.app.preflight.compatible``,
  behind the GUI's manifest builder and the manifest-less cross-join) treats an
  ``['any']`` model as compatible with every dataset.
"""

from __future__ import annotations

import pytest

from multiverse.app.manifest_builder import compatible_pairs
from multiverse.app.preflight import compatible
from multiverse.catalog.log import CatalogDataset, CatalogModel


def _make_manifest(omics):
    from multiverse.models_ingest import ModelManifest

    return ModelManifest(
        name="demo",
        version="1.0.0",
        supported_omics=omics,
        runtime={"image": "multiverse-demo:1.0.0"},
    )


def test_manifest_accepts_any():
    manifest = _make_manifest(["any"])
    assert manifest.supported_omics == ["any"]


def test_manifest_normalizes_case():
    manifest = _make_manifest(["ANY"])
    assert manifest.supported_omics == ["any"]


def test_manifest_rejects_any_mixed_with_modality():
    with pytest.raises(ValueError):
        _make_manifest(["any", "rna"])


def test_any_is_compatible_with_all_datasets():
    datasets = [CatalogDataset(slug="rna_only", name="RNA only", path="/r", omics=("rna",)),
                CatalogDataset(slug="multiome", name="Multiome", path="/m", omics=("rna", "atac"))]
    models = [CatalogModel(slug="agnostic", version="1.0.0", supported_omics=("any",)),
              CatalogModel(slug="atac_only", version="1.0.0", supported_omics=("atac",))]
    assert compatible_pairs(datasets, models) == [
        ("multiome", "agnostic"), ("multiome", "atac_only"), ("rna_only", "agnostic")]


def test_any_is_case_insensitive():
    assert compatible(("ANY",), ("rna",)) and not compatible(("adt",), ("RNA",))
