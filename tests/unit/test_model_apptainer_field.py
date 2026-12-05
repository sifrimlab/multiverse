"""Tests for H1: ApptainerSpec in ModelManifest and the catalog record it yields."""

from __future__ import annotations


import pytest

from multiverse.catalog import CatalogLog
from multiverse.models_ingest import (ApptainerSpec, ModelManifest,
                                      load_model_manifest)


def test_apptainer_spec_roundtrip():
    spec = ApptainerSpec(sif_path="/data/pca.sif", gpu_required=False)
    assert spec.sif_path == "/data/pca.sif"
    assert spec.gpu_required is False


def test_model_manifest_with_apptainer_and_docker():
    m = ModelManifest(
        name="test",
        version="1.0.0",
        supported_omics=["rna"],
        runtime={"image": "myrepo/test:1.0.0"},
        apptainer={"sif_path": "/hpc/test.sif", "gpu_required": False},
    )
    assert m.apptainer.sif_path == "/hpc/test.sif"
    assert m.runtime.image == "myrepo/test:1.0.0"


def test_model_manifest_apptainer_only():
    m = ModelManifest(
        name="test",
        version="1.0.0",
        supported_omics=["rna"],
        apptainer={"sif_path": "/hpc/test.sif", "gpu_required": True},
    )
    assert m.runtime is None
    assert m.apptainer.gpu_required is True


def test_model_manifest_neither_raises():
    with pytest.raises(Exception, match="at least one"):
        ModelManifest(
            name="test",
            version="1.0.0",
            supported_omics=["rna"],
        )


def _register(tmp_path, apptainer: str):
    from multiverse.models_ingest import register_model_from_manifest

    d = tmp_path / "store" / "models" / "m"
    d.mkdir(parents=True)
    (d / "model.yaml").write_text(
        'name: m\nversion: "1.0.0"\nsupported_omics: ["any"]\n'
        'runtime:\n  image: "img:1.0"\n' + apptainer)
    register_model_from_manifest(str(d / "model.yaml"), state_root=tmp_path)
    return CatalogLog(tmp_path).state().models[("m", "1.0.0")]


def test_catalog_record_carries_sif_path_and_gpu_flag(tmp_path):
    rec = _register(tmp_path, 'apptainer:\n  sif_path: "/hpc/m.sif"\n  gpu_required: true\n')
    assert (rec.sif_path, rec.gpu_required) == ("/hpc/m.sif", True)
    assert rec.sif_degraded  # named by path: no derivation evidence (ADR 0002)


def test_catalog_record_docker_only_has_no_sif_and_no_gpu(tmp_path):
    rec = _register(tmp_path, "")
    assert (rec.sif_path, rec.gpu_required, rec.sif_degraded) == (None, False, False)


def test_bind_sif_records_a_sif_and_keeps_it_across_reregistration(tmp_path):
    from multiverse.catalog.register import bind_sif
    from multiverse.models_ingest import register_model_from_manifest

    _register(tmp_path, "")
    log = CatalogLog(tmp_path)
    assert bind_sif(log, "m", "1.0.0", "/hpc/m-1.0.0.sif", degraded=True)
    assert not bind_sif(log, "nope", "1.0.0", "/x.sif", degraded=True)
    register_model_from_manifest(str(tmp_path / "store" / "models" / "m" / "model.yaml"),
                                 state_root=tmp_path)
    assert log.state().models[("m", "1.0.0")].sif_path == "/hpc/m-1.0.0.sif"
