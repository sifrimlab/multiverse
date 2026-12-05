"""multiverse.app.manifest_builder: the GUI's Configure flow as pure functions."""

from __future__ import annotations

import yaml

from multiverse.app.manifest import parse_text
from multiverse.app.manifest_builder import (build_manifest, compatible_pairs, is_seed_param,
                                             schema_fields)
from multiverse.catalog.log import CatalogDataset, CatalogModel


def test_schema_fields_types_defaults_and_seed_detection() -> None:
    fields = {f.name: f for f in schema_fields({"properties": {
        "k": {"type": "integer", "default": 3, "minimum": 1},
        "lr": {"type": ["number", "null"], "default": 0.01},
        "mode": {"enum": ["a", "b"]},
        "flag": {"type": "boolean"},
        "random_state": {"type": "integer"},
        "umap_seed": {"type": "integer"},
    }})}
    assert (fields["k"].type, fields["k"].default, fields["k"].minimum) == ("integer", 3, 1)
    assert fields["lr"].type == "number" and fields["mode"].choices == ("a", "b")
    assert fields["mode"].sweepable and not fields["flag"].sweepable
    assert [n for n, f in fields.items() if f.seed] == ["random_state", "umap_seed"]
    assert schema_fields(None) == [] and schema_fields({"properties": 3}) == []
    assert is_seed_param("seed") and not is_seed_param("n_seeds_total")


def test_build_manifest_writes_decimals_as_strings_and_parses() -> None:
    text = build_manifest(experiment="exp", global_seed=9, jobs=[
        {"dataset": "pbmc", "model": "pca", "params": {"k": 3, "lr": 0.001, "off": None},
         "replicates": 3, "gpu": True, "mem_limit": "8g",
         "preprocessing": {"normalization_target_sum": 10000.0}},
        {"dataset": "pbmc", "model": "vi", "replicates": 1,
         "sweep": {"metric": "model_metrics.elbo", "direction": "minimize", "n_trials": 4,
                   "space": {"lr": {"type": "float", "low": 0.0001, "high": 0.1, "log": True},
                             "act": {"type": "categorical", "choices": ["relu", 0.5]}}}},
        {"dataset": "pbmc", "model": "x", "sweep": {"metric": "m", "space": {}}},
    ])
    doc = yaml.safe_load(text)
    a, b, c = doc["jobs"]
    assert a["params"] == {"k": 3, "lr": "0.001"} and a["replicates"] == 3 and a["gpu"] is True
    assert a["preprocessing"] == {"normalization_target_sum": "10000"}  # canonical lexeme
    assert b["sweep"]["space"]["lr"] == {"type": "float", "low": "0.0001", "high": "0.1",
                                         "log": True}
    assert b["sweep"]["space"]["act"]["choices"] == ["relu", "0.5"]
    assert "replicates" not in b and "sweep" not in c  # an empty space is no sweep
    parsed = parse_text(text)
    assert parsed.ok, parsed.errors  # SPEC-01: no float anywhere


def test_compatible_pairs_uses_latest_active_model_version() -> None:
    ds = [CatalogDataset(slug="r", name="r", path="/r", omics=("rna",)),
          CatalogDataset(slug="a", name="a", path="/a", omics=("atac",)),
          CatalogDataset(slug="gone", name="g", path="/g", omics=("rna",), status="REMOVED")]
    models = [CatalogModel(slug="pca", version="1.10.0", supported_omics=("any",)),
              CatalogModel(slug="pca", version="1.9.0", supported_omics=("rna",)),
              CatalogModel(slug="rnaonly", version="1", supported_omics=("rna",)),
              CatalogModel(slug="old", version="1", supported_omics=("any",), active=False)]
    assert compatible_pairs(ds, models) == [("a", "pca"), ("r", "pca"), ("r", "rnaonly")]
