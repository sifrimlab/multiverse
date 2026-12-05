"""R1: manifest v2, v1 conversion, and the typed Plan."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from multiverse.app.manifest import ManifestV2, convert_v1, parse, parse_text
from multiverse.app.plan import (DatasetRecord, EmptyCatalog, ModelRecord, build_plan,
                                 dry_run_report)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
DIG = "sha256:" + "d" * 64


class FakeCatalog:
    def __init__(self, datasets=(), models=()):
        self._d = {d.slug: d for d in datasets}
        self._m = {m.slug: m for m in models}

    def dataset(self, slug):
        return self._d.get(slug)

    def model(self, slug):
        return self._m.get(slug)


CAT = FakeCatalog(
    datasets=[DatasetRecord("pbmc", "/d/pbmc.h5mu", n_obs=100, content_digest="sha256:" + "a" * 64),
              DatasetRecord("raw", "/d/raw.h5mu", n_obs=50)],
    models=[ModelRecord("cobolt", "1.0", "ghcr.io/lab/cobolt:1.0", image_digest=DIG,
                        contract_version="2.0.0",
                        hyperparameter_types={"learning_rate": "number", "num_epochs": "integer",
                                              "device": "string"}),
            ModelRecord("pca", "1.0", "multiverse-pca:1.0.0",
                        hyperparameter_types={"n_components": "integer"})],
)


def _m(**job) -> ManifestV2:
    doc = {"schema_version": 2, "experiment": "e", "global_seed": 7,
           "jobs": [{"dataset": "pbmc", "model": "cobolt", **job}]}
    parsed = parse(doc)
    assert parsed.ok, parsed.errors
    return parsed.manifest


# ------------------------------------------------------------------ parse


def test_parse_aggregates_errors_and_rejects_floats() -> None:
    parsed = parse_text(
        "schema_version: 2\nexperiment: 'bad name!'\nbogus: 1\n"
        "jobs:\n  - dataset: pbmc\n    model: cobolt\n    params: {learning_rate: 0.001}\n"
        "    replicates: 0\n"
    )
    assert not parsed.ok
    codes = {(e.field, e.code) for e in parsed.errors}
    assert ("jobs[0].params.learning_rate", "decimal_not_string") in codes
    assert any(f == "experiment" for f, _ in codes)
    assert any(f == "bogus" for f, _ in codes)
    assert any(f == "jobs[0].replicates" for f, _ in codes)
    assert '"0.001"' in next(e.message for e in parsed.errors if e.code == "decimal_not_string")


def test_parse_refuses_v1_with_pointer_to_converter() -> None:
    parsed = parse({"globals": {}, "jobs": []})
    assert [e.code for e in parsed.errors] == ["unsupported_schema_version"]


def test_canonical_digest_ignores_key_order_and_defaults() -> None:
    a = parse({"schema_version": 2, "experiment": "e",
               "jobs": [{"dataset": "pbmc", "model": "pca"}]}).manifest
    b = parse({"jobs": [{"model": "pca", "dataset": "pbmc", "replicates": 1}],
               "global_seed": 42, "experiment": "e", "schema_version": 2}).manifest
    assert a.digest() == b.digest()


# ------------------------------------------------------------------ plan


def test_types_follow_model_schema() -> None:
    plan = build_plan(_m(params={"learning_rate": "1e-3", "num_epochs": 5, "device": "cpu"}), CAT)
    [j] = plan.jobs
    assert j.params_identity == {"learning_rate": "0.001", "num_epochs": 5, "device": "cpu"}
    assert j.params_runtime == {"learning_rate": 0.001, "num_epochs": 5, "device": "cpu"}
    assert build_plan(_m(params={"learning_rate": 1}), CAT).jobs[0].params_identity == {"learning_rate": "1"}


def test_schema_defaults_reach_the_container_but_not_the_identity() -> None:
    """A manifest without params ran mofa with n_factors=None (int(None) in mofapy2)."""
    from dataclasses import replace

    from multiverse.app.sweeps import trial_job

    mofa = ModelRecord("mofa", "1.0", "multiverse-mofa:1.0.0",
                       hyperparameter_types={"n_factors": "integer", "device": "string"},
                       hyperparameter_defaults={"n_factors": 20, "device": "cpu"})
    cat = FakeCatalog(datasets=CAT._d.values(), models=[mofa])
    doc = {"schema_version": 2, "experiment": "e", "global_seed": 7,
           "jobs": [{"dataset": "pbmc", "model": "mofa"}]}
    [j] = build_plan(parse(doc).manifest, cat).jobs
    assert j.params_runtime == {"n_factors": 20, "device": "cpu"}
    assert j.params_identity == {}
    doc["jobs"][0]["params"] = {"n_factors": 5}
    plan = build_plan(parse(doc).manifest, cat)
    [k] = plan.jobs
    assert k.params_runtime == {"n_factors": 5, "device": "cpu"}
    assert k.params_identity == {"n_factors": 5}
    # Without defaults the identity is the same: the schema does not enter job ids.
    bare = replace(mofa, hyperparameter_defaults={})
    assert build_plan(parse(doc).manifest, FakeCatalog(CAT._d.values(), [bare])).jobs[0].job_id == k.job_id
    # A sweep trial keeps the defaults for what it does not sample.
    assert trial_job(k, plan, {"n_factors": 9}, 0).params_runtime == {"n_factors": 9, "device": "cpu"}


def test_catalog_reader_reads_schema_defaults(tmp_path: Path) -> None:
    from multiverse.app.catalog_reader import LogCatalogReader
    from multiverse.catalog import CatalogLog
    from multiverse.catalog.register import register_model

    schema = tmp_path / "hp.schema.json"
    schema.write_text(json.dumps({"properties": {
        "n_factors": {"type": "integer", "default": 20}, "lr": {"type": "number"}}}))
    log = CatalogLog(tmp_path / "state")
    register_model(log, {"slug": "m", "version": "1.0.0", "name": "m", "image": "m:1",
                         "hyperparameters_schema": str(schema), "active": True})
    m = LogCatalogReader(log).model("m")
    assert dict(m.hyperparameter_defaults) == {"n_factors": 20}


def test_type_errors_are_aggregated() -> None:
    plan = build_plan(_m(params={"num_epochs": "5", "learning_rate": "fast"}), CAT)
    assert not plan.ok and plan.jobs == ()
    assert {e.code for e in plan.errors} == {"invalid_param_type"}
    assert len(plan.errors) == 2


def test_replicates_get_distinct_job_ids_and_seeds() -> None:
    plan = build_plan(_m(replicates=3), CAT)
    assert [j.replicate_index for j in plan.jobs] == [0, 1, 2]
    assert len({j.job_id for j in plan.jobs}) == 3
    assert len({j.seeds["pythonhashseed"] for j in plan.jobs}) == 3
    assert [j.name for j in plan.jobs] == ["pbmc_cobolt_r0", "pbmc_cobolt_r1", "pbmc_cobolt_r2"]


def test_job_id_is_stable_and_param_sensitive() -> None:
    a = build_plan(_m(params={"learning_rate": "0.001"}), CAT).jobs[0].job_id
    b = build_plan(_m(params={"learning_rate": "1e-3"}), CAT).jobs[0].job_id
    c = build_plan(_m(params={"learning_rate": "0.01"}), CAT).jobs[0].job_id
    assert a == b != c


def test_grade_and_claim_boundary() -> None:
    doc = {"schema_version": 2, "experiment": "e", "jobs": [
        {"dataset": "pbmc", "model": "cobolt"}, {"dataset": "raw", "model": "pca"}]}
    plan = build_plan(parse(doc).manifest, CAT)
    assert [j.grade for j in plan.jobs] == [6, 1]
    assert plan.jobs[0].strict_acceptable and not plan.jobs[1].strict_acceptable
    v1 = build_plan(parse({**doc, "jobs": [{"dataset": "pbmc", "model": {
        "slug": "old", "image": f"old@{DIG}", "image_digest": DIG}}]}).manifest, CAT)
    assert v1.jobs[0].grade == 6 and not v1.jobs[0].strict_acceptable
    assert "contract v1" in dry_run_report(v1)
    assert plan.claim_boundary == 1
    report = dry_run_report(plan)
    assert "claim boundary: grade 1" in report and "strict mode will refuse" in report


def test_assets_enter_the_job_id() -> None:
    a = build_plan(_m(assets={"w": {"path": "/w.bin", "digest": DIG}}), CAT).jobs[0]
    b = build_plan(_m(assets={"w": {"path": "/elsewhere.bin", "digest": DIG}}), CAT).jobs[0]
    c = build_plan(_m(), CAT).jobs[0]
    assert a.job_id == b.job_id != c.job_id  # digest, not path, is identity
    assert a.assets == {"w": {"path": "/w.bin", "digest": DIG}}


def test_unknown_nouns_aggregate() -> None:
    doc = {"schema_version": 2, "experiment": "e", "jobs": [
        {"dataset": "nope", "model": "cobolt"}, {"dataset": "pbmc", "model": "ghost"}]}
    plan = build_plan(parse(doc).manifest, CAT)
    assert {e.code for e in plan.errors} == {"unknown_dataset", "unknown_model"}
    assert "error:" in dry_run_report(plan)


def test_inline_nouns_need_no_catalog() -> None:
    doc = {"schema_version": 2, "experiment": "e", "jobs": [{
        "dataset": {"slug": "demo", "path": "/x.h5mu", "n_obs": 4},
        "model": {"slug": "pca", "image": f"multiverse-pca@{DIG}", "image_digest": DIG},
    }]}
    plan = build_plan(parse(doc).manifest, EmptyCatalog())
    assert plan.ok and plan.jobs[0].model.image_digest == DIG


def test_sweep_space_runtime_is_numeric() -> None:
    plan = build_plan(_m(sweep={"metric": "ari", "space": {
        "learning_rate": {"type": "loguniform", "low": "0.0001", "high": "0.1"}}}), CAT)
    assert plan.jobs[0].sweep["space"]["learning_rate"]["low"] == 0.0001


# ------------------------------------------------------------------ v1 conversion


def test_convert_mvd_v1_sweep_fixture() -> None:
    v1 = yaml.safe_load((FIXTURES / "run_manifest_sweep.yaml").read_text())
    v2, notes = convert_v1(v1)
    parsed = parse(v2)
    assert parsed.ok, parsed.errors
    [job] = parsed.manifest.jobs
    assert job.sweep.metric == "total_variance" and job.sweep.n_trials == 3
    assert job.sweep.space["learning_rate"]["low"] == "0.0001"
    assert any("decimals rewritten" in n for n in notes)


def test_convert_simple_v1() -> None:
    v1 = {"schema_version": "1", "jobs": [{
        "name": "demo_pca",
        "model": {"slug": "pca", "version": "1.0.0", "image": "multiverse-pca:1.0.0", "gpu": True},
        "dataset": {"slug": "demo", "path": "/p.h5mu", "n_obs": 100},
        "params": {"n_components": 4, "tol": 0.5},
    }]}
    v2, _ = convert_v1(v1)
    parsed = parse(v2)
    assert parsed.ok, parsed.errors
    plan = build_plan(parsed.manifest, EmptyCatalog())
    [j] = plan.jobs
    assert j.name == "demo_pca" and j.gpu and j.dataset.n_obs == 100
    assert j.params_identity == {"n_components": 4, "tol": "0.5"}


def test_convert_drops_params_when_run_user_params_false() -> None:
    v2, notes = convert_v1({"globals": {"experiment_name": "x y", "run_user_params": False},
                            "jobs": [{"dataset_slug": "pbmc", "models": ["PCA", "Cobolt"],
                                      "model_params": {"a": 1}}]})
    assert v2["experiment"] == "x_y"
    assert [j["model"] for j in v2["jobs"]] == ["pca", "cobolt"]
    assert all(j["params"] == {} for j in v2["jobs"])
    assert any("run_user_params" in n for n in notes) and any("expanded" in n for n in notes)


def test_converted_manifest_plans_same_expansion_as_legacy_planner() -> None:
    """R1 exit criterion: same (dataset, model, params, mode) cells as the
    previous runner's planner. That planner was removed in 0.3.0; the cells
    below are what it produced for this manifest (pinned while both existed)."""
    v1 = {"globals": {"experiment_name": "e", "random_seed": 3},
          "jobs": [{"dataset_slug": "pbmc", "models": ["pca", "cobolt"],
                    "model_params": {"n_components": 3}},
                   {"dataset_slug": "raw", "model_name": "pca", "mode": "sweep",
                    "optimize_metric": "ari", "search_space": {"n_components": {"type": "int",
                                                                                "low": 2, "high": 9}}}]}
    legacy = [("pbmc", "cobolt", '{"n_components": 3}', "run"),
              ("pbmc", "pca", '{"n_components": 3}', "run"),
              ("raw", "pca", "{}", "sweep")]
    new = build_plan(parse(convert_v1(v1)[0]).manifest, CAT)
    assert sorted((j.dataset.slug, j.model.slug, json.dumps(j.params_runtime, sort_keys=True),
                   "sweep" if j.sweep else "run") for j in new.jobs) == legacy
    assert new.global_seed == 3


def test_template_is_a_valid_v2_manifest() -> None:
    from multiverse.app.manifest import TEMPLATES

    for name, text in TEMPLATES.items():
        parsed = parse_text(text)
        assert parsed.ok, (name, parsed.errors)
