"""R1: catalog binding log, legacy import, and Plan over the catalog."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from multiverse.app.catalog_reader import LogCatalogReader
from multiverse.app.manifest import parse
from multiverse.app.plan import build_plan
from multiverse.catalog import CatalogIntegrityError, CatalogLog
from multiverse.catalog.legacy import import_legacy

DIG = "sha256:" + "c" * 64


def _ds(slug="pbmc", **kw):
    return {"slug": slug, "name": slug, "path": f"/d/{slug}.h5mu", "omics": ["rna"], **kw}


def _model(slug="pca", version="1.0.0", **kw):
    return {"slug": slug, "version": version, "image": f"multiverse-{slug}:{version}",
            "supported_omics": ["any"], "hyperparameter_types": {"n_components": "integer"}, **kw}


def test_chain_verifies_and_detects_tampering(tmp_path) -> None:
    log = CatalogLog(tmp_path)
    log.append("dataset_registered", _ds())
    log.append("model_registered", _model())
    assert log.verify() == 2
    lines = log.path.read_text().splitlines()
    ev = json.loads(lines[0])
    ev["data"]["path"] = "/evil.h5mu"
    log.path.write_text("\n".join([json.dumps(ev), lines[1]]) + "\n")
    with pytest.raises(CatalogIntegrityError):
        log.verify()


def test_fold_bindings_versions_and_deactivation(tmp_path) -> None:
    log = CatalogLog(tmp_path)
    log.append("model_registered", _model(version="1.0.0"))
    log.append("model_registered", _model(version="1.10.0"))
    log.append("model_registered", _model(version="1.9.0"))
    assert log.model_latest("pca").version == "1.10.0"  # numeric, not lexical
    log.append("model_image_bound", {"slug": "pca", "version": "1.10.0", "image_digest": DIG})
    log.append("sif_materialized", {"slug": "pca", "version": "1.10.0", "sif_path": "/s.sif"})
    log.append("model_registered", _model(version="1.10.0"))  # re-register keeps bindings
    m = log.model_latest("pca")
    assert (m.image_digest, m.sif_path) == (DIG, "/s.sif")
    log.append("model_deactivated", {"slug": "pca", "version": "1.10.0"})
    assert log.model_latest("pca").version == "1.9.0"
    log.append("dataset_registered", _ds())
    log.append("dataset_deactivated", {"slug": "pbmc"})
    assert log.datasets() == [] and len(log.datasets(include_removed=True)) == 1
    with pytest.raises(ValueError):
        log.append("nonsense", {})


def test_plan_over_catalog(tmp_path) -> None:
    log = CatalogLog(tmp_path)
    log.append("dataset_registered", _ds(n_obs=10, content_digest="sha256:" + "a" * 64))
    log.append("model_registered", _model(image_digest=DIG))
    doc = {"schema_version": 2, "experiment": "e",
           "jobs": [{"dataset": "pbmc", "model": "PCA", "params": {"n_components": 5}}]}
    plan = build_plan(parse(doc).manifest, LogCatalogReader(log))
    assert plan.ok and plan.jobs[0].grade == 6 and plan.jobs[0].dataset.n_obs == 10


def _legacy_db(path: Path, datasets, models) -> None:
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE datasets (id INTEGER PRIMARY KEY, slug TEXT, name TEXT, path TEXT, "
                 "omics_available TEXT, batch_key TEXT, cell_type_key TEXT, manifest_path TEXT, "
                 "manifest_hash TEXT, status TEXT)")
    conn.execute("CREATE TABLE models (slug TEXT, version TEXT, name TEXT, docker_image TEXT, "
                 "image_digest TEXT, supported_omics TEXT, manifest_path TEXT, manifest_hash TEXT, "
                 "hyperparameters_schema TEXT, status TEXT, sif_path TEXT, gpu_required INTEGER)")
    for d in datasets:
        conn.execute("INSERT INTO datasets (slug,name,path,omics_available,batch_key,status) "
                     "VALUES (?,?,?,?,?,?)", d)
    for m in models:
        conn.execute("INSERT INTO models VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", m)
    conn.commit()
    conn.close()


def test_legacy_import_merges_reports_conflicts_and_is_idempotent(tmp_path) -> None:
    asset, state = tmp_path / "asset_registry.db", tmp_path / "multiverse_state.db"
    _legacy_db(asset,
               [("pbmc", "pbmc", "/new/pbmc.h5mu", '["rna"]', "batch", "READY")],
               [("pca", "1.0.0", "PCA", "multiverse-pca:1.0.0", None, '["any"]', "m.yaml", "h",
                 "store/models/pca/hyperparameters.schema.json", "ACTIVE", "/s/pca.sif", 0)])
    _legacy_db(state,
               [("pbmc", "pbmc", "/old/pbmc.h5mu", '["rna"]', "batch", "READY"),
                ("gone", "gone", "/g.h5mu", '["rna"]', None, "REMOVED")],
               [])
    log = CatalogLog(tmp_path / "state")
    dry = import_legacy(log, asset_db=asset, state_db=state, dry_run=True)
    assert len(dry["appended"]) == 3 and not log.path.exists()
    result = import_legacy(log, asset_db=asset, state_db=state)
    assert result["appended"] == dry["appended"]
    assert any("pbmc" in c and "path" in c for c in result["conflicts"])
    assert log.state().datasets["pbmc"].path == "/new/pbmc.h5mu"  # asset_registry wins
    assert log.state().datasets["gone"].status == "REMOVED"
    pca = log.model_latest("pca")
    assert pca.sif_degraded and pca.hyperparameter_types["n_components"] == "integer"
    assert import_legacy(log, asset_db=asset, state_db=state)["appended"] == []
    assert log.verify() == 3


def test_legacy_registries_are_imported_by_migrate_only(tmp_path) -> None:
    """0.3.0: the catalog is the only source of truth. Planning never reads or
    syncs the legacy registries; it says how to import them, once."""
    from multiverse import cli_entrypoints
    from multiverse.app import run_cmd
    from multiverse.app.services import legacy_registry_note

    asset = tmp_path / "asset_registry.db"
    _legacy_db(asset, [("a", "a", "/a.h5mu", '["rna"]', None, "READY")], [])
    _, notes, _ = run_cmd.plan_text(None, catalog_root=tmp_path, backend=None, seed=None)
    assert any("multiverse migrate" in n for n in notes)
    assert not CatalogLog(tmp_path).path.exists()  # planning wrote nothing
    assert cli_entrypoints.main(["migrate", "--state-root", str(tmp_path)]) == 0
    assert legacy_registry_note(tmp_path) == []
    assert CatalogLog(tmp_path).state().datasets["a"].path == "/a.h5mu"
    n = CatalogLog(tmp_path).verify()
    assert cli_entrypoints.main(["migrate", "--state-root", str(tmp_path)]) == 0
    assert CatalogLog(tmp_path).verify() == n  # idempotent


def _h5mu(path: Path, n: int) -> Path:
    import h5py
    import numpy as np

    with h5py.File(path, "w") as f:
        f.create_dataset("obs/_index", data=np.arange(n).astype("S"))
    return path


def test_fingerprint_survives_legacy_reimport_and_enables_strict(tmp_path, capsys) -> None:
    from multiverse import cli_entrypoints
    from multiverse.canonical import file_digest

    data = _h5mu(tmp_path / "pbmc.h5mu", 7)
    asset = tmp_path / "asset_registry.db"
    _legacy_db(asset, [("pbmc", "pbmc", str(data), '["rna"]', None, "READY")], [])
    root = ["--state-root", str(tmp_path)]
    assert cli_entrypoints.main(["migrate", *root]) == 0
    assert cli_entrypoints.main(["catalog", "fingerprint", *root]) == 0
    assert f"recorded {file_digest(data)} n_obs=7" in capsys.readouterr().out
    assert cli_entrypoints.main(["migrate", *root]) == 0  # re-import keeps the fingerprint
    assert "0 event(s) appended" in capsys.readouterr().out
    ds = CatalogLog(tmp_path).state().datasets["pbmc"]
    assert (ds.content_digest, ds.n_obs) == (file_digest(data), 7)
    assert cli_entrypoints.main(["catalog", "fingerprint", *root]) == 0
    assert "unchanged" in capsys.readouterr().out
    assert cli_entrypoints.main(["catalog", "verify", *root]) == 0
    assert cli_entrypoints.main(["catalog", "list", *root]) == 0
    assert "n_obs=7" in capsys.readouterr().out


def test_reader_reads_n_obs_lazily_and_plan_refuses_unknown(tmp_path) -> None:
    log = CatalogLog(tmp_path)
    log.append("dataset_registered", _ds(path=str(_h5mu(tmp_path / "a.h5mu", 5))))
    log.append("dataset_registered", _ds(slug="broken", path=str(tmp_path / "missing.h5mu")))
    log.append("model_registered", _model())
    reader = LogCatalogReader(log)
    assert reader.dataset("pbmc").n_obs == 5
    doc = {"schema_version": 2, "experiment": "e",
           "jobs": [{"dataset": "broken", "model": "pca"}]}
    plan = build_plan(parse(doc).manifest, reader)
    assert [e.code for e in plan.errors] == ["dataset_n_obs_unknown"]


def test_migrate_reads_registries_from_explicit_paths(tmp_path, capsys) -> None:
    """Pre-M1 installs kept both DBs at the repo root, not the state root."""
    from multiverse import cli_entrypoints

    old = tmp_path / "old"
    old.mkdir()
    _legacy_db(old / "asset_registry.db", [], [("pca", "1.0.0", "pca", "img-pca", None, '["any"]',
                                             None, None, None, "ACTIVE", None, 0)])
    root = tmp_path / "state"
    assert cli_entrypoints.main(["migrate", "--state-root", str(root),
                                 "--legacy-asset-db", str(old / "asset_registry.db"),
                                 "--legacy-state-db", str(old / "multiverse_state.db")]) == 0
    assert [m.slug for m in CatalogLog(root).models()] == ["pca"]


def test_note_names_the_exact_migrate_command_for_a_pre_m1_install(tmp_path, monkeypatch) -> None:
    from multiverse import state_paths
    from multiverse.app.services import legacy_registry_note

    old = tmp_path / "checkout" / "multiverse_state.db"
    old.parent.mkdir()
    old.write_bytes(b"")
    monkeypatch.setattr(state_paths, "legacy_db_search_locations", lambda: [old])
    [note] = legacy_registry_note(tmp_path / "state")
    assert f"--legacy-state-db {old}" in note and "--legacy-asset-db" in note
    CatalogLog(tmp_path / "state").append("model_registered", {"slug": "m", "version": "1"})
    assert legacy_registry_note(tmp_path / "state") == []  # once there is a catalog, silence
