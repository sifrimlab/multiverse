"""R6: registering through the CLI writes the catalog (the only registry)."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from multiverse import cli_entrypoints
from multiverse.canonical import file_digest
from multiverse.catalog import CatalogLog


def test_data_register_writes_the_catalog_and_fingerprints(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("MULTIVERSE_STATE_DIR", str(tmp_path / "state"))
    ds = tmp_path / "datasets" / "tiny"
    (ds / "data").mkdir(parents=True)
    with h5py.File(ds / "data" / "processed.h5mu", "w") as f:
        f.create_dataset("obs/_index", data=np.arange(6).astype("S"))
    (ds / "dataset.yaml").write_text(
        "name: tiny\nomics: [rna]\nprocessed_path: data/processed.h5mu\n")

    assert cli_entrypoints.main(["data", "register", "--manifest", str(ds / "dataset.yaml")]) == 0
    rec = CatalogLog(tmp_path / "state").state().datasets["tiny"]
    assert (rec.content_digest, rec.n_obs) == (file_digest(ds / "data" / "processed.h5mu"), 6)
    assert "catalog: tiny content" in capsys.readouterr().out
    # The catalog is the only registry: no legacy DB is written.
    assert not list((tmp_path / "state").glob("*.db"))


def test_no_fingerprint_flag_is_not_forwarded(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MULTIVERSE_STATE_DIR", str(tmp_path))
    seen = []
    monkeypatch.setattr(cli_entrypoints, "_runner_cli_main",
                        lambda cmd, argv: seen.append(argv) or 0)
    assert cli_entrypoints.main(["data", "register", "--slug", "x", "--no-fingerprint"]) == 0
    assert seen == [["--slug", "x"]]


def test_init_creates_the_state_root_and_no_legacy_db(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("MULTIVERSE_STATE_DIR", str(tmp_path / "state"))
    assert cli_entrypoints.main(["init"]) == 0
    root = tmp_path / "state"
    assert all((root / sub).is_dir() for sub in ("store/datasets", "store/models", "catalog"))
    assert not list(root.glob("*.db"))
    assert str(root) in capsys.readouterr().out


def test_migrate_asset_registry_points_at_migrate(capsys) -> None:
    assert cli_entrypoints.main(["migrate-asset-registry", "--dry-run"]) == 2
    assert "multiverse migrate" in capsys.readouterr().err
