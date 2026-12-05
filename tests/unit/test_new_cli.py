"""New command tree: multiverse manifest convert|plan, multiverse migrate."""

from __future__ import annotations

from pathlib import Path

import yaml

from multiverse import cli_entrypoints
from multiverse.catalog import CatalogLog

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def test_manifest_convert_then_plan(tmp_path, capsys) -> None:
    out = tmp_path / "v2.yaml"
    assert cli_entrypoints.main(["manifest", "convert", str(FIXTURES / "run_manifest_sweep.yaml"),
                                 "-o", str(out)]) == 0
    assert yaml.safe_load(out.read_text())["schema_version"] == 2
    assert "decimals rewritten" in capsys.readouterr().err

    state = tmp_path / "state"
    log = CatalogLog(state)
    log.append("dataset_registered", {"slug": "dummy_dataset", "name": "d", "path": "/d.h5mu", "n_obs": 4})
    log.append("model_registered", {"slug": "pca", "version": "1.0.0", "image": "multiverse-pca:1"})
    rc = cli_entrypoints.main(["manifest", "plan", str(out), "--state-root", str(state)])
    report = capsys.readouterr().out
    assert rc == 0 and "1 job(s)" in report and "sweep" in report


def test_manifest_plan_reports_errors(tmp_path, capsys) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("schema_version: 2\nexperiment: e\njobs:\n  - {dataset: nope, model: nope}\n")
    assert cli_entrypoints.main(["manifest", "plan", str(bad), "--state-root", str(tmp_path)]) == 2
    err = capsys.readouterr().err
    assert "unknown_dataset" in err and "unknown_model" in err


def test_migrate_dry_run_on_empty_state(tmp_path, capsys) -> None:
    assert cli_entrypoints.main(["migrate", "--dry-run", "--state-root", str(tmp_path)]) == 0
    assert "0 event(s) would append" in capsys.readouterr().out
