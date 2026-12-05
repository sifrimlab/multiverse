"""SPEC-02 conformance of the reference layout (spec/SPEC-02-container-contract.md)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from multiverse.contract.layout import (OUTPUT, V1_DATA, V1_JOB_SPEC, V2_ASSETS,
                                        V2_CHECKPOINT, V2_DATA, V2_JOB_SPEC, contract_env,
                                        contract_major, model_run_layout)

ALLOWED_V2 = {V2_JOB_SPEC, V2_DATA, OUTPUT, V2_CHECKPOINT}
FORBIDDEN_IN_MODEL_RUN = {"/input/reference", "/input/predictions"}
REPO = Path(__file__).resolve().parents[2]


def _layout(tmp_path, version="2.0.0", assets=None):
    data = tmp_path / "d.h5mu"
    data.write_bytes(b"")
    return model_run_layout(contract_version=version, dataset_path=data,
                            workspace=tmp_path / "ws", run_dir=tmp_path / "run",
                            assets=assets)


@pytest.mark.parametrize("v,major", [("2.0.0", 2), ("2", 2), ("1.0.0", 1), (None, 1), ("x", 1)])
def test_contract_major(v, major) -> None:
    assert contract_major(v) == major


def test_v2_mounts_only_listed_paths_inputs_read_only(tmp_path) -> None:
    w = tmp_path / "weights"
    w.mkdir()
    lay = _layout(tmp_path, assets={"weights": w})
    targets = {v["bind"]: v["mode"] for v in lay.volumes.values()}
    assert set(targets) == ALLOWED_V2 | {f"{V2_ASSETS}/weights"}
    assert {t for t, m in targets.items() if m == "rw"} == {OUTPUT, V2_CHECKPOINT}
    ckpt_host = next(h for h, v in lay.volumes.items() if v["bind"] == V2_CHECKPOINT)
    assert ckpt_host.startswith(str(tmp_path / "run"))  # never in the workspace -> never in a bundle
    assert not set(targets) & FORBIDDEN_IN_MODEL_RUN
    assert lay.job_spec_host == tmp_path / "run" / "job_spec.json"
    assert not str(lay.job_spec_host).startswith(str(tmp_path / "ws"))  # never under /output
    assert lay.env == contract_env("2.0.0") and lay.env["MVR_JOB_SPEC_PATH"] == V2_JOB_SPEC
    assert lay.name == "v2"


def test_v1_compat_layout(tmp_path) -> None:
    lay = _layout(tmp_path, version="1.0.0")
    assert {v["bind"] for v in lay.volumes.values()} == {V1_DATA, OUTPUT}
    assert lay.env["MVR_JOB_SPEC_PATH"] == V1_JOB_SPEC and lay.name == "v1-compat"
    with pytest.raises(ValueError):
        _layout(tmp_path, version="1.0.0", assets={"w": tmp_path})


@pytest.mark.parametrize("bad", ["../x", "a/b", ".hidden"])
def test_asset_names_cannot_escape(tmp_path, bad) -> None:
    with pytest.raises(ValueError):
        _layout(tmp_path, assets={bad: tmp_path})


def test_builtin_models_declare_contract_v2() -> None:
    for model_yaml in (REPO / "store" / "models").glob("*/model.yaml"):
        assert contract_major(str(yaml.safe_load(model_yaml.read_text())["contract_version"])) == 2, model_yaml


def test_spec_document_lists_every_reference_path() -> None:
    spec = (REPO / "spec" / "SPEC-02-container-contract.md").read_text()
    for path in (V2_JOB_SPEC, V2_ASSETS, "/input/eval/", "/input/train/", "/output/telemetry.json",
                 "/input/reference", "/input/predictions"):
        assert f"`{path}" in spec, path


def test_builtin_models_are_marked_provisional() -> None:
    for model_yaml in (REPO / "store" / "models").glob("*/model.yaml"):
        assert yaml.safe_load(model_yaml.read_text()).get("contract_status") == "v2-provisional"


def test_provisional_marker_reaches_catalog_listing(tmp_path, capsys) -> None:
    from multiverse import cli_entrypoints
    from multiverse.catalog import CatalogLog

    log = CatalogLog(tmp_path)
    log.append("model_registered", {"slug": "a", "version": "1", "image": "a",
                                    "contract_version": "2.0.0", "contract_status": "v2-provisional"})
    log.append("model_registered", {"slug": "b", "version": "1", "image": "b",
                                    "contract_version": "1.0.0"})
    assert cli_entrypoints.main(["catalog", "list", "--provisional", "--state-root", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "contract=2.0.0/v2-provisional" in out and "model   b" not in out
