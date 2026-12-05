"""M4: `multiverse dev` onboarding checks."""

from __future__ import annotations

from pathlib import Path

from multiverse import cli_entrypoints
from multiverse.app.devkit import check

REPO = Path(__file__).resolve().parents[2]

TOY_RUN = '''
import os, h5py, numpy as np
from multiverse.worker import INPUT_DATA_PATH, OUTPUT_DIR
with h5py.File(INPUT_DATA_PATH, "r") as f:
    n = f["obs/_index"].shape[0]
rng = np.random.default_rng(int(os.environ["PYTHONHASHSEED"]))
with h5py.File(os.path.join(OUTPUT_DIR, "embeddings.h5"), "w") as f:
    f.create_dataset("latent", data=rng.random((n, 2)).astype("float32"))
'''


def _toy(tmp_path: Path, run_py: str = TOY_RUN, contract: str = "2.0.0") -> Path:
    d = tmp_path / "toy"
    (d / "container").mkdir(parents=True)
    (d / "container" / "run.py").write_text(run_py)
    (d / "hp.schema.json").write_text('{"properties": {"lr": {"type": "number"}}}')
    (d / "model.yaml").write_text(
        f"name: Toy\nversion: 0.1.0\ncontract_version: {contract}\nsupported_omics: [any]\n"
        "runtime: {image: 'toy:dev'}\nhyperparameters_schema: hp.schema.json\n")
    return d


def test_builtin_model_static_checks() -> None:
    r = check(REPO / "store" / "models" / "pca")
    by = {c.name: c for c in r.checks}
    assert r.ok, r.render()
    assert by["contract v2"].ok and by["no hardcoded contract paths"].ok
    assert not by["image identity"].ok and by["image identity"].level == "warn"
    assert "strict mode refuses it" in by["image identity"].detail


def test_toy_model_runs_against_fixture(tmp_path, capsys) -> None:
    d = _toy(tmp_path)
    assert cli_entrypoints.main(["dev", str(d), "--run", "--timeout", "120"]) == 0, \
        capsys.readouterr().out
    out = capsys.readouterr().out
    assert "[PASS] outputs satisfy the contract" in out and "[WARN] decimal parameters" in out


def test_hardcoded_paths_and_bad_outputs_fail(tmp_path) -> None:
    bad = _toy(tmp_path, run_py='DATA = "/input/data.h5mu"  # hardcoded\nprint(DATA)\n',
               contract="1.0.0")
    r = check(bad, run=True, timeout=120)
    by = {c.name: c for c in r.checks}
    assert not r.ok
    assert not by["no hardcoded contract paths"].ok
    assert by["contract v2"].level == "warn" and not by["contract v2"].ok
    assert not by["outputs satisfy the contract"].ok  # ran, wrote nothing
