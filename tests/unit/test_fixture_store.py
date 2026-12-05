"""M0 committed fixture store: a tiny dataset and a toy model buildable in CI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import h5py

from multiverse.canonical import blob_digest
from multiverse.catalog.fingerprint import obs_count
from multiverse.contract.layout import contract_env
from multiverse.models_ingest import load_model_manifest

STORE = Path(__file__).resolve().parents[1] / "fixtures" / "store"
TINY = STORE / "datasets" / "tiny" / "tiny.h5mu"
TINY_DIGEST = "sha256:615f8e304f07fb4141f64be6c783f997d27b90a5a80fb1b49c9be03afd0f021e"


def test_tiny_dataset_is_pinned_and_regenerates_byte_identical(tmp_path) -> None:
    assert blob_digest(TINY.read_bytes()) == TINY_DIGEST and obs_count(str(TINY)) == 24
    out = tmp_path / "t.h5mu"
    subprocess.run([sys.executable, str(TINY.with_name("make_tiny.py")), str(out)], check=True,
                   capture_output=True)
    assert out.read_bytes() == TINY.read_bytes()


def test_toy_model_runs_on_contract_paths(tmp_path) -> None:
    manifest = load_model_manifest(str(STORE / "models" / "toy" / "model.yaml"))
    assert manifest.contract_version.startswith("2") and manifest.contract_status == "v2-provisional"
    spec = tmp_path / "job_spec.json"
    spec.write_text(json.dumps({"hyperparameters": {"toy": {"n_components": 3}}, "seed": 1}))
    env = {**os.environ, **contract_env("2.0.0"), "MVR_JOB_SPEC_PATH": str(spec),
           "MVR_INPUT_DATA_PATH": str(TINY), "MVR_OUTPUT_DIR": str(tmp_path)}
    subprocess.run([sys.executable, str(STORE / "models" / "toy" / "container" / "run.py")],
                   env=env, check=True, capture_output=True)
    with h5py.File(tmp_path / "embeddings.h5") as f:
        assert f["latent"].shape == (24, 3)
