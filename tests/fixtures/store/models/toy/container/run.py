"""Toy contract-v2 model: truncated SVD of the concatenated modalities.

Reads only the contract paths from the environment the executor sets
(SPEC-02 §4); writes /output/embeddings.h5 (dataset ``latent``, obs order).
"""

import json
import os
from pathlib import Path

import h5py
import numpy as np

spec = json.loads(Path(os.environ.get("MVR_JOB_SPEC_PATH", "/run/job_spec.json")).read_text())
hp = spec.get("hyperparameters") or {}
k = int(hp.get("toy", hp).get("n_components", 2))  # nested under the model slug, or flat
with h5py.File(os.environ.get("MVR_INPUT_DATA_PATH", "/input/eval/data.h5mu"), "r") as f:
    x = np.hstack([np.asarray(f["mod"][m]["X"], dtype=np.float64) for m in sorted(f["mod"])])
x -= x.mean(axis=0)
u, s, _ = np.linalg.svd(x, full_matrices=False)
latent = (u[:, :k] * s[:k]).astype(np.float32)
out = Path(os.environ.get("MVR_OUTPUT_DIR", "/output"))
with h5py.File(out / "embeddings.h5", "w") as f:
    f.create_dataset("latent", data=latent)
(out / "metrics.json").write_text(json.dumps({"model_metrics": {"explained": float(s[:k].sum() / s.sum())}}))
print(f"toy: latent {latent.shape}")
