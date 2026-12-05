"""Regenerate tiny.h5mu (deterministic): 24 cells, rna (30 genes) + adt (6)."""

import sys
from pathlib import Path

import anndata as ad
import mudata as md
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
obs = pd.DataFrame({"cell_type": np.repeat(["A", "B", "C"], 8),
                    "batch": np.tile(["b1", "b2"], 12)},
                   index=[f"cell{i}" for i in range(24)])
mods = {}
for name, n in (("rna", 30), ("adt", 6)):
    shift = np.repeat(np.arange(3), 8)[:, None] * 2.0
    x = rng.poisson(1.0 + shift, size=(24, n)).astype(np.float32)
    mods[name] = ad.AnnData(x, obs=obs.copy(),
                            var=pd.DataFrame(index=[f"{name}{j}" for j in range(n)]))
mdata = md.MuData(mods)
mdata.obs["cell_type"], mdata.obs["batch"] = obs["cell_type"], obs["batch"]
out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("tiny.h5mu"))
mdata.write(out)
print(out)
