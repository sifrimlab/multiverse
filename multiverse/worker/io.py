"""Container I/O: job spec, MuData load/save, and shared preprocessing."""

from __future__ import annotations

import json
import os
import tempfile
from typing import Any, Dict, Optional, Union

import anndata as ad
import h5py
import mudata as md
import numpy as np
import pandas as pd

from .logging import get_logger, setup_logging

logger = get_logger(__name__)

OUTPUT_DIR = os.environ.get("MVR_OUTPUT_DIR", "/output")
INPUT_DATA_PATH = os.environ.get("MVR_INPUT_DATA_PATH", "/input/data.h5mu")
JOB_SPEC_PATH = os.environ.get(
    "MVR_JOB_SPEC_PATH", os.path.join(OUTPUT_DIR, "job_spec.json")
)
# Contract v2 (SPEC-02): content-addressed assets, e.g. pretrained weights.
ASSETS_DIR = os.environ.get("MVR_ASSETS_DIR", "/input/assets")


def job_seeds(job_spec: Dict[str, Any]) -> Dict[str, int]:
    """SPEC-01 seed table from a contract-v2 job spec, parsed exactly (erratum E1).

    Use ``seeds["numpy"]``, ``seeds["torch"]``, ``seeds["python_random"]`` …
    ``PYTHONHASHSEED`` is already applied by the executor before start-up.
    """
    from ..canonical import parse_seed_table

    return parse_seed_table(job_spec["seeds"])


CHECKPOINT_DIR = os.environ.get("MVR_CHECKPOINT_DIR", os.path.join(OUTPUT_DIR, "checkpoint"))


def _checkpoint_dir() -> str:
    return os.environ.get("MVR_CHECKPOINT_DIR", CHECKPOINT_DIR)


def save_checkpoint(name: str, data: bytes) -> str:
    """Atomically write checkpoint ``name`` (temp + fsync + rename).

    Grace periods before preemption vary and can be zero, so a checkpoint is
    either the previous complete one or the new complete one — never torn.
    """
    if "/" in name or name.startswith("."):
        raise ValueError(f"invalid checkpoint name {name!r}")
    os.makedirs(_checkpoint_dir(), exist_ok=True)
    final = os.path.join(_checkpoint_dir(), name)
    tmp = f"{final}.tmp.{os.getpid()}"
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, final)
    return final


def load_checkpoint(name: str) -> Optional[bytes]:
    path = os.path.join(_checkpoint_dir(), name)
    try:
        with open(path, "rb") as fh:
            return fh.read()
    except FileNotFoundError:
        return None


def resume_from(job_spec: Dict[str, Any]) -> Optional[str]:
    """Attempt id this run resumes from (checkpoints seeded), or None."""
    return (job_spec.get("resume") or {}).get("from_attempt")


def asset_path(name: str) -> str:
    """Path of asset ``name`` (contract v2). Raises if the job declared none."""
    path = os.path.join(ASSETS_DIR, name)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"asset {name!r} not mounted; declare it under the job's `assets` "
            "in the run manifest (contract v2)"
        )
    return path


def setup_container_logging(output_dir: str = OUTPUT_DIR) -> None:
    """Ensure ``output_dir`` exists and configure file logging under it."""
    os.makedirs(output_dir, exist_ok=True)
    setup_logging(output_dir)


def load_job_spec(path: str = JOB_SPEC_PATH) -> Dict[str, Any]:
    """Load the JSON job specification written by the orchestrator."""
    with open(path, "r", encoding="utf-8") as fp:
        return json.load(fp)


def load_input_mudata(path: str = INPUT_DATA_PATH) -> md.MuData:
    """Read the input ``.h5mu`` file (default: ``MVR_INPUT_DATA_PATH``)."""
    return md.read_h5mu(path)


def build_model_config(
    model_name: str,
    job_spec: Dict[str, Any],
    output_dir: str = OUTPUT_DIR,
) -> Dict[str, Any]:
    """Build the nested config dict expected by ``ModelFactory`` wrappers."""
    params = job_spec.get("hyperparameters", {})
    scoped = {model_name: params.get(model_name, params)}
    return {
        "output_dir": output_dir,
        "seed": job_spec.get("seed"),
        "model": scoped,
    }


def save_embeddings(latent: np.ndarray, output_dir: str = OUTPUT_DIR) -> str:
    """Atomically write latent matrix to <output_dir>/embeddings.h5 (key: 'latent')."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "embeddings.h5")
    tmp = path + ".tmp"
    arr = np.asarray(latent, dtype=np.float32)
    with h5py.File(tmp, "w") as f:
        f.create_dataset("latent", data=arr)
    os.rename(tmp, path)
    logger.info(f"Embeddings saved to {path} — shape {arr.shape}")
    return path


def save_umap(
    latent: np.ndarray,
    obs: "pd.DataFrame",
    output_dir: str = OUTPUT_DIR,
    color_key: str = "cell_type",
    random_state: int = 42,
) -> "str | None":
    """Generate UMAP from latent embeddings and save to <output_dir>/umap.png.

    Non-fatal: returns None and logs a warning on failure so the container
    run is not aborted due to a visualization error.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import scanpy as sc

        tmp = ad.AnnData(obs=obs.copy())
        tmp.obsm["X_latent"] = np.asarray(latent, dtype=np.float32)

        neighbors_with_fallback(sc, tmp, use_rep="X_latent", random_state=random_state)
        sc.tl.umap(tmp, random_state=random_state)

        effective_color = color_key if color_key and color_key in tmp.obs else None
        sc.pl.umap(tmp, color=effective_color, show=False)

        path = os.path.join(output_dir, "umap.png")
        fd, tmp_path = tempfile.mkstemp(
            prefix=".umap-",
            suffix=".png",
            dir=output_dir,
        )
        os.close(fd)
        try:
            plt.savefig(tmp_path, format="png", bbox_inches="tight", dpi=150)
            os.replace(tmp_path, path)
        finally:
            plt.close()
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        logger.info(f"UMAP saved to {path}")
        return path
    except Exception as exc:
        logger.warning(f"UMAP generation failed (non-fatal): {exc}")
        return None


def anndata_concatenate(
    mdata: md.MuData = None,
    adata_list: list = None,
    selected_modalities: list = None,
    obs: pd.DataFrame = None,
    cell_type_key: str = "cell_type",
    batch_key: str = "batch",
) -> ad.AnnData:
    """Fuse modalities and concatenate along the variable axis."""
    if adata_list is not None and mdata is not None:
        raise ValueError("Provide either adata_list or mdata, not both.")
    if adata_list is None and mdata is None:
        raise ValueError("Either adata_list or mdata must be provided.")
    if selected_modalities is None and mdata is None:
        raise ValueError(
            "selected_modalities has to be provided when mdata is not provided."
        )
    if obs is None and mdata is None:
        raise ValueError("obs has to be provided when mdata is not provided.")
    if obs is None:
        obs = mdata.obs
    if selected_modalities is None and mdata is not None:
        selected_modalities = list(mdata.mod.keys())

    if adata_list is None:
        list_mod_adata = [
            mdata[m] for m in selected_modalities if m in mdata.mod.keys()
        ]
    else:
        list_mod_adata = adata_list
    adata_concat = ad.concat(
        list_mod_adata,
        axis="var",
        label=cell_type_key,
        merge="unique",
        uns_merge="unique",
    )
    adata_concat.obs[batch_key] = obs[batch_key]
    adata_concat.obs[cell_type_key] = obs[cell_type_key]
    adata_concat.obs["modality"] = np.zeros(adata_concat.n_obs, dtype=int)
    return adata_concat


def load_config(config_path: Union[str, dict] = "./config.json"):
    """Load the configuration from a JSON file or return an in-memory dict unchanged."""
    if isinstance(config_path, dict):
        return config_path

    try:
        logger.info("Loading .json file")
        with open(config_path, "r", encoding="utf-8") as file:
            config = json.load(file)
        logger.info("Information from json file loaded successfully.")
    except FileNotFoundError:
        logger.error(f"Configuration file not found at {config_path}")
        raise
    except json.JSONDecodeError as e:
        logger.error(f"Error decoding JSON from {config_path}: {e}")
        raise
    except Exception as e:
        logger.error(
            f"An unexpected error occurred while loading the configuration file: {e}"
        )
        raise
    return config


def resolve_preprocess_params(job_spec, modalities, defaults):
    """Resolve effective preprocessing parameters for a run (issue #22)."""
    resolved = dict(defaults or {})
    if "scale" in resolved and not isinstance(resolved["scale"], dict):
        resolved["scale"] = {mod: bool(resolved["scale"]) for mod in modalities}

    overrides = (job_spec or {}).get("preprocessing") or {}
    for key, val in dict(overrides).items():
        if val is None:
            continue
        if key == "scale":
            if isinstance(val, dict):
                merged = dict(resolved.get("scale") or {})
                merged.update({m: bool(v) for m, v in val.items()})
                resolved["scale"] = merged
            else:
                resolved["scale"] = {mod: bool(val) for mod in modalities}
        else:
            resolved[key] = val
    return resolved


def resolve_labels_key_params(job_spec, defaults=None):
    """Resolve effective label key parameters for a run."""
    resolved = {"cell_type_key": "cell_type", "batch_key": "batch"}
    for key, val in (defaults or {}).items():
        if val is not None:
            resolved[key] = val
    for key in ("cell_type_key", "batch_key"):
        val = (job_spec or {}).get(key)
        if val is not None:
            resolved[key] = val
    return resolved


def preprocess_mudata(
    mdata,
    preprocess_params,
    cell_type_key="cell_type",
    batch_key="batch",
):
    """Preprocess MuData while keeping all modalities cell-aligned."""
    import scanpy as sc  # type: ignore[import-untyped]

    modalities = list(mdata.mod.keys())

    for modality in modalities:
        logger.info(f"Preprocessing modality: {modality}")
        sc.pp.filter_genes(mdata.mod[modality], min_cells=1)

    common_cells = None

    for modality in modalities:
        adata = mdata.mod[modality]

        counts_per_cell = np.asarray(adata.X.sum(axis=1)).ravel()
        valid_cells = adata.obs_names[counts_per_cell > 0]

        if common_cells is None:
            common_cells = set(valid_cells)
        else:
            common_cells &= set(valid_cells)

    common_cells = sorted(common_cells)

    for modality in modalities:
        mdata.mod[modality] = mdata.mod[modality][common_cells].copy()

    mdata.update()

    for modality in modalities:
        adata = mdata.mod[modality]

        if modality.lower() == "rna":
            target_sum = preprocess_params.get("normalization_target_sum", None)

            if target_sum is not None:
                sc.pp.normalize_total(
                    adata,
                    target_sum=target_sum,
                )

            if preprocess_params.get(
                "log_normalization",
                False,
            ):
                sc.pp.log1p(adata)

    n_top_genes = preprocess_params.get("n_top_genes")

    if n_top_genes is not None:
        for modality in modalities:
            adata = mdata.mod[modality]
            if adata.n_vars <= n_top_genes:
                logger.warning(
                    f"Warning: Modality '{modality}' has only {adata.n_vars} features, which is less than or equal to n_top_genes={n_top_genes}. Skipping HVG selection for this modality."
                )

            hvg_flavor = (
                "seurat"
                if (
                    modality.lower() == "rna"
                    and preprocess_params.get("log_normalization", False)
                )
                else "seurat_v3"
            )

            sc.pp.highly_variable_genes(
                adata,
                n_top_genes=min(
                    n_top_genes,
                    adata.n_vars,
                ),
                flavor=hvg_flavor,
            )

            mdata.mod[modality] = adata[
                :,
                adata.var["highly_variable"],
            ].copy()

        mdata.update()

    modality_scaling = preprocess_params.get("scale", {})
    for modality in modalities:
        if modality_scaling.get(modality, False):
            sc.pp.scale(mdata.mod[modality])

        mdata.update()

    ref_obs = mdata.mod[modalities[0]].obs

    mdata.obs[cell_type_key] = (
        ref_obs[cell_type_key] if cell_type_key in ref_obs.columns else "unknown"
    )

    mdata.obs[batch_key] = (
        ref_obs[batch_key] if batch_key in ref_obs.columns else "unknown"
    )
    mdata.var_names_make_unique()
    logger.info("Preprocessing completed.")
    return mdata


def neighbors_with_fallback(sc, adata, **kw) -> None:
    """``sc.pp.neighbors``, falling back to exact kNN (``transformer="sklearn"``)
    when the approximate backend returns a sparse *array* that this scanpy
    cannot read (scanpy 1.10/1.11 call ``.getnnz`` on it; newer pynndescent
    returns ``csr_array``, which has none). Seen on every model image built
    from a fresh environment. Affects the UMAP plot only, not the latent."""
    try:
        sc.pp.neighbors(adata, **kw)
    except AttributeError as exc:
        if "getnnz" not in str(exc):
            raise
        logger.warning("scanpy cannot read the approximate kNN graph (%s); "
                       "using exact kNN (transformer='sklearn') for the UMAP", exc)
        sc.pp.neighbors(adata, transformer="sklearn", **kw)
