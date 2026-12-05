"""PCA model container entrypoint.

Implements the model container contract: reads the read-only input MuData and the job spec at the paths
named by ``MVR_INPUT_DATA_PATH`` and
``MVR_JOB_SPEC_PATH`` (contract v2: ``/input/eval/data.h5mu``, ``/run/job_spec.json``), runs PCA,
and writes its latent embedding and metrics under ``/output/`` (the only
writable tree). Host paths never appear inside this module — all I/O goes
through ``multiverse.worker`` helpers bound to the contract paths.
"""

import random
from typing import Union

import anndata as ad
import numpy as np
import scanpy as sc
from multiverse.worker import (OUTPUT_DIR, ModelFactory, anndata_concatenate,
                        build_model_config, get_logger, load_input_mudata,
                        load_job_spec, preprocess_mudata,
                        resolve_labels_key_params, resolve_preprocess_params,
                        setup_container_logging)

logger = get_logger(__name__)


class PCAModel(ModelFactory):
    """Principal Component Analysis (PCA) model wrapper.

    Performs PCA on concatenated multimodal data to generate low-dimensional
    latent embeddings.

    Attributes:
        n_components (int): The number of principal components to calculate.
        device (str): Computation device (e.g., "cpu").
        gpu_mode (bool): Flag indicating if GPU acceleration is used.
    """

    def __init__(
        self,
        dataset: ad.AnnData,
        dataset_name: str,
        config_path: Union[str, dict],
        is_gridsearch: bool = False,
        cell_type_key: str = "cell_type",
        batch_key: str = "batch",
    ):
        """Initializes the PCAModel.

        Args:
            dataset (ad.AnnData): Concatenated multimodal AnnData object.
            dataset_name (str): Name of the dataset.
            config_path: Path to the JSON configuration file or an in-memory config dict.
            is_gridsearch (bool): Flag indicating if this is a grid search run.
                Defaults to False.
            cell_type_key (str): Key in .obs for cell type annotations. Defaults to "cell_type".
            batch_key (str): Key in .obs for batch annotations. Defaults to "batch".

        Raises:
            ValueError: If 'pca' configuration is not found in the model parameters.
        """
        logger.info("Initializing PCA Model")

        super().__init__(
            dataset,
            dataset_name,
            config_path=config_path,
            model_name="pca",
            is_gridsearch=is_gridsearch,
            cell_type_key=cell_type_key,
            batch_key=batch_key,
        )

        if self.model_name not in self.model_params:
            raise ValueError(
                f"'{self.model_name}' configuration not found in the model parameters."
            )

        pca_params = self.model_params.get(self.model_name)

        self.n_components = pca_params.get("n_components")
        self.device = pca_params.get("device")
        self.umap_random_state = pca_params.get("umap_random_state")
        self.umap_color_type = pca_params.get("umap_color_type")

        logger.info(
            f"PCA initialized with {self.dataset_name}, {self.n_components} components."
        )

    def train(self):
        """Calculates principal components on the dataset."""
        logger.info("Training PCA Model")

        if "highly_variable" in self.dataset.var.keys():
            sc.pp.pca(self.dataset, n_comps=self.n_components, use_highly_variable=True)
        else:
            sc.pp.pca(
                self.dataset, n_comps=self.n_components, use_highly_variable=False
            )

        self.dataset.obsm[self.latent_key] = self.dataset.obsm["X_pca"]
        self.variance_ratio = self.dataset.uns["pca"]["variance_ratio"]

        logger.info(f"Training PCA completed with {self.n_components} components")
        logger.info(f"Total variance explained: {sum(self.variance_ratio)}")

    def evaluate_model(self):
        """Evaluates the PCA model by calculating the total explained variance.

        Writes the resulting metrics to a JSON file.

        Raises:
            IOError: If the metrics file cannot be written.
        """
        requested = self.config_dict.get("metrics", {}).get("model_metrics")
        metrics = {}
        if hasattr(self, "variance_ratio"):
            if requested is None or "total_variance" in requested:
                total_variance = sum(self.variance_ratio)
                logger.info(f"Total Variance Explained: {total_variance}")
                metrics["total_variance"] = total_variance
        else:
            logger.warning("PCA variance ratio not available in the model.")

        logger.info(f"Evaluation metrics: {metrics}")
        self.write_metrics(metrics)


def main() -> None:
    """Container entry: load job spec and data, preprocess, train, write outputs.

    ``cell_type_key`` and ``batch_key`` are fixed to ``cell_type`` / ``batch`` until
    job-spec overrides exist.
    """
    setup_container_logging(OUTPUT_DIR)
    logger.info("PCA container run script started.")
    job_spec = load_job_spec()
    config = build_model_config("pca", job_spec, OUTPUT_DIR)

    seed = config.get("seed") or 42
    random.seed(seed)
    np.random.seed(seed)

    label_keys = resolve_labels_key_params(job_spec)
    cell_type_key = label_keys["cell_type_key"]
    batch_key = label_keys["batch_key"]
    params = config["model"].get("pca", {})
    n_components = params.get("n_components", 50)
    try:

        mudata_obj = load_input_mudata()
        modalities = list(mudata_obj.mod.keys())
        # Preprocessing is resolved from the job spec (run manifest / GUI),
        # falling back to these built-in defaults when unspecified (issue #22).
        config["preprocess_params"] = resolve_preprocess_params(
            job_spec,
            modalities,
            {
                "n_top_genes": 1000,
                "scale": {
                    mod: False for mod in modalities
                },  # Skip scaling to preserve count-based nature of the data
                "normalization_target_sum": 1e4,
                "log_normalization": True,
            },
        )
        mudata_obj = preprocess_mudata(
            mudata_obj,
            config["preprocess_params"],
            cell_type_key=cell_type_key,
            batch_key=batch_key,
        )
        dataset_name = job_spec.get("dataset_slug", "dataset")
        data_concat = anndata_concatenate(
            mdata=mudata_obj,
            selected_modalities=modalities,
            cell_type_key=cell_type_key,
            batch_key=batch_key,
        )
    except Exception as e:
        logger.error(f"Failed to load and concatenate input data: {e}")
        raise

    logger.info(f"Running PCA with n_components={n_components}")
    try:
        pca_model = PCAModel(
            dataset=data_concat,
            dataset_name=dataset_name,
            config_path=config,
            cell_type_key=cell_type_key,
            batch_key=batch_key,
        )
        pca_model.train()
        pca_model.save_latent()
        pca_model.umap()
        pca_model.evaluate_model()
        logger.info(f"PCA model run for {dataset_name} completed successfully.")

    except Exception as e:
        logger.error(f"An error occurred during PCA model run: {e}")
        raise


if __name__ == "__main__":
    main()
