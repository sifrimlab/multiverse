"""Registration commands: ``init``, ``data register|preprocess``,
``model register|build`` (and their deprecated names). They write the catalog
event log (``multiverse.catalog.register``), the only source of truth.

Moved out of the retired ``multiverse.runner.cli`` (0.3.0); only the
registration verbs survive. ``multiverse.cli_entrypoints`` dispatches here and
keeps the catalog in step after a successful registration.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

from .ingestion import (preprocess_dataset, register_from_manifest,
                        resolve_manifest_path)
from .models_ingest import (load_model_manifest, register_model_from_manifest,
                            resolve_model_manifest_path)


def init_state_root() -> Path:
    """Create the state root's store and catalog directories (idempotent)."""
    from .state_paths import resolve_state_root

    root = resolve_state_root()
    for sub in ("store/datasets", "store/models", "catalog"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def build_local_model(manifest):
    """Build a model image locally (needs the docker Python package)."""
    try:
        from .builder import build_local_model as _build
    except ImportError as exc:
        raise RuntimeError(
            "Model image builds require the docker Python package. "
            "Install the Docker dependencies before running build commands."
        ) from exc
    return _build(manifest)


def _slug_or_manifest(p: argparse.ArgumentParser, store: str, manifest: str) -> None:
    p.add_argument("--slug", required=False, help=f"Slug under store/{store}/<slug>/")
    p.add_argument("--manifest", required=False, help=f"Explicit path to {manifest}")


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="multiverse", description="Multiverse registration")
    sub = ap.add_subparsers(dest="command", help="Available commands")

    reg = sub.add_parser("register-dataset", help="Register a dataset from dataset.yaml")
    _slug_or_manifest(reg, "datasets", "dataset.yaml")
    reg.add_argument("--update", action="store_true",
                     help="Update existing registry row when manifest changed.")

    pre = sub.add_parser("preprocess-dataset",
                         help="Fuse raw modality files into processed.h5mu (run after register-dataset)")
    _slug_or_manifest(pre, "datasets", "dataset.yaml")

    sub.add_parser("init-db", help="Create the state root (store and catalog directories)")

    mreg = sub.add_parser("register-model", help="Register a model from model.yaml")
    _slug_or_manifest(mreg, "models", "model.yaml")
    mreg.add_argument("--build", action="store_true",
                      help="Build local Docker image after registration")
    mreg.add_argument("--set-sif-path", default=None,
                      help="After registration, record this SIF for the model in the catalog (degraded).")

    models = sub.add_parser("models", help="Model registry/build commands")
    msub = models.add_subparsers(dest="models_command", help="Models commands")
    m_reg = msub.add_parser("register", help="Register a model from model.yaml")
    _slug_or_manifest(m_reg, "models", "model.yaml")
    m_reg.add_argument("--build", action="store_true",
                       help="Build local Docker image after registration")
    m_build = msub.add_parser("build", help="Build a model image locally from model.yaml")
    _slug_or_manifest(m_build, "models", "model.yaml")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = parser()
    args = ap.parse_args(argv)

    if args.command == "init-db":
        print(f"State root initialized: {init_state_root()}")
    elif args.command == "register-dataset":
        manifest_path = resolve_manifest_path(manifest_path=args.manifest, slug=args.slug)
        try:
            result = register_from_manifest(str(manifest_path),
                                            update=True if args.update else None)
        except RuntimeError as exc:
            choice = input(f"{exc} Update now? [y/N]: ").strip().lower()
            if choice not in {"y", "yes"}:
                print("Skipped update.")
                return 0
            result = register_from_manifest(str(manifest_path), update=True)
        print(result["message"])
        print(f"Dataset slug '{result['slug']}' is in the catalog.")
    elif args.command == "preprocess-dataset":
        manifest_path = resolve_manifest_path(manifest_path=args.manifest, slug=args.slug)
        print(f"Processed dataset written to: {preprocess_dataset(str(manifest_path))}")
    elif args.command == "register-model":
        model_manifest = resolve_model_manifest_path(manifest_path=args.manifest, slug=args.slug)
        result = register_model_from_manifest(str(model_manifest), build=args.build)
        print(result["message"])
        print(f"Model slug '{result['slug']}' registered at version {result['version']}.")
        if args.set_sif_path:
            from .catalog import CatalogLog
            from .catalog.register import bind_sif
            from .state_paths import resolve_state_root

            where = f"{result['slug']}@{result['version']}"
            # A SIF named by path has no derivation evidence: degraded (ADR 0002).
            if bind_sif(CatalogLog(resolve_state_root()), result["slug"], result["version"],
                        args.set_sif_path, degraded=True):
                print(f"sif_path updated to '{args.set_sif_path}' for {where}.")
            else:
                print(f"Warning: no row found to update sif_path for {where}.")
    elif args.command == "models":
        model_manifest = None
        if args.models_command in ("register", "build"):
            model_manifest = resolve_model_manifest_path(manifest_path=args.manifest, slug=args.slug)
        if args.models_command == "register":
            result = register_model_from_manifest(str(model_manifest), build=args.build)
            print(result["message"])
            if args.build:
                print(f"Built local image: {result['docker_image']}")
        elif args.models_command == "build":
            built = build_local_model(load_model_manifest(str(model_manifest)))
            print(f"Built local image: {built}" if built
                  else "Remote image expected, skipping local build.")
        else:
            ap.parse_args(["models", "--help"])
    else:
        ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
