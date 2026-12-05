"""Issue #39 — slug→manifest resolution when the state dir is outside the repo.

The runtime *state store* (``$MULTIVERSE_STATE_DIR/store``) and the shipped
*source store* (``<repo>/store``) are distinct. Built-in model/dataset
manifests live only in the source store, so a slug lookup must fall back to it
when the state store is external. Before the fix, ``register-model --slug pca``
(and the Makefile bulk-register targets) raised ``FileNotFoundError`` whenever
``$MULTIVERSE_STATE_DIR`` pointed outside the checkout; the existing
``test_state_paths.py`` never exercised that split because it always used a
single self-consistent tmp root.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from multiverse import state_paths
from multiverse.ingestion import resolve_manifest_path
from multiverse.models_ingest import resolve_model_manifest_path

pytestmark = pytest.mark.control_plane


def _write(path: Path, text: str = "name: x\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _external_state_and_builtin(tmp_path, monkeypatch):
    """Point the state store at an empty external dir and the source store at a
    separate tmp tree; return the two store roots."""
    external_state = tmp_path / "external_state" / "store"
    source_store = tmp_path / "repo" / "store"
    monkeypatch.setenv("MULTIVERSE_STATE_DIR", str(external_state.parent))
    monkeypatch.setattr(state_paths, "BUILTIN_STORE_DIR", source_store)
    return external_state, source_store


def test_model_slug_falls_back_to_builtin_when_state_external(tmp_path, monkeypatch):
    _, source_store = _external_state_and_builtin(tmp_path, monkeypatch)
    builtin = _write(source_store / "models" / "foo" / "model.yaml")

    resolved = resolve_model_manifest_path(slug="foo")
    assert resolved == builtin.resolve()
    assert resolved.is_file()


def test_dataset_slug_falls_back_to_builtin_when_state_external(tmp_path, monkeypatch):
    _, source_store = _external_state_and_builtin(tmp_path, monkeypatch)
    builtin = _write(source_store / "datasets" / "bar" / "dataset.yaml")

    resolved = resolve_manifest_path(slug="bar")
    assert resolved == builtin.resolve()
    assert resolved.is_file()


def test_state_store_takes_precedence_over_builtin(tmp_path, monkeypatch):
    external_state, source_store = _external_state_and_builtin(tmp_path, monkeypatch)
    # Both stores define the slug; the user's state-store copy must win.
    state_copy = _write(external_state / "models" / "foo" / "model.yaml", "name: state\n")
    _write(source_store / "models" / "foo" / "model.yaml", "name: builtin\n")

    resolved = resolve_model_manifest_path(slug="foo")
    assert resolved == state_copy.resolve()


def test_unknown_slug_returns_state_store_path(tmp_path, monkeypatch):
    external_state, _ = _external_state_and_builtin(tmp_path, monkeypatch)
    # Neither store has 'nope' → the conventional state-store path is returned
    # so the downstream not-found error names the expected location.
    resolved = resolve_model_manifest_path(slug="nope")
    assert resolved == (external_state / "models" / "nope" / "model.yaml").resolve()
    assert not resolved.is_file()


def test_explicit_manifest_path_bypasses_stores(tmp_path, monkeypatch):
    _external_state_and_builtin(tmp_path, monkeypatch)
    explicit = _write(tmp_path / "somewhere" / "model.yaml")
    assert resolve_model_manifest_path(manifest_path=str(explicit)) == explicit.resolve()


def test_real_builtin_pca_resolves_with_external_state(tmp_path, monkeypatch):
    """End-to-end with the REAL shipped source store: a built-in slug resolves
    even though the state store is an empty external directory."""
    # Only redirect the state store; leave BUILTIN_STORE_DIR at the real repo store.
    monkeypatch.setenv("MULTIVERSE_STATE_DIR", str(tmp_path / "external"))
    resolved = resolve_model_manifest_path(slug="pca")
    assert resolved.is_file(), resolved
    assert resolved.parts[-3:] == ("models", "pca", "model.yaml")


# --- build-sif def_file resolution (issue #39 secondary site) ----------------


def test_build_sif_def_file_resolves_from_source_store(tmp_path, monkeypatch):
    """A built-in model's repo-root-relative def_file resolves against the
    source store's repo root, even with an external state dir."""
    from multiverse.cli_entrypoints import _resolve_def_file

    source_store = tmp_path / "repo" / "store"
    monkeypatch.setattr(state_paths, "BUILTIN_STORE_DIR", source_store)
    def_file = _write(
        source_store / "models" / "foo" / "container" / "Singularity.def",
        "Bootstrap: docker\n",
    )
    manifest_path = source_store / "models" / "foo" / "model.yaml"

    resolved = _resolve_def_file(
        "store/models/foo/container/Singularity.def", manifest_path
    )
    assert resolved == def_file.resolve()


def test_build_sif_def_file_manifest_relative(tmp_path, monkeypatch):
    """A user manifest's manifest-dir-relative def_file still resolves."""
    from multiverse.cli_entrypoints import _resolve_def_file

    monkeypatch.setattr(state_paths, "BUILTIN_STORE_DIR", tmp_path / "repo" / "store")
    manifest_dir = tmp_path / "user" / "mymodel"
    def_file = _write(manifest_dir / "Singularity.def", "Bootstrap: docker\n")

    resolved = _resolve_def_file("Singularity.def", manifest_dir / "model.yaml")
    assert resolved == def_file.resolve()


def test_build_sif_def_file_missing_returns_none(tmp_path, monkeypatch):
    from multiverse.cli_entrypoints import _resolve_def_file

    monkeypatch.setattr(state_paths, "BUILTIN_STORE_DIR", tmp_path / "repo" / "store")
    assert (
        _resolve_def_file("nope/Singularity.def", tmp_path / "m" / "model.yaml") is None
    )
