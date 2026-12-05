"""Regression tests for issue #29 — re-registering a deleted model.

After a model is deactivated and then re-registered with an *unchanged*
manifest (same manifest hash), it must reappear as active. The legacy code once
short-circuited on an unchanged hash, leaving a deleted row stuck at INACTIVE
even though re-registration reported success. Since 0.3.0 the catalog event log
is the only registry.
"""

from __future__ import annotations

from pathlib import Path

from multiverse.catalog import CatalogLog


def _write_model_manifest(tmp_path: Path) -> Path:
    model_dir = tmp_path / "store" / "models" / "demo"
    model_dir.mkdir(parents=True, exist_ok=True)
    manifest = model_dir / "model.yaml"
    manifest.write_text(
        "name: demo\n"
        'version: "1.0.0"\n'
        'supported_omics: ["rna"]\n'
        "runtime:\n"
        '  image: "multiverse-demo:1.0.0"\n',
        encoding="utf-8",
    )
    return manifest


def test_reregister_deleted_model_reactivates(tmp_path: Path) -> None:
    from multiverse.models_ingest import register_model_from_manifest

    manifest = _write_model_manifest(tmp_path)
    log = CatalogLog(tmp_path)

    # 1. Register; re-registering the unchanged manifest appends nothing.
    assert register_model_from_manifest(str(manifest), state_root=tmp_path)["action"] != "noop"
    assert [m.slug for m in log.models()] == ["demo"]
    n = log.verify()
    assert register_model_from_manifest(str(manifest), state_root=tmp_path)["action"] == "noop"
    assert log.verify() == n

    # 2. Deactivate.
    log.append("model_deactivated", {"slug": "demo", "version": "1.0.0"})
    assert log.models() == []

    # 3. Re-register the *unchanged* manifest. The model must come back active.
    assert register_model_from_manifest(str(manifest), state_root=tmp_path)["action"] != "noop"
    assert [m.slug for m in log.models()] == ["demo"]
