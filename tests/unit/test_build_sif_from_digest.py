"""ADR 0002: build-sif derives the SIF from the pinned OCI digest by default."""

from __future__ import annotations

import stat

from multiverse import cli_entrypoints
from multiverse.catalog import CatalogLog

DIG = "sha256:" + "ab" * 32
FAKE = "#!/bin/sh\n[ \"$1\" = pull ] && { shift; [ \"$1\" = --force ] && shift; printf SIF > \"$1\"; exit 0; }\nexit 2\n"


def _fake_apptainer(tmp_path, monkeypatch):
    b = tmp_path / "bin"
    b.mkdir()
    (b / "apptainer").write_text(FAKE)
    (b / "apptainer").chmod(0o755 | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{b}:/usr/bin:/bin")


def test_catalog_digest_is_the_default_source(tmp_path, monkeypatch, capsys) -> None:
    _fake_apptainer(tmp_path, monkeypatch)
    state = tmp_path / "state"
    log = CatalogLog(state)
    log.append("model_registered", {"slug": "pca", "version": "1.0.0",
                                    "image": "ghcr.io/lab/pca:1.0.0", "image_digest": DIG})
    rc = cli_entrypoints.main(["model", "build-sif", "--slug", "pca", "--state-root", str(state)])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert f"built_from {DIG}" in out
    m = log.model_latest("pca")
    assert m.sif_path.endswith(f"{'ab' * 32}.sif") and not m.sif_degraded


def test_bad_digest_reference_is_refused(tmp_path, monkeypatch, capsys) -> None:
    _fake_apptainer(tmp_path, monkeypatch)
    rc = cli_entrypoints.main(["model", "build-sif", "--slug", "pca", "--method", "oci-digest",
                               "--from-digest", "pca:latest", "--state-root", str(tmp_path)])
    assert rc == 1 and "name@sha256" in capsys.readouterr().err
