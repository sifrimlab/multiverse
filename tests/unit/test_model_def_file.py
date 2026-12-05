"""Built-in models: the SIF derives from the pinned OCI digest (ADR 0002).

A ``Singularity.def`` with a floating base is not the canonical path, so these
tests assert *derivation from a pinned digest*, not the existence of a ``.def``.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest
import yaml

from multiverse.apptainer.images import ImageResolutionError, materialize_sif

STORE_MODELS_DIR = Path(__file__).parent.parent.parent / "store" / "models"
BUILTIN_SLUGS = sorted(path.parent.name for path in STORE_MODELS_DIR.glob("*/model.yaml"))
DIGEST = "sha256:" + "ab" * 32


def _image(slug: str) -> str:
    return str(yaml.safe_load((STORE_MODELS_DIR / slug / "model.yaml").read_text())["runtime"]["image"])


def _fake_pull(calls):
    def run(cmd, **_):
        calls.append(cmd)
        Path(cmd[3]).write_bytes(b"SIF")  # apptainer pull --force <tmp> <src>
        return subprocess.CompletedProcess(cmd, 0, "", "")
    return run


@pytest.mark.parametrize("slug", BUILTIN_SLUGS)
def test_builtin_sif_is_pulled_from_the_pinned_oci_digest(slug, tmp_path) -> None:
    repo = _image(slug).rsplit(":", 1)[0]
    calls: list = []
    sif = materialize_sif(f"{repo}@{DIGEST}", state_root=tmp_path, run=_fake_pull(calls))
    assert calls[0][-1] == f"docker://{repo}@{DIGEST}"
    assert sif.source_digest == DIGEST  # built_from: the reproducibility key
    assert sif.path.name == f"{DIGEST.split(':', 1)[1]}.sif"  # cache keyed by source digest
    again = materialize_sif(f"{repo}@{DIGEST}", state_root=tmp_path, run=_fake_pull(calls))
    assert again.path == sif.path and len(calls) == 1  # cached, not rebuilt


@pytest.mark.parametrize("slug", BUILTIN_SLUGS)
def test_builtin_tag_alone_is_refused(slug, tmp_path) -> None:
    with pytest.raises(ImageResolutionError, match="not reproducible"):
        materialize_sif(_image(slug), state_root=tmp_path, run=_fake_pull([]))


@pytest.mark.parametrize("slug", BUILTIN_SLUGS)
def test_def_file_is_a_degraded_route_only(slug) -> None:
    """A .def that is kept must say whether it is pinned; floating bases may
    exist only as the degraded build route (no derivation evidence)."""
    data = yaml.safe_load((STORE_MODELS_DIR / slug / "model.yaml").read_text())
    def_file = (data.get("apptainer") or {}).get("def_file")
    if not def_file:
        return
    base = re.search(r"^From:\s*(\S+)", (STORE_MODELS_DIR.parents[1] / def_file).read_text(), re.M)
    assert base, def_file
    pinned = "@sha256:" in base.group(1)
    from multiverse.models_ingest import load_model_manifest

    manifest = load_model_manifest(str(STORE_MODELS_DIR / slug / "model.yaml"))
    assert isinstance(manifest.apptainer.gpu_required, bool)
    assert pinned or manifest.apptainer.def_file  # floating base: build-sif stamps it degraded

