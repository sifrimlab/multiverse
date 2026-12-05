"""PLAN v2 §3 — the payload digest is the equivalence basis for correctness.

Two runs of the same frozen job can never produce byte-identical bundles
(attempt id, timestamps, owner token all differ), so equivalence is defined
on the *result-bearing* artifacts only. These tests pin the two properties
the rest of the correctness story leans on:

* stability — the digest is invariant under provenance churn and volatile
  logs, so a local run and a scheduled run of the same job match;
* sensitivity — the digest changes the moment a real result artifact does,
  so it cannot silently bless a divergent bundle.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import List

import pytest

from multiverse.artifact import (VOLATILE_ENTRIES, ArtifactEntry,
                                 ArtifactManifest, ImageIdentity, ProducedAt,
                                 ProducedBy, payload_digest, write_manifest)

pytestmark = pytest.mark.control_plane


def _manifest(
    *,
    physical_attempt_id: str,
    produced_at: ProducedAt,
    owner_token: str,
    artifacts: List[ArtifactEntry],
) -> ArtifactManifest:
    """Build a manifest that varies only in the provenance fields under test.

    Everything that participates in the logical identity (image, params,
    dataset, contract) is held constant so the only differences between two
    manifests are the ones ``payload_digest`` is supposed to ignore.
    """
    return ArtifactManifest(
        logical_run_id="lrid-fixed",
        physical_attempt_id=physical_attempt_id,
        manifest_hash="mh-fixed",
        dataset_fingerprint={"slug": "demo", "n_obs": 4},
        image_identity=ImageIdentity.registry_digest("sha256:" + "a" * 64),
        params_hash="ph-fixed",
        mv_contract_version="1",
        produced_at=produced_at,
        produced_by=ProducedBy(mvd_version="0.1.0-test"),
        artifacts=artifacts,
        owner_token=owner_token,
    )


def _result_artifacts() -> List[ArtifactEntry]:
    """The result-bearing entries — these define the payload."""
    return [
        ArtifactEntry(name="embeddings.h5", sha256="e" * 64, size=128, role="embedding"),
        ArtifactEntry(name="metrics.json", sha256="c" * 64, size=64, role="metrics"),
    ]


def _write(tmp_path: Path, name: str, manifest: ArtifactManifest) -> Path:
    bundle = tmp_path / name
    write_manifest(bundle, manifest, fsync=False)
    return bundle


def test_volatile_set_contents() -> None:
    """The volatile set is the single source of truth for excluded entries."""
    assert VOLATILE_ENTRIES == frozenset(
        {"run.log", "container.log", "orchestrator.log", "telemetry.json"}
    )


def test_payload_digest_stable_across_provenance(tmp_path: Path) -> None:
    """Same results, different attempt id / timestamps / owner token → equal."""
    a = _manifest(
        physical_attempt_id="attempt-A",
        produced_at=ProducedAt(
            wall="2020-01-01T00:00:00Z", monotonic_ns=1, tz="UTC", mvd_boot_id="boot-A"
        ),
        owner_token="token-A",
        artifacts=_result_artifacts(),
    )
    b = _manifest(
        physical_attempt_id="attempt-B",
        produced_at=ProducedAt(
            wall="2024-12-31T23:59:59Z",
            monotonic_ns=999,
            tz="UTC",
            mvd_boot_id="boot-B",
        ),
        owner_token="token-B",
        artifacts=_result_artifacts(),
    )

    da = payload_digest(_write(tmp_path, "a", a))
    db = payload_digest(_write(tmp_path, "b", b))
    assert da == db


def test_payload_digest_ignores_volatile_entries(tmp_path: Path) -> None:
    """Differing logs/telemetry (timestamps, host paths) must not move it."""
    base = _result_artifacts()
    a = _manifest(
        physical_attempt_id="attempt-A",
        produced_at=ProducedAt(wall="w", monotonic_ns=1, tz="UTC", mvd_boot_id="b"),
        owner_token="t",
        artifacts=base
        + [
            ArtifactEntry(name="run.log", sha256="1" * 64, size=10),
            ArtifactEntry(name="container.log", sha256="2" * 64, size=20),
            ArtifactEntry(name="orchestrator.log", sha256="3" * 64, size=30),
            ArtifactEntry(name="telemetry.json", sha256="4" * 64, size=40),
        ],
    )
    b = _manifest(
        physical_attempt_id="attempt-A",
        produced_at=ProducedAt(wall="w", monotonic_ns=1, tz="UTC", mvd_boot_id="b"),
        owner_token="t",
        artifacts=base
        + [
            # Same volatile names, entirely different content — must be ignored.
            ArtifactEntry(name="run.log", sha256="9" * 64, size=11),
            ArtifactEntry(name="container.log", sha256="8" * 64, size=21),
            ArtifactEntry(name="orchestrator.log", sha256="7" * 64, size=31),
            ArtifactEntry(name="telemetry.json", sha256="6" * 64, size=41),
        ],
    )

    assert payload_digest(_write(tmp_path, "a", a)) == payload_digest(
        _write(tmp_path, "b", b)
    )


def test_payload_digest_order_independent(tmp_path: Path) -> None:
    """The digest sorts entries, so manifest listing order is irrelevant."""
    forward = _result_artifacts()
    reversed_ = list(reversed(_result_artifacts()))
    a = _manifest(
        physical_attempt_id="x",
        produced_at=ProducedAt(wall="w", monotonic_ns=1, tz="UTC", mvd_boot_id="b"),
        owner_token="t",
        artifacts=forward,
    )
    b = _manifest(
        physical_attempt_id="x",
        produced_at=ProducedAt(wall="w", monotonic_ns=1, tz="UTC", mvd_boot_id="b"),
        owner_token="t",
        artifacts=reversed_,
    )
    assert payload_digest(_write(tmp_path, "a", a)) == payload_digest(
        _write(tmp_path, "b", b)
    )


def test_payload_digest_changes_with_result_content(tmp_path: Path) -> None:
    """A changed result artifact must change the digest — no silent blessing."""
    a = _manifest(
        physical_attempt_id="x",
        produced_at=ProducedAt(wall="w", monotonic_ns=1, tz="UTC", mvd_boot_id="b"),
        owner_token="t",
        artifacts=_result_artifacts(),
    )
    mutated = _result_artifacts()
    mutated[0] = ArtifactEntry(
        name="embeddings.h5", sha256="f" * 64, size=128, role="embedding"
    )
    b = _manifest(
        physical_attempt_id="x",
        produced_at=ProducedAt(wall="w", monotonic_ns=1, tz="UTC", mvd_boot_id="b"),
        owner_token="t",
        artifacts=mutated,
    )
    assert payload_digest(_write(tmp_path, "a", a)) != payload_digest(
        _write(tmp_path, "b", b)
    )


def test_payload_digest_detects_new_result_artifact(tmp_path: Path) -> None:
    """Adding a non-volatile artifact changes the digest."""
    a = _manifest(
        physical_attempt_id="x",
        produced_at=ProducedAt(wall="w", monotonic_ns=1, tz="UTC", mvd_boot_id="b"),
        owner_token="t",
        artifacts=_result_artifacts(),
    )
    b = _manifest(
        physical_attempt_id="x",
        produced_at=ProducedAt(wall="w", monotonic_ns=1, tz="UTC", mvd_boot_id="b"),
        owner_token="t",
        artifacts=_result_artifacts()
        + [ArtifactEntry(name="umap.png", sha256="d" * 64, size=256, role="plot")],
    )
    assert payload_digest(_write(tmp_path, "a", a)) != payload_digest(
        _write(tmp_path, "b", b)
    )


def test_determinism_class_bitwise_vs_not(tmp_path: Path) -> None:
    from multiverse.artifact.payload import BITWISE, NOT_BITWISE, determinism_class

    def m(pid, arts):
        at = ProducedAt(wall="2020-01-01T00:00:00Z", monotonic_ns=1, tz="UTC", mvd_boot_id=pid)
        return _manifest(physical_attempt_id=pid, produced_at=at, owner_token=pid, artifacts=arts)

    same_a = _write(tmp_path, "a", m("A", _result_artifacts()))
    same_b = _write(tmp_path, "b", m("B", _result_artifacts()))
    assert determinism_class([same_a, same_b])["class"] == BITWISE

    changed = _result_artifacts()
    changed[0] = dataclasses.replace(changed[0], sha256="f" * 64)
    diff = _write(tmp_path, "c", m("C", changed))
    stamp = determinism_class([same_a, diff])
    assert stamp["class"] == NOT_BITWISE and stamp["scope"] == "same-node"
    with pytest.raises(ValueError):
        determinism_class([same_a])
