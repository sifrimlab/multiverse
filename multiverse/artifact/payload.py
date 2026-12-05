"""Payload digest — the result-bearing half of bundle identity (PLAN v2 §3).

Two runs of the same frozen job can never produce byte-identical bundles:
``ArtifactManifest`` carries a ``physical_attempt_id``, a ``produced_at``
timestamp, and a saga-issued ``owner_token``, all of which legitimately
differ. Comparing whole-bundle bytes for equivalence is therefore wrong
(anti-goal D6).

``payload_digest`` is the defined, present-day equivalence basis: a sha256
over the sorted ``(name, sha256)`` pairs of the *result-bearing* manifest
entries — everything except the volatile, timestamp-/host-path-carrying
logs and telemetry named in :data:`VOLATILE_ENTRIES`. Two bundles that
produced the same scientific outputs share a payload digest even though
their manifests differ in provenance fields.

This is the concrete stand-in for SPEC-01's *result digest* (as opposed to
the *record digest* = whole-bundle integrity, already covered by the
``artifact_manifest.sha256`` sidecar). When SPEC-01 lands this function is
renamed, not redesigned.

Hot-path-clean: standard library only, reusing the artifact package's own
manifest reader and checksum helper.
"""

from __future__ import annotations

from typing import FrozenSet

from .checksums import PathLike, sha256_bytes
from .manifest import read_manifest

VOLATILE_ENTRIES: FrozenSet[str] = frozenset(
    {
        "run.log",
        "container.log",
        "orchestrator.log",
        "telemetry.json",
    }
)
"""Manifest entry names excluded from the payload digest.

These carry timestamps, host paths, or other run-local noise that varies
between two otherwise-equivalent runs. The set is intentionally the single
source of truth: a test asserts that nothing *outside* it varies between two
same-node runs (PLAN v2 §3), so any newly-volatile artifact must be added
here rather than special-cased at a call site.
"""


def payload_digest(bundle_dir: PathLike) -> str:
    """Return the sha256 payload digest of a promoted artifact bundle.

    The digest is taken over the sorted ``(name, sha256)`` pairs of the
    manifest's result-bearing artifact entries — those whose ``name`` is not
    in :data:`VOLATILE_ENTRIES`. It is stable across runs that differ only in
    provenance (attempt id, timestamps, owner token) yet changes the moment
    any result artifact's content changes.

    Args:
        bundle_dir: Directory holding ``artifact_manifest.json`` and its
            ``.sha256`` sidecar. The manifest is read through
            :func:`multiverse.artifact.manifest.read_manifest`, so the sidecar
            is verified before its contents are trusted (R4).

    Returns:
        The hex-encoded sha256 of the canonicalised result-artifact table.

    Raises:
        ManifestMissingError: If the manifest or its sidecar is absent.
        ChecksumMismatchError: If the manifest body does not match its sidecar.
        ManifestCorruptError: If the manifest is malformed.
    """
    entries = read_manifest(bundle_dir).artifacts
    rows = sorted(
        (entry.name, entry.sha256)
        for entry in entries
        if entry.name not in VOLATILE_ENTRIES
    )
    canonical = "\n".join(f"{name}\t{digest}" for name, digest in rows)
    return sha256_bytes(canonical.encode("utf-8"))


BITWISE = "bitwise"
NOT_BITWISE = "not_bitwise"


def determinism_class(bundle_dirs: "list[PathLike]") -> dict:
    """Same-node determinism stamp from ≥2 runs of one frozen job (PLAN v2 §6.2).

    Measures, never promises (architecture §8.3): equal payload digests are
    ``bitwise``; anything else is ``not_bitwise``. Splitting the latter into
    statistically-stable vs nondeterministic needs per-metric tolerances from
    the task-type package, which do not exist yet.

    Only meaningful for runs on the same node: it holds hardware constant and
    says nothing about cross-node reproduction.
    """
    if len(bundle_dirs) < 2:
        raise ValueError("determinism needs at least two runs of the same job")
    digests = [payload_digest(b) for b in bundle_dirs]
    return {
        "class": BITWISE if len(set(digests)) == 1 else NOT_BITWISE,
        "runs": len(digests),
        "payload_digests": digests,
        "scope": "same-node",
    }
