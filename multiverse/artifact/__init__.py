"""Artifact contract library — STRATEGY.md Milestone 1.

Hot-path-clean: this package does not import MLflow, Optuna, Docker, Streamlit,
or any other dependency outside the Python standard library (and pydantic for
schema validation). It is the durable contract that every other layer — the
simple-mode runner, the daemon kernel, the export tooling — reads and writes
through. See ADR 0001 §8 (process model) and §11 (time, identity, durability).
"""

from .bundle import (BundleInputs, RunAttemptManifest, write_bundle,
                     write_run_attempt_manifest)
from .checksums import atomic_write_bytes, sha256_bytes, sha256_file
from .errors import (ArtifactContractError, ChecksumMismatchError,
                     ManifestCorruptError, ManifestMissingError)
from .ids import (PARAMS_HASH_CANONICAL_SEPARATORS,
                  compute_dataset_fingerprint_hash, compute_logical_run_id,
                  compute_manifest_hash, compute_params_hash,
                  new_physical_attempt_id, runtime_identity_fingerprint)
from .image_identity import (ImageIdentity, ImageIdentityKind,
                             verify_runtime_identity_matches_source)
from .manifest import (ARTIFACT_MANIFEST_FILENAME,
                       ARTIFACT_MANIFEST_SCHEMA_VERSION,
                       ARTIFACT_MANIFEST_SHA256_FILENAME, ArtifactEntry,
                       ArtifactManifest, ProducedAt, ProducedBy,
                       ResourceObservations, StateTransition, read_manifest,
                       write_manifest)
from .payload import VOLATILE_ENTRIES, payload_digest
from .timestamps import (BootContext, new_boot_id, produced_at_now,
                         timestamp_now_struct)
from .validation import (ExpectedArtifact, ExpectedArtifactRole, IssueSeverity,
                         ModelOutputContract, ValidationIssue, ValidationLevel,
                         ValidationReport, validate_output_bundle)

__all__ = [
    "ARTIFACT_MANIFEST_FILENAME",
    "ARTIFACT_MANIFEST_SCHEMA_VERSION",
    "ARTIFACT_MANIFEST_SHA256_FILENAME",
    "ArtifactContractError",
    "ArtifactEntry",
    "ArtifactManifest",
    "BootContext",
    "BundleInputs",
    "ChecksumMismatchError",
    "ExpectedArtifact",
    "ExpectedArtifactRole",
    "ImageIdentity",
    "ImageIdentityKind",
    "IssueSeverity",
    "ManifestCorruptError",
    "ManifestMissingError",
    "ModelOutputContract",
    "PARAMS_HASH_CANONICAL_SEPARATORS",
    "ProducedAt",
    "ProducedBy",
    "ResourceObservations",
    "RunAttemptManifest",
    "StateTransition",
    "VOLATILE_ENTRIES",
    "ValidationIssue",
    "ValidationLevel",
    "ValidationReport",
    "atomic_write_bytes",
    "compute_dataset_fingerprint_hash",
    "compute_logical_run_id",
    "compute_manifest_hash",
    "compute_params_hash",
    "new_boot_id",
    "new_physical_attempt_id",
    "payload_digest",
    "runtime_identity_fingerprint",
    "produced_at_now",
    "read_manifest",
    "sha256_bytes",
    "sha256_file",
    "timestamp_now_struct",
    "validate_output_bundle",
    "verify_runtime_identity_matches_source",
    "write_bundle",
    "write_manifest",
    "write_run_attempt_manifest",
]
