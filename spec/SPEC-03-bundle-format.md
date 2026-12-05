# SPEC-03 — Job Bundle Format

**Status:** Draft 0.1 — describes the format produced and verified today
(`multiverse.artifact`, `multiverse.verify`). **Depends on:** SPEC-01, SPEC-02.

Key words per RFC 2119/8174 when uppercase.

## 1. Layout

A **job bundle** is an immutable directory produced by atomic promotion. On the
current runner it sits at

```
<artifacts root>/<experiment>_<dataset>_<model>_<jobid12>/attempt-<attempt12>/
```

The job folder is deterministic per SPEC-01 job id; each attempt gets its own
bundle, and a bundle is never overwritten (ADR 0004 Q5). Contents:

| Path | Required | Description |
|---|---|---|
| `artifact_manifest.json` | yes | The manifest (§2). |
| `artifact_manifest.sha256` | yes | Sidecar: `<64 lowercase hex>  artifact_manifest.json\n` over the manifest's exact bytes. |
| `embeddings.h5` (or `outputs/embeddings.h5`) | task-type | Prediction artifact (implicit embedding task type). |
| `job_spec.json` | contract v2 | The resolved job spec the container read (SPEC-02 §3). |
| `metrics.json`, `telemetry.json`, `umap.png` | optional | Self-reported telemetry; never comparable. |
| `run.log`, `container.log`, `orchestrator.log` | optional | Logs. |

## 2. Manifest (`schema_version: "1"`)

A JSON object. REQUIRED fields: `schema_version`, `logical_run_id`,
`physical_attempt_id`, `manifest_hash`, `dataset_fingerprint` (MUST contain
`slug`, `n_obs`; SHOULD contain `content_digest`, the SPEC-01 digest of the
processed-data bytes), `image_identity` (`{kind, value, …}`, kinds per SPEC-01 §4),
`params_hash`, `mv_contract_version`, `produced_at`, `produced_by`
(`mvd_version`, `git_commit` — the platform version and commit), `artifacts`
(list of `{name, sha256, size, produced, validated, role?}`),
`state_transitions`.

OPTIONAL: `owner_token`, `resource_observations`, `runtime_image_identity`
(a `sif_digest` identity whose `built_from` MUST equal `image_identity.value` when
the latter is content-addressed — the dual-digest invariant), `runtime_environment`
(host fingerprint; `engine`; `enforced` isolation flags; `contract`
`{version, layout, status?}`).

Readers MUST ignore unknown optional fields and MUST NOT treat an absent optional
field as `null`.

## 3. Integrity (record digest)

A reader MUST verify the sidecar against the manifest bytes before trusting any
field, and MUST verify each `artifacts[]` entry's size and sha256 before trusting
the file. The sidecar digest is the bundle's **record digest**: integrity and
tamper evidence only, never an equality claim.

## 4. Result digest

The **result digest** (`payload_digest`) is
`sha256( "\n".join(f"{name}\t{sha256}") )` over the manifest's artifact entries
sorted by name, **excluding** the volatile set
`{run.log, container.log, orchestrator.log, telemetry.json}`. It is the basis of
every equality claim (determinism class, local-vs-scheduled equivalence). No
volatile file ever participates in an equality claim.

## 5. Noun grades and claim boundary

Each noun is graded per SPEC-01 §4: image (from `image_identity`), runtime SIF
(grade 4 with valid `built_from`, else 3), dataset (6 iff
`dataset_fingerprint.content_digest`, else 1), and each asset listed in the job
spec (6). The **claim boundary** is the minimum grade; a bundle is
strict-acceptable iff integrity holds and the boundary is ≥ 4.

## 6. Export

The self-contained export is a gzip'd PAX tar with exactly one top-level
directory (the bundle), entries sorted, `mtime`/`uid`/`gid` zeroed and gzip
`mtime` 0, so the same bundle always yields the same archive bytes. Importers MUST
reject traversal, links and special files, MUST verify after extraction, and MUST
NOT keep a bundle that fails verification.

## 7. Conformance

`multiverse verify` is the reference checker (`tests/unit/test_verify_bundle.py`).
