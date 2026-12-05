# SPEC-04 — Comparability Predicate

**Status:** Draft 0.1 · **Depends on:** SPEC-01, SPEC-03. Architecture v6 §8.5.

## 1. Predicate

Two bundles MAY share a comparison table only when they agree on all of:

| Term | Source | Enforced today |
|---|---|---|
| processed-data digest | `dataset_fingerprint.content_digest` (SPEC-03 §2) | **yes** — `multiverse report` never puts different dataset bytes in one table; unfingerprinted data forms its own table, labelled as such |
| task-type version | task-type package digest (SPEC-05) | implicit: one task type exists |
| split digest | SPEC-01 §5.2 | implicit: the implicit task type has no split |
| evaluator digest | task-type package binding (SPEC-05) | not yet recorded |

Agreement is byte equality of the digests.

## 2. Failure is an observation

When the predicate fails, an implementation MUST NOT silently drop or merge rows.
It MUST report an **observation** naming the failing term and both values (e.g.
"computed on different processed inputs: sha256:aaaa… vs sha256:ffff…") and SHOULD
offer the executable fix (re-run or re-evaluate against the other noun).

## 3. Statistics

Within one comparable table, replicates of the same cell (same SPEC-01 job id apart
from `replicate_index`) are summarized as mean and sample standard deviation. A cell
with one run MUST be stamped "n=1: no uncertainty estimate"; an implementation MUST
NOT print a ±0 for it.

## 4. Conformance

`tests/unit/test_report.py` (table split by dataset digest; n=1 stamp; mean ± sd).
