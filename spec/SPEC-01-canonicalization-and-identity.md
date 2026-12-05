# SPEC-01 — Canonicalization, Identity, and Derivation

**Status:** Draft 0.2 · **Layer:** foundational (all other specs reference this one)
**Depends on:** nothing · **Referenced by:** container-contract, task-type-package,
bundle-format, comparability-predicate, sweep-expansion specs.

This document defines the *arithmetic* of the platform: the byte-exact canonical serialization,
the digest primitives, the identity of every noun, the canonical job id, the input/stratum keys,
and the seed derivation. Everything downstream that claims "two implementations agree" agrees
*here* or not at all.

### Errata against Draft 0.2 (found by the first fixture corpus, `spec/fixtures/spec01.json`)
- **E1 — seed table serialization (§9).** §9's "the derived seed table (§8.2 as integers)" is
  wrong: the 8-byte consumers (`python_random`, `generic`, and `torch` after masking) exceed the
  §2.3 safe-integer range, and §2.3 already requires such integers to be declared decimal-typed.
  E1 is therefore an **application of §2.3, not an exception to it**. Normative replacement text:
  > The job spec **MUST** contain the derived seed table with every seed stored **as a canonical
  > decimal string of an unsigned integer** (`^(0|[1-9][0-9]*)$`), for every consumer including the
  > 4-byte ones, so that no field's JSON type depends on its value. A reader **MUST** convert each
  > string to an integer by exact integer parsing and **MUST NOT** route it through a binary
  > floating-point value. A seed written as a JSON number is non-conformant and **MUST** be
  > rejected, as are non-canonical strings (sign, leading zeros, fraction, exponent), values wider
  > than the consumer's byte width, and tables missing a normative consumer.

  The *values* in §8 are unchanged. Fixtures: `spec/fixtures/spec01.json` → `seed_table_negative`.

### Changelog 0.1 → 0.2
- **Number rule is type-driven, not value-driven** (§2.3): integral values in float-typed fields
  no longer collide with integers. Deleted the self-contradictory `"1.0"` example.
- **Canonical decimal form is plain-decimal only** (§2.4): scientific notation removed, erasing
  the exponent-threshold ambiguity; canonicalization is defined as **lexeme arithmetic**, never a
  round-trip through a binary float. Manifest-authoring obligation stated (§2.5).
- **Grade enum split** into container-noun and data-noun kinds sharing one numeric scale (§4).
- **Tree paths**: NFC clause removed (ASCII-only), **case-fold collision** is a validation error (§3.4).
- **Model input-key minimized** to remove derivable fields (§7.1); **evaluation runs are
  parameter-free** (§7.1). `gpu_count` MUST be `0` when `gpu` is null (§7.3).
- **Seed KDF simplified** to a single Extract; **`python_random` consumer added**; seed widths
  restated as byte-width integers, not no-op reductions (§8).
- `global_seed` pinned as a non-negative integer (§8.1).

---

## 1. Conventions

The key words **MUST**, **MUST NOT**, **REQUIRED**, **SHALL**, **SHALL NOT**, **SHOULD**,
**SHOULD NOT**, **RECOMMENDED**, **MAY**, and **OPTIONAL** are to be interpreted as described in
RFC 2119 and RFC 8174 (only when in **bold**/uppercase).

A **conformant implementation** MUST reproduce, byte for byte, every digest and derived value
defined here for the fixture corpus (§10). Agreement with any particular reference codebase is
neither necessary nor sufficient; agreement with this document and its fixtures is both.

### 1.1 Normative references
- **RFC 8785** — JSON Canonicalization Scheme (JCS). Base for §2, as constrained by §2.2–§2.4.
- **RFC 8174 / RFC 2119** — requirement keywords.
- **RFC 5869** — HKDF. Base for §8.
- **FIPS 180-4** — SHA-256. **RFC 6234** — SHA-2/HMAC test vectors.

### 1.2 Terminology
- **Noun** — any object whose digest participates in a result's identity: image, processed-data
  artifact, weights/asset, split artifact, reference artifact, evaluator, validator, task-type
  package.
- **Identity-bearing document** — any JSON document whose digest is used as, or as part of, an
  identity or key. Subject to §2.2–§2.4.
- **Digest** — a value `sha256:<hex>` per §3.

---

## 2. Canonical serialization

### 2.1 Base scheme
Identity-bearing JSON **MUST** be serialized per **RFC 8785 (JCS)**: UTF-8 output, no
insignificant whitespace, sorted members, and string escaping exactly as JCS specifies.
JCS is normative for structure, string escaping, and member ordering. §2.2–§2.4 constrain the
*input value space* so the one part of JCS most prone to cross-language divergence — number
formatting — is never exercised on identity-bearing data.

### 2.2 Member ordering (footgun made explicit)
JCS orders members by the **UTF-16 code-unit** sequence of their keys, which differs from
code-point and UTF-8 byte order outside the BMP. To remove the hazard: **keys in identity-bearing
objects MUST match `^[A-Za-z0-9_.:-]+$`** (ASCII). Under this restriction UTF-16, code-point, and
byte order coincide, so an implementation MAY sort by byte value and remain conformant.
Non-identity JSON (report bodies) is unconstrained.

### 2.3 Numbers are decided by declared type, not by value
Float formatting is where digest agreement most often dies (few languages emit the shortest
round-tripping form by default). Therefore, in **identity-bearing documents**, the JSON
representation of a numeric field is fixed by the field's **declared schema type**, never by
whether its runtime value happens to be integral:

- A field declared **integer** type **MUST** be a JSON **number**, and **MUST** be an integer in
  the closed range `[-(2^53 - 1), 2^53 - 1]` (the JCS/ECMAScript safe-integer range). An integer
  outside that range **MUST** instead be declared as a decimal-typed field (string form below).
- A field declared **decimal/float** type **MUST** be a **canonical decimal string** (§2.4),
  **including** integral values (written with no fractional part: `"1"`, never `"1.0"`).
- `NaN`, `+Infinity`, `-Infinity` **MUST NOT** appear.

Distinctness between an integer `1` and a decimal `1` is carried by the JSON type — `1` (number)
versus `"1"` (string) — which JCS preserves. Implementations **MUST NOT** normalize across types.
Because no identity-bearing JSON *number* is ever non-integer, JCS's number-formatting algorithm
is never reached on identity-bearing data.

### 2.4 Canonical decimal string (plain decimal, lexeme arithmetic)
A canonical decimal string is a base-10 numeral with **no exponent form**:

- Grammar: `[ "-" ] int-part [ "." frac-part ]`, where `int-part` and `frac-part` are digit runs.
- `int-part` **MUST** have no leading zeros except a single `0`.
- `frac-part`, if present, **MUST** be non-empty and have no trailing zeros; a value with no
  fractional part **MUST NOT** carry a `.`.
- Negative zero **MUST** be written `0` (no sign).
- **Scientific/exponent notation MUST NOT appear** in canonical form. A value such as `1e-8`
  canonicalizes to `0.00000001` by shifting the decimal point. (Removing exponent form removes
  any threshold rule and with it a place two implementations could disagree.)

**Canonicalization MUST be performed as decimal-string (lexeme) arithmetic** — parsing the input
numeral into `(sign, integer-digits, fraction-digits, base-10 exponent)`, applying the exponent
by shifting digits, then stripping per the grammar. It **MUST NOT** be performed by parsing to a
binary floating-point value and printing it. Two decimal values are equal for identity purposes
iff their canonical decimal strings are byte-equal (so `"0.10"`, `"0.1"`, and `"1e-1"` all
canonicalize to `"0.1"` and are equal; `"1"`-decimal and `"1"`-integer remain distinct by JSON
type per §2.3).

### 2.5 Authoring obligation (belongs to the manifest/sweep-expansion spec, stated here for closure)
The "no float printer" guarantee holds only if the pipeline is lexical end-to-end. A YAML manifest
scalar `0.001` is eagerly converted to a binary double by mainstream parsers. Therefore
**non-integer numerics in manifests MUST be authored as strings** (`learning_rate: "0.001"`),
enforced by the linter and shown in the template gallery. (The alternative — mandating a
lexeme-preserving YAML parser — is a nonstandard obligation on a second implementer and is
rejected.)

---

## 3. Digest primitives

### 3.1 Hash and encoding
Hash = **SHA-256** (FIPS 180-4). A **digest** is `sha256:` followed by the 64-char **lowercase**
hex of the 32-byte hash. The prefix provides algorithm agility; SHA-256 is the only algorithm
this version defines, and identity-bearing digests **MUST** use it.

### 3.2 Blob digest
`blob-digest(B) = sha256:hex(SHA-256(B))` for a byte sequence *B*.

### 3.3 JSON digest
`json-digest(J) = blob-digest( JCS(J) )` for an identity-bearing JSON value *J*.

### 3.4 Tree digest
Multi-file nouns use a normative tree digest (file enumeration order otherwise feeds shuffling —
a classic silent-divergence source):

1. Enumerate every **regular file** under the root, recursively. Paths are recorded **relative**
   to the root, `/`-separated, and **MUST** match `^[A-Za-z0-9_.:/-]+$` (ASCII; this is the
   materialized internal layout the pipeline controls, so ASCII is a free restriction).
2. **Symlinks, devices, sockets, FIFOs, and empty directories MUST NOT** appear; their presence
   is a validation error. Directories carry no identity; they are implied by file paths.
3. File **mode/permissions, ownership, timestamps are NOT included** (they vary across stagings).
4. **Two paths equal under ASCII case-folding are a validation error** — case-insensitive
   filesystems (macOS/Windows dev-kit) would merge them and the tree digest would reference bytes
   that cannot coexist on disk.
5. `entries = [ {"path": p, "digest": blob-digest(content of p)}, ... ]`, **sorted ascending by
   `path` as UTF-8 bytes**.
6. `tree-digest(root) = json-digest({"v": 1, "entries": entries})`.

A single-file noun **MAY** use `blob-digest`; which form each noun uses is fixed in §5.

---

## 4. Identity kinds and the grade order

Every noun resolves to an **identity kind** carrying an integer **grade** (reproducibility rank).
The claim-boundary is the *minimum* grade over a bundle's required nouns (bundle-format spec).
Kinds are domain-specific but share one numeric scale, so the `min` fold is well-defined across
mixed nouns.

**Container nouns** (image, evaluator, validator):

| Grade | Kind | Strict-admissible |
|---:|---|:--:|
| 6 | `registry_digest` (OCI manifest digest) | yes |
| 5 | `build_context_hash` | yes |
| 4 | `container_file_digest` **with** valid `built_from` → `registry_digest` | yes |
| 3 | `container_file_digest` **without** `built_from` | no |
| 2 | `local_image_id` | no |
| 1 | `unverified_local_tag` | no |

**Data nouns** (processed-data, weights/asset, split, reference):

| Grade | Kind | Strict-admissible |
|---:|---|:--:|
| 6 | `content_digest` (blob- or tree-digest of the bytes; registry-or-not) | yes |
| 1 | `unresolved_reference` (a bare catalog name not resolved to bytes) | no |

Rules:
- Grade is a small integer; `min` over required nouns is the fold.
- **Strict mode MUST reject** any required noun whose kind is not strict-admissible.
- Grade 4 vs 3 is the same serialized container kind distinguished solely by a valid `built_from`;
  grade **on that field**, not the kind name.

An **identity record** for a noun is the identity-bearing object:
`{ "kind": <enum name>, "digest": <sha256:...>, "built_from": <sha256:... | absent> }`.

---

## 5. Noun identity

| Noun | Digest is over | Form |
|---|---|---|
| **Image / evaluator / validator** | the container identity record (§4); `digest` = registry/build-context/container-file digest per kind | identity record |
| **Processed-data artifact** | the artifact bytes, **including** the canonical instance-id column (§5.1) | tree- or blob-digest → `content_digest` |
| **Weights / asset** | the asset bytes; each asset enumerated separately with its own digest; **opaque** (lineage out of scope) | tree- or blob-digest |
| **Split artifact** | the canonical split definition (§5.2) | json-digest |
| **Reference artifact** | the reference bytes **only**; seal state (`open`/`held`/`released`) is a binding-log lifecycle attribute and **MUST NOT** enter this digest | tree- or blob-digest |
| **Task-type package** | the package's OCI artifact digest | registry digest |

### 5.1 Instance identity
The processed-data artifact **MUST** define a canonical **instance-id**: unique per instance,
stable under re-serialization, possibly composite (e.g. `["series_id","timestamp"]`). Predictions,
per-instance scores, and paired-test joins key on it. Its column(s) and types are declared in the
data-artifact schema; a duplicate or missing instance id is a validation error. Absent this,
"same processed-data digest ⇒ same instance set" does not hold.

### 5.2 Canonical split definition
```
{ "v": 1,
  "split_kind": <string enum>,
  "partitions": { "<name>": [ <instance-id>, ... ], ... } }
```
Instance-id lists **MUST** be sorted ascending by canonical instance-id ordering (byte-wise over
the JCS serialization of each id). `split_kind` is matched against the task-type package's allowed
kinds by a decidable enum check.

---

## 6. Canonical job id

The **job id** is the backend-independent logical identity of one job cell. It **MUST NOT**
include the derived seed (a function of it, §8), the hardware class, or any environment
fingerprint.

```
job-id-doc :=
{ "v": 1,
  "task_type": <task-type package digest>,
  "dataset":   <processed-data digest>,
  "split":     <split digest>,
  "model":     <image identity digest>,
  "assets":    [ {"name": <ascii>, "digest": <sha256:...>}, ... ],   ; sorted by name, names unique
  "hyperparameters": <canonical hyperparameter object>,             ; §6.1
  "replicate_index": <integer, 0-based> }                           ; §6.2

job-id := json-digest(job-id-doc)
```
Duplicate `name` in `assets` is a validation error.

### 6.1 Hyperparameters
Contains **every** value that affects the model's output, each a typed identity-bearing scalar per
§2.3 (float-typed → canonical decimal string). Not restricted to determinism-relevant fields — a
learning rate changes predictions and therefore the job id, even though it is
determinism-*irrelevant* for stratum purposes (§7.2).

### 6.2 Replicate index
`replicates: N` expands (sweep-expansion spec) to N cells with `replicate_index ∈ {0,…,N-1}`.
Because the index is inside `job-id-doc`, each replicate has a distinct job id, hence a distinct
seed (§8), hence a distinct draw and input key (§7). Omitting it would collapse replicates onto
one seed and one cache entry. `replicate_index` **MUST** be present (`0` when unspecified).

---

## 7. Input key and stratum key

Two keys, different memberships, different jobs. **input-key ⊇ stratum-key** in information.

### 7.1 Input key (cache identity)
Answers "have we run *this exact execution*?" **Design rule: an identity document contains no field
derivable from another field** (every derivable field is a place two implementations can disagree
about which wins). The model key is therefore minimal — `job_id` already commits to the nouns and
`job_spec` (§9) already commits to the resolved seeds and thread counts:

```
input-key-doc(model) :=
{ "v": 1, "run_kind": "model",
  "job_id":  <job-id>,
  "job_spec": <resolved job-spec digest>,     ; §9; contains derived seeds + thread counts
  "hardware_class": <hardware-class doc §7.3> }

input-key-doc(eval) :=
{ "v": 1, "run_kind": "eval",
  "evaluator":  <evaluator identity digest>,
  "prediction": <prediction result digest>,   ; result digest, not record digest (bundle-format spec)
  "reference":  <reference digest | null §7.4>,
  "task_type":  <task-type package digest>,
  "hardware_class": <hardware-class doc> }

input-key := json-digest(input-key-doc)
```
The store maps `input-key → [ bundle-address, ... ]` (plural for nondeterministic cells with
recorded draws). A served nondeterministic draw **MUST** be stamped `cache-satisfied`.

**Evaluation runs are parameter-free.** All evaluator configuration (metric selection, tolerances,
judge prompt templates) lives **only** in the task-type package, so a config change is a package
version change is a new digest. There is therefore no per-run evaluator config to key on, and the
five eval nouns above are complete.

### 7.2 Stratum key (determinism-probe identity)
Answers "does *this kind of job* reproduce?" — a strict subset:
```
stratum-key-doc :=
{ "v": 1,
  "image": <image identity digest>,        ; eval runs: evaluator identity
  "task_type": <task-type package digest>,
  "hardware_class": <hardware-class doc>,
  "det_relevant_hparams": <object> }        ; only fields the package declares determinism-relevant
stratum-key := json-digest(stratum-key-doc)
```
A field is determinism-relevant unless the package declares it irrelevant; the seed is irrelevant
by construction; shape-determining fields cannot be declared irrelevant. Conflating this with the
input key would cache two runs differing only in a determinism-irrelevant but output-affecting
field (e.g. learning rate) as one — a correctness bug.

### 7.3 Hardware class
Errs **fine** (a false hit is a silent wrong result; a false miss is a recompute):
```
hardware-class-doc :=
{ "v": 1,
  "gpu": { "model": <string>, "driver": <full version string>, "cuda_rt": "<major>.<minor>" } | null,
  "gpu_count": <integer>,                    ; MUST be 0 when "gpu" is null; enters the class (reduction order)
  "cpu": { "isa_level": <string, e.g. "x86-64-v3"> } }
```
Full fingerprints (exact microarchitecture, PCI ids, full CUDA patch) are **recorded** in the
bundle but **MUST NOT** partition the class. Cross-class coarsening is achieved only through
evidence-gated **merge assertions** (merge spec), never by widening this document.

### 7.4 Canonical-null reference
When a task type declares **no reference** (unsupervised), the `reference` slot **MUST** be the
JSON literal `null` (JCS). The string `"null"`, an empty string, and omission are non-conformant.

---

## 8. Seed derivation

Per-job randomness derives from the manifest `global_seed` and the job id via **HKDF-SHA256
(RFC 5869)**, single Extract then per-consumer Expand.

### 8.1 Extract
```
global_seed : non-negative integer (manifest-pinned; §2.3 integer type, safe range).
IKM  := UTF-8 bytes of the decimal digits of global_seed        ; no leading zeros
PRK  := HKDF-Extract( salt = SHA-256("multiverse/seed/v1"), IKM )
```

### 8.2 Per-consumer Expand
Each consumer's `info` binds the job id and a stable label, delimited so no (job-id, label) pair
can collide:
```
info(label) := UTF-8(job-id) || 0x1F || UTF-8("rng:" || label)
sub(label, L) := HKDF-Expand( PRK, info(label), L )
```
An optional recorded master (for debugging) is `HKDF-Expand(PRK, UTF-8(job-id), 32)`; it is not
used to derive sub-seeds.

Normative consumers (bytes are big-endian; the value is the unsigned integer of those bytes):

| Consumer | `label` | Bytes | Interpretation |
|---|---|---:|---|
| Python hash seed | `pythonhashseed` | 4 | 32-bit big-endian unsigned; exported as `PYTHONHASHSEED` **before** interpreter start |
| Python stdlib `random` | `python_random` | 8 | 64-bit big-endian unsigned; passed to `random.seed` |
| NumPy | `numpy` | 4 | 32-bit big-endian unsigned |
| PyTorch (CPU+CUDA) | `torch` | 8 | low 63 bits (`& (2^63 - 1)`) → `int64` `manual_seed` |
| Framework-generic | `generic` | 8 | 64-bit big-endian unsigned |

New consumers **MAY** be added with new labels; existing labels **MUST NOT** change (they are
reproducibility identity). The contract runner (not model code) applies all of these before any
stochastic call.

---

## 9. Resolved job spec

`/run/job_spec.json` (container-contract spec) is an identity-bearing document whose `json-digest`
appears in the model input key (§7.1). It **MUST** contain: the model image identity, model
version, the full hyperparameter object (§6.1), `replicate_index`, the derived seed table (§8.2 as
integers), and the pinned thread counts. It **MUST NOT** contain host paths, wall-clock times, the
hardware class (that lives in the hardware-class document, §7.3), or any value not reproducible
from (manifest, resolution). Its digest is stable across nodes for a fixed logical job.

---

## 10. Conformance

For every fixture, a conformant implementation **MUST**:
1. Produce exact `JCS` bytes for each identity-bearing document.
2. Produce exact `blob-`, `tree-`, `json-digest` values.
3. Produce exact `job-id`, `input-key`, `stratum-key`, and derived seed table.
4. Reject every negative fixture with a validation error: non-ASCII identity key; a float-typed
   field emitted as a JSON number; a JSON number that is non-integer or out of safe range;
   exponent notation in a canonical decimal string; a symlink or case-fold path collision in a
   tree; missing `replicate_index`; `"null"`-string (or omitted) reference slot; `gpu_count ≠ 0`
   with `gpu = null`; duplicate asset name; per-run evaluator configuration; a seed-table entry
   written as a JSON number or as a non-canonical decimal string (erratum E1).

The fixture corpus is normative and versioned with this document, and **SHOULD begin accreting
during the container-contract draft, not after all specs exist** — the two defects found in Draft
0.1 (the YAML float-printer boundary and the integral-float contradiction) were invisible in prose
and both would have been caught by the first fixture that swept a dropout rate. The
reviewer-verifier (depending only on the spec repo) is the conformance oracle; CI agreement is
what keeps "the standard is whatever the kernel does" false.

---

## Appendix A — Worked micro-example (informative)

One deterministic classification job, `global_seed = 7`, one replicate.
```
job-id-doc:
{ "v":1, "task_type":"sha256:aaaa…", "dataset":"sha256:bbbb…", "split":"sha256:cccc…",
  "model":"sha256:dddd…", "assets":[{"name":"weights","digest":"sha256:eeee…"}],
  "hyperparameters": { "batch_size": 32, "learning_rate": "0.001" },
  "replicate_index": 0 }
```
- `batch_size` is JSON number `32` (integer-typed, safe range); `learning_rate` is the string
  `"0.001"` (decimal-typed → §2.3/§2.4).
- JCS sorts top-level keys `assets, dataset, hyperparameters, model, replicate_index, split,
  task_type, v`; within `hyperparameters`: `batch_size, learning_rate`.
- `job-id = sha256:hex(SHA-256(JCS(job-id-doc)))`.
- `PRK = HKDF-Extract(SHA-256("multiverse/seed/v1"), UTF-8("7"))`;
  `PYTHONHASHSEED = uint32_be(HKDF-Expand(PRK, UTF-8(job-id)||0x1F||UTF-8("rng:pythonhashseed"), 4))`.
- `input-key(model) = json-digest({v, run_kind:"model", job_id, job_spec:<digest>, hardware_class})`.
- Changing only `learning_rate` changes `job-id` and `input-key` but **not** `stratum-key`.

*(Concrete byte values live in the fixture corpus, not here, so this appendix cannot drift.)*
