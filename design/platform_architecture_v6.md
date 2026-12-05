# Reproducible Benchmarking Platform — System Architecture (v6)

*Consolidated working architecture. v6 settles the last four review catches — the held-reference
per-instance score leak (a guarantee-level contradiction), the conditional training partition,
the unified input-key construction, and the explicit replicate index. With these the
architecture is **done in the honest sense**: the only remaining risks are the two already named
(task-type abstraction generality, wrapper cost), both assigned to checkpoints designed to catch
them. The next work is the implementation spec, not another architecture round.*

## Changelog from v5
- **Held-reference per-instance score leak — fixed (guarantee-level)** (§8.9). Per-instance
  scores are a function of (prediction, label) and the prediction is in the bundle, so exporting
  per-instance tables against a `held` reference is a partial decryption of the seal (for binary
  classification, a single wrong prediction reveals the label). **Score-export granularity is now
  a function of seal state**; per-instance export is banned for `held`, with an honest statement
  of the residual, query-count-audited aggregate leak.
- **`/input/train/` is conditional** (§4, §7). The modal domain-scientist run is inference-only
  against a pretrained model; the task-type package declares its partition set
  (`train+eval` / `eval-only` / transductive), and the frozen table marks `/input/train/`
  present-iff-declared. Touches the frozen table — caught pre-freeze.
- **One unified input-key function** (§2, §8.6). Evaluation runs are runs; they use the same
  input-key construction as model runs (role-appropriate noun sets incl. hardware class), so
  nondeterministic-judge draws are keyed consistently with model draws.
- **Evaluator determinism is same-environment** (§7). A declared-deterministic evaluator licenses
  score-digest comparison **within CPU class**; cross-class equality is earned through the same
  merge-assertion machinery as predictions, not assumed.
- **Replicate index is an explicit sweep-expansion noun** (§8.7). `replicates: N` expands to
  indexed cells; the index enters the canonical job id (hence distinct KDF seeds, distinct input
  keys, no cache collision) — the mechanism the statistical layer silently depended on.

Decisions are tagged **[settled]**, **[open]**, or **[risk]** so iteration stays focused.

## Carried from earlier versions (still in force)
Two-level Merkle bundles (§2); evaluation as a per-member run kind (§3.7); in-container metrics
demoted to `telemetry.json` (§4); catalog as an append-only hash-chained binding log (§3.2);
seed-KDF + sweep-expansion in spec (§8.7); simple mode unified onto the shared contract-runner
library (§3.10); the reference/label channel task-type-shaped with a structural seal (§4);
computed claim-boundary (§8.4); comparability predicate (§8.5); three-state sealing lifecycle
(§8.9); input-key ≠ content-address, result vs record digest (§8.6); cross-node bitwise gate with
total mismatch semantics (§8.9 ↔ §8.6a).

---

## 0. Purpose and scope

A **reproducible benchmarking system for applied-ML practitioners** — people applying ML to
a domain task whose question is *"does this model do my task well."* Not aimed at ML/systems
researchers optimizing models, so compute-efficiency metrics are not a reported axis;
task-quality metrics are. Core activity: **benchmarking through reproduction** — a user
defines and runs a *battery* of model × dataset × hyperparameter jobs under a recorded,
re-runnable recipe. Reproducibility is a property of the **execution**.

### Settled scope (fixed constraint)
- Premise is **"valid execution under a *declared* protocol,"** the protocol being **the
  user's own** — never a comparison against any published result.
- The platform does **not** register "what a paper reported" and does **not** adjudicate the
  literature. A battery with no published counterpart is a first-class case.
- "Validity" = **internal consistency of what the user declared** (e.g. refusing a split
  whose kind contradicts the declared task type). It is **not** policing the user's science.
- The guarantee has an explicit **start line**: the platform owns execution + environment
  from the *content-addressed processed inputs onward*; everything upstream is
  **user-attested context, not platform claim**, and the bundle states this so an immutable
  checksummed artifact never *reads* as end-to-end soundness.
- **Execution scope is single-node** (v1). Multi-GPU *within* a node is permitted (GPU count
  enters the job spec and hence the input key); distributed multi-node training is out of scope
  by construction — the Slurm path is one `sbatch`/one `apptainer exec`, and the hardware class
  carries no interconnect dimension, so NCCL cross-topology reduction order would otherwise
  poison merge assertions. Multi-GPU jobs should expect a **non-bitwise** determinism class
  unless NCCL determinism is explicitly forced.

### Ambition
General-purpose applied-ML benchmarking where a single **manifest** (given a model
definition + config that already exists or ships with paper supplementaries) makes an
experiment reproducible **from the processed-data artifact onward**. The load-bearing gap:
the platform is shaped around **one implicit task type** (data → single result-matrix
artifact → evaluate matrix). Typing the task contract (§7) is the top structural item.

---

## 1. Design invariants

1. **The journal is the source of truth.** Append-only; everything database-shaped is a
   projection rebuildable from the journal + bundles.
2. **Projections are never truth.** Tracking/sweep dashboards are read-only surfaces.
3. **Content-addressing over naming.** Every noun in a result's identity — image, dataset
   bytes, weights, split, evaluator, *validator* — resolves to a digest.
4. **Zero-path promise.** Model code reads standard input + job-spec paths, writes standard
   output paths; host paths never appear in model code.
5. **Strict vs degraded, always stamped.** Strict refuses anything not content-pinned;
   degraded permits it but stamps the fact. No silent downgrades.
6. **Atomic promotion at the *job* level.** A job cell promotes all-or-nothing; batteries
   compose from job digests (§2).
7. **Sole-writer discipline.** One writer module per derived store; a CI gate.
8. **Names are mutable pointers; digests are truth.** The catalog is legitimate authority for
   *human intent* but must be represented as an auditable binding log (§3.2), not a mutable
   table.

---

## 2. Domain model — two-level Merkle bundles **[settled]**

Atomic promotion of a 400-cell sweep is the wrong atom. Instead:

- **Job bundle** — one dataset × model × hyperparameter cell, promoted independently and
  content-addressed. Contains: typed predictions, logs, job spec, `telemetry.json` (see §4),
  and the **per-noun provenance table** (§8.4). Its **content-address is a result identity, not
  the cache key** — the cache key is the *input key* the result is looked up by (§8.6).
- **Battery bundle** — a small object: **both the canonical manifest form (identity-bearing)
  and the source text (provenance)** + the ordered list of job-bundle digests + globals.
  Content-addressed.
- **Evaluation bundle** — produced by an evaluation *run* (§3.7). The evaluation **atom is
  per-member**: one prediction-job-bundle digest × one evaluator digest × one label-artifact
  digest, promoting its own evaluation bundle. Battery-scoped evaluation is forbidden — it
  would invalidate the whole evaluation on adding one model and defeat the cache and
  supersession stories. The comparison report is a **projection that joins per-member
  evaluation bundles** (invariant 2).
- **Supersession** — partial re-run promotes *new* job bundles for failed cells and emits a
  *new* battery bundle referencing old successful digests + new ones, with a `supersedes`
  edge journaled. Immutability and sole-writer intact; lineage explicit.

The battery bundle's Merkle list + the per-job provenance tables **are** the provenance DAG.
Don't build a graph store — derive the graph.

| Object | Role | Identity |
|---|---|---|
| Manifest | Recipe: globals + jobs + declared task type | **Canonical-form hash** (parsed, normalized, sweep-expanded); source-text hash kept separately for provenance |
| Task type | (input schema, prediction schema, evaluation protocol), versioned + pluggable | OCI artifact digest (§7) |
| Job bundle | One promoted job cell | Content-addressed result identity (looked up by input key, §8.6) |
| Battery bundle | Manifest + **canonically ordered** job-bundle digests | Content-addressed |
| Evaluation bundle | Output of a per-member evaluation run | Content-addressed; looked up by the **same input-key function** as model runs (§8.6), nouns = (evaluator, prediction, reference, task-type version, hardware/CPU class) |
| Provenance table | Per-noun declared + witnessed grades | Derived (canonical JSON) |
| Identity union | Image / evaluator / **validator** / label provenance kinds | Digest / hash / tag |

---

## 3. Component architecture

### 3.1 Kernel
Owns the run-state machine for **every run kind** (training runs and evaluation runs alike):
admission, supervision (Docker or Slurm), output validation, atomic promotion, cancellation.
Explicit journaled transitions. GUI/CLI never supervise containers directly.

### 3.2 Journal, index, and the binding log **[settled, w/ nuance]**
- **Journal** — append-only source of truth for run state + reservations; **hash-chain the
  segments** for tamper-evidence, so "rebuild from journal" also becomes "trust the journal."
  Because evaluation-as-a-run-kind multiplies journal traffic by member count, a **spec'd
  segment/rotation policy plus a snapshot format** is required so `rebuild-index` doesn't replay
  years of history; the snapshot chains into the segment chain and inherits its tamper-evidence.
- **Index** — SQLite projection for fast listings; may be stale/lost; rebuilt from journals +
  bundle manifests.
- **Catalog / binding log** — the dataset/model/task-type catalog. It legitimately holds
  *human intent that is not derivable from any digest* (which task types a model supports,
  hyperparameter schemas, descriptions), so it **is** a source of truth — but its
  representation must change from a mutable authoritative table to an **append-only,
  hash-chained `name → digest` binding log** (rebuildable, auditable, signable). **Names are
  deployment-scoped (v1):** the binding log is per-deployment, so a name means one thing within
  a deployment; shared-lab or cross-deployment name ownership (well before "community-writable")
  is deferred, but the per-deployment scoping is written now because it is the kind of ambient
  assumption that otherwise becomes a migration. *Nuance vs the sharper framing: this is a
  representation fix, not a demotion of authority; its urgency is tied to signing (§9/Q9), not
  to a Phase-0 correctness emergency.*

### 3.3 Resource broker
Admission before any container starts: parallelism limits, per-device GPU accounting (NVML
where present; serialized GPU jobs when absent), back-pressure. Broker history keyed by
(image digest, dataset size, task type) feeds the appraiser (§9.3).

### 3.4 Executors
- **Docker supervisor** — engine protocol + real engine, labels, leases, cancel saga. Default
  degraded (locally-built images); `--strict` requires a pinned digest.
- **Slurm + Apptainer** — one `sbatch` per attempt wrapping one `apptainer exec`; structured
  directives + free-form escape hatch; node-local staging (§9.3); OOM detection. Default
  strict. Dual-digest invariant (source digest + executed-binary digest).

### 3.5 Identity as a tagged union
Variants ordered most→least reproducible: **registry digest**, **build-context hash**,
**container-file digest** (with `built_from` back-pointer), **local image id**, **unverified
local tag**. Strict admits only pinnable kinds. **Extended to evaluators and validators**, not
just models (§7).

### 3.6 Promotion saga
Per **job** bundle: validate outputs against the task schema, then promote atomically —
content-addressed manifest, detached checksum sidecar, each entry checksummed. Readers verify
before trusting; repair is separate. Failures quarantine, never half-publish. Battery/eval
bundles are small objects promoted the same way once their referenced job digests exist.

### 3.7 Evaluation as a run kind **[settled]**
No bespoke side path. An evaluation run goes through the *same* kernel, state machine,
journal, and promotion saga; supervision, quarantine, cancellation, caching, and provenance
come for free. **The evaluation atom is per-member** — one prediction bundle × one evaluator
× one reference → one evaluation bundle, keyed by the **unified input-key function** (§8.6) over
(evaluator digest, prediction digest, reference digest, task-type version, hardware/CPU class).
This inherits the composability that made the
two-level bundle model right: adding a model to a battery re-scores only the new member;
superseded batteries reuse surviving members' scores. The evaluator image and the label
artifact are pinned nouns in the evaluation run's provenance table. Re-evaluation is a new
evaluation run over stored predictions. The comparison report is a **projection that joins
per-member evaluation bundles** (invariant 2).

*Nondeterministic evaluators (model-as-judge):* judge output is recorded data; a cache hit
serves the *recorded judgment* (consistent with §8.6), and re-judging is a new evaluation
run — stated explicitly here because for a model-judge it is otherwise surprising.

### 3.8 Projections
Tracking/sweep dashboards + the comparison report, populated from the store, read-only.

### 3.9 Doctor
Filesystem-safety classification (supported/degraded/dangerous/blocked; `--accept-degraded`
stamped), engine/scheduler/reservation/storage probes. Its FS classification sets the
per-site staging threshold (§9.3).

### 3.10 Contract runner + simple mode **[settled]**
Simple mode is **the same contract-runner library the executors link**, not a parallel path —
and **kernel-vs-simple equivalence is a conformance test**, so the two can't drift. It is the
substrate for the dev-kit and reviewer-verifier (§9).

### 3.11 Client / transport
Line-delimited JSON RPC over a `0600` unix socket (single-user threat model).

---

## 4. Container I/O contract **[Phase-0 freeze]**

Contract paths are the one thing that cannot be iterated after wrapper generators ship, so
the **complete path layout is enumerated and frozen in Phase 0** (a Phase-0 exit criterion,
§12) — nothing left implicit. `job_spec` moves out of the output tree (it is a machine-written
*input*, and living under `/output/` was a v1 fossil).

**Model-container mounts** (a *model* run):

| Path | Direction | Description |
|---|---|---|
| `/run/job_spec.json` | read | Machine-written runtime instruction (model, version, params, derived seed). Moved out of `/output/`. |
| `/input/assets/<name>` | read | **Content-addressed pretrained weights / tokenizers / embeddings / config blobs**, enumerated with digests in the job spec. The legal door for everything the "no runtime hub fetch" rule (§8.1) forbids fetching; a weights row distinct from the image row in the provenance table. |
| `/input/train/` | read | Training partition: features **and** references/labels where the task type is supervised. **Present iff the task type declares a training partition** — inference-only task types (`eval-only`) omit it; the modal domain-scientist run applies a pretrained model (weights via `/input/assets/`) with no training. |
| `/input/eval/` | read | Eval partition: **features only**. The eval-partition reference/label artifact is *never mounted into a model container*. |
| `/output/<predictions>` | write | Typed, per-instance prediction artifact keyed by the canonical instance id (§7), conforming to the task-type schema. |
| `/output/telemetry.json` | write | **Self-reported training telemetry only.** Never a comparable result; rendered in a visibly separate lane. Comparable numbers come *only* from the pinned evaluator. |
| `/output/checkpoint/` | write | Optional, opt-in; atomic-write discipline required (§9.3). |
| `/output/run.log` | write | Structured log. |

**Evaluator-container mounts** (an *evaluation* run — separate kernel run, §3.7):

| Path | Direction | Description |
|---|---|---|
| `/input/predictions` | read | The prediction artifact being scored (by digest). |
| `/input/reference` | read | The eval-partition **reference artifact** — supervised labels, generative targets, or, **for the unsupervised case, the held-out metadata/structure scored against** (always a defined content-addressed artifact at this path). Mounted *only here*, never into a model container. The eval cache key uses a **normative null encoding** when a task type declares no reference, so two implementations agree on the key bytes. |
| `/output/scores/per_instance` | write | Per-instance score table keyed by instance id (§8.8). |
| `/output/scores/aggregate.json` | write | Aggregate metrics. |

**Validator-container mounts** (§7): prediction artifact read-only; `verdict.json` written
(pass/fail + per-instance failure records keyed by instance id); network-disabled always; no
other writes.

### The reference/label channel is task-type-shaped, and the seal is structural **[settled]**
The v2 contract leaked eval labels to the examinee. The seal is fixed *structurally*: no mount
that scores the eval partition ever reaches a model container, so "eval labels cannot enter a
model container" is a property of the topology, not a promise — and because evaluation runs are
journaled, "this sealed set has been evaluated against N times since ingestion" is a free
journal query.

But the channel's *shape* is **declared by the task-type package**, not fixed, because
"labels" is a supervised-only concept:
- **Supervised** — reference = labels; the split defines which instances are eval; labels are
  scoped out of `/input/eval/`.
- **Generative / structured** — reference = target artifacts (possibly large content-addressed
  side objects); same seal.
- **Unsupervised / representation** — *no reference at all*; evaluation scores output structure
  against held-out metadata. A first-class case, not a degenerate one.

*Caveat for the spec:* transductive methods that legitimately consume unlabeled eval *features*
at training time are covered (features available; references not). Methods needing eval
*references* at training time are outside the protocol, and the task type must say so.

Determinism rules (necessary, insufficient — see §8): seed the standard RNGs before any
stochastic call; no wall-clock seeds; no implicit GPU-0 pinning. **The contract runner normalizes
the ambient environment (Phase-0, normative):** `TZ=UTC`, fixed locale, sorted directory
enumeration in the runner's own materialization, and **`PYTHONHASHSEED` set from the derived
seed before the interpreter starts** — hash randomization silently reorders dict/set iteration
and is one of the most common invisible nondeterminism sources in exactly the script-shaped
models the wrapper targets. Because it is read at interpreter startup, this is the
runner/entrypoint's job, not the model code's.

---

## 5. Execution flow

1. **Author** writes the manifest (GUI/CLI).
2. **Validate** — parse; aggregate *all* errors (unknown refs, schema-invalid params,
   task-type/split/metric illegality). Compute the *declared* provenance grades + planned
   claim-boundary (§8.4) for the dry-run planner.
3. **Admit** — broker grants resources; reservation journaled.
4. **Execute** — per job: cache lookup (§8.6); on miss, executor launches the container.
5. **Validate outputs** — against the task schema; then, where the task type declares one, a
   **pinned validator container** (flow-ordered after schema validation, before promotion) for
   well-formedness the schema can't express. A validator *fail* classifies as contract
   violation (quarantine); a validator *crash* as infrastructure (retry). Classify failures
   (§9.3).
6. **Promote** — per job bundle, atomic; witnessed provenance grades recorded; or quarantine.
7. **Battery bundle** — emitted referencing all job digests (new + reused + cache-satisfied),
   **canonically ordered** (§8.7).
8. **Evaluate** — per-member evaluation *runs* (one prediction × one evaluator × one reference)
   → evaluation bundles (§3.7).
9. **Project** — comparison report (joins per-member evaluation bundles) + dashboards,
   read-only.

---

## 6. Stable vs in-flight

**Stable/built today:** kernel + state machine, journal + rebuildable index, catalog, broker,
both executors, identity union + dual-digest, promotion saga + quarantine, projections,
doctor, pre-flight aggregate validation, opt-in resume/skip-completed.

**Phase-0 redesigns:** two-level bundle model, evaluation-as-per-member-run-kind, telemetry
demotion, catalog-as-binding-log, seed-KDF/sweep-expansion spec, contract-runner unification,
**contract path freeze incl. the reference/label channel and instance-id spec**.

**In-flight direction:** task-contract typing (§7); provenance graph + computed claim-boundary
+ comparability predicate (§8); determinism/statistical-honesty layer (§8); the
researcher-journey feature surface (§9).

---

## 7. Typing the task contract **[settled]**

Governing principle (Fable's, extended to validation): **everything a second implementation
must *check* is data; everything that *computes* is a pinned container.**

A **task-type package** is a versioned artifact — distributed as an **OCI artifact (ORAS)** so
it inherits the identity union — containing:

- **Input schema + per-instance prediction schema** as JSON Schema over a **Parquet/Arrow**
  prediction artifact keyed by the canonical instance id (typed columns; large generative
  payloads as content-addressed side objects referenced by a digest column).
- **Reference/label channel shape** (§4): supervised labels, generative reference artifacts, or
  none (unsupervised) — declared here, sealed structurally by the orchestrator.
- **Partition set** — the task type declares which partitions exist: `train+eval`, `eval-only`
  (inference against a pretrained model, no training partition mounted), or the transductive
  variant (eval features available at training time, references not). This is what makes
  `/input/train/` conditional in the frozen contract (§4).
- **Split legality as a declarative enum check:** the split artifact carries a `split_kind`;
  the package declares allowed kinds; matching is a decidable enum comparison, no code (e.g. a
  temporal task refuses a shuffled split).
- **Evaluator binding by digest** + a **declared determinism flag**. Pin the evaluator *in* the
  package; a community updating its evaluator cuts a new package version and comparability breaks
  across versions legibly. The determinism flag is normative: **validators are required
  deterministic; judges are declared nondeterministic; ordinary metric evaluators must state
  which** — the flag is what licenses treating an evaluation bundle as verifiable (Tier-S
  digest-style, §8.9) versus a recorded draw. *Caveat:* evaluator determinism is
  **same-environment** determinism — cross-node score-digest equality has the same BLAS/ISA
  caveats as predictions, so a declared-deterministic evaluator licenses digest comparison
  **within CPU class**, with cross-class equality earned through the merge-assertion machinery
  (§8.6a), not assumed.
- **Evaluator output contract — two normative outputs:** a **per-instance score table** keyed
  by instance id (where the metric decomposes) **and** the aggregate. Non-decomposable metrics
  (AUC, corpus BLEU) must **declare themselves aggregate-only**, so the report can label which
  comparisons support pairing. Mandating per-instance output *now* is what keeps the Phase-4
  statistical layer (§8.8) buildable instead of an ecosystem retrofit.
- **Default per-metric tolerances** with rationale.
- **Determinism-relevant hyperparameter declaration** (§8.3).
- **Validator container binding [settled].** A fourth pinned-container role with the narrowest
  contract (prediction read-only; `verdict.json` = pass/fail + per-instance failure records;
  network-disabled; deterministic; no other writes), for well-formedness checks that
  JSON-Schema-over-Arrow can't express — generative/structured outputs especially. Its digest
  is a required noun in the provenance table. This is where the governing principle extends to
  validation.

**Instance identity [settled].** Predictions are keyed by instance id, the evaluator joins
predictions to references on it, and paired tests join members on it — so the id must be a
**canonical, stable, possibly-composite key defined by the data-artifact / task-type spec**
(e.g. `(series_id, timestamp)` for forecasting, `prompt_id` for generation), not row order and
not something each wrapper invents. The data-artifact spec requires an instance-id column,
uniqueness, and stability under re-serialization. Cheap now; catastrophic to retrofit after
wrappers exist. This is also the silent premise under §8.5: "same processed-data digest ⇒ same
instance set" holds *only* if instance ids are canonical.

**Schema validation** lives in a **shared validation library** linked by kernel, dev-kit, and
reviewer-verifier — but the *normative* object is the schema, and the conformance suite tests
implementations against fixtures, not against the library. **Versioning:** prediction-schema
changes are major; tolerance/metadata changes minor.

**Nondeterministic evaluators (model-as-judge):** judge output is *recorded data*;
re-evaluation is a new run over stored predictions, not a reproduction failure (§3.7).

---

## 8. Reproducibility, identity, and honesty

### 8.1 Content-address every referenced noun **[settled]**
Data, weights, split, evaluator, validator reach the same bar as images — bytes, including
file-enumeration order and split definition. A bare catalog reference, or a runtime hub fetch
of weights, defeats strict mode; weights and other assets arrive only through
`/input/assets/<name>` (§4). **Weights are pinned as opaque content-addressed blobs**: how a
checkpoint was produced (e.g. fine-tuned from base B on data D) is another experiment's bundle,
and weights lineage is out of scope for v1 — otherwise users expect training→fine-tuning
provenance chaining the tool does not do.

### 8.2 Environment fingerprint (host, not just userland) **[settled]**
Record GPU model, driver, CUDA runtime, CPU instruction set, pinned thread counts. Strict mode
runs **network-disabled**; needed inputs arrive through the content-addressed contract.
Degraded permits network with the fact stamped.

### 8.3 Determinism class — measure, don't promise **[settled]**
An optional **sampled/truncated** probe stamps a measured class: *bitwise-deterministic*,
*statistically stable within declared tolerance*, or *nondeterministic beyond tolerance*.
Economics: **stratify** (class is a property of a *stratum*, not a cell), **truncate** (a short
same-node double-run screens bitwise nondeterminism, which surfaces in early reductions),
**scavenge** (if the manifest already sweeps seeds, tolerance stats come free from the user's
replicates). *Same-node caveat:* this stamps determinism **holding hardware constant**; it does
not by itself certify cross-node reproduction, which is what §8.6a/§8.9 handle.

Stratum key = **(image, task type, hardware class, + determinism-relevant hyperparameters)**.
*Note the two keys are different:* the **stratum key** (this, a subset) answers "does this
reproduce"; the **input key** (§8.6, the *full* canonical job spec + environment) answers "have
we run this exact thing." **Input key ⊇ stratum key** — e.g. learning rate is in the input key
(it changes predictions) but not the stratum key (it doesn't change *whether* the run
reproduces). Conflating them would cache two different-LR runs as one.
Normative constants: **the seed is stratum-irrelevant by construction** (replicates are the same
stratum — this is what scavenging assumes); **any shape-determining hyperparameter is relevant
and cannot be opted out** (batch size, sequence/context length, hidden width — anything changing
tensor shapes changes kernel selection). The opt-out surface is only value-like scalars:
optimizer scalars (lr, weight decay, momentum, betas), regularization *magnitudes* (dropout
rate given dropout-on; the on/off toggle stays relevant), and logging/reporting intervals.
Default is declare-irrelevant-explicitly: undeclared fields are relevant (conservative,
per-config probing — more expensive, never wrong).

**An opt-out is a falsifiable claim, tested once then monitored.** When a package first declares
a field irrelevant, the probe spends **one bounded paired measurement across that field's range**
to earn the claim before trusting it — test-once-at-declaration, not assume-forever. Thereafter,
if any two cells sharing a stratum (differing only in opted-out fields) ever exhibit different
measured classes, the kernel records a **stratum violation** (journaled, attributed to the
package version): it flags every extant class stamp that relied on that stratum, reverts the
field to relevant for the package's next version, and degrades to per-config probing meanwhile.
*Honest scope:* under pure stratified sampling this ongoing monitoring is **opportunistic** (it
fires only when ≥2 probes happen to land on differing opted-out values), which is why the
one-time at-declaration test carries the trust; the monitoring is a backstop, not the primary
guarantee.

### 8.4 Computed claim-boundary **[settled]**
A **flat canonical-JSON provenance table** in each job bundle, one row per noun:
role · declared reference · identity kind (shared grading enum) · digest · **declared grade**
(resolved at admission) · **witnessed grade** (what physically executed — dual-digest
generalized to every noun). Claim boundary = **min grade over required nouns** — a pure fold,
so the planner computes it at authoring time and promotion recomputes it with witnessed values;
backend-stable because it reads digests, not executor internals. **Serialize as in-toto
statements in DSSE envelopes** rather than a bespoke format — provenance rows become predicate
fields, witness attestations a predicate type, and Sigstore signing becomes config, not a
subsystem (this is Q9 arriving early).

### 8.5 Comparability predicate **[settled]**
Two bundles share a comparison table only when they agree on **evaluator digest, split digest,
task-type version, and processed-data digest.** This is the platform not lying in its own
report, not an audit. On failure, surface an **observation** ("computed on different processed
inputs," both digests shown) with an executable fix, never a judgment. *Silent premise:*
"same processed-data digest ⇒ same instance set" holds only because instance ids are canonical
and stable (§7).

### 8.6 Execution cache **[settled]**
The cache is keyed by an **input key**, not by a bundle's content address (the latter includes
outputs, which aren't known until the job runs — and for nondeterministic cells aren't a function
of the inputs at all, so "content-address = cache key" would be circular and unimplementable).

- **Input key** = a canonical digest over (image digest, processed-data digest, weights/asset
  digests, split digest, task-type version, **full canonical job spec**, hardware class). The
  store maps `input-key → bundle-address(es)` — plural in principle, since a nondeterministic
  cell may have multiple recorded draws. **One input-key function serves both run kinds** with
  role-appropriate noun sets: a model run keys on the nouns above; an **evaluation run** keys on
  (evaluator digest, prediction digest, reference digest, task-type version, hardware/CPU class).
  It collapses to a small tuple for a declared-deterministic evaluator, but using one construction
  keeps a nondeterministic judge's recorded draws keyed consistently with model draws.
- **Result identity vs record identity (two spec'd digests).** A bundle carries volatile files
  (`run.log`, telemetry timestamps), so a whole-bundle digest differs across re-runs *even for a
  bitwise-deterministic stratum*. Split them: the **result digest** — over the equality-bearing
  outputs only (the *model* bundle's result digest = the prediction artifact, what Tier-E
  compares and a model run's determinism class is defined over; the *evaluation* bundle's result
  digest = the score tables, what Tier-S compares) — and the **record digest** — whole-bundle,
  integrity/tamper-evidence only. **No volatile file ever participates in an equality claim.**

Cacheability criteria:
- **(a) Fully content-pinned key.** Any noun at a degraded grade makes the key unstable and the
  cell uncacheable — so *everything strict-admissible is cacheable*.
- **(b) Hardware-scoped, erring *fine*, coarsened only by evidence.** Strict-mode keys include
  the hardware-fingerprint equivalence class (§8.6a); cross-serving between classes is permitted
  only where a **merge assertion** covers the stratum. Costs are asymmetric — a false miss is a
  recompute, a false hit is a silent wrong result under a reproducibility stamp — so the class
  errs fine and coarsening is data, not spec (§8.6a). Degraded mode may cross-serve coarsely
  with the mismatch stamped.
- Determinism class is **not** the criterion: a cached result of a nondeterministic job is *the
  recorded sample*; serving it is more honest than a silent fresh draw. Mandatory bypasses: the
  determinism probe never reads the cache; replicate cells differ by derived seed (assert both
  in the suite).
- **The `cache-satisfied` stamp** (with origin run id) is **spec-required visible in the report
  and lineage**, never silent — a reused sample of a nondeterministic cell is a valid draw but
  not a *fresh* one, and the user's belief about result independence depends on knowing which
  they got.

### 8.6a Hardware equivalence class + merge assertions **[settled]**
Conservative class fixed in spec; coarsening is evidence, not spec. Normative class per device
kind: **GPU = (model, full driver version, CUDA runtime major.minor)**; **CPU = ISA feature
level** (the dispatch key BLAS branches on — x86-64-v3/v4 or equivalent), with full
microarchitecture recorded but not partitioning; thread counts are pinned in the job spec, so
they are key material already. Full fingerprints always recorded.

Coarsening happens through **merge assertions** — derived, per-stratum facts created only when
cross-class evidence exists, in **two tiers with different cross-serve semantics**:
- **Bitwise merge** — a witnessed cross-node (same-image) *prediction result-digest equality*.
  Licenses **exact** cross-serve: A's bytes satisfy a B request identically.
- **Tolerance merge** — a witnessed *within-per-metric-tolerance score* match.
  The prediction artifacts may differ, so this licenses only **alternate-draw** cross-serve:
  A's bytes are served for B **stamped as an alternate draw**, legal only where serving a
  nondeterministic sample is already acceptable (§8.6). A tolerance merge never licenses a
  bitwise/exact claim.

**Cross-image is never bitwise.** The prediction writer lives in the pinned image and Parquet is
not a canonical encoding (same logical table → different bytes across writer version, compression,
row-group size), so the **result digest is defined over bytes-as-written-by-the-pinned-image**;
digest equality is expected only **cross-node under the same image**, never cross-image. A bitwise
merge is therefore inherently image-scoped (already true — the stratum includes the image), and
anything cross-image is tolerance-merge territory by construction. (Logical-content equality across
two images is a canonical-serialization profile to spec later, not an accident to assume.)

**Bootstrap guard (normative):** the *first* cross-node comparison for a stratum cannot assume
equality — it **tests** it and records pass/fail as the assertion. False hits stay impossible by
construction (no evidence, no merge); false misses erode exactly as fast as attestations
accumulate; the witness network becomes the instrument that answers the empirical class question
instead of a research task blocking the spec.

**Coupling with §8.9 (ratified).** Tier-E full verification via prediction-digest equality is
sound cross-node **only for a stratum carrying a cross-node bitwise merge assertion** — same-node
determinism (§8.3) does not imply cross-node equality (cuDNN benchmark-mode autotuning is the
standard counterexample). §8.9 and §8.6a are therefore **one mechanism**: a Tier-E run on a
not-yet-asserted stratum *is* the bootstrap observation, and its mismatch semantics are defined in
§8.9.

### 8.6b GC and retention — reproducible vs verifiable **[settled]**
Content-addressing means no invalidation, only GC — and the policy writes itself once two bundle
states are separated: a bundle is **reproducible** (payload bytes present, can re-run) or merely
**verifiable** (digests + provenance + per-instance *scores* present, integrity checkable,
payload bytes gone). Decisions:
- **Granularity.** User verbs `pin` / `archive` / `restore` operate on **battery bundles** (the
  unit users think in). Job bundles are governed by **reference counting** over the Merkle lists:
  a job bundle's payload is archivable iff every referencing battery is archived, and
  **collectible iff referenced by no promoted battery at all and not itself pinned**. Promoted
  batteries are **never hard-deleted** (they are the scientific record), so the collectible
  branch is **orphan-only** — it exists solely for cache-produced job bundles never incorporated
  into any promoted battery. Reference counting handles cache-induced sharing (one job bundle
  serving three batteries) without users reasoning about job-level state.
- **Quota UX (invariant).** Quota pressure **never triggers action**; it produces an *archive
  plan* — candidates ordered by (superseded, unreferenced-by-active-lineage, size, last-verified)
  with the space each frees — executed only by explicit command. Nothing in retention is
  automatic.
- **Format.** The archive payload format **is the self-contained (bytes-carrying) bundle-export
  form** (the thin manifest-plus-digests form and the RO-Crate deposit are separate
  serializations for other purposes). `restore` is therefore `import` from cold storage with the
  verify-on-import that already exists; any content-addressed remote (institutional object store,
  tape-backed staging, a repository deposit) is a valid archive target. Deposited bundles are
  pinned unconditionally.
- **Tombstone completeness.** The tombstone retains manifest, provenance tables, all digests,
  checksums, signatures, **and the per-instance score tables** — scores are kilobytes, so a
  tombstoned bundle **still participates fully in comparison reports and paired tests**; only
  payload bytes (predictions, checkpoints, logs, images) leave. **Archiving degrades
  reproducibility, never readability.**

### 8.7 Seed derivation + sweep expansion **[settled]**
A global manifest seed + a sweep requires a spec'd expansion: **per-job seed =
KDF(global_seed, canonical job id)**, and the sweep-expansion algorithm (how the job matrix is
enumerated and canonicalized) is normative. Both are part of manifest identity; two
implementations must expand the same manifest into the same randomness or the format can't be a
standard. **Replicates are an explicit sweep noun:** `replicates: N` expands to N indexed cells,
and the **replicate index enters the canonical job id** — otherwise every replicate shares a job
id, hence the same KDF seed, hence identical runs (not replicates), and the cache would collapse
them into one entry. The index in the job id gives distinct seeds → distinct draws → distinct
input keys → no collision → the scavenged tolerance statistics (§8.3) and the cache-bypass
assertion (§8.6) both rest on this.

### 8.8 Statistical honesty **[settled]**
Don't mandate replicates (user-hostile on a scheduler); make uncertainty intrinsic where cheap
and its **absence always visible** — a single-seed result is stamped as carrying no uncertainty
estimate. Where replicates exist: confidence intervals, paired tests across battery members on
shared instances, multiple-comparison correction. The report must distinguish "B is better"
from "B is noise." Paired tests consume the **per-instance score table** mandated in §7.

**Completeness (settled).** `require_complete_predictions` is a task-package field **defaulting
to `true`**, enforced as a schema check (the prediction artifact's instance-id set must equal the
eval partition's — no validator container needed). All three core packages (classification,
regression, forecasting) require it, so the paired-test instance-set problem **does not exist**
for the core ecosystem. On a completeness-required package, an evaluator that cannot score a
valid prediction is an **eval-run failure**, not a silent score gap (prediction-completeness does
not by itself guarantee score-completeness). Abstention, where meaningful, is an **explicit
prediction value** in the schema, never an absent row; absence means *not scored*.

**Partial-allowed packages (opt-out only).** Paired tests run over the **intersection of scored
instances across exactly the members in that comparison family** (one set per table, so the
multiple-comparison correction is over homogeneous tests). The report prints the intersection
size, each member's coverage fraction, and a **low-overlap stamp** below a package-declared
threshold (default 0.9) — stamp, never refuse. Each member's aggregate stays over its own scored
set, labeled as such. *Consequence to surface:* one low-coverage member drags the intersection
down for the whole family; the coverage-fraction reporting is what makes that legible.
**Imputation is rejected normatively** — penalizing a missing prediction is a scientific
judgment (the researcher's / the evaluator's domain, where it is pinned and versioned), not a
platform default. *Export note:* whether the per-instance table itself travels depends on the
reference's seal state — for `held` references it is holder-retained and paired tests are
holder-computed or unavailable (§8.9).

---

### 8.9 Reference sealing lifecycle + witness attestation **[settled]**
Sealing is not binary; it is a **three-state lifecycle attribute of the reference artifact**,
journaled in the binding log:
- **`open`** — bytes travel with any export/deposit. **Default for user-supplied data**, because
  most users hold their own reference and want full independent reproduction; sealed-by-default
  would break deposit/reviewer for the majority to serve a guarantee they didn't ask for.
- **`held`** — the digest travels in every bundle (it must — it is a comparability-predicate
  key, §8.5); bytes stay with the holder. The bundle carries a holder pointer + policy stanza.
  This is the registry-hosted community-benchmark state.
- **`released`** — a one-way, journaled transition from `held`. Sealing history is never erased,
  so the guarantee stays historically precise: *"evaluated N times during the sealed period,
  which ended D."*

**Export clause:** the **digest always travels; the bytes travel iff state ∈ {open, released}.**
`verify` on a held-reference bundle reports "reference sealed; re-scoring requires the holder."

**Two normative witness-attestation tiers** (the reviewer `--rerun` claim, §9.5):
- **Tier E — execution attestation.** The witness re-ran the *model* and produced a
  schema-conforming prediction artifact under matching pinned nouns. **No reference needed, seal
  intact.** For a stratum carrying a **cross-node bitwise merge assertion (§8.6a)**, Tier E is
  upgraded to **full verification at the prediction layer** via **result-digest** equality —
  reference-free verification, the payoff of the determinism probe. **Mismatch semantics are
  total** (no observation lacks a defined meaning):
  - *Mismatch on a not-yet-asserted stratum* is **not** falsification — it is the **bootstrap
    observation returning negative**: the Tier-E run still succeeds as an attestation
    (schema-conforming execution under matching nouns) *and* records a "no" for the
    merge-assertion machinery. One run, two facts.
  - *Mismatch on an asserted stratum* records a **conflict event** (journaled, attributed),
    **suspends** the assertion (cross-serve reverts to within-class), and downgrades the verdict
    to **inconclusive pending adjudication** — never "falsified" on one observation, since the
    assertion may simply have been overbroad. A **third run on a node independent of both priors**
    resolves it: agreeing with the original ⇒ original stands (the witness was the anomaly);
    agreeing with the witness ⇒ original **falsified**; a **third distinct digest ⇒ the stratum
    isn't bitwise cross-node — the *assertion* is falsified (not the bundle) and the stratum
    reclassifies to non-bitwise.** Adjudication is asynchronous/opt-in; the verdict stays
    inconclusive until it resolves and never auto-escalates.
- **Tier S — score attestation.** Re-scored within per-metric tolerance. Requires reference
  access: `open`, `released`, or **holder-scored** — the holder runs an ordinary evaluation run
  (existing run kind, no new component) over the witness's prediction bundle and returns the
  signed evaluation bundle. Sealed-scoring-as-a-service falls out of evaluation-as-a-run-kind
  for free.

The tolerance verdict in "re-runs to the same result within tolerance" is defined over
**scores**, so a non-bitwise stratum with a held reference can reach only Tier E unaided; the
report and any "reproduced by N" badge **must state which tier was reached.**

**Score-export granularity is a function of seal state [settled].** A per-instance score is a
function of (prediction, reference), and the prediction travels in the bundle — so exporting a
per-instance score table against a `held` reference is a *partial decryption of the seal*. The
worst case is stark: for binary classification, a single wrong prediction in one exported
evaluation bundle reveals the label outright (it is the other class); a handful of diverse
prediction bundles reconstructs the reference. So:
- **`open` / `released`** — unchanged: per-instance tables travel, tombstones keep them, paired
  tests work everywhere.
- **`held`** — the holder's evaluation service returns the **aggregate** plus a
  **holder-retained** per-instance table (it exists so the holder can run paired tests, and it
  can travel once the reference is `released` — at which point third parties could recompute it
  anyway). Per-instance export outside the holder boundary is governed by the reference's policy
  stanza, with coarse middle options (quantized/batched scores) as a **leak-rate knob**, not a
  safe setting. The evaluation-bundle format therefore permits the per-instance table to be
  absent or coarsened, **stamped** as such.
- **Honest guarantee.** The per-instance ban prevents *instant* decryption; it does not make the
  seal information-theoretic. Aggregate export still leaks — the classic adaptive-data-analysis
  oracle reconstructs a reference from aggregates over enough queries — but at O(1) bits/query
  instead of the per-instance table's O(n) bits/query, and that residual channel is **bounded by
  the journaled evaluation count** (§3.7). The seal's real promise is "leak rate reduced to the
  aggregate channel and query-count-audited," stated rather than leaked around.
- **Consequence (absence-always-visible).** For `held` references, independent third parties can
  verify aggregates and Tier-E execution but **cannot independently re-derive paired tests**; the
  report stamps such paired tests as *holder-computed* or *unavailable*. This is the honest cost
  of sealing.

---

## 9. Feature surface (researcher journey)

Adoption unit = cost of making a model compliant; second-order = cost of a *failed* run
(HPC failures burn queue cycles). Ordered wrapping → authoring → running → reading → sharing.

### 9.1 Wrapping
- **Local conformance dev-kit** (`dev`): runs the contract locally against fixtures, no
  kernel/journal/index (contract-runner library). Conformance checklist **+ provenance-grade
  lint** ("this grades as unverified local tag; strict will refuse it; here's the fix")
  *before* an allocation is burned.
- **Wrapper generators**: standard estimator / pipeline / training-module / other-language
  model → compliant container in one command.
- **Environment-capture wrapper**: existing conda/venv + entrypoint script → deterministic
  build context. The 30-minutes-vs-3-days lever; the median academic model is a script, not a
  packaged library.

### 9.2 Authoring
- **Template gallery per task type** (`init --task <type>`): commented skeleton with split
  stanza, default tolerances, sweep syntax.
- **Schema-aware linting** editor-side (LSP / JSON-schema export): aggregate-error validation
  at keystroke time.
- **Dry-run planner**: expanded job matrix, storage footprint, per-noun provenance grades
  (= claim-boundary preview), and a broker-history node-hour estimate. Reuses the §8.4 fold.

### 9.3 Running
- **Partial re-run** (`rerun --failed-only`): promote new job bundles for failed cells + a new
  battery bundle with a `supersedes` edge. Trivial given §2.
- **Failure triage**: kernel classifies each death — contract violation / resource kill (broker
  evidence) / infrastructure / model error (last N log lines) — recorded in the run.
- **Repro-shell** (`debug <job-id>`): interactive shell in the *exact* image with *exact*
  mounts + job spec, network-disabled. Nearly free given the zero-path promise.
- **Execution cache**: §8.6.
- **Node-local staging**: stage **by digest, checksum after copy** (verify-before-trust makes
  this safe by construction; staged blobs reuse across jobs on a node). **Always stage the
  container file to local scratch** (startup from shared parallel FS is a latency/metadata
  sink); stage datasets below a size threshold, shared-FS above; threshold per-site from the
  doctor's FS classification.
- **Preemption / checkpoint** (opt-in per model): standard `/output/checkpoint/` path,
  `resume` flag + `checkpoint_hint_seconds` in the job spec, kernel translating the scheduler's
  preemption signal into SIGTERM-with-grace. **Checkpoints require the same atomic-write
  discipline as promotion (temp + rename)** — grace periods vary by site, sometimes
  to zero, and a truncated grace yields a half-written checkpoint that resumes into garbage.
- **Calibration pilot**: the first run of a new stratum is a short truncated job yielding a
  wall-clock slope + memory high-water mark **and** doubling as the first leg of the determinism
  bitwise screen — one truncated run feeds both the appraiser and the probe.
- **Appraiser**: inputs are broker history keyed by (image digest, dataset size, task type);
  refuse to fabricate estimates without history (use a calibration pilot instead). Outputs:
  node-hour estimate with interval, partition suggestion, storage footprint, predicted
  determinism class from stratum history, and an **affordability gate against a user-declared
  budget** — never an efficiency report (scope).

### 9.4 Reading
- **Bundle diff**: exactly which nouns differ (comparability predicate as explanation).
- **"Why not comparable"** as first-class output listing failing predicate terms with an
  *executable* fix ("re-evaluate bundle B under evaluator sha256:… to restore comparability" —
  actionable because re-evaluation is a new run over stored predictions).
- **Publication-grade export**: one command → LaTeX/booktabs + CSV, n=1/uncertainty stamps as
  footnotes, bundle digest in the caption. Zero manual transcription; the channel by which the
  honesty stamps reach reviewers.

### 9.5 Sharing
- **`bundle export` / `import`**: self-contained verifiable bundle (or thin
  manifest-plus-digests form); verify-on-import from checksum discipline.
- **Standards-native deposit**: **RO-Crate 1.2** envelope, specifically the **Workflow Run
  Crate (WRROC)** profile (extends a live profile the workflow-engine communities emit rather
  than inventing an island); **PROV-O** with the profile; **Croissant** for dataset
  description; OCI digests as-is; **DataCite/CFF** at deposit for citability; the in-toto/DSSE
  attestations embedded as first-class crate entities. Native manifest stays the sole authoring
  format; exporter is **one-way**, pinned by round-trip conformance tests over the
  identity-carrying fields. **[refinement — name it correctly]** This buys **citability +
  deposit + DOI**, *not* semantic interop: the novel guarantees (comparability predicate,
  determinism class, computed claim-boundary) have no representation in WRROC/PROV-O and will
  land as opaque custom extensions only the verifier understands. Don't overpromise interop.
  *(Verify current WRROC/RO-Crate/Croissant profile versions before committing — this reflects
  early-2026 knowledge.)*
- **Reviewer mode** (`verify <bundle>`): re-check integrity, print per-noun grades + computed
  claim-boundary + signature tier (§10), and (given hardware) `--rerun`, which produces a
  **Tier-E or Tier-S attestation per §8.9**: `--rerun` reproduces the *model* (predictions,
  seal intact, no reference needed) and reaches **prediction-layer full verification only where a
  cross-node bitwise merge assertion covers the stratum (§8.6a)**; re-*scoring* against a sealed
  reference needs `open`/`released` bytes or holder-scoring. One command, no account, no kernel
  (contract-runner library). A tombstoned/archived bundle (§8.6b) reports "payload archived,"
  still verifies integrity, and still renders in comparison reports via its retained scores.
  "Reproduced by N parties" is kept **only** in its literal form, **stamped with the tier
  reached** — witnesses attesting the bundle re-runs to the same result within tolerance — never
  as a badge implying a match to any publication.

*Multi-tenancy note:* the `0600`-socket single-user threat model (§3.11) is right for v1, but
**holder-scoring (§8.9) is the first feature that breaks it** — it implies a network-reachable
evaluation endpoint — so the phase that ships holder-scoring owns the authentication story rather
than inheriting the socket's.

---

## 10. Trust boundary **[settled]**
Two-tier, scheme-agnostic at the format level: the **DSSE envelope is the fixed spec surface**
(§8.4); *what key signed it* is site policy.
- **Baseline** — detached signing at promotion with an institutional long-lived key. Works
  air-gapped; verifiable against a site-published public key.
- **Enhancement** — Sigstore **keyless countersigning at export/deposit time**: the moment the
  bundle crosses the egress boundary is exactly when public transparency infrastructure is
  reachable, so deferred-signing-on-egress isn't a compromise, it's the natural home for the
  public-trust layer, and the keyless identity cryptographically names the attesting institution.

`verify` reports signature provenance in tiers (**unsigned / site-key / transparency-logged**),
mirroring the identity-grade pattern; strict-mode policy names the tier it requires. Journal
segments hash-chained (§3.2). TUF in front of the task-type registry only if it becomes
community-writable.

---

## 11. Genuinely open items
No open *design* questions remain. The two residues below are data/reality, not design — neither
blocks a line of spec.

- **[open — data, not design]** Accumulation of class-merge evidence (§8.6a). The conservative
  hardware class is fixed; coarsening erodes as cross-node attestations arrive. The witness
  network answers the empirical class question over time.
- **[open — self-correcting]** Per-package determinism opt-out lists' contact with reality
  (§8.3). Tested once at declaration, monitored opportunistically, reverted on stratum violation.

The failure modes still worth worrying about are not design holes — they are the task-type
abstraction proving wrong and the wrapper cost proving too high — and the roadmap already assigns
them to the Phase-0 gauntlet (§12) and the Phase-1 design partner.

**The architecture is complete in the honest sense.** The next real findings live in the
implementation spec, not here — specifically in four places where "the spec says" becomes
arithmetic: the **canonical-JSON definition** (cite an existing spec — RFC 8785 / JSON
Canonicalization Scheme — rather than describing one; canonicalization is where "two
implementations agree on bytes" lives or dies), the **sweep-expansion + job-id canonicalization**
algorithm, the **promotion saga's crash-recovery state table**, and the **input-key function**.
Those four are the spec repo's first documents.

---

## 12. Roadmap (each phase leaves the system releasable)

**Phase 0 — foundations.** Two-level bundle model; evaluation as a per-member run kind; catalog
→ binding log; seed-KDF + sweep-expansion spec; contract-runner unification (incl. environment
normalization — `TZ`/locale/`PYTHONHASHSEED`/sorted enumeration, §4); **and the complete
contract path layout frozen (§4, incl. `/input/assets` and `/input/reference`) — a hard exit
criterion: a normative path table with nothing implicit, because no path can change after
wrappers ship.** **Open the spec repo now, not in Phase 5:** the Phase-0 exit artifacts (path
table, seed KDF, sweep expansion, input-key definition, result-vs-record digest) *are* spec
content and must land in the spec repo as they're decided — the reviewer-verifier-as-second-
implementation trick (Phase 5) only falsifies "the standard is whatever the kernel does" if the
spec was never entangled with the kernel to begin with.
**[risk — sequencing]** Phase 0 freezes the bundle shape *before* Phase 1 builds task types, but
task types are the most likely thing to reveal the bundle shape is wrong. **Prototype the
concrete hardest case before freezing: generation with reference-set evaluation** — per-instance
structured outputs as content-addressed side objects, a validator container for well-formedness,
an evaluator joining on instance ids, judge-output-as-recorded-data. It exercises every hard
corner at once; if the two-level bundle model and the per-member evaluation atom survive it
end-to-end on fixtures, the freeze is safe — if anything cracks, it cracks there. **Concrete
exit gauntlet the prototype must survive:** per-member evaluation; a `held`-reference seal with
holder-scoring; a Tier-E attestation (and, where a bitwise merge assertion exists, prediction-
digest full verification); a completeness-opt-out package with intersection reporting and a
low-overlap stamp; and a tombstoned bundle still rendering in a comparison report from retained
scores.
**[risk — execution]** Phase 0 is months of invisible refactoring with no user-facing output —
for an academic team, the failure mode where a project quietly dies mid-rebuild. **Interleave
repro-shell and failure triage specifically:** both depend only on machinery that exists today
(zero-path promise, kernel supervision), neither touches the bundle shape being rebuilt
underneath them, so they are the rare features that are simultaneously user-visible and
refactor-orthogonal.

**Phase 1 — generalization + entry ramp.** Task-type packages (classification, regression,
forecasting), shared validation library, evaluator pinning; dev-kit + environment-capture
wrapper. Exit: a naive user wraps a conda-script and passes `dev` locally in under an hour.
**[risk — design partner]** Recruit a **second domain community as a design *input* from Phase
1**, not a Phase-6 reward. The task-type package format cannot be validated as general in a
vacuum; discovering the abstraction is wrong at Phase 6 is catastrophic and un-undoable.

**Phase 2 — epistemic layer.** Provenance table (declared/witnessed), computed claim-boundary,
comparability predicate, bundle diff, "why not comparable," dry-run planner. One machinery,
five feature names — build it as one.

**Phase 3 — operational trust.** Partial re-run (trivial post-Phase 0), execution cache (§8.6
rules incl. finer hardware class + GC/archive tombstone), calibration pilots → appraiser,
preemption contract (incl. checkpoint atomic-write). (Repro-shell and failure triage already
shipped in Phase 0 as the interleaved visible wins.) Determines whether HPC users stay.

**Phase 4 — honesty + last mile.** Determinism probe (stratified/truncated/scavenged,
stratum-key incl. determinism-relevant hyperparameters), n=1/uncertainty stamps, paired tests
where replicates exist, publication-grade export (ships here — the channel for the stamps to
reach reviewers).

**Phase 5 — standard-making.** The spec repo (opened in Phase 0) now holds five RFC-2119
documents accreted as decisions were made (manifest schema incl. sweep-expansion + seed-KDF +
input-key definition; container contract incl. the frozen path table + result-vs-record digest;
task-type package format; bundle format incl. provenance table; comparability predicate). Phase 5
is therefore **conformance + governance, not archaeology**: build the conformance suite = valid
cases + **adversarial must-reject cases** (shuffled split under temporal task, unpinned evaluator
in strict, network-enabled strict job, cross-evaluator comparison) + golden bundles a verifier
must validate/re-index/classify. **The reviewer-verifier is a separate codebase depending only on
the spec repo** — simultaneously the reviewer feature, the conformance oracle, and the embryo of a
second implementation, so "the standard is whatever the kernel does" is falsified by CI daily.
WRROC/Croissant emission; DSSE/Sigstore signing; deposit + DOI. Exit: a stranger runs `verify` on
a deposited bundle, on a machine that has never seen the kernel, in five minutes.

**Phase 6 — ecosystem.** Remaining wrapper generators, template gallery, seeded public registry
of pre-wrapped models + evaluators, and the pilot community publishing its own task-type package
end to end. The standard exists when *that* happens, not when the spec does.

---

## 13. State-of-the-art claim
Nothing currently occupies this intersection: data-versioning tools have digests but no
execution guarantee; tracking tools have tracking but *mutable* stores (the inverse of
invariant 1); container-notebook platforms have containers but no comparability semantics;
workflow engines have execution but no honesty model. The defensible, to-our-knowledge-unclaimed
claim after Phase 4: **comparability as a machine-checked predicate; reproducibility as a
measured, stamped property rather than a promise; and a claim boundary computed from provenance
rather than asserted in prose.** Those three sentences are the pitch; the rest of this document
is how they become true.
