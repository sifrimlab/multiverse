# End-to-End Platform Workflow

This visual reference maps the complete five-phase Multiverse lifecycle across **catalog registration**, **Manifest v2 planning**, **dual-runtime execution (Docker, local Apptainer, and frozen Slurm jobs)**, **cryptographic bundle verification**, and **containerized `scIB` evaluation + statistical reporting**.

---

## High-Level Five-Phase Pipeline

```mermaid
flowchart TD
    accTitle: Five phases of a benchmark
    accDescr: Register assets, plan jobs, execute them, promote successful results, then evaluate the cohort.

    REGISTER["Register and fingerprint assets"] --> PLAN["Plan benchmark jobs"]
    PLAN --> RUN["Run containers"]
    RUN --> PROMOTE["Validate and promote bundles"]
    PROMOTE --> EVALUATE["Evaluate and report the cohort"]
```

---

## Execution, Promotion and Evaluation

```mermaid
flowchart TD
    accTitle: How a benchmark recipe becomes a scored cohort
    accDescr: The plan resolves catalog assets and expands replicates. Docker, local Apptainer and Slurm jobs share output validation. Successful bundles feed the launch cohort and failed attempts feed triage.

    CAT["Registered datasets and models"] --> PLAN["Resolve manifest and derive job IDs and seeds"]
    PLAN --> D["Docker"]
    PLAN --> A["Local Apptainer"]
    PLAN --> S["Slurm runs a frozen Apptainer job"]
    D --> CHECK{"Execution and validation successful?"}
    A --> CHECK
    S --> CHECK
    CHECK -->|Yes| B["Promoted embedding bundle"]
    CHECK -->|No| TRIAGE["Attempt status and failure logs"]
    B --> COHORT["Resolve successful members of the launch cohort"]
    COHORT --> EVAL["Score eligible metrics in the evaluator"]
    EVAL --> REPORT["Compare scores and export tables"]
    B --> NOTEBOOK["Load embeddings in your notebook"]
```

For scheduled runs, `hpc collect` adds completed bundle paths to the launch cohort. Evaluation reads the bundles and the registered datasets. The dataset’s batch and cell-type columns determine which metric families are eligible.

- [Runner & Orchestration](../RUNNER.md)
- [Model Containers](../MODEL_CONTAINERS.md)
- [Evaluation Metrics](EVALUATION_METRICS.md)
