# End-to-End Platform Workflow

This visual reference maps the complete five-phase Multiverse lifecycle across **catalog registration**, **Manifest v2 planning**, **dual-runtime execution (Docker, local Apptainer, and frozen Slurm jobs)**, **cryptographic bundle verification**, and **containerized `scIB` evaluation + statistical reporting**.

---

## High-Level Five-Phase Pipeline

```mermaid
flowchart LR
    classDef bio fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef control fill:#e0e7ff,stroke:#4f46e5,stroke-width:2px,color:#1e1b4b
    classDef hpc fill:#ccfbf1,stroke:#0d9488,stroke-width:2px,color:#134e4a
    classDef gate fill:#fae8ff,stroke:#a21caf,stroke-width:2px,color:#4a044e
    classDef truth fill:#fef9c3,stroke:#ca8a04,stroke-width:2px,color:#713f12

    P1["Phase 1<br/>Catalog & Fingerprinting"]:::bio
    P2["Phase 2<br/>Manifest v2 & SPEC-01 Plan"]:::control
    P3["Phase 3<br/>Docker · Apptainer · Slurm"]:::hpc
    P4["Phase 4<br/>Promotion & Dual-Digest Verify"]:::gate
    P5["Phase 5<br/>Containerized scIB & Report"]:::truth

    P1 -->|catalog/events.jsonl| P2
    P2 -->|PlannedJob + HKDF seeds| P3
    P3 -->|embeddings.h5 + exit file| P4
    P4 -->|ARTIFACT_SUCCESS cohort| P5
```

---

## Detailed Cross-Runtime Execution & Data-Flow Schematic

```mermaid
flowchart TD
    classDef uiAction fill:#f1f5f9,stroke:#475569,stroke-width:2px,color:#0f172a
    classDef compute fill:#e0e7ff,stroke:#4f46e5,stroke-width:2px,color:#1e1b4b
    classDef docker fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    classDef hpc fill:#ccfbf1,stroke:#0d9488,stroke-width:2px,color:#134e4a
    classDef decision fill:#fae8ff,stroke:#a21caf,stroke-width:2px,color:#4a044e
    classDef artifact fill:#fef9c3,stroke:#ca8a04,stroke-width:2px,color:#713f12
    classDef bio fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d

    subgraph Phase1["Phase 1 — Asset Registration & Content Fingerprinting"]
        direction TB
        R1(["Register Datasets (processed.h5mu or raw_files)"])
        R2(["Register Models (Dockerfile + Singularity.def / OCI Digest)"])
        R3[("Hash-Chained Catalog Log<br/>catalog/events.jsonl<br/>SHA-256 content_digest + OCI / SIF bindings")]
        R1 --> R3
        R2 --> R3
    end

    subgraph Phase2["Phase 2 — Manifest v2 Planning & Identity Derivation"]
        direction TB
        A(["Author or GUI-Configure run_manifest.yaml (v2)"])
        C["PlanService: Expand Dataset × Model × Replicates / Sweep<br/>Derive SPEC-01 job_id + HKDF Seed Table + Noun Grades (1-6)"]
        D{"Resume enabled?<br/>(--skip-completed)"}
        E["Record Launch Cohort<br/>(.multiverse/launches/{launch_id}/cohort.json)"]
        R3 --> A --> C --> D --> E
    end

    subgraph Phase3["Phase 3 — Multi-Runtime Container Execution (Contract v2)"]
        direction TB
        RT{"Selected Runtime<br/>& Target?"}
        EX_D["Workstation Docker<br/>Kernel + RealDockerEngine"]
        EX_A["Local Apptainer<br/>Kernel + LocalApptainerEngine<br/>(setsid wrapper + isolation probe)"]
        EX_S["HPC Slurm + Apptainer<br/>freeze() -> frozen.json -> sbatch<br/>Compute Node: run-local + $TMPDIR SIF"]
        CONT["Zero-Path Sandbox<br/>ro: /run/job_spec.json, /input/eval/data.h5mu, /input/assets<br/>rw: /output/embeddings.h5, /output/checkpoint"]

        E --> RT
        RT -->|Docker| EX_D --> CONT
        RT -->|Apptainer Local| EX_A --> CONT
        RT -->|Apptainer Slurm| EX_S --> CONT
    end

    subgraph Phase4["Phase 4 — Promotion Saga, Dual-Digest & Reviewer Verification"]
        direction TB
        V1{"embeddings.h5 shape == n_obs<br/>& Dual-Digest built_from valid?"}
        PROM["PromotionSaga Atomic Rename"]
        BUND[("Immutable Bundle (ARTIFACT_SUCCESS)<br/>{job_folder}/attempt-{id12}/<br/>artifact_manifest.json + .sha256")]
        TRI["Automated Failure Triage<br/>(contract_violation · resource_kill · infra · model_error · refused)"]
        IDX[("Rebuildable SQLite Index & MLflow Projection")]

        CONT --> V1
        V1 -->|Valid| PROM --> BUND --> IDX
        V1 -->|Invalid / Crash| TRI
    end

    subgraph Phase5["Phase 5 — Containerized scIB Evaluation & Statistical Reporting"]
        direction TB
        MP{"MetricPlan .obs Gate<br/>(batch_key & cell_type_key >= 2 groups?)"}
        EV["Containerized Evaluator<br/>(Docker Image OR Apptainer evaluation.def SIF)<br/>Reads bundles & datasets READ-ONLY"]
        ER[("evaluations/{member}.json +<br/>evaluation_report.json + scib_results.svg")]
        RP["Statistical Report & Jupyter Bridge<br/>Replicate mean ± SD · Holm Permutation Tests<br/>CSV & LaTeX booktabs · Scanpy UMAPs"]

        BUND --> MP --> EV --> ER --> RP
    end

    class R1,R2,A uiAction
    class C,E,PROM,TRI,EV compute
    class EX_D docker
    class EX_A,EX_S,CONT hpc
    class D,RT,V1,MP decision
    class R3,BUND,IDX,ER artifact
    class RP bio
```
