"""Seed a state root at scale for GUI v2, and time every view.

Usage
-----
    # 100 datasets x 50 models x 1000 runs, 2 Slurm workdirs of 50 jobs
    python -m tests.fixtures.scale_state --root /scratch/mvr-scale

    # ... then time every view in both runtimes (Streamlit AppTest, no browser)
    python -m tests.fixtures.scale_state --root /scratch/mvr-scale --time

Successor of the GUI v1 ``synthetic_registry.py`` (which seeded the retired
SQLite registry). Everything goes through the writers the platform uses: the
catalog event log (``catalog.register``), the index (``open_index``), and the
files ``multiverse hpc submit`` leaves in a workdir. The GUI Strategy's
budget (every view under 3 s at 100 x 50 x 1000) is a manual check, not a CI
assertion: timings on shared runners are noise.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List

from multiverse.app import hpc
from multiverse.catalog import CatalogLog
from multiverse.catalog.register import register_dataset, register_model
from multiverse.index import open_index
from multiverse.index.sqlite_index import INDEX_FILENAME
from multiverse.scheduler import EXIT_FILE

OMICS = ["rna", "atac", "adt"]
STATES = ["ARTIFACT_SUCCESS", "FAILED", "RUNNING", "PENDING", "CANCELLED"]
WEIGHTS = [0.70, 0.20, 0.04, 0.04, 0.02]
REASONS = ["VALIDATION_ERROR: missing batch_key 'batch'", "container exit 137 (OOM)",
           "TimeoutError: container exceeded 3600s wall clock"]
VIEWS = ("Catalog", "Configure", "Run", "Results", "Report", "Analysis", "Status", "Settings")


def seed(root: Path, *, datasets: int = 100, models: int = 50, runs: int = 1000,
         workdirs: int = 2, jobs_per_workdir: int = 50, rng_seed: int = 42) -> Dict[str, int]:
    """Populate ``root``; returns the counts written."""
    rng = random.Random(rng_seed)
    root = Path(root)
    log = CatalogLog(root)
    for i in range(datasets):
        slug = f"synthetic-ds-{i:04d}"
        register_dataset(log, {
            "slug": slug, "name": f"Synthetic Dataset {i:04d}",
            "path": str(root / "data" / f"{slug}.h5mu"),
            "omics": rng.sample(OMICS, k=rng.randint(1, len(OMICS))),
            "n_obs": rng.randint(500, 50_000), "batch_key": "batch",
            "cell_type_key": "cell_type", "manifest_hash": f"hash{i:08x}"}, update=True)
    slugs = []
    for i in range(models):
        slug = f"synthetic-model-{i:03d}"
        slugs.append(slug)
        sif = rng.random() < 0.5
        register_model(log, {
            "slug": slug, "version": "1.0.0", "name": slug, "image": f"{slug}:1.0.0",
            "supported_omics": ["any"] if rng.random() < 0.3 else rng.sample(OMICS, k=2),
            "contract_version": "2.0.0", "contract_status": "v2-provisional",
            "sif_path": str(root / "sif" / f"{slug}.sif") if sif else None,
            "sif_degraded": sif, "active": True})
    with open_index(root / "kernel" / INDEX_FILENAME) as idx:
        for i in range(runs):
            state = rng.choices(STATES, weights=WEIGHTS)[0]
            backend = rng.choice(["docker", "apptainer"])
            idx.upsert_run({
                "physical_attempt_id": f"synthetic-attempt-{i:05d}", "primary_state": state,
                "failure_reason": rng.choice(REASONS) if state == "FAILED" else None,
                "options": {"backend": backend, "model_slug": rng.choice(slugs),
                            "dataset_slug": f"synthetic-ds-{rng.randrange(datasets):04d}"}})
    for w in range(workdirs):
        _workdir(root / "hpc" / f"synthetic-{w}", jobs_per_workdir, slugs, rng)
        hpc.record_workdir(root, root / "hpc" / f"synthetic-{w}")
    return {"datasets": datasets, "models": models, "runs": runs,
            "workdirs": workdirs, "scheduled_jobs": workdirs * jobs_per_workdir}


def _workdir(work: Path, jobs: int, slugs: List[str], rng: random.Random) -> None:
    """Finished jobs only (result + exit file), so status never calls a scheduler."""
    rows = []
    for j in range(jobs):
        ws = work / f"{j:04d}-{rng.getrandbits(48):012x}"
        ws.mkdir(parents=True, exist_ok=True)
        ok = rng.random() < 0.8
        (ws / "frozen.json").write_text(json.dumps({"options": {
            "dataset_slug": f"synthetic-ds-{j:04d}", "model_slug": rng.choice(slugs)}}))
        (ws / "result.json").write_text(json.dumps({
            "primary_state": "ARTIFACT_SUCCESS" if ok else "FAILED",
            "artifact_dir": str(ws / "state" / "bundle") if ok else None,
            "failure_reason": None if ok else rng.choice(REASONS),
            "physical_attempt_id": f"p-{j}"}))
        (ws / EXIT_FILE).write_text("0" if ok else "1")
        rows.append({"adapter": "local-batch", "id": str(10_000 + j), "workspace": str(ws),
                     "cluster": None})
    (work / "handles.json").write_text(json.dumps(rows, indent=2))


def time_views(root: Path) -> List[Dict[str, object]]:
    """Render every view in both runtimes with Streamlit's AppTest; seconds each."""
    from streamlit.testing.v1 import AppTest

    gui = Path(__file__).resolve().parents[2] / "multiverse" / "gui_v2.py"
    out = []
    for runtime in ("docker", "apptainer"):
        from multiverse.app import gui_settings

        gui_settings.save(root, runtime)
        for view in VIEWS:
            at = AppTest.from_file(str(gui), default_timeout=120)
            at.session_state["v2_state_root"] = str(root)
            at.session_state["v2_tab"] = view
            t0 = time.perf_counter()
            at.run()
            out.append({"runtime": runtime, "view": view,
                        "seconds": round(time.perf_counter() - t0, 2),
                        "error": str(at.exception[0].message) if at.exception else ""})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tests.fixtures.scale_state")
    ap.add_argument("--root", type=Path, required=True, help="state root to create or reuse")
    ap.add_argument("--datasets", type=int, default=100)
    ap.add_argument("--models", type=int, default=50)
    ap.add_argument("--runs", type=int, default=1000)
    ap.add_argument("--workdirs", type=int, default=2)
    ap.add_argument("--jobs-per-workdir", type=int, default=50)
    ap.add_argument("--time", action="store_true", help="also time every view (both runtimes)")
    ap.add_argument("--budget", type=float, default=3.0, help="seconds per view (--time)")
    args = ap.parse_args(argv)
    if not (args.root / "catalog").exists():
        print(seed(args.root, datasets=args.datasets, models=args.models, runs=args.runs,
                   workdirs=args.workdirs, jobs_per_workdir=args.jobs_per_workdir))
    if not args.time:
        return 0
    rows = time_views(args.root)
    slow = [r for r in rows if r["error"] or r["seconds"] > args.budget]
    for r in rows:
        flag = "  ERROR " + r["error"] if r["error"] else (
            "  over budget" if r["seconds"] > args.budget else "")
        print(f"{r['runtime']:<10} {r['view']:<11} {r['seconds']:>6.2f}s{flag}")
    return 1 if slow else 0


if __name__ == "__main__":
    raise SystemExit(main())
