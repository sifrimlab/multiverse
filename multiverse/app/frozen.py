"""Resolve-on-submit, execute-from-frozen (APPTAINER-ROLLOUT-PLAN-v2 §7.2, D4).

``freeze`` runs on the submitting host: it materializes the SIF from the OCI
digest, probes enforceability, and writes every decision into one JSON file.
``run_local`` runs inside the allocation and makes **no** resolution
decisions: no pull, no re-probe, no seed derivation — it verifies the staged
SIF against the frozen checksum and executes. Local and scheduled runs both
go through ``run_local``, which is why their payloads must be identical.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..apptainer import SifRef, materialize_sif
from ..apptainer.probe import Enforceability, probe
from ..canonical import blob_digest
from ..mvd import PrimaryState
from ..scheduler import Handle, ResourceSpec, SchedState, SchedulerAdapter
from .compose import apptainer_engine, build_kernel
from .plan import Plan, PlannedJob
from .runs import container_image, submit_options, verify_assets

FROZEN_VERSION = 1


def freeze(
    job: PlannedJob,
    plan: Plan,
    *,
    state_root: Path,
    accept_degraded: bool,
    binary: str = "apptainer",
    prober=probe,
    manifest_text: str = "",
) -> Dict[str, Any]:
    """Every decision for one job, made once, on the submitting host."""
    verify_assets(replace(plan, jobs=(job,)))
    sif = materialize_sif(container_image(job, "apptainer"), state_root=state_root, binary=binary)
    caps = prober(sif.path, binary=binary)
    options = submit_options(job, replace(plan, backend="apptainer"), manifest_text=manifest_text)
    options["model_image"] = str(sif.path)
    doc: Dict[str, Any] = {
        "v": FROZEN_VERSION,
        "options": options,
        "sif": {"path": str(sif.path), "sif_sha256": sif.sif_sha256,
                "source_digest": sif.source_digest},
        "accept_degraded": accept_degraded,
        "enforceability": caps.to_dict(),
    }
    doc["frozen_digest"] = blob_digest(json.dumps(doc, sort_keys=True).encode())
    return doc


def write_frozen(doc: Dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True))
    return path


def run_local(
    frozen_path: Path,
    *,
    state_root: Path,
    binary: str = "apptainer",
    stage_dir: Optional[Path] = None,
    engine: Any = None,
) -> Dict[str, Any]:
    """Execute one frozen job to a terminal state; returns the run snapshot."""
    doc = json.loads(Path(frozen_path).read_text())
    if doc.get("v") != FROZEN_VERSION:
        raise ValueError(f"unsupported frozen job version {doc.get('v')!r}")
    options = dict(doc["options"])
    sif = SifRef(Path(doc["sif"]["path"]), doc["sif"]["sif_sha256"], doc["sif"]["source_digest"])
    if stage_dir is not None:
        # Node-local staging (§7.3): copy by digest; the engine re-checks the
        # checksum after the copy before anything runs.
        staged = Path(stage_dir) / f"{sif.sif_sha256.split(':', 1)[1]}.sif"
        if not staged.is_file():
            staged.parent.mkdir(parents=True, exist_ok=True)
            tmp = staged.with_suffix(".sif.tmp")
            shutil.copyfile(sif.path, tmp)
            tmp.replace(staged)
        sif = SifRef(staged, sif.sif_sha256, sif.source_digest)
    caps = Enforceability(**doc["enforceability"])
    if engine is None:
        engine = apptainer_engine(
            state_root=Path(state_root), binary=binary,
            accept_degraded=bool(doc["accept_degraded"]),
            prober=lambda *a, **k: caps,  # frozen: never re-probe in the allocation
            frozen_sifs={options["model_image"]: sif},
        )
    kernel = build_kernel(backend="apptainer", state_root=Path(state_root),
                          accept_degraded=bool(doc["accept_degraded"]), engine=engine)

    async def go() -> Dict[str, Any]:
        attempt = await kernel.submit_run(manifest_path=str(frozen_path), options=options)
        await kernel._execution_tasks[attempt]  # noqa: SLF001 — single-shot driver
        snap = await kernel.query_run(physical_attempt_id=attempt)
        await kernel.shutdown()
        return snap

    return asyncio.run(go())


def run_local_command(frozen_path: Path, state_root: Path, *, binary: str,
                      stage_dir: Optional[str] = None) -> List[str]:
    """argv the batch script runs inside the allocation."""
    argv = [sys.executable, "-m", "multiverse", "run-local", str(frozen_path),
            "--state-root", str(state_root), "--apptainer", binary,
            "--result", str(Path(state_root).parent / "result.json")]
    if stage_dir:
        argv += ["--stage-dir", stage_dir]
    return argv


def submit_frozen(adapter: SchedulerAdapter, frozen_path: Path, workspace: Path, *,
                  resources: ResourceSpec = ResourceSpec(), binary: str = "apptainer",
                  stage_dir: Optional[str] = None) -> Handle:
    """Submit one frozen job; the allocation gets its own state root (journal)."""
    return adapter.submit(
        command=run_local_command(frozen_path, Path(workspace) / "state",
                                  binary=binary, stage_dir=stage_dir),
        resources=resources, workspace=Path(workspace),
    )


def collect(adapter: SchedulerAdapter, handle: Handle) -> Dict[str, Any]:
    """Terminal result of a scheduled job: run snapshot + scheduler accounting."""
    state = adapter.poll(handle)
    if state in (SchedState.PENDING, SchedState.RUNNING):
        raise RuntimeError(f"job {handle.id} is still {state.value}")
    result_file = handle.workspace / "result.json"
    snap = json.loads(result_file.read_text()) if result_file.exists() else {}
    acct = adapter.accounting(handle)
    return {"snapshot": snap, "scheduler_state": state.value, "exit_code": acct.exit_code,
            "oom": acct.oom, "disagreement": acct.disagreement,
            "succeeded": snap.get("primary_state") == PrimaryState.ARTIFACT_SUCCESS.value}
