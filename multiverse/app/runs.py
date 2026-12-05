"""RunService: submit a Plan, list/show/cancel/hide runs (APP-LAYER-REDESIGN §3.4–3.5).

Run truth is the journal (via the kernel client); listings come from the
index only — there is no third source to reconcile.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..canonical import blob_digest, tree_digest
from ..index.sqlite_index import INDEX_FILENAME, open_index
from ..mvd import build_executor_options
from .admission import parse_mem
from .plan import Plan, PlannedJob

RUNNABLE_BACKENDS = ("docker", "apptainer")  # Slurm: `multiverse hpc submit` (frozen jobs)


def container_image(job: PlannedJob, backend: str) -> str:
    """Image reference the engine runs (Apptainer: pull by digest, ADR 0002)."""
    m = job.model
    if backend != "apptainer":
        return m.image
    if m.image_digest:
        repo = m.image.split("@", 1)[0]
        if ":" in repo.rsplit("/", 1)[-1]:
            repo = repo.rsplit(":", 1)[0]
        return f"{repo}@{m.image_digest}"
    return m.sif_path or m.image


def submit_options(job: PlannedJob, plan: Plan, *, manifest_text: str = "") -> Dict[str, Any]:
    """Kernel ``submit_run`` options for one planned job."""
    d, m = job.dataset, job.model
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{plan.experiment}_{job.name}")
    opts = build_executor_options(
        model_slug=m.slug, model_image=container_image(job, plan.backend),
        image_digest=m.image_digest, model_version=m.version,
        dataset_slug=d.slug, dataset_path=d.path, dataset_n_obs=int(d.n_obs or 0),
        dataset_n_vars=d.n_vars, batch_key=d.batch_key, cell_type_key=d.cell_type_key,
        params=job.params_runtime, manifest_text=manifest_text,
        mem_limit=job.mem_limit, gpu_requested=job.gpu, preprocessing=job.preprocessing,
        validators=job.validators or "basic",
        artifact_dir_name=job.bundle_name or f"{slug}_{job.job_id[7:19]}",
        contract_version=m.contract_version or "1",
        # numpy accepts < 2**32; the full SPEC-01 table travels below.
        seed=job.seeds["numpy"],
        container_env_extra={"PYTHONHASHSEED": str(job.seeds["pythonhashseed"])},
        # Admission reserves what the job declares, not a fixed default — the
        # same number AdmissionPreview asks the broker about.
        ram_request_bytes=parse_mem(job.mem_limit) if job.mem_limit else 256 * 1024 * 1024,
    )
    opts["backend"] = plan.backend  # the GUI filters runs by runtime
    if job.assets:
        opts["assets"] = {n: dict(a) for n, a in job.assets.items()}
    if d.content_digest:
        # Recorded in the bundle's dataset_fingerprint so a verifier can grade
        # the dataset noun without the catalog.
        opts["dataset_fingerprint_extra"] = {"content_digest": d.content_digest}
    opts.update(
        spec01_job_id=job.job_id,
        replicate_index=job.replicate_index,
        seeds={k: str(v) for k, v in job.seeds.items()},  # decimal strings (SPEC-01 E1)
        identity_grade=job.grade,
        plan_manifest_digest=plan.manifest_digest,
        # Deterministic job folder, unique bundle per attempt (ADR 0004 Q5).
        bundle_per_attempt=True,
        contract_status=m.contract_status,
    )
    return opts


def verify_assets(plan: Plan) -> None:
    """Resolve-on-submit: every asset's bytes must match its declared digest."""
    for job in plan.jobs:
        for name, a in job.assets.items():
            path = Path(a["path"])
            if not path.exists():
                raise RunServiceError("asset_missing", f"{job.name}: asset {name!r} not found at {path}")
            actual = tree_digest(path) if path.is_dir() else blob_digest(path.read_bytes())
            if actual != a["digest"]:
                raise RunServiceError(
                    "asset_digest_mismatch",
                    f"{job.name}: asset {name!r} is {actual}, manifest declares {a['digest']}",
                )


class RunServiceError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class RunService:
    client: Any  # KernelClient: InProcessClient | KernelSocketClient
    state_root: Path

    def _check_daemon_backend(self, backend: str) -> None:
        """A daemon runs one backend: an apptainer plan sent to a docker daemon
        would hand Docker a SIF path. In-process clients build their kernel for
        the plan, so only a daemon (socket client) is checked."""
        from ..client import KernelSocketClient
        from .daemon import served_backend

        if not isinstance(self.client, KernelSocketClient):
            return
        served = served_backend(self.state_root)
        if served and served != backend:
            raise RunServiceError(
                "backend_mismatch",
                f"the daemon runs the {served} backend but this plan is {backend}: stop it and "
                f"start `multiverse daemon start --backend {backend}`, or plan for {served}")

    def _promoted_job_ids(self, *, include_hidden: bool) -> set:
        done = set()
        for row in self.list(state="ARTIFACT_SUCCESS", include_hidden=include_hidden):
            opts = json.loads(row.get("options_json") or "{}")
            if opts.get("spec01_job_id") and row.get("artifact_dir") and Path(row["artifact_dir"]).is_dir():
                done.add(opts["spec01_job_id"])
        return done

    def completed_job_ids(self) -> set:
        """SPEC-01 job ids with a promoted, still-present, *accepted* bundle.

        Hidden runs do not count (ADR 0004 Q4): hiding means "not acceptable
        as my result", so --skip-completed re-runs exactly those jobs.
        """
        return self._promoted_job_ids(include_hidden=False)

    def last_failed_attempts(self) -> Dict[str, str]:
        """job id -> most recent failed attempt (resume source for checkpoints)."""
        out: Dict[str, str] = {}
        for row in self.list():  # submission order
            if row["primary_state"] in {"FAILED", "RECOVERY_PENDING", "EVALUATION_FAILED",
                                        "PROMOTION_FAILED", "CANCELLED"}:
                jid = json.loads(row.get("options_json") or "{}").get("spec01_job_id")
                if jid:
                    out[jid] = row["physical_attempt_id"]
        return out

    def failed_job_ids(self) -> set:
        """Job ids whose attempts all failed (no accepted success): the
        `--failed-only` re-run set. Jobs that never ran are not included."""
        failed = set()
        for row in self.list():
            if row["primary_state"] in {"FAILED", "RECOVERY_PENDING", "EVALUATION_FAILED",
                                        "PROMOTION_FAILED", "CANCELLED"}:
                jid = json.loads(row.get("options_json") or "{}").get("spec01_job_id")
                if jid:
                    failed.add(jid)
        return failed - self.completed_job_ids()

    def hidden_reruns(self, plan: Plan) -> int:
        """Planned jobs that will re-run although a hidden successful result exists."""
        hidden_only = self._promoted_job_ids(include_hidden=True) - self.completed_job_ids()
        return sum(1 for j in plan.jobs if j.job_id in hidden_only)

    async def submit_plan(
        self, plan: Plan, *, strict: bool, manifest_text: str = "", skip_completed: bool = False,
        failed_only: bool = False,
    ) -> List[str]:
        """Submit every job; refuses up front if strict and any job is degraded.
        With ``skip_completed``, jobs whose SPEC-01 job id already promoted are
        skipped (ResumeService semantics over the index only)."""
        if not plan.ok:
            raise RunServiceError("invalid_plan", "plan has errors; run `manifest plan` to see them")
        sweeps = [j.name for j in plan.jobs if j.sweep]
        if sweeps:
            # The Optuna controller runs in `multiverse run`, not in the daemon;
            # submitting the base job alone would silently drop the study.
            raise RunServiceError(
                "sweep_needs_run",
                f"sweep job(s) {', '.join(sweeps)} need a study driver: use `multiverse run` "
                "or `multiverse runs submit` (app.sweeps.run_sweeps_via_daemon)",
            )
        if plan.backend not in RUNNABLE_BACKENDS:
            raise RunServiceError("unsupported_backend",
                                  f"backend {plan.backend!r} is not runnable through RunService yet")
        self._check_daemon_backend(plan.backend)
        if strict:
            weak = [j.name for j in plan.jobs if not j.strict_acceptable]
            if weak:
                raise RunServiceError(
                    "strict_refused",
                    "strict mode refuses jobs without content-addressed nouns or with a "
                    f"contract-v1 image: {', '.join(weak)}",
                )
        verify_assets(plan)
        done = self.completed_job_ids() if skip_completed else set()
        resume_from: Dict[str, str] = {}
        if failed_only:
            wanted = self.failed_job_ids()
            done |= {j.job_id for j in plan.jobs if j.job_id not in wanted}
            # Re-runs of failed cells resume from the last failed attempt's
            # checkpoints, when the model wrote any (opt-in).
            resume_from = self.last_failed_attempts()
        # The kernel collapses identical submissions onto one attempt (retry
        # safety). A deliberate re-run is a new submission, so key it per call:
        # retries of this call still dedupe, a later re-run gets a new attempt.
        submission = uuid.uuid4().hex
        attempts = []
        for j in plan.jobs:
            if j.job_id in done:
                continue
            opts = submit_options(j, plan, manifest_text=manifest_text)
            opts["idempotency_key"] = f"{submission}:{j.job_id}"
            if j.job_id in resume_from:
                opts["resume_from_attempt"] = resume_from[j.job_id]
            attempts.append(await self.client.submit_run(
                manifest_path=f"plan:{plan.manifest_digest}", options=opts))
        return attempts

    async def cancel(self, physical_attempt_id: str) -> None:
        await self.client.cancel_run(physical_attempt_id=physical_attempt_id)

    async def hide(self, physical_attempt_id: str, reason: Optional[str] = None) -> None:
        """Journaled tombstone, then project it so the listing updates now."""
        await self.client.tombstone_run(physical_attempt_id=physical_attempt_id, reason=reason)
        with open_index(self.state_root / INDEX_FILENAME) as idx:
            idx.hide_run(physical_attempt_id, reason)

    async def show(self, physical_attempt_id: str) -> Dict[str, Any]:
        return await self.client.query_run(physical_attempt_id=physical_attempt_id)

    def list(self, *, state: Optional[str] = None, include_hidden: bool = False) -> List[Dict[str, Any]]:
        """Listing = the index (a projection); never merged with other sources."""
        path = self.state_root / INDEX_FILENAME
        if not path.exists():
            return []
        with open_index(path) as idx:
            return idx.list_runs(primary_state=state, include_hidden=include_hidden)
