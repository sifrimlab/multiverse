"""Synchronous facade over the services for the Streamlit GUI v2 (R5).

Streamlit reruns a script per interaction; these calls are one-shot and
blocking so the GUI stays presentation-only (no asyncio, no sockets).
Runs live in the daemon, so closing the browser never orphans work.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import daemon
from .bundles import verify
from .runs import RunService, RunServiceError
from .services import CatalogService, PlanService, kernel_root, legacy_registry_note


def _options(snap: Dict[str, Any]) -> Dict[str, Any]:
    """A run snapshot's options, whether given as a dict or as ``options_json``."""
    import json

    opts = snap.get("options")
    if isinstance(opts, dict):
        return opts
    try:
        return json.loads(snap.get("options_json") or "{}")
    except ValueError:
        return {}


@dataclass
class Gui:
    state_root: Path
    # The runtime the GUI is switched to (``docker`` | ``apptainer``); every
    # view follows it. None: callers that predate the switch (Docker).
    runtime: Optional[str] = None
    # Outcome of the last submit's launch record (cohort for evaluation).
    last_launch: Optional[str] = None
    last_launch_error: Optional[str] = None

    @property
    def kroot(self) -> Path:
        return kernel_root(self.state_root)

    # catalog
    def catalog(self) -> Dict[str, List[Any]]:
        return CatalogService(self.state_root).list()

    def catalog_notes(self) -> List[str]:
        return legacy_registry_note(self.state_root)

    def fingerprint(self, slug: str) -> List[Dict[str, Any]]:
        return CatalogService(self.state_root).fingerprint([slug])

    def register(self, kind: str, manifest_path: str, *, update: bool = False,
                 build: bool = False) -> Dict[str, Any]:
        svc = CatalogService(self.state_root)
        if kind == "dataset":
            return svc.register_dataset(Path(manifest_path), update=update)
        return svc.register_model(Path(manifest_path), build=build)

    # report
    def report(self, output_dir: str, launch: Optional[str] = None):
        from . import report

        tables = report.from_evaluation(Path(output_dir), launch)
        return {"text": report.render_text(tables), "comparisons": report.render_comparisons(tables),
                "csv": report.to_csv(tables), "latex": report.to_latex(tables)}

    # plan
    def dry_run(self, text: str) -> tuple:
        return PlanService.for_state_root(self.state_root).dry_run(text, backend=self.runtime)

    # runs
    def _plan(self, text: str):
        """Plan ``text`` for the GUI's runtime: the switch overrides the
        manifest's ``backend`` the way ``--backend`` does on the CLI."""
        return PlanService.for_state_root(self.state_root).plan_text(text, backend=self.runtime)

    @staticmethod
    def declared_backend(text: str) -> Optional[str]:
        """The backend a v2 manifest names (None for v1: the GUI plans v2 only)."""
        import yaml

        try:
            doc = yaml.safe_load(text)
        except yaml.YAMLError:
            return None
        if not isinstance(doc, dict):
            return None
        # v1 manifests are not planned here (convert them first): nothing to say.
        b = doc.get("backend") if doc.get("schema_version") == 2 else None
        return str(b) if b else None

    @staticmethod
    def declared_experiment(text: str) -> Optional[str]:
        import yaml

        try:
            doc = yaml.safe_load(text)
        except yaml.YAMLError:
            return None
        if not isinstance(doc, dict):
            return None
        if doc.get("experiment"):
            return str(doc["experiment"])
        g = doc.get("globals")
        return str(g["experiment_name"]) if isinstance(g, dict) and g.get("experiment_name") \
            else None

    @staticmethod
    def with_backend(text: str, backend: str) -> str:
        """A v2 manifest ``text`` naming ``backend``; its formatting is kept
        (one line changes or is added). v1 manifests: convert them first."""
        import re

        import yaml

        doc = yaml.safe_load(text)
        if not (isinstance(doc, dict) and doc.get("schema_version") == 2):
            raise ValueError("not a v2 manifest")
        if re.search(r"(?m)^backend:.*$", text):
            return re.sub(r"(?m)^backend:.*$", f"backend: {backend}", text, count=1)
        return re.sub(r"(?m)^(schema_version:.*)$", rf"\1\nbackend: {backend}", text, count=1)

    def daemon_running(self) -> bool:
        async def ping() -> bool:
            client = await daemon.connect(self.kroot)
            try:
                await client.health()
                return True
            finally:
                await client.close()
        try:
            return asyncio.run(ping())
        except (ConnectionError, OSError):
            return False

    def daemon_backend(self) -> Optional[str]:
        """The backend the running daemon serves (None: no daemon, or one too
        old to say)."""
        return daemon.served_backend(self.kroot) if self.daemon_running() else None

    def daemon_info(self) -> Dict[str, Any]:
        """``{running, backend, accept_degraded}`` for the sidebar."""
        if not self.daemon_running():
            return {"running": False, "backend": None, "accept_degraded": None}
        doc = daemon.info(self.kroot)
        return {"running": True, "backend": doc.get("backend"),
                "accept_degraded": doc.get("accept_degraded")}

    def start_daemon(self, backend: str, *, accept_degraded: bool = False) -> Dict[str, Any]:
        """Start ``multiverse daemon start --backend`` detached (it outlives the page)."""
        import subprocess
        import sys
        import uuid

        if backend not in ("docker", "apptainer"):
            raise ValueError(f"unknown backend {backend!r}")
        if self.daemon_running():
            raise ValueError(f"a daemon already runs here ({self.daemon_backend() or 'unknown'} "
                             "backend); stop it first")
        log = self.kroot / "drivers" / f"daemon-{backend}-{uuid.uuid4().hex[:8]}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "multiverse", "daemon", "start", "--backend", backend,
               "--state-root", str(self.state_root)]
        cmd += ["--accept-degraded"] if accept_degraded else []
        with open(log, "ab") as fh:
            proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True)
        return {"pid": proc.pid, "log": str(log)}

    @staticmethod
    def process_alive(pid: int) -> bool:
        """A process we started (e.g. a daemon still booting) is still there."""
        import os

        try:
            os.kill(int(pid), 0)
        except (OSError, ValueError, TypeError):
            return False
        try:  # a zombie (exited, not yet reaped by us) is not alive
            os.waitpid(int(pid), os.WNOHANG)
            os.kill(int(pid), 0)
        except ChildProcessError:
            pass
        except OSError:
            return False
        return True

    def stop_daemon(self) -> int:
        """SIGTERM the daemon (it stops like Ctrl-C; runs in flight are
        recovered from the journal by the next daemon). Returns its pid."""
        import os
        import signal

        pid = daemon.info(self.kroot).get("pid")
        if not self.daemon_running() or not isinstance(pid, int):
            raise ValueError("no daemon that this GUI can stop is running here")
        os.kill(pid, signal.SIGTERM)
        return pid

    def preview(self, text: str) -> List[Dict[str, Any]]:
        """Broker-backed "will this fit?" for the plan's plain jobs (AdmissionPreview)."""
        from dataclasses import replace

        from .admission import preview

        plan, errors = self._plan(text)
        if plan is None or errors:
            return []
        plan = replace(plan, jobs=tuple(j for j in plan.jobs if not j.sweep))
        return [{"job": r.job, "starts now": r.admitted_now, "detail": r.detail}
                for r in preview(plan, state_root=self.kroot)]

    def has_sweeps(self, text: str) -> bool:
        plan, errors = self._plan(text)
        return bool(plan and not errors and any(j.sweep for j in plan.jobs))

    def submit_detached(self, text: str, *, strict: bool, skip_completed: bool) -> Dict[str, Any]:
        """Hand a plan with sweeps to a detached ``multiverse runs submit``: the
        study driver outlives this page (trials themselves run in the daemon)."""
        import subprocess
        import sys
        import uuid

        drv = self.kroot / "drivers"
        drv.mkdir(parents=True, exist_ok=True)
        stem = drv / uuid.uuid4().hex[:12]
        manifest = stem.with_suffix(".yaml")
        manifest.write_text(text, encoding="utf-8")
        log = stem.with_suffix(".log")
        cmd = [sys.executable, "-m", "multiverse", "runs", "submit", str(manifest),
               "--state-root", str(self.state_root)]
        cmd += ["--backend", self.runtime] if self.runtime else []
        cmd += ["--strict"] if strict else []
        cmd += ["--skip-completed"] if skip_completed else []
        with open(log, "ab") as fh:
            proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True)
        return {"pid": proc.pid, "log": str(log)}

    def status(self) -> Dict[str, Any]:
        """Service status for the sidebar/Status view: daemon, projection, MLflow."""
        import os

        from ..doctor.projection_probe import probe_projection_consistency

        proj = probe_projection_consistency(self.kroot)
        return {"daemon": self.daemon_running(), "daemon_backend": self.daemon_backend(),
                "projection": {"probe": proj.probe.value, "detail": proj.detail},
                "mlflow_tracking_uri": os.environ.get("MLFLOW_TRACKING_URI") or ""}

    def mlflow_sync(self, bundle: str) -> Dict[str, Any]:
        """Push one bundle to MLflow (a projection: an outage is reported, not fatal)."""
        import json
        import subprocess
        import sys

        r = subprocess.run([sys.executable, "-m", "multiverse", "mlflow-sync", "--bundle", bundle,
                            "--json"], capture_output=True, text=True, timeout=300)
        try:
            return json.loads(r.stdout)
        except ValueError:
            return {"outcome": "error", "failure_reason": (r.stderr or r.stdout).strip()[-500:]}

    def degraded_jobs(self, text: str) -> List[str]:
        """Jobs strict mode would refuse (degraded nouns or a contract-v1 image)."""
        plan, errors = self._plan(text)
        return [j.name for j in plan.jobs if not j.strict_acceptable] \
            if plan is not None and not errors else []

    def blockers(self, text: str) -> Dict[str, str]:
        """Jobs pre-flight refuses (wrong omics, missing/unreadable/empty data)."""
        from .preflight import blockers

        plan, errors = self._plan(text)
        return blockers(plan) if plan is not None and not errors else {}

    def submit(self, text: str, *, strict: bool, skip_completed: bool) -> List[str]:
        from .preflight import blockers, without

        plan, errors = self._plan(text)
        if plan is None or errors:
            raise RunServiceError("invalid_plan", "; ".join(e.message for e in errors))
        plan = without(plan, blockers(plan))
        if not plan.jobs:
            raise RunServiceError("preflight_refused", "pre-flight refused every job")

        async def go() -> tuple:
            client = await daemon.connect(self.kroot)
            try:
                svc = RunService(client, self.kroot)
                attempts = await svc.submit_plan(
                    plan, strict=strict, manifest_text=text, skip_completed=skip_completed)
                # The launch record needs each attempt's job id now; the index
                # (a projection) only catches up on the daemon's next tick.
                return attempts, [await svc.show(a) for a in attempts]
            finally:
                await client.close()
        attempts, snaps = asyncio.run(go())
        self._record_launch(plan, text, attempts, snapshots=snaps)
        return attempts

    # launches: GUI submissions are evaluable like `multiverse run --output`
    @property
    def launches_dir(self) -> Path:
        return Path(self.state_root) / "gui-launches"

    def _snapshots(self, attempts: List[str]) -> List[Dict[str, Any]]:
        import json

        want = set(attempts)
        out = []
        for r in self.runs(include_hidden=True):
            if r["physical_attempt_id"] in want:
                out.append({**r, "options": json.loads(r.get("options_json") or "{}")})
        return out

    def _record_launch(self, plan, text: str, attempts: List[str],
                       snapshots: Optional[List[Dict[str, Any]]] = None) -> Optional[str]:
        """Record the launch cohort; a failure never undoes the submission —
        it is logged and kept in ``last_launch_error`` for the page to show."""
        import logging

        from .evaluation import record_launch

        self.last_launch, self.last_launch_error = None, None
        if not attempts:
            return None
        try:
            snaps = [{**sn, "options": _options(sn)} for sn in snapshots] \
                if snapshots is not None else self._snapshots(attempts)
            self.last_launch = record_launch(plan, output=self.launches_dir, manifest_text=text,
                                             snapshots=snaps)
        except OSError as exc:
            self.last_launch_error = f"launch cohort write failed: {exc}"
            logging.getLogger(__name__).warning("%s (runs were submitted)", self.last_launch_error)
        return self.last_launch

    def evaluate_detached(self, output_dir: Optional[str] = None, *, force: bool = False,
                          all_members: bool = False, force_build: bool = False) -> Dict[str, Any]:
        """Evaluate the latest launch in ``output_dir`` (default: this GUI's
        launches) in a detached ``multiverse eval``; bundles of members that
        finished since submission are back-filled from the index first."""
        import subprocess
        import sys
        import uuid

        from ..evaluation.cohort import load_latest_cohort, update_cohort_artifact_dirs

        out = Path(output_dir) if output_dir else self.launches_dir
        cohort = load_latest_cohort(out)
        if not cohort:
            raise ValueError(f"no launch recorded in {out}")
        launch = cohort["launch_id"]
        attempts = [m.get("submitted_attempt_id") for m in cohort.get("members", [])]
        done = [s for s in self._snapshots([a for a in attempts if a])
                if s.get("primary_state") == "ARTIFACT_SUCCESS"]
        update_cohort_artifact_dirs(output_dir=out, launch_id=launch, completed_snapshots=done)
        # Members with a bundle: daemon runs just back-filled, or Slurm jobs
        # that `hpc collect` filled in.
        ready = sum(1 for m in (load_latest_cohort(out) or {}).get("members", [])
                    if m.get("artifact_dir"))
        log = self.kroot / "drivers" / f"eval-{uuid.uuid4().hex[:12]}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "multiverse", "eval", "--output", str(out)]
        if self.runtime:  # the evaluation container of the GUI's runtime (SIF on Apptainer)
            cmd += ["--backend", self.runtime]
        cmd += ["--force"] if force else []
        cmd += ["--all-members"] if all_members else []
        if force_build:
            cmd.append("--force-build")
        with open(log, "ab") as fh:
            proc = subprocess.Popen(cmd,
                                    stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    start_new_session=True)
        return {"pid": proc.pid, "log": str(log), "output": str(out), "launch": launch,
                "ready": ready, "members": len(attempts)}

    # configure (the v1 Configure tab's builder, over the catalog)
    def compatible_pairs(self) -> List[tuple]:
        from .manifest_builder import compatible_pairs

        rows = self.catalog()
        return compatible_pairs(rows["datasets"], rows["models"])

    def model_fields(self, slug: str) -> list:
        from .manifest_builder import load_schema, schema_fields

        m = CatalogService(self.state_root).log.model_latest(slug)
        return schema_fields(load_schema(m.hyperparameters_schema if m else None))

    def model_resources(self, slug: str) -> Dict[str, Any]:
        """``resources`` defaults (memory_limit, gpu) from the model's model.yaml."""
        import yaml

        m = CatalogService(self.state_root).log.model_latest(slug)
        out = {"memory_limit": None, "gpu": bool(m and m.gpu_required), "preprocessing": {}}
        try:
            spec = yaml.safe_load(Path(m.manifest_path).read_text()) or {}
            res = spec.get("resources") or {}
            out["memory_limit"] = res.get("memory_limit")
            out["gpu"] = bool(res.get("gpu", out["gpu"]))
            out["preprocessing"] = dict(spec.get("preprocessing") or {})
        except (AttributeError, TypeError, OSError, ValueError):
            pass
        return out

    @staticmethod
    def build_manifest(**kw) -> str:
        from .manifest_builder import build_manifest

        return build_manifest(**kw)

    # images (Docker; Apptainer pulls by digest)
    def image_status(self, text: str) -> List[Dict[str, Any]]:
        from .preflight import image_present

        plan, errors = self._plan(text)
        if plan is None or errors or plan.backend != "docker":
            return []
        seen: Dict[str, Dict[str, Any]] = {}
        for j in plan.jobs:
            if j.model.image not in seen:
                ok, detail = image_present(j.model.image)
                seen[j.model.image] = {"model": j.model.slug, "image": j.model.image,
                                       "present": ok, "detail": detail or "",
                                       "buildable": bool(j.model.manifest_path)}
        return list(seen.values())

    # Apptainer SIFs (`multiverse model build-sif`, ADR 0002)
    def sif_status(self) -> List[Dict[str, Any]]:
        """Latest active version of every model with its SIF binding."""
        from ..catalog.log import _version_key

        latest: Dict[str, Any] = {}
        for m in self.catalog()["models"]:
            if m.slug not in latest or _version_key(m.version) > _version_key(latest[m.slug].version):
                latest[m.slug] = m
        return [{"model": m.slug, "version": m.version, "sif": m.sif_path or "",
                 "present": bool(m.sif_path and Path(m.sif_path).is_file()),
                 "degraded": bool(m.sif_path) and m.sif_degraded,
                 "image_digest": m.image_digest or "", "manifest": m.manifest_path or ""}
                for m in sorted(latest.values(), key=lambda m: m.slug)]

    def sif_missing(self, text: str) -> List[str]:
        """Models of an apptainer plan with neither a pinned digest nor a SIF on disk."""
        plan, errors = self._plan(text)
        if plan is None or errors or plan.backend != "apptainer":
            return []
        out: List[str] = []
        for j in plan.jobs:
            m = j.model
            if not m.image_digest and not (m.sif_path and Path(m.sif_path).is_file()) \
                    and m.slug not in out:
                out.append(m.slug)
        return out

    def build_sif(self, slug: str, *, method: Optional[str] = None,
                  force: bool = False) -> Dict[str, Any]:
        return self.build_sifs([slug], method=method, force=force)

    def build_sifs(self, slugs: List[str], *, method: Optional[str] = None,
                   force: bool = False) -> Dict[str, Any]:
        """Run ``multiverse model build-sif`` for each model, one after another,
        in one detached job (builds are heavy: memory, disk, the Apptainer
        cache); a failed build does not stop the rest. Each records its SIF in
        this root's catalog. Returns the shared log path."""
        status = {r["model"]: r for r in self.sif_status()}
        self._known(slugs, status)
        steps = []
        for slug in slugs:
            cmd = ["model", "build-sif", "--slug", slug, "--state-root", str(self.state_root)]
            if status[slug]["manifest"]:
                cmd += ["--manifest", status[slug]["manifest"]]
            if method:
                cmd += ["--method", method]
            if force:
                cmd.append("--force")
            steps.append((f"build-sif {slug}", cmd))
        return self._detached_steps(steps, "sif", slugs)

    def build_images_detached(self, slugs: List[str]) -> Dict[str, Any]:
        """``multiverse model build`` (the model's Docker image) for each model,
        one after another in one detached job, like :meth:`build_sifs`."""
        status = {r["model"]: r for r in self.sif_status()}
        self._known(slugs, status)
        no_manifest = [s for s in slugs if not status[s]["manifest"]]
        if no_manifest:
            raise ValueError("no model.yaml recorded for " + ", ".join(no_manifest)
                             + ": re-register them from their manifest to build here")
        steps = [(f"build {s}", ["model", "build", "--manifest", status[s]["manifest"]])
                 for s in slugs]
        return self._detached_steps(steps, "image", slugs)

    @staticmethod
    def _known(slugs: List[str], status: Dict[str, Any]) -> None:
        unknown = [s for s in slugs if s not in status]
        if unknown or not slugs:
            raise ValueError(f"not in the catalog: {', '.join(unknown)}" if unknown
                             else "no model selected")

    def _detached_steps(self, steps: List[tuple], kind: str, slugs: List[str]) -> Dict[str, Any]:
        """Run ``multiverse <cmd>`` steps one after another in one detached bash
        job with one log; a failed step is marked and the next one still runs."""
        import shlex
        import subprocess
        import sys
        import uuid

        parts = []
        for label, args in steps:
            line = " ".join(shlex.quote(c) for c in [sys.executable, "-m", "multiverse", *args])
            parts.append(f"echo {shlex.quote('$ ' + line)}; {line} || echo "
                         f"{shlex.quote(label + ' FAILED')}")
        name = slugs[0] if len(slugs) == 1 else f"{len(slugs)}-models"
        log = Path(self.state_root) / "gui-builds" / f"{kind}-{name}-{uuid.uuid4().hex[:8]}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "ab") as fh:
            proc = subprocess.Popen(["bash", "-c", "; ".join(parts)], stdout=fh,
                                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    start_new_session=True)
        return {"pid": proc.pid, "log": str(log), "models": list(slugs)}

    def container_status(self, runtime: Optional[str] = None) -> List[Dict[str, Any]]:
        """Each model's container for ``runtime`` (default: the GUI's):
        ``{model, version, container, state}``. Docker: the image and whether
        it is built here. Apptainer: the SIF and whether it is strict
        (derived from a pinned digest), degraded, pulled by digest at run
        time, or missing."""
        from .preflight import image_present

        runtime = runtime or self.runtime or "docker"
        models = {(m.slug, m.version): m for m in self.catalog()["models"]}
        out = []
        for r in self.sif_status():
            if runtime == "docker":
                m = models[(r["model"], r["version"])]
                if not m.image:
                    state, ref = "no image declared", ""
                else:
                    ok, detail = image_present(m.image)
                    ref = m.image
                    state = ("built" if ok else "missing"
                             if detail and ("404" in detail or "No such image" in detail
                                            or "Not Found" in detail)
                             else "unknown (Docker not reachable)")
            else:
                ref = r["sif"]
                if r["present"]:
                    state = "degraded" if r["degraded"] else "strict (from digest)"
                elif r["image_digest"]:
                    state = "pulled by digest at run time"
                else:
                    state = "missing" + (" (file gone)" if r["sif"] else "")
            out.append({"model": r["model"], "version": r["version"], "container": ref,
                        "state": state, "missing": state.startswith("missing")})
        return out

    @staticmethod
    def log_tail(path: str, max_bytes: int = 6000) -> str:
        p = Path(path)
        if not p.is_file():
            return ""
        data = p.read_bytes()
        return data[-max_bytes:].decode("utf-8", "replace")

    def build_images(self, text: str) -> List[tuple]:
        from .preflight import ensure_images

        plan, errors = self._plan(text)
        if plan is None or errors:
            raise ValueError("; ".join(e.message for e in errors) or "invalid plan")
        return ensure_images(plan)

    # bundles: artifact tree and downloads
    @staticmethod
    def bundle_files(bundle: str) -> List[Dict[str, Any]]:
        root = Path(bundle)
        return [{"path": str(p.relative_to(root)), "bytes": p.stat().st_size}
                for p in sorted(root.rglob("*")) if p.is_file()]

    @staticmethod
    def bundle_file(bundle: str, rel: str, *, max_bytes: int = 50 * 1024 * 1024) -> bytes:
        root = Path(bundle).resolve()
        path = (root / rel).resolve()
        if root not in path.parents or not path.is_file():
            raise ValueError(f"{rel!r} is not a file in this bundle")
        if path.stat().st_size > max_bytes:
            raise ValueError(f"{rel} is larger than {max_bytes // 2**20} MiB; open it from disk")
        return path.read_bytes()

    def register_dataset_fields(self, *, name: str, slug: str, omics: List[str],
                                processed: Optional[str] = None,
                                raw: Optional[Dict[str, str]] = None,
                                batch_key: Optional[str] = None,
                                cell_type_key: Optional[str] = None) -> Dict[str, Any]:
        """v1's "build manifest from fields": write dataset.yaml under the state
        root, then register it (a processed file, or raw files to preprocess)."""
        import yaml

        if not slug or not omics or not (processed or raw):
            raise ValueError("slug, omics and a processed file or raw files are required")
        doc: Dict[str, Any] = {"name": name or slug, "omics": list(omics)}
        if processed:
            doc["processed_path"] = str(Path(processed).resolve())
        else:
            doc["raw_files"] = {k: str(Path(v).resolve()) for k, v in (raw or {}).items() if v}
        # The names the loader reads (ingestion: metadata_keys.batch_key / .cell_type_key).
        keys = {k: v for k, v in (("batch_key", batch_key), ("cell_type_key", cell_type_key)) if v}
        if keys:
            doc["metadata_keys"] = keys
        target = Path(self.state_root) / "datasets" / slug
        target.mkdir(parents=True, exist_ok=True)
        manifest = target / "dataset.yaml"
        manifest.write_text(yaml.safe_dump(doc, sort_keys=False))
        return self.register("dataset", str(manifest), update=True)

    def missing_data(self) -> List[str]:
        """Registered datasets whose processed file does not exist (yet)."""
        return [d.slug for d in self.catalog()["datasets"]
                if d.status != "REMOVED" and not Path(d.path).exists()]

    def preprocess(self, slug: str) -> Dict[str, Any]:
        """Fuse a dataset's raw files into its processed file (`data preprocess`)."""
        import subprocess
        import sys

        d = next((d for d in self.catalog()["datasets"] if d.slug == slug), None)
        cmd = [sys.executable, "-m", "multiverse", "data", "preprocess"]
        cmd += ["--manifest", d.manifest_path] if d and d.manifest_path else ["--slug", slug]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        if r.returncode == 0:
            self.fingerprint(slug)
        return {"ok": r.returncode == 0, "output": (r.stdout + r.stderr)[-4000:]}

    # scheduled runs (Apptainer mode's Slurm target; `multiverse hpc`)
    def hpc_workdirs(self) -> List[Dict[str, Any]]:
        from . import hpc

        return hpc.workdirs(self.state_root)

    @staticmethod
    def hpc_status(workdir: str) -> List[Dict[str, Any]]:
        from . import hpc

        return hpc.status(Path(workdir))

    @staticmethod
    def hpc_collect(workdir: str) -> List[Dict[str, Any]]:
        """``hpc collect``: report finished jobs and release their reservations."""
        from . import hpc

        return hpc.collect_all(Path(workdir))

    @staticmethod
    def hpc_cancel(workdir: str, ids: List[str]) -> List[str]:
        from . import hpc

        return hpc.cancel(Path(workdir), ids)

    def hpc_submit_detached(self, text: str, *, workdir: str, scheduler: str = "slurm",
                            accept_degraded: bool = False,
                            resources: Optional[Dict[str, Any]] = None,
                            stage_dir: Optional[str] = None) -> Dict[str, Any]:
        """``multiverse hpc submit`` detached: it freezes every job on this host
        and submits one scheduled job each (sweeps: drives the study, which can
        take hours), so it must outlive the page. ``resources``: partition,
        account, qos, clusters, time_minutes, mem_gb, gpus, cpus_per_task."""
        import subprocess
        import sys
        import uuid

        from . import hpc

        if scheduler not in hpc.ADAPTERS:
            raise ValueError(f"unknown scheduler {scheduler!r}")
        if not workdir:
            raise ValueError("a workdir on a filesystem the compute nodes see is required")
        workdir = str(Path(workdir).expanduser().resolve())  # job scripts `cd`; keep it absolute
        drv = self.kroot / "drivers"
        drv.mkdir(parents=True, exist_ok=True)
        stem = drv / f"hpc-{uuid.uuid4().hex[:12]}"
        manifest = stem.with_suffix(".yaml")
        manifest.write_text(text, encoding="utf-8")
        cmd = [sys.executable, "-m", "multiverse", "hpc", "submit", str(manifest),
               "--workdir", str(workdir), "--scheduler", scheduler,
               "--state-root", str(self.state_root)]
        for key, val in (resources or {}).items():
            if val not in (None, "", 0):
                cmd += [f"--{key.replace('_', '-')}", str(val)]
        if stage_dir:
            cmd += ["--stage-dir", stage_dir]
        if accept_degraded:
            cmd.append("--accept-degraded")
        log = stem.with_suffix(".log")
        with open(log, "ab") as fh:
            proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True)
        hpc.record_workdir(self.state_root, Path(workdir))
        return {"pid": proc.pid, "log": str(log), "workdir": str(workdir), "cmd": cmd}

    @staticmethod
    def run_runtime(row: Dict[str, Any]) -> Optional[str]:
        """The runtime a run used: recorded at submit, else inferred from its
        image (a ``.sif`` path is Apptainer); None for runs that cannot tell."""
        import json

        try:
            opts = json.loads(row.get("options_json") or "{}")
        except ValueError:
            return None
        if not isinstance(opts, dict):
            return None
        if opts.get("backend") in ("docker", "apptainer"):
            return opts["backend"]
        return "apptainer" if str(opts.get("model_image") or "").endswith(".sif") else None

    def runs(self, *, include_hidden: bool = False, state: Optional[str] = None) -> List[Dict[str, Any]]:
        return RunService(None, self.kroot).list(state=state, include_hidden=include_hidden)

    def hide(self, attempt: str, reason: Optional[str] = None) -> None:
        async def go() -> None:
            client = await daemon.connect(self.kroot)
            try:
                await RunService(client, self.kroot).hide(attempt, reason=reason)
            finally:
                await client.close()
        asyncio.run(go())

    def rebuild_index(self) -> Dict[str, Any]:
        from .evaluation import MaintenanceService

        if self.daemon_running():
            raise ValueError("stop the daemon first: rebuild-index rewrites the index it projects")
        return MaintenanceService(self.kroot).rebuild_index()

    def verify(self, bundle: str):
        return verify(Path(bundle))

    # ------------------------------------------------------------ catalog (v1 Registry)
    def remove_dataset(self, slug: str) -> None:
        CatalogService(self.state_root).remove_dataset(slug)

    def remove_model(self, slug: str, version: Optional[str] = None) -> None:
        CatalogService(self.state_root).remove_model(slug, version)

    def register_model_fields(self, *, name: str, version: str, image: str, omics: List[str],
                              build: bool = False) -> Dict[str, Any]:
        """v1's "model from fields": write model.yaml under the state root and
        register it (a model needs at least its runtime image)."""
        import re

        import yaml

        if not name or not version or not image:
            raise ValueError("name, version and runtime image are required")
        if not omics:
            raise ValueError("choose at least one supported omics")
        if "any" in omics and len(omics) > 1:
            raise ValueError("`any` must be chosen alone")
        slug = re.sub(r"[^a-z0-9._-]+", "-", name.lower()).strip("-")
        target = Path(self.state_root) / "models" / slug
        target.mkdir(parents=True, exist_ok=True)
        manifest = target / "model.yaml"
        manifest.write_text(yaml.safe_dump({"name": name, "version": version,
                                            "supported_omics": list(omics),
                                            "runtime": {"image": image}}, sort_keys=False))
        return self.register("model", str(manifest), build=build)

    # ------------------------------------------------------------ configure (v1 Configure)
    def compatibility(self) -> List[Dict[str, Any]]:
        from .manifest_builder import compatibility_rows

        rows = self.catalog()
        return compatibility_rows(rows["datasets"], rows["models"])

    def metric_choices(self, model: Optional[str] = None) -> List[str]:
        """Metric keys a sweep can optimise: the numeric keys of this model's
        successful bundles' ``metrics.json`` (dotted), most common first."""
        import collections
        import json

        seen: "collections.Counter[str]" = collections.Counter()
        for r in self.runs(state="ARTIFACT_SUCCESS"):
            opts = _options(r)
            if model and opts.get("model_slug") != model:
                continue
            path = Path(r.get("artifact_dir") or "") / "metrics.json"
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            seen.update(k for k, v in _flatten(doc).items()
                        if isinstance(v, (int, float)) and not isinstance(v, bool))
            if sum(seen.values()) > 500:
                break
        return [k for k, _ in seen.most_common()]

    @staticmethod
    def parse_for_builder(text: str) -> Dict[str, Any]:
        from .manifest_builder import parse_for_builder

        return parse_for_builder(text)

    @staticmethod
    def save_manifest(text: str, path: str) -> str:
        p = Path(path).expanduser()
        if not p.suffix:
            p = p.with_suffix(".yaml")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return str(p.resolve())

    # ------------------------------------------------------------ run (v1 Run)
    @staticmethod
    def host_resources() -> Dict[str, Any]:
        """RAM (GiB), CPUs and the GPU on this host, for the resource ledger."""
        import os
        import shutil
        import subprocess

        gib = 1024 ** 3
        try:
            import psutil

            vm = psutil.virtual_memory()
            ram = {"total": vm.total / gib, "used": (vm.total - vm.available) / gib,
                   "available": vm.available / gib}
        except ImportError:
            pages, size = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
            avail = os.sysconf("SC_AVPHYS_PAGES") * size
            ram = {"total": pages * size / gib, "used": (pages * size - avail) / gib,
                   "available": avail / gib}
        limit = _cgroup_memory_limit()
        if limit is not None and limit < ram["total"] * gib:  # a Slurm allocation, a container
            used = _cgroup_memory_current() or 0
            ram = {"total": limit / gib, "used": used / gib,
                   "available": max(limit - used, 0) / gib, "allocation": True}
        try:
            cpus = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            cpus = os.cpu_count() or 1
        gpu = {"ok": False, "detail": "no nvidia-smi on PATH (no NVIDIA driver here)"}
        if shutil.which("nvidia-smi"):
            r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
            names = [ln.split(" (UUID")[0] for ln in r.stdout.splitlines() if ln.startswith("GPU")]
            gpu = ({"ok": True, "detail": "; ".join(names)} if r.returncode == 0 and names else
                   {"ok": False, "detail": (r.stderr or r.stdout).strip()[:300] or "no GPU listed"})
        return {"ram_gb": ram, "cpus": cpus, "gpu": gpu}

    def ledger(self, text: str, cap_gb: Optional[float] = None) -> Dict[str, Any]:
        """v1's resource ledger and admission-wave simulation: each job's
        memory (its ``mem_limit``, else the model's, else 16 GiB), greedily
        packed into waves under ``cap_gb`` (default: available RAM). The
        broker's own answer for right now is :meth:`preview`."""
        from .manifest_builder import parse_for_builder

        host = self.host_resources()
        cap = float(cap_gb or host["ram_gb"]["available"])
        try:
            jobs = parse_for_builder(text)["jobs"]
        except ValueError:
            jobs = []
        rows, waves = [], []  # waves: remaining capacity per wave
        for j in jobs:
            mem = j.get("mem_limit") or self.model_resources(j["model"]).get("memory_limit") or "16g"
            gb = parse_memory_gb(mem)
            if gb > cap:
                wave = "too large"
            else:
                for i, left in enumerate(waves):
                    if gb <= left:
                        waves[i] -= gb
                        wave = f"wave {i + 1}"
                        break
                else:
                    waves.append(cap - gb)
                    wave = f"wave {len(waves)}"
            rows.append({"job": f"{j['dataset']} × {j['model']}", "RAM (GiB)": round(gb, 2),
                         "GPU": bool(j.get("gpu")), "wave": wave})
        committed = sum(r["RAM (GiB)"] for r in rows)
        return {"cap_gb": cap, "committed_gb": committed, "rows": rows, "waves": len(waves),
                "host": host}

    def label_warnings(self, text: str) -> List[str]:
        """Evaluation metrics that will be N/A (missing batch / cell-type keys)."""
        from ..evaluation.label_readiness import label_key_warnings

        plan, errors = self._plan(text)
        if plan is None or errors:
            return []
        out, seen = [], set()
        for j in plan.jobs:
            if j.dataset.slug in seen:
                continue
            seen.add(j.dataset.slug)
            out += label_key_warnings(dataset_name=j.dataset.slug, batch_key=j.dataset.batch_key,
                                      cell_type_key=j.dataset.cell_type_key)
        return out

    def cancel(self, attempts: List[str]) -> List[str]:
        """Ask the daemon to cancel ``attempts`` (it stops their containers)."""
        async def go() -> List[str]:
            client = await daemon.connect(self.kroot)
            try:
                svc = RunService(client, self.kroot)
                done = []
                for a in attempts:
                    await svc.cancel(a)
                    done.append(a)
                return done
            finally:
                await client.close()
        return asyncio.run(go())

    def live_states(self, attempts: List[str]) -> Dict[str, Dict[str, Any]]:
        """The daemon's current snapshot of each attempt (not the index, which
        lags a tick): ``{attempt: snapshot}``."""
        async def go() -> Dict[str, Dict[str, Any]]:
            client = await daemon.connect(self.kroot)
            try:
                out = {}
                for a in attempts:
                    try:
                        out[a] = await client.query_run(physical_attempt_id=a)
                    except Exception:  # unknown to this daemon
                        continue
                return out
            finally:
                await client.close()
        try:
            return asyncio.run(go())
        except (ConnectionError, OSError):
            return {}

    def launch_members(self, output_dir: Optional[str] = None) -> Dict[str, Any]:
        """The latest launch (GUI submissions by default) with each member's
        live state: v1's run monitor table."""
        from ..evaluation.cohort import load_latest_cohort

        out = Path(output_dir) if output_dir else self.launches_dir
        cohort = load_latest_cohort(out) if out.exists() else None
        if not cohort:
            return {"launch": None, "rows": []}
        members = cohort.get("members", [])
        attempts = [m.get("submitted_attempt_id") for m in members if m.get("submitted_attempt_id")]
        live = self.live_states(attempts)
        index = {r["physical_attempt_id"]: r for r in self._snapshots(attempts)} if len(live) < len(attempts) else {}
        rows = []
        for m in members:
            a = m.get("submitted_attempt_id")
            snap = live.get(a) or index.get(a) or {}
            state = snap.get("primary_state") or ("NOT SUBMITTED" if not a else "UNKNOWN")
            rows.append({"job": m.get("job_name") or m.get("member_id"),
                         "dataset": m.get("dataset_slug") or m.get("dataset"),
                         "model": m.get("model_slug") or m.get("model"),
                         "status": bucket(state), "state": state, "attempt": a,
                         "reason": snap.get("failure_reason") or ""})
        return {"launch": cohort.get("launch_id"), "rows": rows}

    # ------------------------------------------------------------ results drill-down
    @staticmethod
    def run_detail(bundle: Optional[str]) -> Dict[str, Any]:
        """What v1's drill-down showed for a bundle: flattened numeric metrics,
        images, logs (in v1's order) and the job spec."""
        import json

        out: Dict[str, Any] = {"metrics": {}, "metrics_raw": None, "images": [], "logs": [],
                               "job_spec": None}
        if not bundle or not Path(bundle).is_dir():
            return out
        root = Path(bundle)
        m = root / "metrics.json"
        if m.is_file():
            try:
                raw = json.loads(m.read_text(encoding="utf-8"))
                out["metrics_raw"] = raw
                out["metrics"] = {k: v for k, v in _flatten(raw).items()
                                  if isinstance(v, (int, float)) and not isinstance(v, bool)}
            except ValueError:
                out["metrics_raw"] = m.read_text(encoding="utf-8", errors="replace")
        out["images"] = [str(p.relative_to(root)) for p in sorted(root.rglob("*"))
                         if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".svg")]
        order = ["run.log", "container.log", "orchestrator.log", "model.log"]
        logs = [str(p.relative_to(root)) for p in sorted(root.rglob("*.log"))]
        out["logs"] = sorted(logs, key=lambda r: (order.index(Path(r).name)
                                                  if Path(r).name in order else len(order), r))
        spec = root / "job_spec.json"
        if spec.is_file():
            try:
                out["job_spec"] = json.loads(spec.read_text(encoding="utf-8"))
            except ValueError:
                out["job_spec"] = spec.read_text(encoding="utf-8", errors="replace")
        return out

    @staticmethod
    def log_lines(bundle: str, rel: str, *, tail: int = 200, pattern: str = "") -> Dict[str, Any]:
        """The last ``tail`` lines of a bundle log matching ``pattern`` (case-insensitive)."""
        data = Gui.bundle_file(bundle, rel).decode("utf-8", errors="replace").splitlines()
        hits = [ln for ln in data if pattern.lower() in ln.lower()] if pattern else data
        return {"lines": hits[-int(tail):], "matching": len(hits), "total": len(data)}

    @staticmethod
    def run_experiment(row: Dict[str, Any]) -> Optional[str]:
        """The experiment a run was planned under (its manifest), for MLflow."""
        import yaml

        text = _options(row).get("manifest_text") or ""
        try:
            doc = yaml.safe_load(text) if text else None
        except yaml.YAMLError:
            return None
        if isinstance(doc, dict):
            exp = doc.get("experiment") or (doc.get("globals") or {}).get("experiment_name")
            return str(exp) if exp else None
        return None

    def rerun(self, row: Dict[str, Any], *, strict: bool = False) -> List[str]:
        """Submit this run's job again: its own manifest, planned now, only the
        job with its SPEC-01 job id (a new attempt; the old one stays)."""
        from dataclasses import replace

        opts = _options(row)
        text, jid = opts.get("manifest_text"), opts.get("spec01_job_id")
        if not text or not jid:
            raise ValueError("this run did not record its manifest and job id; resubmit it "
                             "from Run")
        plan, errors = self._plan(text)
        if plan is None or errors:
            raise ValueError("its manifest no longer plans: " + "; ".join(e.message for e in errors))
        jobs = tuple(j for j in plan.jobs if j.job_id == jid)
        if not jobs:
            raise ValueError("its job is not in the manifest's plan any more (the catalog "
                             "changed); resubmit from Run")
        return self.submit_plan(replace(plan, jobs=jobs), text, strict=strict)

    def submit_plan(self, plan, text: str, *, strict: bool, skip_completed: bool = False) -> List[str]:
        async def go() -> tuple:
            client = await daemon.connect(self.kroot)
            try:
                svc = RunService(client, self.kroot)
                attempts = await svc.submit_plan(plan, strict=strict, manifest_text=text,
                                                 skip_completed=skip_completed)
                return attempts, [await svc.show(a) for a in attempts]
            finally:
                await client.close()
        attempts, snaps = asyncio.run(go())
        self._record_launch(plan, text, attempts, snapshots=snaps)
        return attempts

    # ------------------------------------------------------------ MLflow / Optuna
    def services(self) -> Dict[str, Dict[str, Any]]:
        """MLflow / Optuna UIs and their containers for this GUI's runtime."""
        from . import observability

        return observability.status(self.state_root, self.runtime or "docker")

    def build_service(self, name: str, *, force: bool = False) -> Dict[str, Any]:
        from . import observability

        return observability.build(self.state_root, name, self.runtime or "docker", force=force)

    def configure_services(self, **values: Optional[str]) -> None:
        from . import observability

        observability.configure(self.state_root, **values)

    def start_service(self, name: str) -> Dict[str, Any]:
        from . import observability

        return observability.start(self.state_root, name, self.runtime or "docker")

    def stop_service(self, name: str) -> str:
        from . import observability

        return observability.stop(self.state_root, name)

    def sync_to_mlflow(self, bundle: str, experiment: Optional[str] = None) -> Dict[str, Any]:
        """Push one bundle to this GUI's MLflow store, under its experiment.
        ``ok`` is True when MLflow has it (TRACKING_SYNCED)."""
        import json
        import subprocess
        import sys

        from . import observability

        # A bundle never changes: one MLflow run per attempt, however often
        # the button is pressed.
        attempt = self._bundle_attempt(bundle)
        existing = observability.find_mlflow_run(self.state_root, attempt) if attempt else None
        if existing:
            return {"outcome": "TRACKING_SYNCED", "ok": True, "already": True,
                    "target_run_id": existing["run_id"], "physical_attempt_id": attempt}
        cmd = [sys.executable, "-m", "multiverse", "maintain", "mlflow-sync", "--bundle", bundle,
               "--tracking-uri", observability.mlflow_tracking_uri(self.state_root), "--json"]
        if experiment:
            cmd += ["--experiment", experiment]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        try:
            out = json.loads(r.stdout[r.stdout.index("{"):])
        except ValueError:
            out = {"outcome": "error", "failure_reason": (r.stderr or r.stdout).strip()[-500:]}
        out["ok"] = out.get("outcome") == "TRACKING_SYNCED"
        return out

    @staticmethod
    def _bundle_attempt(bundle: str) -> Optional[str]:
        import json

        try:
            doc = json.loads((Path(bundle) / "artifact_manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return doc.get("physical_attempt_id") if isinstance(doc, dict) else None

    def mlflow_link(self, attempt: str) -> Optional[str]:
        """The MLflow UI page of the run synced from ``attempt`` (None: not synced)."""
        from . import observability

        try:
            hit = observability.find_mlflow_run(self.state_root, attempt)
        except Exception:  # store unreachable / not created yet
            return None
        if not hit:
            return None
        return observability.experiment_url(observability.mlflow_ui_url(self.state_root),
                                            hit["experiment_id"], hit["run_id"])

    def mlflow_experiments(self) -> List[Dict[str, Any]]:
        from . import observability

        return observability.mlflow_experiments(self.state_root)

    def mlflow_runs(self, experiment: str, *, history: bool = False) -> List[Dict[str, Any]]:
        from . import observability

        return observability.mlflow_runs(self.state_root, experiment, history=history)

    def mlflow_experiment_url(self, experiment_id: Optional[str]) -> str:
        from . import observability

        return observability.experiment_url(observability.mlflow_ui_url(self.state_root),
                                            experiment_id)

    def optuna_studies(self, storage: Optional[str] = None) -> List[Dict[str, Any]]:
        from . import observability

        return observability.optuna_studies(storage or observability.optuna_storage(self.state_root))

    def optuna_trials(self, study: str, storage: Optional[str] = None) -> List[Dict[str, Any]]:
        from . import observability

        return observability.optuna_trials(storage or observability.optuna_storage(self.state_root),
                                           study)

    # ------------------------------------------------------------ report
    def launch_dirs(self) -> List[Dict[str, str]]:
        """Directories with recorded launches: this GUI's, and every Slurm
        workdir submitted from this state root."""
        out = [{"label": "GUI launches (this state root)", "path": str(self.launches_dir)}]
        for w in self.hpc_workdirs()[::-1]:
            out.append({"label": f"Slurm workdir {w['workdir']}", "path": str(w["workdir"])})
        return out

    @staticmethod
    def report_plots(output_dir: str) -> List[str]:
        """scIB plots the evaluation wrote for the latest launch."""
        root = Path(output_dir)
        return [str(p) for p in sorted(root.rglob("scib_results.svg"))] if root.is_dir() else []

    # ------------------------------------------------------------ settings (Docker)
    @staticmethod
    def docker_settings() -> Dict[str, Any]:
        """v1's Settings panel: Docker's data root and the disk under it."""
        import shutil

        from ..multiverse_config import DEFAULT_DOCKER_DATA_ROOT, get_docker_data_root

        path = get_docker_data_root()
        out = {"default": DEFAULT_DOCKER_DATA_ROOT, "current": path, "disk": None}
        probe = Path(path)
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        try:
            u = shutil.disk_usage(probe)
            out["disk"] = {"used_gb": u.used / 1e9, "total_gb": u.total / 1e9,
                           "free_gb": u.free / 1e9, "exists": Path(path).exists()}
        except OSError:
            pass
        return out

    @staticmethod
    def set_docker_data_root(path: str, *, restart: bool = True) -> Dict[str, Any]:
        """Save Docker's data root (multiverse config + rootless daemon.json)
        and restart the user Docker daemon (interrupts running containers)."""
        import json
        import subprocess
        import time

        from ..multiverse_config import get_config, save_config

        if not path or not Path(path).is_absolute():
            raise ValueError("give an absolute path")
        cfg = get_config()
        cfg["docker_data_root"] = path
        save_config(cfg)
        daemon_json = Path.home() / ".config" / "docker" / "daemon.json"
        daemon_json.parent.mkdir(parents=True, exist_ok=True)
        try:
            doc = json.loads(daemon_json.read_text()) if daemon_json.exists() else {}
        except ValueError:
            doc = {}
        doc["data-root"] = path
        daemon_json.write_text(json.dumps(doc, indent=2) + "\n")
        out = {"saved": True, "restarted": False, "detail": ""}
        if not restart:
            return out
        r = subprocess.run(["systemctl", "--user", "restart", "docker"], capture_output=True,
                           text=True, timeout=60)
        if r.returncode != 0:
            out["detail"] = (r.stderr or r.stdout).strip()[-500:]
            return out
        for _ in range(20):
            if subprocess.run(["docker", "info"], capture_output=True).returncode == 0:
                out["restarted"] = True
                break
            time.sleep(0.5)
        return out

    @staticmethod
    def track(event: str, **fields: Any) -> None:
        """Local GUI telemetry (``~/.multiverse/gui_events.jsonl``; off with
        ``MULTIVERSE_GUI_TELEMETRY=0``). Never raises."""
        try:
            from ..gui_telemetry import track

            track(event, **fields)
        except Exception:
            pass


STATUS_BUCKETS = {"ARTIFACT_SUCCESS": "Done", "CANCELLED": "Cancelled", "FAILED": "Failed",
                  "EVALUATION_FAILED": "Failed", "PROMOTION_FAILED": "Failed",
                  "RECOVERY_PENDING": "Failed"}


def bucket(state: str) -> str:
    """v1's monitor status: Done / Cancelled / Failed / Running."""
    return STATUS_BUCKETS.get(state, "Running" if state not in ("NOT SUBMITTED", "UNKNOWN")
                              else state.title())


def _cgroup_dirs() -> List[Path]:
    """This process's cgroup (v2) and its ancestors, innermost first."""
    try:
        rel = next(ln[3:].strip() for ln in Path("/proc/self/cgroup").read_text().splitlines()
                   if ln.startswith("0::"))
    except (OSError, StopIteration):
        return []
    p, out = Path("/sys/fs/cgroup") / rel.lstrip("/"), []
    while str(p).startswith("/sys/fs/cgroup") and p != Path("/sys/fs/cgroup"):
        out.append(p)
        p = p.parent
    return out


def _cgroup_memory_limit() -> Optional[int]:
    """The tightest cgroup memory.max above this process (a Slurm job's
    allocation), or None when unlimited / not cgroup v2."""
    limits = []
    for d in _cgroup_dirs():
        try:
            raw = (d / "memory.max").read_text().strip()
        except OSError:
            continue
        if raw.isdigit():
            limits.append(int(raw))
    return min(limits) if limits else None


def _cgroup_memory_current() -> Optional[int]:
    """memory.current of the cgroup that holds the tightest limit."""
    best = None
    for d in _cgroup_dirs():
        try:
            raw = (d / "memory.max").read_text().strip()
            cur = int((d / "memory.current").read_text().strip())
        except (OSError, ValueError):
            continue
        if raw.isdigit() and (best is None or int(raw) < best[0]):
            best = (int(raw), cur)
    return best[1] if best else None


def _flatten(d: Any, parent: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if isinstance(d, dict):
        for k, v in d.items():
            key = f"{parent}.{k}" if parent else str(k)
            if isinstance(v, dict):
                out.update(_flatten(v, key))
            else:
                out[key] = v
    return out


def parse_memory_gb(value: Any) -> float:
    """``"16g"``, ``"512m"``, ``"1t"``, ``"2048k"`` or bytes, in GiB."""
    s = str(value).strip().lower().rstrip("ib").rstrip("b") if value is not None else ""
    units = {"t": 1024, "g": 1, "m": 1 / 1024, "k": 1 / 1024 ** 2}
    try:
        if s and s[-1] in units:
            return float(s[:-1]) * units[s[-1]]
        return float(s) / 1024 ** 3 if s else 16.0
    except ValueError:
        return 16.0
