"""LocalApptainerEngine — bare local Apptainer as a ContainerEngine (PLAN v2 §2, §5).

This is the reproducibility reference implementation: every scheduler must
produce payload-identical bundles to it.

Daemonless ⇄ daemon-shaped adaptation:

* ``launch`` writes the registry entry, then spawns a detached wrapper in a
  new session (``start_new_session``) that runs ``apptainer`` and writes the
  exit code temp+rename. The wrapper — not this process — owns the exit code,
  so an orchestrator crash never loses it (D3).
* ``container_id`` is ``apptainer-<physical_attempt_id>`` (never a pid).
* State is derived from registry + exit file + process-group liveness.
* ``remove`` tombstones; the SIF digest stays readable for promotion.

Wrapper log and exit files live beside the registry entry, not inside the
attempt workspace, so they can never leak into a promoted bundle; the
executor copies the log into the workspace via ``logs()``.
"""

from __future__ import annotations

import os
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from ..docker_supervisor.client import ContainerInfo, ContainerState
from ..docker_supervisor.labels import LABEL_RUN_ID
from .images import (ImageResolutionError, SifRef, apptainer_env, compute_sif_digest,
                     materialize_sif)
from .probe import Enforceability, EnforceabilityError, probe
from .registry import RunEntry, RunRegistry

# Runs the container, then publishes its exit code atomically. The child is
# forked before the trap, so it keeps default SIGTERM handling (stop() reaches
# it) while the wrapper ignores TERM and survives to write the exit code.
_WRAPPER = (
    '"$@" >"$MVR_WRAP_LOG" 2>&1 & c=$!; trap "" TERM; wait "$c"; rc=$?; '
    'printf %s "$rc" >"$MVR_WRAP_EXIT.tmp" && mv "$MVR_WRAP_EXIT.tmp" "$MVR_WRAP_EXIT"'
)


def _bind(spec) -> tuple:
    """``"/t"`` or Docker-SDK ``{"bind": "/t", "mode": "ro"}`` -> (target, mode|None)."""
    if isinstance(spec, dict):
        return spec["bind"], spec.get("mode")
    return spec, None


LOST_MARKER = "[multiverse] lost_without_exit_file: the run's wrapper ended without publishing an exit code"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _group_alive(pgid: Optional[int]) -> bool:
    if not pgid:
        return False
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class LocalApptainerEngine:
    """ContainerEngine over a local ``apptainer`` binary."""

    def __init__(
        self,
        *,
        state_root: Path,
        binary: str = "apptainer",
        require_network_isolation: bool = False,
        extra_flags: Sequence[str] = (),
        prober: Callable[..., Enforceability] = probe,
        frozen_sifs: Optional[Dict[str, SifRef]] = None,
    ) -> None:
        """
        Args:
            require_network_isolation: strict mode — refuse to launch when the
                probe shows ``--network none`` cannot be enforced (D8).
            prober: enforceability probe, run once per engine against the
                first SIF (tests inject a stub).
            frozen_sifs: in-allocation mode (PLAN v2 §7.2): image path ->
                SifRef resolved on the submitting host. The SIF is verified
                against the frozen sha256 (checksum after staging) and nothing
                is pulled or re-resolved.
        """
        self.name = "apptainer-local"
        self.state_root = Path(state_root)
        self.binary = binary
        self.require_network_isolation = require_network_isolation
        self.extra_flags = list(extra_flags)
        self._prober = prober
        self.enforceability: Optional[Enforceability] = None
        self.frozen_sifs = dict(frozen_sifs or {})
        self.registry = RunRegistry(self.state_root)
        self._children: Dict[str, subprocess.Popen] = {}

    # ------------------------------------------------------------- launch

    def launch(
        self,
        *,
        image: str,
        command: Optional[List[str]],
        labels: Dict[str, str],
        env: Optional[Dict[str, str]],
        volumes: Optional[Dict[str, str]],
        mem_limit: Optional[str],
        name: Optional[str],
        entrypoint: Optional[str] = None,
        gpu_requested: bool = False,
    ) -> ContainerInfo:
        run_id = labels.get(LABEL_RUN_ID) or name
        if not run_id:
            raise ValueError("apptainer launch needs a multiverse.run_id label or a name")
        container_id = f"apptainer-{run_id}"
        existing = self.registry.get(container_id)
        if existing is not None and not existing.removed:
            return self.inspect(container_id)  # idempotent relaunch: never double-spawn

        frozen = self.frozen_sifs.get(image)
        if frozen is not None:
            actual = compute_sif_digest(frozen.path)
            if actual != frozen.sif_sha256:
                raise ImageResolutionError(
                    f"staged SIF {frozen.path} is {actual}, frozen job expects {frozen.sif_sha256}"
                )
            sif = frozen
        else:
            sif = materialize_sif(image, state_root=self.state_root, binary=self.binary)
        if self.enforceability is None:
            self.enforceability = self._prober(
                sif.path, binary=self.binary, env=apptainer_env(self.state_root)
            )
        caps = self.enforceability
        if self.require_network_isolation and not caps.network_isolation:
            raise EnforceabilityError(
                "strict mode requires network isolation, but this Apptainer "
                "installation cannot enforce --network none; rerun with "
                "--accept-degraded to run with network access stamped"
            )
        if gpu_requested and not caps.gpu:
            raise EnforceabilityError("GPU requested but --nv is not usable on this host")
        apply_mem = bool(mem_limit) and caps.mem_limit
        base = self.registry.path(container_id).with_suffix("")
        workspace = next((h for h, t in (volumes or {}).items() if _bind(t)[0] == "/output"), "")
        entry = RunEntry(
            container_id=container_id,
            labels=dict(labels),
            workspace=str(workspace),
            exit_file=f"{base}.exit",
            log_file=f"{base}.log",
            sif_path=str(sif.path),
            sif_sha256=sif.sif_sha256,
            source_digest=sif.source_digest,
            # D8: record what is actually enforced; never claim a limit we did not apply.
            enforced={
                "network_isolation": caps.network_isolation,
                "mem_limit": apply_mem,
            },
        )
        self.registry.write(entry)  # before spawn: a crash here reads as "launched, unknown"

        argv = self.build_argv(
            sif_path=sif.path, command=command, entrypoint=entrypoint,
            env=env or {}, volumes=volumes or {}, gpu=gpu_requested,
            network_none=caps.network_isolation, mem_limit=mem_limit if apply_mem else None,
        )
        wrap_env = apptainer_env(self.state_root)
        wrap_env.update(MVR_WRAP_LOG=entry.log_file, MVR_WRAP_EXIT=entry.exit_file)
        proc = subprocess.Popen(
            ["sh", "-c", _WRAPPER, "mvr-apptainer-wrapper", *argv],
            env=wrap_env, start_new_session=True,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        self._children[container_id] = proc
        entry.pid, entry.started_at = proc.pid, _now()
        self.registry.write(entry)
        return ContainerInfo(
            container_id=container_id, state=ContainerState.RUNNING,
            labels=dict(labels), started_at=entry.started_at, image=image,
        )

    def build_argv(
        self, *, sif_path: Path, command: Optional[List[str]], entrypoint: Optional[str],
        env: Dict[str, str], volumes: Dict[str, str], gpu: bool,
        network_none: bool = False, mem_limit: Optional[str] = None,
    ) -> List[str]:
        """The ``apptainer`` invocation. Flags encode required properties (§5.2):
        no host $HOME/tmp/env leakage, only declared binds, executor-owned env."""
        argv = [self.binary, "exec" if entrypoint else "run",
                "--containall", "--cleanenv", "--writable-tmpfs", "--pwd", "/output"]
        for host, spec in volumes.items():
            target, mode = _bind(spec)
            if mode is None:
                mode = "ro" if Path(host).is_file() else "rw"
            argv += ["--bind", f"{host}:{target}:{mode}"]
        for k, v in sorted(env.items()):
            argv += ["--env", f"{k}={v}"]
        if gpu:
            argv.append("--nv")
        if network_none:
            argv += ["--net", "--network", "none"]
        if mem_limit:
            argv += ["--memory", str(mem_limit)]
        argv += self.extra_flags
        argv.append(str(sif_path))
        if entrypoint:
            argv.append(entrypoint)
        argv += list(command or [])
        return argv

    # ------------------------------------------------------------- observe

    def inspect(self, container_id: str) -> ContainerInfo:
        entry = self.registry.get(container_id)
        if entry is None:
            return ContainerInfo(container_id=container_id, state=ContainerState.UNKNOWN, labels={})
        child = self._children.get(container_id)
        if child is not None:
            child.poll()  # reap so a finished wrapper is not a live zombie
        code = self._exit_code(entry)
        info = ContainerInfo(
            container_id=container_id, state=ContainerState.RUNNING,
            labels=dict(entry.labels), started_at=entry.started_at,
            image=entry.sif_path,
        )
        if code is not None:
            info.state, info.exit_code = ContainerState.EXITED, code
        elif not _group_alive(entry.pid):
            # Wrapper died without publishing an exit code (e.g. SIGKILL of the group).
            # Covers "registry written, spawn never happened" too.
            info.state, info.exit_code = ContainerState.EXITED, 1
        return info

    @staticmethod
    def _exit_code(entry: RunEntry) -> Optional[int]:
        try:
            return int(Path(entry.exit_file).read_text().strip())
        except (FileNotFoundError, ValueError):
            return None

    def list_by_labels(self, *, labels: Dict[str, str]) -> List[ContainerInfo]:
        return [self.inspect(e.container_id) for e in self.registry.find(labels)]

    def logs(self, container_id: str) -> bytes:
        entry = self.registry.get(container_id)
        if entry is None:
            return b""
        try:
            data = Path(entry.log_file).read_bytes()
        except FileNotFoundError:
            data = b""
        if self._exit_code(entry) is None and not _group_alive(entry.pid):
            # ContainerInfo cannot carry a reason; the log can. Failure triage
            # reads this marker to class the run as infrastructure.
            data += b"\n" + LOST_MARKER.encode() + b"\n"
        return data

    def sif_digest_for(self, container_id: str) -> Optional[str]:
        entry = self.registry.get(container_id)
        return entry.sif_sha256 if entry else None

    def runtime_environment_for(self, container_id: str) -> Dict[str, Any]:
        """Engine facts for the bundle: what ran, and what was enforced."""
        entry = self.registry.get(container_id)
        caps = self.enforceability
        return {
            "engine": self.name,
            "apptainer": caps.to_dict() if caps else None,
            "enforced": dict(entry.enforced) if entry else {},
        }

    def source_oci_digest_for(self, container_id: str) -> Optional[str]:
        entry = self.registry.get(container_id)
        return entry.source_digest if entry else None

    # ------------------------------------------------------------- control

    def stop(self, container_id: str, *, timeout: int) -> None:
        """SIGTERM the process group, wait ≤ timeout. Idempotent."""
        entry = self.registry.get(container_id)
        if entry is None or not self._signal(entry, signal.SIGTERM):
            return
        deadline = time.monotonic() + max(0, timeout)
        while time.monotonic() < deadline:
            if self.inspect(container_id).state is ContainerState.EXITED:
                return
            time.sleep(0.05)

    def kill(self, container_id: str) -> None:
        entry = self.registry.get(container_id)
        if entry is not None:
            self._signal(entry, signal.SIGKILL)
            child = self._children.get(container_id)
            if child is not None:
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass

    def remove(self, container_id: str, *, force: bool = False) -> None:
        if force:
            self.kill(container_id)
        self.registry.tombstone(container_id)
        self._children.pop(container_id, None)

    @staticmethod
    def _signal(entry: RunEntry, sig: int) -> bool:
        if not entry.pid:
            return False
        try:
            os.killpg(entry.pid, sig)
            return True
        except (ProcessLookupError, PermissionError):
            return False
