"""Scheduler adapters (APPTAINER-ROLLOUT-PLAN-v2 §7) — the only new abstraction for HPC.

A scheduler is not an executor and never drives a container engine remotely:
it submits a batch script that runs the *identical* in-allocation reference
path (``multiverse run-local <frozen-job>``), then polls, cancels and reports
accounting. Scheduled and local runs therefore differ only in *where* they
ran, never in *what* they produced — the equivalence harness checks exactly
that via payload digests.

This package MUST NOT import ``multiverse.mvd`` (same rule as apptainer).
"""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Dict, List, Optional, Protocol, Sequence

Runner = Callable[..., "subprocess.CompletedProcess[str]"]
EXIT_FILE = "exit_code"


class SchedState(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    DONE = "DONE"
    FAILED = "FAILED"


@dataclass(frozen=True)
class ResourceSpec:
    partition: Optional[str] = None
    account: Optional[str] = None
    qos: Optional[str] = None
    time_minutes: Optional[int] = None
    mem_gb: Optional[int] = None
    cpus_per_task: int = 1
    gpus: int = 0
    extra_directives: Sequence[str] = ()
    # Multi-cluster Slurm sites (e.g. VSC: genius, wice) refuse jobs without
    # -M/--clusters; sacct/scancel then need the same cluster to find the job.
    clusters: Optional[str] = None


@dataclass(frozen=True)
class Handle:
    adapter: str
    id: str
    workspace: Path
    cluster: Optional[str] = None  # Slurm cluster the job lives on (multi-cluster sites)


@dataclass(frozen=True)
class ExitInfo:
    exit_code: Optional[int]
    oom: bool = False
    scheduler_state: Optional[str] = None
    disagreement: Optional[str] = None  # wrapper exit file vs scheduler accounting


class SchedulerAdapter(Protocol):
    name: str

    def submit(self, *, command: List[str], resources: ResourceSpec, workspace: Path) -> Handle: ...
    def poll(self, handle: Handle) -> SchedState: ...
    def cancel(self, handle: Handle) -> None: ...
    def accounting(self, handle: Handle) -> ExitInfo: ...


def batch_body(command: List[str], workspace: Path) -> str:
    """The script every adapter runs: the command, then an atomic exit file.

    The exit file is written by the allocation itself, so it survives the
    submitting process and can be checked against scheduler accounting.
    """
    ws = shlex.quote(str(workspace))
    return (
        "set -u\n"
        f"cd {ws}\n"
        f"{shlex.join(command)} > {ws}/run-local.log 2>&1\n"
        "rc=$?\n"
        f'printf %s "$rc" > {ws}/{EXIT_FILE}.tmp && mv {ws}/{EXIT_FILE}.tmp {ws}/{EXIT_FILE}\n'
        'exit "$rc"\n'
    )


def read_exit_file(workspace: Path) -> Optional[int]:
    try:
        return int((Path(workspace) / EXIT_FILE).read_text().strip())
    except (FileNotFoundError, ValueError):
        return None


def _write_script(workspace: Path, text: str) -> Path:
    workspace.mkdir(parents=True, exist_ok=True)
    script = workspace / "job.sh"
    script.write_text(text)
    script.chmod(0o755)
    return script


# --------------------------------------------------------------------- local


def _alive(pid: str) -> bool:
    try:
        os.killpg(int(pid), 0)
    except (ProcessLookupError, ValueError):
        return False
    except PermissionError:
        return True
    return True


class LocalAdapter:
    """Bare local subprocess — the reference and permanent correctness oracle."""

    name = "local"

    def __init__(self) -> None:
        self._procs: Dict[str, subprocess.Popen] = {}

    def submit(self, *, command: List[str], resources: ResourceSpec, workspace: Path) -> Handle:
        script = _write_script(workspace, "#!/bin/sh\n" + batch_body(command, workspace))
        proc = subprocess.Popen(["sh", str(script)], start_new_session=True,
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
        self._procs[str(proc.pid)] = proc
        return Handle(self.name, str(proc.pid), Path(workspace))

    def poll(self, handle: Handle) -> SchedState:
        proc = self._procs.get(handle.id)
        if proc is not None and proc.poll() is None:
            return SchedState.RUNNING
        code = read_exit_file(handle.workspace)
        if code is None and proc is None and _alive(handle.id):
            return SchedState.RUNNING  # submitted by another process, still going
        if code is None:
            return SchedState.FAILED  # died without publishing an exit code
        return SchedState.DONE if code == 0 else SchedState.FAILED

    def cancel(self, handle: Handle) -> None:
        try:
            os.killpg(int(handle.id), signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass

    def accounting(self, handle: Handle) -> ExitInfo:
        return ExitInfo(read_exit_file(handle.workspace))


class LocalBatchAdapter(LocalAdapter):
    """Serial, run-to-completion adapter. Exists to prove the seam is
    scheduler-agnostic: a new adapter needs zero executor/engine changes."""

    name = "local-batch"

    def submit(self, *, command: List[str], resources: ResourceSpec, workspace: Path) -> Handle:
        script = _write_script(workspace, "#!/bin/sh\n" + batch_body(command, workspace))
        subprocess.run(["sh", str(script)], stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return Handle(self.name, "serial", Path(workspace))


# --------------------------------------------------------------------- slurm

_SLURM_DONE = {"COMPLETED"}
_SLURM_ACTIVE = {"PENDING": SchedState.PENDING, "CONFIGURING": SchedState.PENDING,
                 "REQUEUED": SchedState.PENDING, "RUNNING": SchedState.RUNNING,
                 "COMPLETING": SchedState.RUNNING, "SUSPENDED": SchedState.RUNNING}


@dataclass
class SlurmAdapter:
    """sbatch / sacct / scancel. ``runner`` is injectable (CI uses a fake)."""

    runner: Runner = subprocess.run
    name: str = "slurm"
    _submitted: Dict[str, Path] = field(default_factory=dict)

    def script(self, command: List[str], resources: ResourceSpec, workspace: Path) -> str:
        r = resources
        d = [f"#SBATCH --job-name=mvr-{Path(workspace).name}",
             f"#SBATCH --output={workspace}/slurm-%j.out",
             f"#SBATCH --cpus-per-task={r.cpus_per_task}"]
        for flag, value in (("clusters", r.clusters), ("partition", r.partition),
                            ("account", r.account), ("qos", r.qos)):
            if value:
                d.append(f"#SBATCH --{flag}={value}")
        if r.time_minutes:
            d.append(f"#SBATCH --time={r.time_minutes}")
        if r.mem_gb:
            d.append(f"#SBATCH --mem={r.mem_gb}G")
        if r.gpus:
            d.append(f"#SBATCH --gpus={r.gpus}")
        d += [f"#SBATCH {x}" for x in r.extra_directives]
        return "#!/bin/sh\n" + "\n".join(d) + "\n" + batch_body(command, workspace)

    def submit(self, *, command: List[str], resources: ResourceSpec, workspace: Path) -> Handle:
        script = _write_script(workspace, self.script(command, resources, workspace))
        out = self._run(["sbatch", "--parsable", str(script)]).stdout.strip()
        job_id, _, cluster = out.partition(";")  # "<id>;<cluster>" on multi-cluster sites
        if not job_id.isdigit():
            raise RuntimeError(f"sbatch returned no job id: {out!r}")
        self._submitted[job_id] = Path(workspace)
        return Handle(self.name, job_id, Path(workspace),
                      cluster=cluster.strip() or resources.clusters or None)

    @staticmethod
    def _cluster_args(handle: Handle) -> List[str]:
        return ["-M", handle.cluster] if handle.cluster else []

    def _sacct(self, handle: Handle) -> tuple:
        out = self._run(["sacct", *self._cluster_args(handle), "-j", handle.id, "-X",
                         "--noheader", "--parsable2", "--format=State,ExitCode"]).stdout.strip()
        if not out:
            return "PENDING", None  # sacct lags submission
        state, _, code = out.splitlines()[0].partition("|")
        state = state.split()[0]  # "CANCELLED by 123"
        rc = int(code.split(":", 1)[0]) if code else None
        return state, rc

    def poll(self, handle: Handle) -> SchedState:
        state, _ = self._sacct(handle)
        if state in _SLURM_ACTIVE:
            return _SLURM_ACTIVE[state]
        return SchedState.DONE if state in _SLURM_DONE else SchedState.FAILED

    def cancel(self, handle: Handle) -> None:
        self._run(["scancel", *self._cluster_args(handle), handle.id])

    def accounting(self, handle: Handle) -> ExitInfo:
        state, rc = self._sacct(handle)
        wrapper = read_exit_file(handle.workspace)
        disagreement = None
        if wrapper is not None and rc is not None and wrapper != rc:
            disagreement = f"wrapper exit {wrapper} != sacct exit {rc} ({state})"
        elif wrapper is None and state not in _SLURM_ACTIVE:
            disagreement = f"no wrapper exit file; sacct says {state}"
        return ExitInfo(
            exit_code=wrapper if wrapper is not None else rc,
            oom=state == "OUT_OF_MEMORY",
            scheduler_state=state,
            disagreement=disagreement,
        )

    def _run(self, argv: List[str]):
        proc = self.runner(argv, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"{argv[0]} failed ({proc.returncode}): {proc.stderr.strip()}")
        return proc
