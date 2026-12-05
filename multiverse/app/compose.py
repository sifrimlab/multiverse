"""The single composition root (DEVELOPMENT-STRATEGY M0.5, APP-LAYER-REDESIGN §3.1).

Every kernel + executor in the platform is built here. CLI commands, the
in-process GUI controller and sweeps call :func:`build_kernel`; adding an
execution engine (e.g. Apptainer) is a change to this file only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from ..artifact import BootContext
from ..broker import HostMetrics, InMemoryHostObserver, ResourceBroker
from ..journal import JournalLayout, JournalWriter
from ..mvd import Kernel, KernelConfig
from ..promotion import StoreLayout
from ..version import PLATFORM_VERSION, git_commit

BACKENDS = ("docker", "apptainer")  # docker stays the default (D9); Slurm is `hpc submit`


def build_kernel(
    *,
    backend: str,
    state_root: Path,
    accept_degraded: bool,
    artifact_root: Optional[Path] = None,
    engine: Any = None,
    observer: Any = None,
    max_inflight_dispatches: Optional[int] = None,
) -> Kernel:
    """Wire journal, store, broker and the backend's executor into a Kernel.

    Args:
        backend: ``"docker"`` or ``"apptainer"`` (local, opt-in). Slurm runs go
            through frozen jobs (:mod:`multiverse.app.hpc`), not a kernel backend.
        state_root: Root of the mvd state tree (journal, index, store).
        accept_degraded: Image-identity policy (``False`` = strict).
        artifact_root: Override for where promoted bundles land.
        engine: Container engine; defaults to the real one for
            ``backend``. Tests pass fakes here.
        observer: Broker host observer; defaults to psutil-backed metrics.
        max_inflight_dispatches: Optional broker dispatch budget.
    """
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; expected one of {BACKENDS}")

    boot = BootContext.new(mvd_version=PLATFORM_VERSION, git_commit=git_commit())
    config = KernelConfig(state_root=state_root, accept_degraded=accept_degraded)
    journal = JournalWriter(
        JournalLayout.at(state_root / "journal").ensure(),
        boot_id=boot.boot_id,
        user_id=config.user_id,
    )
    store_kwargs = {"artifacts_root": artifact_root} if artifact_root is not None else {}
    store = StoreLayout(root=state_root / "store", **store_kwargs).ensure()
    broker_kwargs = {}
    if max_inflight_dispatches is not None:
        broker_kwargs["max_inflight_dispatches"] = max_inflight_dispatches
    broker = ResourceBroker(
        observer=observer if observer is not None else host_observer(),
        journal=journal,
        **broker_kwargs,
    )
    common = dict(
        journal=journal,
        boot=boot,
        store=store,
        broker=broker,
        state_root=state_root,
        accept_degraded=config.accept_degraded,
        user_id=config.user_id,
        mvd_version=boot.mvd_version,
        git_commit=boot.git_commit,
    )

    from ..docker_supervisor import DockerSupervisor
    from ..mvd import MvdContainerExecutor

    if engine is None and backend == "apptainer":
        from ..apptainer import LocalApptainerEngine

        engine = LocalApptainerEngine(
            state_root=state_root,
            require_network_isolation=not accept_degraded,
        )
    elif engine is None:
        from ..docker_supervisor.client import RealDockerEngine

        engine = RealDockerEngine()
    supervisor = DockerSupervisor(
        engine=engine, journal=journal, mvd_version=boot.mvd_version
    )
    executor = MvdContainerExecutor(supervisor=supervisor, **common)

    return Kernel(config, executor=executor, journal=journal, boot=boot, broker=broker)


def host_observer() -> InMemoryHostObserver:
    """psutil-backed host metrics; generous synthetic values if psutil is absent."""
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        return InMemoryHostObserver(
            HostMetrics(ram_free_bytes=int(vm.available), ram_total_bytes=int(vm.total))
        )
    except Exception:
        return InMemoryHostObserver(
            HostMetrics(ram_free_bytes=8 * 1024**3, ram_total_bytes=16 * 1024**3)
        )


def apptainer_engine(*, state_root: Path, accept_degraded: bool, binary: str = "apptainer",
                     prober: Any = None, frozen_sifs: Any = None) -> Any:
    """The Apptainer engine, constructed here like every other engine."""
    from ..apptainer import LocalApptainerEngine

    kw = {"prober": prober} if prober is not None else {}
    return LocalApptainerEngine(state_root=state_root, binary=binary,
                                require_network_isolation=not accept_degraded,
                                frozen_sifs=frozen_sifs, **kw)
