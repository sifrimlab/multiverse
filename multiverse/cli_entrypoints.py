"""First-class maintenance CLI commands (STRATEGY v2 §7).

* ``multiverse doctor`` — read-only diagnostics. ``--repair-health-probes``
  invokes the sweeper.
* ``multiverse rebuild-index`` — paused-kernel rebuild from journal +
  artifacts.
* ``multiverse gc`` — dry-run report by default; ``--apply`` actually
  deletes (with all three Tier-2 gates).
* ``multiverse mlflow-sync`` — push artifact manifests to MLflow; outage
  is reported, never crashes.

Each command is lazy-import-friendly: ``--help`` works without
``mlflow``/``optuna``/``scanpy``/etc. installed. The grep gate test in
``tests/unit/test_first_class_commands.py`` enforces that.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional

if TYPE_CHECKING:
    from .doctor.report import SectionStatus
    from .doctor.storage_probes import StorageReport

from .state_paths import resolve_state_root


def _default_state_root() -> Path:
    """argparse default that follows the M1 resolver precedence chain."""
    return resolve_state_root()


def _default_store_root() -> Path:
    """Default store root: ``store/`` under the resolved state root."""
    return _default_state_root() / "store"


# ---------------------------------------------------------------------------
# multiverse doctor
# ---------------------------------------------------------------------------


def doctor_main(argv: Optional[List[str]] = None) -> int:
    """Run read-only diagnostics across state paths, engines, and storage.

    Probes the state-root resolution, container engines, artifact store,
    workspace health, reservation ledger, and projection consistency, then
    prints a human or JSON report. ``--repair-health-probes`` additionally
    sweeps expired hidden health-probe namespaces.

    Args:
        argv: CLI arguments (defaults to ``sys.argv`` via argparse).

    Returns:
        Process exit code: 2 if any section is BLOCKED, 1 if any is a
        WARNING, 0 when everything is OK.
    """
    parser = argparse.ArgumentParser(prog="multiverse doctor")
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Store root to probe (default: <state-root>/store).",
    )
    parser.add_argument(
        "--state-root",
        type=Path,
        default=None,
        help="State root for the state-paths probe "
        "(default: $MULTIVERSE_STATE_DIR / config / $XDG_STATE_HOME/multiverse / $HOME/.multiverse).",
    )
    parser.add_argument(
        "--repair-health-probes",
        action="store_true",
        help="Sweep expired entries from hidden health-probe namespaces.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit a machine-readable JSON report on stdout.",
    )
    parser.add_argument(
        "--backend",
        choices=["any", "docker", "apptainer", "slurm"],
        default="any",
        help=(
            "Execution backend whose readiness must be checked. 'any' warns "
            "when no complete Docker or Slurm+Apptainer path is available."
        ),
    )
    parser.add_argument(
        "--apptainer-sif",
        type=Path,
        default=None,
        help="Also probe isolation enforceability (network/memory/GPU) against this SIF.",
    )
    parser.add_argument(
        "--deep-slurm",
        action="store_true",
        help=(
            "Probe Slurm beyond binary presence: enumerate partitions via "
            "sinfo and submit a one-second `--wrap=true` smoke job. "
            "Allocates a node briefly; off by default."
        ),
    )
    parser.add_argument(
        "--slurm-smoke-partition",
        type=str,
        default=None,
        help="Partition for the --deep-slurm smoke job (default: first sinfo entry).",
    )
    args = parser.parse_args(argv)

    from .doctor import run_storage_probes, sweep_expired_health_probes
    from .doctor.engines_probe import probe_container_engines
    from .doctor.health_probes import probe_workspace_directory
    from .doctor.projection_probe import probe_projection_consistency
    from .doctor.report import DoctorReport, DoctorSection, SectionStatus
    from .doctor.reservation_probe import probe_reservation_ledger
    from .doctor.slurm_probe import probe_slurm_deep
    from .doctor.state_paths_probe import probe_state_root

    explicit = args.state_root is not None or args.root is not None
    if args.state_root is not None:
        state_root = args.state_root
    elif args.root is not None:
        state_root = args.root.parent
    else:
        state_root = _default_state_root()
    store_root = args.root or (state_root / "store")

    state_paths_report = probe_state_root(state_root, explicit=explicit)
    state_paths_section = DoctorSection(
        name="state_paths",
        status=(
            SectionStatus.BLOCKED
            if state_paths_report.probe.value == "fail"
            else SectionStatus.OK
        ),
        rows=[state_paths_report.to_dict()],
    )

    engines_report = probe_container_engines(
        deep=False, required_backend="any" if args.backend == "apptainer" else args.backend
    )
    engines_rows = [engines_report.to_dict()]
    if engines_report.probe.value == "fail":
        engines_status = (
            SectionStatus.WARNING if args.backend == "any" else SectionStatus.BLOCKED
        )
    else:
        engines_status = SectionStatus.OK
    if args.deep_slurm:
        slurm_deep = probe_slurm_deep(
            smoke_test=True,
            smoke_partition=args.slurm_smoke_partition,
        )
        engines_rows.append(slurm_deep.to_dict())
        if slurm_deep.probe.value == "fail" and engines_status is SectionStatus.OK:
            engines_status = SectionStatus.WARNING
    engines_section = DoctorSection(
        name="engines",
        status=engines_status,
        rows=engines_rows,
    )

    storage = run_storage_probes(store_root)
    storage_section = DoctorSection(
        name="storage",
        status=_storage_status(storage),
        rows=[r.to_dict() for r in storage.results],
        summary=f"worst-level={storage.worst_level.value}",
    )
    # Workspace health probe.
    workspaces_root = store_root / "workspaces"
    workspaces_root.mkdir(parents=True, exist_ok=True)
    health = probe_workspace_directory(workspaces_root)
    health_section = DoctorSection(
        name="health_probes",
        status=(
            SectionStatus.WARNING
            if health.leak_count > 0 or health.cleanup.value != "clean"
            else SectionStatus.OK
        ),
        rows=[health.to_dict()],
    )

    reservation_report = probe_reservation_ledger(state_root)
    reservation_section = DoctorSection(
        name="reservations",
        status=(
            SectionStatus.WARNING
            if reservation_report.leak_count > 0
            or reservation_report.probe.value == "fail"
            else SectionStatus.OK
        ),
        rows=[reservation_report.to_dict()],
    )

    projection_report = probe_projection_consistency(state_root)
    projection_section = DoctorSection(
        name="projection",
        status=(
            SectionStatus.WARNING
            if projection_report.probe.value == "fail"
            else SectionStatus.OK
        ),
        rows=[projection_report.to_dict()],
    )

    sweep_report: dict = {}
    if args.repair_health_probes:
        sweep_report = sweep_expired_health_probes(workspaces_root)

    sections_extra = []
    if args.backend in ("apptainer", "slurm") or args.apptainer_sif:
        from .doctor.apptainer_probe import apptainer_facts, apptainer_section_rows

        a_status, a_rows, a_summary = apptainer_section_rows(
            apptainer_facts(state_root, sif=args.apptainer_sif),
            required=args.backend in ("apptainer", "slurm"),
        )
        sections_extra.append(DoctorSection(name="apptainer", status=SectionStatus(a_status),
                                            rows=a_rows, summary=a_summary))
    report = DoctorReport(
        sections=[
            *sections_extra,
            state_paths_section,
            engines_section,
            storage_section,
            health_section,
            reservation_section,
            projection_section,
        ],
        accept_degraded=False,
    )
    payload = report.to_dict()
    payload["sweep"] = sweep_report
    if args.json:
        json.dump(payload, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
    else:
        _print_human_doctor(report, sweep_report)

    if report.overall_status is SectionStatus.BLOCKED:
        return 2
    if report.overall_status is SectionStatus.WARNING:
        return 1
    return 0


def _storage_status(report: StorageReport) -> SectionStatus:
    """Map a storage report's worst level onto a doctor section status.

    BLOCKED stays BLOCKED; DEGRADED/DANGEROUS soften to WARNING; everything
    else is OK.
    """
    from .doctor import StorageLevel
    from .doctor.report import SectionStatus

    worst = report.worst_level
    if worst is StorageLevel.BLOCKED:
        return SectionStatus.BLOCKED
    if worst in (StorageLevel.DEGRADED, StorageLevel.DANGEROUS):
        return SectionStatus.WARNING
    return SectionStatus.OK


def _print_human_doctor(report, sweep_report) -> None:
    """Print the doctor report as a human-readable section listing."""
    print(f"=== multiverse doctor ({report.overall_status.value}) ===")
    for section in report.sections:
        print(f"-- {section.name}: {section.status.value} --")
        for row in section.rows:
            print(f"  {row}")
    if sweep_report:
        print(f"sweep: {sweep_report}")


# ---------------------------------------------------------------------------
# multiverse rebuild-index
# ---------------------------------------------------------------------------


def rebuild_index_main(argv: Optional[List[str]] = None) -> int:
    """Rebuild the SQLite run index from the journal plus artifact bundles.

    The index is a rebuildable projection (STRATEGY M5), so this command can
    safely truncate and replay. ``--verify`` switches to a read-only drift
    check that writes nothing, letting operators decide before rebuilding.

    Args:
        argv: CLI arguments (defaults to ``sys.argv`` via argparse).

    Returns:
        Process exit code. Under ``--verify``: 0 if the projection is in
        sync with the journal, 1 otherwise. Otherwise 0 on a completed
        rebuild.
    """
    parser = argparse.ArgumentParser(prog="multiverse rebuild-index")
    parser.add_argument(
        "--state-root",
        type=Path,
        default=None,
        help="State root containing journal/ "
        "(default: $MULTIVERSE_STATE_DIR / config / $XDG_STATE_HOME/multiverse / $HOME/.multiverse).",
    )
    parser.add_argument(
        "--store-root",
        type=Path,
        default=None,
        help="Store root containing artifacts/ (default: <state-root>/store).",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="SQLite index file (default <state-root>/multiverse_state.db).",
    )
    parser.add_argument(
        "--no-truncate",
        action="store_true",
        help="Append-style rebuild — do not truncate the index first.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help=(
            "Read-only mode: report drift between the journal and the "
            "projection without writing. Exit code 0 if in sync, 1 "
            "otherwise. STRATEGY M5 — the projection is rebuildable; "
            "this flag lets operators check before doing it."
        ),
    )
    args = parser.parse_args(argv)

    from .index import INDEX_FILENAME, open_index, rebuild_index
    from .index_projection import verify_projection_against_journal
    from .promotion import StoreLayout

    state_root = args.state_root or _default_state_root()
    store_root = args.store_root or (state_root / "store")
    db_path = args.db or (state_root / INDEX_FILENAME)
    state_root.mkdir(parents=True, exist_ok=True)

    if args.verify:
        report = verify_projection_against_journal(state_root)
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        return 0 if report.in_sync else 1

    store = StoreLayout(root=store_root).ensure()
    with open_index(db_path) as idx:
        result = rebuild_index(
            index=idx,
            state_root=state_root,
            store=store,
            truncate=not args.no_truncate,
        )
    print(json.dumps(result.summary_dict(), indent=2, sort_keys=True))
    return 0


# ---------------------------------------------------------------------------
# multiverse gc
# ---------------------------------------------------------------------------


def gc_main(argv: Optional[List[str]] = None) -> int:
    """Garbage-collect failed/cancelled workspaces and quarantine entries.

    Defaults to a dry-run that reports what would be deleted; ``--apply``
    performs deletion behind the Tier-2 gates (retention thresholds, an
    EXPORTED marker unless ``--no-export-required``, and a refusal to touch
    promoted artifacts unless ``--apply-to-promoted``).

    Args:
        argv: CLI arguments (defaults to ``sys.argv`` via argparse).

    Returns:
        Process exit code: 2 if ``--apply`` and ``--dry-run`` conflict, else 0.
    """
    parser = argparse.ArgumentParser(prog="multiverse gc")
    parser.add_argument(
        "--store-root",
        type=Path,
        default=None,
        help="Store root (default: <state-root>/store).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually delete (default is dry-run).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Force dry-run (default; useful for clarity).",
    )
    parser.add_argument(
        "--retention-failed",
        type=int,
        default=None,
        help="Retention threshold (seconds) for failed workspaces.",
    )
    parser.add_argument(
        "--retention-cancelled",
        type=int,
        default=None,
        help="Retention threshold (seconds) for cancelled workspaces.",
    )
    parser.add_argument(
        "--retention-quarantine",
        type=int,
        default=None,
        help="Retention threshold (seconds) for quarantine entries.",
    )
    parser.add_argument(
        "--no-export-required",
        action="store_true",
        help="Do not require an EXPORTED marker before deletion.",
    )
    parser.add_argument(
        "--apply-to-promoted",
        action="store_true",
        help="Consider promoted artifacts as candidates (still requires "
        "--apply; default policy refuses).",
    )
    args = parser.parse_args(argv)

    if args.apply and args.dry_run:
        print("--apply and --dry-run are mutually exclusive", file=sys.stderr)
        return 2

    from .gc import RetentionPolicy, apply_plan, build_plan, enumerate_candidates
    from .promotion import StoreLayout

    store_root = args.store_root or _default_store_root()
    store = StoreLayout(root=store_root).ensure()
    policy = RetentionPolicy(
        failed_workspaces_seconds=args.retention_failed,
        cancelled_workspaces_seconds=args.retention_cancelled,
        quarantine_seconds=args.retention_quarantine,
    )
    candidates = enumerate_candidates(store)
    plan = build_plan(
        candidates,
        policy=policy,
        require_export=not args.no_export_required,
        apply_to_promoted=args.apply_to_promoted,
    )
    result = apply_plan(plan, store_root=store.root, apply=bool(args.apply))
    print(
        f"gc {'apply' if args.apply else 'dry-run'}: "
        f"would-delete={len(plan.to_delete)} kept={len(plan.to_keep)}; "
        f"report={result.report_path}"
    )
    if args.apply:
        print(
            f"deleted={len(result.deleted_paths)} refused={len(result.refused_paths)}"
        )
    return 0


# ---------------------------------------------------------------------------
# multiverse mlflow-sync
# ---------------------------------------------------------------------------


def mlflow_sync_main(argv: Optional[List[str]] = None) -> int:
    """Push an artifact bundle's manifest into MLflow.

    MLflow is a projection, not the source of run truth, so an outage is
    reported rather than fatal: a target-construction failure exits 2, and a
    non-SYNCED outcome exits 1, but neither crashes the process.

    Args:
        argv: CLI arguments (defaults to ``sys.argv`` via argparse).

    Returns:
        Process exit code: 0 when synced, 1 on a non-synced outcome, 2 if
        the MLflow target could not be constructed.
    """
    parser = argparse.ArgumentParser(prog="multiverse mlflow-sync")
    parser.add_argument(
        "--bundle",
        type=Path,
        required=True,
        help="Artifact-bundle directory (contains artifact_manifest.json).",
    )
    parser.add_argument(
        "--experiment",
        default="multiverse",
        help="MLflow experiment name.",
    )
    parser.add_argument(
        "--tracking-uri",
        default=None,
        help="MLflow tracking URI (defaults to MLFLOW_TRACKING_URI env var).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON sync result on stdout.",
    )
    args = parser.parse_args(argv)

    from .projection import MLflowSyncPlugin, SyncOutcome

    try:
        target = _build_mlflow_target(args.tracking_uri)
    except Exception as exc:
        print(f"mlflow-sync: could not construct MLflow target: {exc}", file=sys.stderr)
        return 2

    plugin = MLflowSyncPlugin(target=target, experiment_name=args.experiment)
    result = plugin.sync_bundle(args.bundle)
    if args.json:
        json.dump(
            {
                "outcome": result.outcome.value,
                "physical_attempt_id": result.physical_attempt_id,
                "target_run_id": result.target_run_id,
                "failure_reason": result.failure_reason,
                "metrics_logged": result.metrics_logged,
                "artifacts_logged": result.artifacts_logged,
            },
            sys.stdout,
            indent=2,
            sort_keys=True,
        )
        sys.stdout.write("\n")
    else:
        print(
            f"mlflow-sync: {args.bundle} -> {result.outcome.value}"
            + (f" (run_id={result.target_run_id})" if result.target_run_id else "")
        )
    return 0 if result.outcome is SyncOutcome.SYNCED else 1


# ---------------------------------------------------------------------------
# multiverse evaluate
# ---------------------------------------------------------------------------


def evaluate_main(argv: Optional[List[str]] = None) -> int:
    """Run cohort evaluation inside the ``multiverse-evaluate`` container.

    Keeps the host thin: the heavy scientific stack lives only in the image.
    """
    parser = argparse.ArgumentParser(prog="multiverse evaluate")
    parser.add_argument(
        "--cohort",
        type=Path,
        required=False,
        help="Path to a launch cohort.json (under <output>/.multiverse/launches/<id>/).",
    )
    parser.add_argument(
        "--image",
        default=None,
        help="Evaluation image tag (default: $MULTIVERSE_EVALUATION_IMAGE or "
        "multiverse-evaluate:latest); with --backend apptainer, a .sif path (default: "
        "$MULTIVERSE_EVALUATION_SIF, else multiverse-evaluate.sif in $MULTIVERSE_SIF_DIR "
        "or <state root>/sif).",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "docker", "apptainer", "host"],
        default="auto",
        help="Evaluation runtime (default: the Docker container when Docker answers, "
        "else the Apptainer SIF, else the host).",
    )
    parser.add_argument(
        "--all-members",
        action="store_true",
        help="Evaluate every cohort member, not just the ready ones (advanced; "
        "may fail on incomplete runs).",
    )
    parser.add_argument(
        "--force-build",
        action="store_true",
        help="Rebuild the evaluation image before running, even if it exists.",
    )
    parser.add_argument(
        "--no-build",
        action="store_true",
        help="Do not auto-build a missing image; fail with a build hint instead.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-evaluate members already recorded as 'done' instead of skipping "
        "them (evaluation is idempotent by default).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Run output directory: evaluate its latest launch (instead of --cohort).",
    )
    args = parser.parse_args(argv)

    from .evaluation.docker_runner import EvaluationError, run_cohort_evaluation

    if args.cohort is None:
        if args.output is None:
            parser.error("give --cohort or --output")
        from .app.evaluation import latest_cohort

        try:
            args.cohort = latest_cohort(args.output)
        except FileNotFoundError as exc:
            print(f"evaluate: {exc}", file=sys.stderr)
            return 2
    try:
        return run_cohort_evaluation(
            args.cohort,
            image=args.image,
            ready_members_only=not args.all_members,
            force=args.force,
            auto_build=not args.no_build,
            force_build=args.force_build,
            backend=args.backend,
        )
    except EvaluationError as exc:
        print(f"evaluate: {exc}", file=sys.stderr)
        return 2


def _build_mlflow_target(tracking_uri: Optional[str]):
    """Lazily construct a real MLflow target adapter.

    Tests exercise the failure path by pointing ``--bundle`` at an
    unreachable URI; the adapter itself is a thin wrapper over the ``mlflow``
    SDK's run/param/metric/artifact logging calls.

    Args:
        tracking_uri: Explicit tracking URI; falls back to
            ``MLFLOW_TRACKING_URI`` then :func:`default_mlflow_tracking_uri`.

    Returns:
        An MLflow target adapter implementing the projection target protocol.

    Raises:
        RuntimeError: If the ``mlflow`` package is not installed.
    """
    import os

    try:
        from multiverse.mlflow_sdk import import_mlflow

        import_mlflow()
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "the mlflow package is required for mlflow-sync; install multiverse"
        ) from exc

    mlflow = import_mlflow()

    from multiverse.ports import default_mlflow_tracking_uri

    uri = (
        tracking_uri
        or os.environ.get("MLFLOW_TRACKING_URI")
        or default_mlflow_tracking_uri()
    )

    # Defer to a thin adapter living alongside the projection module.
    class _RealAdapter:
        name = "mlflow"

        def __init__(self) -> None:
            mlflow.set_tracking_uri(uri)

        def create_run(self, *, experiment_name, run_name, tags):
            from multiverse.mlflow_sdk import ensure_experiment

            ensure_experiment(mlflow, experiment_name, uri)
            with mlflow.start_run(run_name=run_name, tags=dict(tags)) as run:
                self._current = run.info.run_id
            return self._current

        def log_params(self, *, run_id, params):
            with mlflow.start_run(run_id=run_id):
                mlflow.log_params(dict(params))

        def log_metrics(self, *, run_id, metrics):
            with mlflow.start_run(run_id=run_id):
                mlflow.log_metrics(dict(metrics))

        def log_artifact(self, *, run_id, path):
            with mlflow.start_run(run_id=run_id):
                mlflow.log_artifact(path)

        def set_terminal_status(self, *, run_id, status):
            client = mlflow.MlflowClient()
            client.set_terminated(run_id, status=status)

    return _RealAdapter()


# ---------------------------------------------------------------------------
# multiverse migrate-state-dir
# ---------------------------------------------------------------------------


def migrate_state_dir_main(argv: Optional[List[str]] = None) -> int:
    """Relocate a pre-M1 state directory (DB + store/) to the resolver's
    chosen location.

    The default behavior is a dry-run: report what *would* move. ``--apply``
    actually performs the move (using ``os.replace`` when the source and
    target live on the same filesystem; falling back to copy+remove
    otherwise). The DB is moved last so a failed copy mid-flight leaves
    the legacy install intact.
    """
    parser = argparse.ArgumentParser(prog="multiverse migrate-state-dir")
    parser.add_argument(
        "--from",
        dest="src",
        type=Path,
        default=None,
        help="Source legacy state root (default: auto-detected package directory).",
    )
    parser.add_argument(
        "--to",
        dest="dst",
        type=Path,
        default=None,
        help="Destination state root (default: M1 resolver output).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually move files (default is dry-run).",
    )
    args = parser.parse_args(argv)

    import shutil

    from .state_paths import REPO_ROOT_GUESS, find_legacy_db

    legacy_db = find_legacy_db()
    if args.src is None:
        if legacy_db is None:
            print(
                "migrate-state-dir: no legacy state detected. "
                "Specify --from explicitly if you need to migrate from elsewhere.",
                file=sys.stderr,
            )
            return 0
        src = legacy_db.parent
    else:
        src = args.src.expanduser().resolve()
    dst = (args.dst or _default_state_root()).expanduser().resolve()

    if src == dst:
        print(
            f"migrate-state-dir: source and destination are the same ({src!r}); nothing to do."
        )
        return 0

    src_db = src / "multiverse_state.db"
    src_store = src / "store"
    src_journal = src / "journal"

    plan: list[tuple[Path, Path, str]] = []
    if src_journal.is_dir():
        plan.append((src_journal, dst / "journal", "journal/"))
    if src_store.is_dir():
        plan.append((src_store, dst / "store", "store/"))
    if src_db.is_file():
        plan.append((src_db, dst / "multiverse_state.db", "multiverse_state.db"))

    if not plan:
        print(f"migrate-state-dir: nothing to migrate at {str(src)!r}.")
        return 0

    print(f"migrate-state-dir: {'APPLY' if args.apply else 'dry-run'}")
    print(f"  from: {str(src)!r}")
    print(f"  to:   {str(dst)!r}")
    for source, target, label in plan:
        existing = " (target exists)" if target.exists() else ""
        print(f"  - {label}: {str(source)!r} -> {str(target)!r}{existing}")

    if not args.apply:
        print("\nRe-run with --apply to perform the move.")
        return 0

    # Refuse to clobber a non-empty destination — the user must resolve.
    conflicts = [t for _, t, _ in plan if t.exists()]
    if conflicts:
        print(
            "migrate-state-dir: destination already has entries that would be "
            "overwritten:",
            file=sys.stderr,
        )
        for c in conflicts:
            print(f"  {str(c)!r}", file=sys.stderr)
        print(
            "Refusing to proceed. Remove or rename them, or pick a different --to.",
            file=sys.stderr,
        )
        return 2

    dst.mkdir(parents=True, exist_ok=True)
    # Move the DB last; a failure mid-flight in store/ leaves the legacy
    # install fully bootable.
    plan_ordered = sorted(plan, key=lambda item: item[2] == "multiverse_state.db")
    for source, target, label in plan_ordered:
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            source.rename(target)
        except OSError:
            # Cross-filesystem; fall back to copy + remove.
            if source.is_dir():
                shutil.copytree(source, target)
                shutil.rmtree(source)
            else:
                shutil.copy2(source, target)
                source.unlink()
        print(f"  moved {label}")

    # Drop a one-line breadcrumb at the old location so a confused user
    # can find their data.
    breadcrumb = src / "MIGRATED_TO_STATE_ROOT.txt"
    if not breadcrumb.exists() and src != REPO_ROOT_GUESS.parent:
        try:
            breadcrumb.write_text(
                f"multiverse state migrated to {str(dst)!r} by "
                "`multiverse migrate-state-dir --apply`.\n",
                encoding="utf-8",
            )
        except OSError:
            pass
    print(f"\nmigrate-state-dir: done. New state root: {str(dst)!r}")
    return 0


# ---------------------------------------------------------------------------
# Dispatch table for ``multiverse <cmd>``
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# multiverse build-sif
# ---------------------------------------------------------------------------


def _resolve_def_file(def_file_ref: str, manifest_path: Path):
    """Resolve a model.yaml ``apptainer.def_file`` to an existing path.

    Built-in manifests store repo-root-relative paths (e.g.
    ``store/models/pca/container/Singularity.def``), while user-authored ones
    may use manifest-dir-relative paths (e.g. ``Singularity.def``). Try the
    plausible bases and return the first that exists, or None.
    """
    from pathlib import Path as _Path

    from .state_paths import BUILTIN_STORE_DIR

    ref = _Path(def_file_ref)
    if ref.is_absolute():
        return ref if ref.is_file() else None

    # Built-in manifests store repo-root-relative def_file paths (e.g.
    # ``store/models/pca/container/Singularity.def``) that anchor at the source
    # store's repo root, NOT the runtime state store. Anchoring at the state
    # store broke def-file resolution whenever $MULTIVERSE_STATE_DIR was
    # external (issue #39).
    repo_root = BUILTIN_STORE_DIR.parent  # <repo>/store -> <repo>
    candidates = [
        _Path.cwd() / ref,  # repo-root-relative when run from checkout
        repo_root / ref,  # repo-root-relative, location-independent
        manifest_path.parent / ref,  # manifest-dir-relative
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def _catalog_digest_ref(state_root, slug, version, manifest):
    """``repo@sha256:...`` from the catalog's recorded image digest, if any."""
    from .catalog import CatalogLog

    rec = CatalogLog(state_root).state().models.get((slug, version))
    if rec is None or not rec.image_digest:
        return None
    image = rec.image or (manifest.runtime.image if manifest.runtime else "")
    repo = image.split("@", 1)[0]
    if ":" in repo.rsplit("/", 1)[-1]:
        repo = repo.rsplit(":", 1)[0]
    return f"{repo}@{rec.image_digest}"


def _sif_from_digest(slug, version, digest_ref, state_root) -> int:
    """ADR 0002: the SIF is derived from the pinned OCI digest (pull by digest
    into the content-addressed cache) and recorded with derivation evidence."""
    from .apptainer.images import ImageResolutionError, materialize_sif, parse_pinned
    from .catalog import CatalogLog
    from .catalog.register import bind_sif

    if not digest_ref or parse_pinned(digest_ref) is None:
        print(f"error: --from-digest must be name@sha256:<digest>, got {digest_ref!r}",
              file=sys.stderr)
        return 1
    import shutil as _shutil

    binary = _shutil.which("apptainer") or _shutil.which("singularity")
    if binary is None:
        print("error: 'apptainer' (or 'singularity') not found on PATH", file=sys.stderr)
        return 1
    try:
        sif = materialize_sif(digest_ref, state_root=state_root, binary=binary)
    except ImageResolutionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not bind_sif(CatalogLog(state_root), slug, version, str(sif.path), degraded=False,
                    image_digest=sif.source_digest):
        print(f"note: {slug}@{version} is not in the catalog; SIF not recorded "
              "(register the model first)", file=sys.stderr)
    print(f"SIF {sif.path}\n  built_from {sif.source_digest}\n  sif sha256 {sif.sif_sha256} (runtime witness)")
    return 0


def _sif_build_env(state_root: Path, build_cmd: List[str]):
    """Environment and working directory for ``apptainer build``.

    * The image cache defaults to ``$HOME/.apptainer``, which overflows the
      small home quotas of HPC sites (CUDA bases are several GB): when neither
      ``APPTAINER_CACHEDIR`` nor ``SINGULARITY_CACHEDIR`` is set, use
      ``<state root>/cache/apptainer``.
    * A definition file's ``%files`` paths are relative to the checkout that
      holds it (``store/models/<slug>/...``, ``multiverse/``), so build from
      that checkout, whatever directory the caller (e.g. the GUI) runs in.
    """
    env = dict(os.environ)
    if not (env.get("APPTAINER_CACHEDIR") or env.get("SINGULARITY_CACHEDIR")):
        cache = Path(state_root) / "cache" / "apptainer"
        cache.mkdir(parents=True, exist_ok=True)
        env["APPTAINER_CACHEDIR"] = str(cache)
        print(f"note: APPTAINER_CACHEDIR not set; caching images in {cache}")
    cwd = None
    src = Path(str(build_cmd[-1]))
    if src.suffix == ".def" and src.is_file():
        cwd = next((str(d) for d in src.resolve().parents if (d / "pyproject.toml").is_file()),
                   None)
    return env, cwd


def build_sif_main(argv=None):
    """Build an Apptainer SIF from a model's Dockerfile or Singularity.def.

    Resolves the build method from ``apptainer.build_from`` when declared,
    otherwise preferring a Singularity.def over the Docker daemon, streams the
    ``apptainer build`` output, then records the resulting ``sif_path`` in
    the asset registry — registering the model from its manifest first if it
    is not yet present, so the path lands on a real row.

    Args:
        argv: CLI arguments (defaults to ``sys.argv`` via argparse).

    Returns:
        Process exit code: 0 on a successful build that recorded the SIF
        path, the apptainer exit code on a build failure, or 1 on a
        preflight/registration failure.
    """
    import argparse
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    parser = argparse.ArgumentParser(prog="multiverse build-sif")
    parser.add_argument("--slug", required=True, help="Model slug (e.g. pca)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write the .sif file (default: <state-root>/sif/)",
    )
    parser.add_argument(
        "--method",
        choices=["oci-digest", "docker-daemon", "def-file"],
        default=None,
        help=(
            "Build method. Defaults to oci-digest (pull from the pinned image digest, "
            "ADR 0002) when a digest is known, else apptainer.build_from, then def-file, "
            "then docker-daemon (both degraded: no derivation evidence)."
        ),
    )
    parser.add_argument(
        "--from-digest",
        default=None,
        help="Pinned OCI reference to derive the SIF from: name@sha256:<digest>.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing .sif file",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Path to model.yaml (overrides slug-based lookup)",
    )
    parser.add_argument(
        "--state-root",
        type=Path,
        default=None,
    )
    args = parser.parse_args(argv)

    from .catalog import CatalogLog
    from .catalog.register import bind_sif
    from .models_ingest import load_model_manifest, resolve_model_manifest_path
    from .state_paths import resolve_state_root

    state_root = args.state_root or resolve_state_root()

    if args.manifest:
        manifest_path = args.manifest
    else:
        manifest_path = resolve_model_manifest_path(slug=args.slug)

    try:
        manifest = load_model_manifest(str(manifest_path))
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: could not load model manifest: {exc}", file=sys.stderr)
        return 1

    version = manifest.version
    sif_filename = f"{args.slug}-{version}.sif"

    # Absolute: the build may run from the def file's checkout (_sif_build_env).
    state_root = Path(state_root).expanduser().resolve()
    # SIFs are GBs each: $MULTIVERSE_SIF_DIR moves them off a small quota
    # (e.g. to scratch) for every build, the GUI's included.
    output_dir = Path(args.output_dir or os.environ.get("MULTIVERSE_SIF_DIR")
                      or (state_root / "sif")).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / sif_filename

    digest_ref = args.from_digest or _catalog_digest_ref(state_root, args.slug, version, manifest)
    if args.method == "oci-digest" or (args.method is None and digest_ref):
        return _sif_from_digest(args.slug, version, digest_ref, state_root)

    method = args.method
    if method is None:
        declared = manifest.apptainer.build_from if manifest.apptainer else None
        if declared in {"def_file", "def-file"}:
            method = "def-file"
        elif declared in {"dockerfile", "docker-daemon"}:
            method = "docker-daemon"
        elif manifest.apptainer and manifest.apptainer.def_file:
            method = "def-file"
        elif manifest.build and manifest.build.dockerfile:
            method = "docker-daemon"
        else:
            print(
                "error: cannot determine build method; specify --method docker-daemon or --method def-file",
                file=sys.stderr,
            )
            return 1

    # --- Preflight checks ---
    apptainer_bin = shutil.which("apptainer") or shutil.which("singularity")
    if apptainer_bin is None:
        print(
            "error: 'apptainer' (or 'singularity') not found on PATH; install Apptainer first",
            file=sys.stderr,
        )
        return 1

    if output_path.exists() and not args.force:
        print(
            f"error: output file already exists: {output_path}; use --force to overwrite",
            file=sys.stderr,
        )
        return 1

    # --force also passes through to `apptainer build --force` (and removes any
    # stale output first) so the overwrite actually happens — bypassing the
    # preflight check alone is not enough, since Apptainer refuses an existing
    # target by default.
    build_prefix = [apptainer_bin, "build"]
    if args.force:
        build_prefix.append("--force")
        try:
            output_path.unlink(missing_ok=True)
        except OSError as exc:
            print(
                f"error: could not remove existing output {output_path}: {exc}",
                file=sys.stderr,
            )
            return 1

    if method == "docker-daemon":
        if manifest.runtime is None:
            print(
                "error: --method docker-daemon requires 'runtime.image' in model.yaml",
                file=sys.stderr,
            )
            return 1
        image_ref = manifest.runtime.image
        check = subprocess.run(
            ["docker", "image", "inspect", image_ref],
            capture_output=True,
            text=True,
        )
        if check.returncode != 0:
            print(
                f"error: Docker image '{image_ref}' not found locally; build it first with 'make build-{args.slug}'",
                file=sys.stderr,
            )
            return 1
        build_cmd = [*build_prefix, str(output_path), f"docker-daemon://{image_ref}"]

    elif method == "def-file":
        if manifest.apptainer is None or not manifest.apptainer.def_file:
            print(
                "error: --method def-file requires 'apptainer.def_file' in model.yaml",
                file=sys.stderr,
            )
            return 1
        def_file = _resolve_def_file(manifest.apptainer.def_file, Path(manifest_path))
        if def_file is None:
            print(
                "error: Singularity.def not found for "
                f"'{manifest.apptainer.def_file}' (tried manifest dir, repo root, and cwd)",
                file=sys.stderr,
            )
            return 1
        build_cmd = [*build_prefix, str(output_path), str(def_file)]
    else:
        print(f"error: unknown method {method!r}", file=sys.stderr)
        return 1

    print(f"Building SIF: {' '.join(str(c) for c in build_cmd)}")
    env, cwd = _sif_build_env(Path(state_root), build_cmd)

    # --- Stream apptainer build output ---
    proc = subprocess.Popen(
        build_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        cwd=cwd,
    )
    for line in proc.stdout:
        print(line, end="", flush=True)
    proc.wait()

    if proc.returncode != 0:
        print(
            f"error: apptainer build exited with code {proc.returncode}",
            file=sys.stderr,
        )
        return proc.returncode

    print(f"SIF built: {output_path}")

    # --- Record the SIF in the catalog (degraded: built by path, no built_from) ---
    # If the model is not yet registered, register it from the manifest first
    # (idempotent) so the binding lands on a real record.
    def _bind() -> bool:
        return bind_sif(CatalogLog(state_root), args.slug, version, str(output_path),
                        degraded=True)

    updated = _bind()
    if not updated:
        from .models_ingest import register_model_from_manifest

        print(
            f"model '{args.slug}' version '{version}' not yet registered; "
            "registering from manifest before recording sif_path.",
            file=sys.stderr,
        )
        try:
            register_model_from_manifest(str(manifest_path), state_root=state_root)
        except Exception as exc:
            print(
                f"error: could not register model '{args.slug}' to record the SIF path: {exc}",
                file=sys.stderr,
            )
            return 1
        updated = _bind()

    if updated:
        print(f"Recorded sif_path in the catalog: {output_path}")
        print(
            f"note: built with --method {method}: this SIF has no derivation evidence "
            "(no built_from), so it runs degraded and strict mode refuses it. Derive it "
            "from the pinned image instead: --from-digest <name>@sha256:<digest> (ADR 0002).",
            file=sys.stderr,
        )
    else:
        print(
            f"error: failed to record sif_path for model '{args.slug}' version '{version}'.",
            file=sys.stderr,
        )
        return 1

    return 0


COMMANDS = {
    "doctor": doctor_main,
    "rebuild-index": rebuild_index_main,
    "gc": gc_main,
    "mlflow-sync": mlflow_sync_main,
    "evaluate": evaluate_main,
    "migrate-state-dir": migrate_state_dir_main,
    "run": lambda argv: _new_cli("run_main", argv),
    "build-sif": build_sif_main,
    "manifest": lambda argv: _new_cli("manifest_main", argv),
    "migrate": lambda argv: _new_cli("migrate_main", argv),
    "daemon": lambda argv: _new_cli("daemon_main", argv),
    "runs": lambda argv: _new_cli("runs_main", argv),
    "run-local": lambda argv: _new_cli("run_local_main", argv),
    "hpc": lambda argv: _new_cli("hpc_main", argv),
    "catalog": lambda argv: _new_cli("catalog_main", argv),
    "verify": lambda argv: _new_cli("verify_main", argv),
    "bundle": lambda argv: _new_cli("bundle_main", argv),
    "dev": lambda argv: _new_cli("dev_main", argv),
    "report": lambda argv: _new_cli("report_main", argv),
    "wrap": lambda argv: _new_cli("wrap_main", argv),
}


def _new_cli(handler: str, argv: List[str]) -> int:
    """Dispatch into the new command tree (multiverse.cli) lazily."""
    from .cli import commands

    return getattr(commands, handler)(argv)

RUNNER_COMMANDS = {
    "register-dataset",
    "preprocess-dataset",
    "register-model",
    "init-db",
    "models",
}


def _runner_cli_main(cmd: str, argv: List[str]) -> int:
    """Run a registration command (multiverse.registration_cli), loaded lazily."""
    from . import registration_cli

    try:
        return int(registration_cli.main([cmd, *argv]) or 0)
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        return int(code) if isinstance(code, int) else 1


# APP-LAYER-REDESIGN §4.1: new noun-verb names. Values are the current
# implementation (legacy runner verb or first-class command).
NEW_TREE = {
    ("data", "register"): "register-dataset",
    ("data", "preprocess"): "preprocess-dataset",
    ("model", "register"): "register-model",
    ("model", "build"): ("models", "build"),
    ("model", "build-sif"): "build-sif",
    ("model", "wrap"): "wrap",
    ("maintain", "gc"): "gc",
    ("maintain", "rebuild-index"): "rebuild-index",
    ("maintain", "mlflow-sync"): "mlflow-sync",
    ("eval",): "evaluate",
    ("init",): "init-db",
}

# Old name -> new name, announced for one release before removal.
DEPRECATED = {
    "register-dataset": "data register",
    "preprocess-dataset": "data preprocess",
    "register-model": "model register",
    "build-sif": "model build-sif",
    "gc": "maintain gc",
    "rebuild-index": "maintain rebuild-index",
    "mlflow-sync": "maintain mlflow-sync",
    "evaluate": "eval",
    "init-db": "init",
}

# Removed commands -> what to use instead (printed, exit 2; never silently dropped).
REMOVED = {
    "migrate-asset-registry": ("the catalog event log is the only registry; import "
                               "legacy registries with `multiverse migrate [--dry-run]`"),
    "slurm-submit": ("Slurm runs go through frozen jobs: "
                     "`multiverse hpc submit MANIFEST --workdir DIR --scheduler slurm`"),
}


def _fingerprint_after_registration(argv: List[str]) -> None:
    """R6: a newly registered dataset is fingerprinted straight away, so it is
    strict-acceptable (``--no-fingerprint`` skips the hashing)."""
    from .app.services import CatalogService
    from .state_paths import resolve_state_root

    slug = None
    if "--slug" in argv[:-1]:
        slug = argv[argv.index("--slug") + 1]
    elif "--manifest" in argv[:-1]:
        slug = Path(argv[argv.index("--manifest") + 1]).resolve().parent.name
    if slug:
        for r in CatalogService(resolve_state_root()).fingerprint([slug]):
            if "error" in r:
                print(f"note: not fingerprinted ({r['error']}); run `multiverse catalog "
                      "fingerprint` once the processed file exists", file=sys.stderr)
            else:
                print(f"catalog: {r['slug']} content {r['digest']} n_obs={r['n_obs']}")


def _resolve_new_tree(argv: List[str]) -> Optional[List[str]]:
    """Map ``data register ...`` etc. onto the implementing command's argv."""
    for key, target in NEW_TREE.items():
        if tuple(argv[: len(key)]) == key:
            rest = argv[len(key):]
            return [*target, *rest] if isinstance(target, tuple) else [target, *rest]
    return None


def main(argv: Optional[List[str]] = None) -> int:
    """Top-level entry point for the canonical ``multiverse`` command.

    Dispatches the first argument to a first-class command handler or, for
    registration verbs, delegates to :mod:`multiverse.registration_cli`.

    Args:
        argv: Argument vector (defaults to ``sys.argv[1:]``).

    Returns:
        The handler's exit code; 2 for an unknown command or bare ``--help``
        with no other args, 0 for ``--help`` given as the sole argument.
    """
    argv = list(argv if argv is not None else sys.argv[1:])
    if not argv or argv[0] in {"-h", "--help"}:
        _print_usage()
        return 0 if argv else 2
    mapped = _resolve_new_tree(argv)
    if mapped is not None:
        argv = mapped
    elif argv[0] in DEPRECATED or argv[:2] == ["models", "register"]:
        new = DEPRECATED.get(argv[0], "model register")
        print(f"note: `multiverse {' '.join(argv[:2]) if argv[0] == 'models' else argv[0]}` "
              f"is deprecated; use `multiverse {new}` (old name removed next release)",
              file=sys.stderr)
    cmd = argv.pop(0)
    handler = COMMANDS.get(cmd)
    if handler is not None:
        return handler(argv)
    if cmd in REMOVED:
        print(f"error: `multiverse {cmd}` was removed in 0.3.0; {REMOVED[cmd]}", file=sys.stderr)
        return 2
    if cmd in RUNNER_COMMANDS:
        fingerprint = "--no-fingerprint" not in argv
        argv = [a for a in argv if a != "--no-fingerprint"]
        rc = _runner_cli_main(cmd, argv)
        if rc == 0 and cmd == "register-dataset" and fingerprint:
            _fingerprint_after_registration(argv)
        return rc
    print(f"unknown command: {cmd}", file=sys.stderr)
    _print_usage()
    return 2


def _print_usage() -> None:
    """Print the top-level ``multiverse`` command listing to stderr."""
    print(
        "usage: multiverse <command> [options]\n"
        "\n"
        "new names: data register|preprocess, model register|build|build-sif|wrap,\n"
        "           maintain gc|rebuild-index|mlflow-sync, eval, init\n"
        "           (the older names below still work for one release)\n"
        "\n"
        "commands:\n"
        "  run             execute a benchmark through the mvd kernel (Slurm: see `hpc`)\n"
        "  register-dataset register a dataset manifest\n"
        "  register-model  register a model manifest\n"
        "  models          model registry/build commands\n"
        "  init-db         initialize local registry/index state\n"
        "  doctor          run diagnostics; --repair-health-probes invokes sweeper\n"
        "  rebuild-index   rebuild the SQLite index from journal + artifacts\n"
        "  gc              dry-run by default; --apply to delete (Tier-2 gates)\n"
        "  mlflow-sync     push an artifact bundle into MLflow\n"
        "  evaluate        run cohort evaluation in the multiverse-evaluate container\n"
        "  migrate-state-dir  move a pre-M1 state directory to the resolver location\n"
        "  build-sif       build an Apptainer SIF from a model's Dockerfile or Singularity.def\n"
        "  manifest        convert v1 manifests to v2; plan (dry-run) a v2 manifest\n"
        "  migrate         import legacy registries into the catalog event log\n"
        "  daemon          start|status the long-lived kernel daemon\n"
        "  runs            submit|list|show|cancel|hide runs via the daemon\n"
        "  run-local       execute one frozen job in this allocation (HPC reference path)\n"
        "  hpc             submit|collect frozen jobs via local/slurm schedulers\n"
        "  catalog         list|verify|fingerprint the catalog binding log\n"
        "  verify          check a bundle: integrity, identity grades, claim boundary\n"
        "  bundle          export|import self-contained, verifiable bundles\n"
        "  dev             check a model directory against contract v2 (no kernel)\n"
        "  report          comparison tables (n=1 stamped) with CSV / LaTeX export",
        file=sys.stderr,
    )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
