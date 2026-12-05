"""``multiverse manifest …`` and ``multiverse migrate``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from ..app.services import MigrationService, PlanService, kernel_root, state_root_or_default


def manifest_main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="multiverse manifest")
    sub = parser.add_subparsers(dest="cmd", required=True)
    conv = sub.add_parser("convert", help="convert a v1 manifest to schema_version 2")
    conv.add_argument("manifest", type=Path)
    conv.add_argument("-o", "--output", type=Path, help="write here instead of stdout")
    tpl = sub.add_parser("template", help="print a commented v2 manifest for a task type")
    tpl.add_argument("--task", default="embedding")
    plan = sub.add_parser("plan", help="validate a v2 manifest and print the dry-run plan")
    plan.add_argument("manifest", type=Path)
    plan.add_argument("--backend", choices=["docker", "apptainer", "slurm"])
    plan.add_argument("--state-root", type=Path)
    args = parser.parse_args(argv)

    if args.cmd == "template":
        from ..app.manifest import TEMPLATES

        if args.task not in TEMPLATES:
            print(f"unknown task {args.task!r}; available: {', '.join(TEMPLATES)}", file=sys.stderr)
            return 2
        sys.stdout.write(TEMPLATES[args.task])
        return 0
    text = args.manifest.read_text(encoding="utf-8")
    if args.cmd == "convert":
        v2, notes = PlanService.convert(text)
        for note in notes:
            print(f"note: {note}", file=sys.stderr)
        if args.output:
            args.output.write_text(v2, encoding="utf-8")
            print(f"wrote {args.output}", file=sys.stderr)
        else:
            sys.stdout.write(v2)
        return 0
    report, ok = PlanService.for_state_root(args.state_root).dry_run(text, backend=args.backend)
    print(report, file=sys.stdout if ok else sys.stderr)
    return 0 if ok else 2


def migrate_main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="multiverse migrate",
        description="Import both legacy registries into the catalog event log (idempotent).",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--state-root", type=Path)
    parser.add_argument("--legacy-state-db", type=Path,
                        help="path to multiverse_state.db (default: <state-root>/multiverse_state.db)")
    parser.add_argument("--legacy-asset-db", type=Path,
                        help="path to asset_registry.db (default: <state-root>/asset_registry.db)")
    args = parser.parse_args(argv)
    service = MigrationService(state_root_or_default(args.state_root))
    result = service.import_registries(dry_run=args.dry_run, legacy_state_db=args.legacy_state_db,
                                       legacy_asset_db=args.legacy_asset_db)
    runs = service.import_runs(dry_run=args.dry_run, legacy_state_db=args.legacy_state_db)
    for c in result.conflicts:
        print(f"conflict: {c}", file=sys.stderr)
    verb = "would append" if result.dry_run else "appended"
    for a in result.appended:
        print(f"{verb}: {a}")
    print(f"{len(result.appended)} event(s) {verb}; {len(result.conflicts)} conflict(s)")
    n = runs["would_import"] if args.dry_run else runs["imported"]
    print(f"legacy runs: {n} {'would be ' if args.dry_run else ''}imported as legacy_import "
          f"({runs['already']} already imported); see them with `multiverse runs list`")
    return 0


def daemon_main(argv: Optional[List[str]] = None) -> int:
    import asyncio

    from ..app import daemon

    parser = argparse.ArgumentParser(prog="multiverse daemon")
    sub = parser.add_subparsers(dest="cmd", required=True)
    start = sub.add_parser("start", help="run the kernel daemon in the foreground")
    start.add_argument("--backend", choices=["docker", "apptainer"], default="docker")
    start.add_argument("--accept-degraded", action="store_true")
    status = sub.add_parser("status", help="ping the daemon")
    for p in (start, status):
        p.add_argument("--state-root", type=Path)
    args = parser.parse_args(argv)
    root = state_root_or_default(args.state_root)
    if args.cmd == "start":
        print(f"multiverse daemon: {args.backend} kernel on {daemon.socket_path(kernel_root(root))}",
              file=sys.stderr)
        async def serve() -> None:
            import signal

            stop = asyncio.Event()
            # SIGTERM (e.g. the GUI's "Stop daemon") stops as cleanly as Ctrl-C.
            asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stop.set)
            await daemon.serve(kernel_root(root), backend=args.backend,
                               accept_degraded=args.accept_degraded, stop=stop)

        try:
            asyncio.run(serve())
        except KeyboardInterrupt:
            pass
        except daemon.DaemonRunning as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        return 0

    async def ping() -> dict:
        client = await daemon.connect(kernel_root(root))
        try:
            return await client.health()
        finally:
            await client.close()

    try:
        health = asyncio.run(ping())
    except ConnectionError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(health)
    print(f"backend: {daemon.served_backend(kernel_root(root)) or 'unknown'}")
    return 0


def runs_main(argv: Optional[List[str]] = None) -> int:
    import asyncio
    import json

    from ..app import daemon
    from ..app.runs import RunService, RunServiceError

    parser = argparse.ArgumentParser(prog="multiverse runs")
    sub = parser.add_subparsers(dest="cmd", required=True)
    submit = sub.add_parser("submit", help="plan a v2 manifest and submit it to the daemon")
    submit.add_argument("manifest", type=Path)
    submit.add_argument("--strict", action="store_true")
    submit.add_argument("--skip-completed", action="store_true",
                        help="skip jobs whose SPEC-01 job id already promoted")
    submit.add_argument("--backend", choices=["docker", "apptainer"],
                        help="overrides the manifest's backend (the daemon must serve it)")
    lst = sub.add_parser("list")
    lst.add_argument("--state")
    lst.add_argument("--all", action="store_true", help="include hidden runs")
    for name in ("show", "cancel", "hide"):
        p = sub.add_parser(name)
        p.add_argument("attempt")
        if name == "hide":
            p.add_argument("--reason")
    for p in sub.choices.values():
        p.add_argument("--state-root", type=Path)
    args = parser.parse_args(argv)
    root = state_root_or_default(args.state_root)

    if args.cmd == "list":
        for r in RunService(None, kernel_root(root)).list(state=args.state, include_hidden=args.all):
            print(f"{r['physical_attempt_id']}  {r['primary_state']:<18} {r.get('artifact_dir') or ''}")
        return 0

    async def go() -> int:
        client = await daemon.connect(kernel_root(root))
        svc = RunService(client, kernel_root(root))
        try:
            if args.cmd == "submit":
                text = args.manifest.read_text(encoding="utf-8")
                plan, errors = PlanService.for_state_root(root).plan_text(text, backend=args.backend)
                if plan is None or errors:
                    for e in errors:
                        print(f"error: {e.field}: {e.message} ({e.code})", file=sys.stderr)
                    return 2
                from dataclasses import replace as _replace

                sweep_plan = plan
                plan = _replace(plan, jobs=tuple(j for j in plan.jobs if not j.sweep))
                if args.skip_completed and svc.hidden_reruns(plan):
                    print(f"note: {svc.hidden_reruns(plan)} job(s) rerun despite a hidden "
                          "successful result", file=sys.stderr)
                if plan.jobs:
                    for attempt in await svc.submit_plan(plan, strict=args.strict,
                                                         manifest_text=text,
                                                         skip_completed=args.skip_completed):
                        print(attempt)
                state["sweep_plan"], state["text"] = sweep_plan, text
            elif args.cmd == "show":
                from ..app.triage import triage

                snap = await svc.show(args.attempt)
                print(json.dumps(snap, indent=2, sort_keys=True))
                t = triage(snap)
                if t is not None:
                    print(f"\ntriage: {t.render()}")
            elif args.cmd == "cancel":
                await svc.cancel(args.attempt)
            elif args.cmd == "hide":
                await svc.hide(args.attempt, reason=args.reason)
            return 0
        finally:
            await client.close()

    state: dict = {}
    try:
        rc = asyncio.run(go())
        sweep_plan = state.get("sweep_plan")
        if rc == 0 and sweep_plan is not None and any(j.sweep for j in sweep_plan.jobs):
            from ..app.sweeps import run_sweeps_via_daemon

            print("driving sweep(s): trials run in the daemon; interrupting this resumes "
                  "later (Optuna storage)", file=sys.stderr)
            for best in run_sweeps_via_daemon(sweep_plan, connect=lambda: daemon.connect(kernel_root(root)),
                                              state_root=kernel_root(root), strict=args.strict,
                                              manifest_text=state["text"]):
                print(f"[sweep] {best['job']}: best {best['best_value']} {best['best_params']}")
        return rc
    except ConnectionError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except RunServiceError as exc:
        print(f"error: {exc} ({exc.code})", file=sys.stderr)
        return 2


def run_local_main(argv: Optional[List[str]] = None) -> int:
    """``multiverse run-local FROZEN`` — the in-allocation reference path."""
    import json

    from ..app.frozen import run_local

    parser = argparse.ArgumentParser(
        prog="multiverse run-local",
        description="Execute one frozen job (no resolution decisions) under local Apptainer.",
    )
    parser.add_argument("frozen", type=Path)
    parser.add_argument("--state-root", type=Path, required=True)
    parser.add_argument("--apptainer", default="apptainer", help="apptainer binary")
    parser.add_argument("--stage-dir", type=Path, help="node-local scratch to stage the SIF into")
    parser.add_argument("--result", type=Path, help="write the run snapshot here as JSON")
    args = parser.parse_args(argv)
    snap = run_local(args.frozen, state_root=args.state_root, binary=args.apptainer,
                     stage_dir=args.stage_dir)
    if args.result:
        args.result.write_text(json.dumps(snap, indent=2, sort_keys=True, default=str))
    print(f"{snap['physical_attempt_id']} {snap['primary_state']} {snap.get('artifact_dir') or ''}")
    return 0 if snap["primary_state"] == "ARTIFACT_SUCCESS" else 1


def hpc_main(argv: Optional[List[str]] = None) -> int:
    """``multiverse hpc submit|collect`` — scheduled runs from frozen jobs."""
    import json

    from ..app import hpc

    parser = argparse.ArgumentParser(prog="multiverse hpc")
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit", help="freeze each job on this host and submit it")
    s.add_argument("manifest", type=Path)
    s.add_argument("--workdir", type=Path, required=True, help="shared-filesystem directory")
    s.add_argument("--scheduler", choices=sorted(hpc.ADAPTERS), default="slurm")
    s.add_argument("--accept-degraded", action="store_true")
    s.add_argument("--apptainer", default="apptainer")
    s.add_argument("--stage-dir", help="node-local scratch, e.g. '$TMPDIR'")
    s.add_argument("--state-root", type=Path)
    s.add_argument("--experimental", action="store_true",
                   help="ignored: no longer needed (gate lifted in 0.3.0)")
    for flag in ("partition", "account", "qos"):
        s.add_argument(f"--{flag}")
    s.add_argument("--clusters", help="Slurm -M/--clusters (multi-cluster sites, e.g. VSC 'wice')")
    for flag in ("time-minutes", "mem-gb", "gpus"):
        s.add_argument(f"--{flag}", type=int)
    s.add_argument("--cpus-per-task", type=int, default=1)
    s.add_argument("--max-inflight", type=int, default=100,
                   help="dispatch budget: jobs submitted and not yet collected")
    c = sub.add_parser("collect", help="report results of a submitted workdir")
    c.add_argument("--workdir", type=Path, required=True)
    args = parser.parse_args(argv)

    args.workdir = args.workdir.expanduser().resolve()  # batch scripts `cd` into it
    if args.cmd == "collect":
        rows = hpc.collect_all(args.workdir)
        for r in rows:
            snap = r.get("snapshot") or {}
            status = r.get("pending") or snap.get("primary_state", "NO_RESULT")
            extra = f" [{r['disagreement']}]" if r.get("disagreement") else ""
            print(f"{r['handle']['id']} {status} {snap.get('artifact_dir') or ''}{extra}")
        return 0 if all(r.get("succeeded") for r in rows) else 1

    if args.experimental:
        print("note: --experimental is no longer needed (the Slurm path passed the "
              "equivalence check, ADR 0004 Q7) and is ignored", file=sys.stderr)
    root = state_root_or_default(args.state_root)
    text = args.manifest.read_text(encoding="utf-8")
    from ..app import run_cmd

    # v1 manifests convert in memory, as `multiverse run` does (the previous
    # runner's `--backend slurm` took them).
    plan, notes, errors = run_cmd.plan_text(text, catalog_root=root, backend="apptainer",
                                            seed=None)
    for n in notes:
        print(f"note: {n}", file=sys.stderr)
    if plan is None or errors:
        for e in errors:
            print(f"error: {e}", file=sys.stderr)
        return 2
    from ..app.preflight import blockers, without

    blocked = blockers(plan)
    for name, why in blocked.items():
        print(f"skipped {name}: {why}", file=sys.stderr)
    plan = without(plan, blocked)
    if not plan.jobs:
        print("error: pre-flight refused every job; nothing to submit", file=sys.stderr)
        return 2
    # The manifest may opt into degraded nouns (v2 `accept_degraded`, v1
    # `globals.accept_degraded`), as the previous Slurm route allowed.
    import yaml

    raw = yaml.safe_load(text) or {}
    manifest_accepts = bool(raw.get("accept_degraded") if raw.get("schema_version") == 2
                            else (raw.get("globals") or {}).get("accept_degraded"))
    args.accept_degraded = args.accept_degraded or manifest_accepts
    resources = hpc.ResourceSpec(partition=args.partition, account=args.account, qos=args.qos,
                             clusters=args.clusters,
                             time_minutes=args.time_minutes, mem_gb=args.mem_gb,
                             cpus_per_task=args.cpus_per_task, gpus=args.gpus or 0)
    from dataclasses import replace as _replace

    adapter = hpc.adapter_for(args.scheduler)
    kw = dict(login_state=root, accept_degraded=args.accept_degraded, resources=resources,
              binary=args.apptainer, stage_dir=args.stage_dir, manifest_text=text,
              max_inflight=args.max_inflight)
    plain = _replace(plan, jobs=tuple(j for j in plan.jobs if not j.sweep))
    hpc.record_workdir(root, args.workdir)  # the GUI's Slurm jobs view lists it
    try:
        handles = (hpc.submit_plan(plain, adapter=adapter, workdir=args.workdir, **kw)
                   if plain.jobs else [])
        if plain.jobs:
            try:
                launch = hpc.record_cohort(plain, args.workdir, text)
                if launch:
                    print(f"note: launch {launch} recorded in {args.workdir}; evaluate it with "
                          f"`multiverse eval --output {args.workdir}` after `hpc collect`",
                          file=sys.stderr)
            except OSError as exc:  # the jobs are submitted; only evaluation needs this
                print(f"warning: launch cohort not written: {exc}", file=sys.stderr)
        print(json.dumps([h.id for h in handles]))
        if any(j.sweep for j in plan.jobs):
            print("driving sweep(s) from this host: one scheduled job per trial; "
                  "interrupt and re-run the same command to resume", file=sys.stderr)
            for best in hpc.run_sweeps_scheduled(plan, adapter=adapter, workdir=args.workdir,
                                                 **kw):
                print(f"[sweep] {best['job']}: best {best['best_value']} {best['best_params']}")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def run_main(argv: Optional[List[str]] = None) -> int:
    """``multiverse run`` for v2 manifests, and ``--dry-run`` for any manifest."""
    from ..app import run_cmd
    from ..app.plan import dry_run_report

    parser = argparse.ArgumentParser(prog="multiverse run")
    parser.add_argument("--manifest", type=Path,
                        help="v1 or v2 run manifest (omit: every compatible pair in the catalog)")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--backend", choices=["docker", "apptainer", "slurm"])
    parser.add_argument("--seed", type=int, help="overrides the manifest's global_seed")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--accept-degraded", action="store_true",
                        help="default for docker runs; kept for compatibility")
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--failed-only", action="store_true",
                        help="re-run only jobs whose previous attempts all failed")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--state-root", type=Path, help="catalog state root")
    for legacy in ("--evaluate", "--simple", "--no-build", "--experimental", "--old-runner"):
        parser.add_argument(legacy, action="store_true")
    parser.add_argument("--validators")
    args = parser.parse_args(argv)

    if args.old_runner:
        print("error: --old-runner was removed in 0.3.0 (ADR 0004 Q7: the Slurm equivalence "
              "check passed); runs use the kernel path, Slurm runs use `multiverse hpc submit`",
              file=sys.stderr)
        return 2
    try:
        text = args.manifest.read_text(encoding="utf-8") if args.manifest else None
    except OSError as exc:
        print(f"error: cannot read manifest: {exc}", file=sys.stderr)
        return 2
    if text is not None and not run_cmd.is_v2(text) and not args.dry_run and run_cmd.is_mapping(text):
        print("note: v1 manifest runs on the kernel path (converted in memory)", file=sys.stderr)
    plan, notes, errors = run_cmd.plan_text(
        text, catalog_root=state_root_or_default(args.state_root),
        backend=args.backend, seed=args.seed)
    for n in notes:
        print(f"note: {n}", file=sys.stderr)
    if plan is None or errors:
        print("Manifest validation failed:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 2
    from ..app.preflight import blockers, without

    blocked = blockers(plan)
    if args.dry_run:
        from ..app.appraiser import appraise, default_indexes

        print(dry_run_report(plan))
        for name, why in blocked.items():
            print(f"pre-flight: {name} will be skipped — {why}")
        root = state_root_or_default(args.state_root)
        print("\n" + appraise(plan, default_indexes(args.output, kernel_root(root))))
        return 0
    if not args.output:
        print("--output is required", file=sys.stderr)
        return 2
    if args.evaluate:
        # The legacy flag was accepted but never evaluated anything; say so.
        print("note: --evaluate has never run evaluation; use `multiverse evaluate --cohort`",
              file=sys.stderr)
    problems = run_cmd.unsupported(plan, flags={})
    if problems:
        for p in problems:
            print(f"error: {p}", file=sys.stderr)
        return 2
    for name, why in blocked.items():
        print(f"skipped {name}: {why}", file=sys.stderr)
    plan = without(plan, blocked)
    if not plan.jobs:
        print("error: pre-flight refused every job; nothing to run", file=sys.stderr)
        return 2
    if args.simple:
        plan = run_cmd.as_simple_profile(plan, validators=args.validators)
    from ..app.preflight import ensure_images, label_warnings

    for w in label_warnings(plan):
        print(f"warning: {w}", file=sys.stderr)
    if not args.no_build:
        failures = ensure_images(plan)
        if failures:
            print("Auto-build of model images failed:", file=sys.stderr)
            for slug, msg in failures:
                print(f"  - {slug}: {msg}", file=sys.stderr)
            return 2
    try:
        outcome = run_cmd.execute(plan, output=args.output, strict=args.strict,
                                  # manifest-less runs skip finished pairs, as before
                                  skip_completed=args.skip_completed or text is None,
                                  manifest_text=text or "", failed_only=args.failed_only)
    except ValueError as exc:  # RunServiceError (strict refusal, assets)
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for line in outcome.lines:
        print(line)
    return outcome.exit_code


def catalog_main(argv: Optional[List[str]] = None) -> int:
    from ..app.services import CatalogService

    parser = argparse.ArgumentParser(prog="multiverse catalog")
    sub = parser.add_subparsers(dest="cmd", required=True)
    lst = sub.add_parser("list", help="datasets and models in the catalog")
    lst.add_argument("--provisional", action="store_true",
                     help="only models built against a not-yet-frozen contract")
    sub.add_parser("verify", help="check the catalog's hash chain")
    fp = sub.add_parser("fingerprint", help="record content digest + n_obs (makes datasets strict-acceptable)")
    fp.add_argument("slugs", nargs="*")
    for p in sub.choices.values():
        p.add_argument("--state-root", type=Path)
    args = parser.parse_args(argv)
    svc = CatalogService(state_root_or_default(args.state_root))
    if args.cmd == "verify":
        try:
            print(f"catalog OK: {svc.verify()} event(s)")
        except Exception as exc:  # CatalogIntegrityError
            print(f"catalog INVALID: {exc}", file=sys.stderr)
            return 1
        return 0
    if args.cmd == "list":
        rows = svc.list()
        if not args.provisional:
            for d in rows["datasets"]:
                print(f"dataset {d.slug:<24} n_obs={d.n_obs} digest={d.content_digest or '-'}")
        for m in rows["models"]:
            if args.provisional and m.contract_status != "v2-provisional":
                continue
            print(f"model   {m.slug:<24} {m.version:<10} contract={m.contract_version or '1'}"
                  f"{'/' + m.contract_status if m.contract_status else ''} "
                  f"digest={m.image_digest or '-'}")
        return 0
    rc = 0
    for r in svc.fingerprint(args.slugs or None):
        if "error" in r:
            rc = 1
            print(f"{r['slug']}: {r['error']}", file=sys.stderr)
        else:
            state = "unchanged" if r.get("unchanged") else "recorded"
            print(f"{r['slug']}: {state} {r['digest']} n_obs={r['n_obs']}")
    return rc


def verify_main(argv: Optional[List[str]] = None) -> int:
    """``multiverse verify BUNDLE`` — integrity, grades, claim boundary; no kernel."""
    import json

    from ..app.bundles import verify

    parser = argparse.ArgumentParser(prog="multiverse verify")
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--require-strict", action="store_true",
                        help="exit non-zero unless the claim boundary is strict-acceptable")
    args = parser.parse_args(argv)
    report = verify(args.bundle)
    print(json.dumps(report.to_dict(), indent=2) if args.json else report.render())
    if not report.integrity_ok:
        return 1
    return 3 if args.require_strict and not report.strict_acceptable else 0


def bundle_main(argv: Optional[List[str]] = None) -> int:
    from ..app.bundles import export_bundle, import_bundle

    parser = argparse.ArgumentParser(prog="multiverse bundle")
    sub = parser.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export", help="write a self-contained, deterministic .tar.gz")
    ex.add_argument("bundle", type=Path)
    ex.add_argument("-o", "--output", type=Path, required=True)
    im = sub.add_parser("import", help="extract and verify; a failing bundle is removed")
    im.add_argument("archive", type=Path)
    im.add_argument("--to", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.cmd == "export":
            print(export_bundle(args.bundle, args.output))
            return 0
        report = import_bundle(args.archive, args.to)
    except (ValueError, FileExistsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(report.render())
    return 0 if report.integrity_ok else 1


def dev_main(argv: Optional[List[str]] = None) -> int:
    """``multiverse dev MODEL_DIR`` — onboarding checks, no kernel."""
    from ..app.devkit import check

    parser = argparse.ArgumentParser(
        prog="multiverse dev",
        description="Check a model directory against contract v2 before registering it.")
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--run", action="store_true",
                        help="also run the entrypoint on this host against a fixture dataset")
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args(argv)
    report = check(args.model_dir, run=args.run, timeout=args.timeout)
    print(report.render())
    return 0 if report.ok else 1


def report_main(argv: Optional[List[str]] = None) -> int:
    """``multiverse report`` — comparison tables from evaluation results."""
    from ..app import report

    parser = argparse.ArgumentParser(prog="multiverse report")
    parser.add_argument("--output", type=Path, required=True, help="the run's --output directory")
    parser.add_argument("--launch", help="launch id (default: latest)")
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--latex", type=Path)
    args = parser.parse_args(argv)
    try:
        tables = report.from_evaluation(args.output, args.launch)
    except FileNotFoundError as exc:
        print(f"error: no evaluation results ({exc}); run `multiverse eval` first", file=sys.stderr)
        return 2
    if not tables:
        print("no evaluated members", file=sys.stderr)
        return 1
    print(report.render_text(tables))
    comparisons = report.render_comparisons(tables)
    if comparisons:
        print("\n" + comparisons)
    if args.csv:
        args.csv.write_text(report.to_csv(tables))
    if args.latex:
        args.latex.write_text(report.to_latex(tables))
    return 0


def wrap_main(argv: Optional[List[str]] = None) -> int:
    """``multiverse model wrap`` — script + environment -> contract-v2 model dir."""
    from ..app.wrap import wrap

    parser = argparse.ArgumentParser(prog="multiverse model wrap")
    parser.add_argument("--script", type=Path, required=True,
                        help="Python file defining embed(input_path, params, seed)")
    parser.add_argument("--env", type=Path, required=True,
                        help="requirements.txt or conda environment.yml")
    parser.add_argument("--name", required=True)
    parser.add_argument("--version", default="0.1.0")
    parser.add_argument("--omics", nargs="*")
    parser.add_argument("-o", "--output", type=Path, required=True, help="new model directory")
    args = parser.parse_args(argv)
    try:
        out = wrap(script=args.script, env_file=args.env, out_dir=args.output, name=args.name,
                   version=args.version, omics=args.omics)
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {out}\nnext: multiverse dev {out} --run   then   multiverse model register --manifest {out}/model.yaml")
    return 0
