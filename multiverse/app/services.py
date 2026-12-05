"""Application services (APP-LAYER-REDESIGN §3.5).

Every user capability is implemented once here; the CLI and GUI are thin
adapters. Services take plain values and return typed results with stable
error codes — never print, never parse argv.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..catalog import CatalogLog
from ..catalog.legacy import import_legacy
from ..state_paths import resolve_state_root
from .catalog_reader import LogCatalogReader
from .manifest import ManifestError, convert_v1_text, parse_text
from .plan import CatalogReader, Plan, build_plan, dry_run_report


def state_root_or_default(state_root: Optional[Path]) -> Path:
    return Path(state_root) if state_root is not None else resolve_state_root()


def kernel_root(state_root: Path) -> Path:
    """Kernel state (journal, index, store) for the shared state root.

    A subdirectory, because the index file and the legacy registry DB share
    the name ``multiverse_state.db`` and the legacy one lives at the root.
    """
    return Path(state_root) / "kernel"


@dataclass
class PlanService:
    catalog: CatalogReader

    @classmethod
    def for_state_root(cls, state_root: Optional[Path] = None) -> "PlanService":
        return cls(LogCatalogReader(CatalogLog(state_root_or_default(state_root))))

    def plan_text(self, text: str, *, backend: Optional[str] = None) -> Tuple[Optional[Plan], List[ManifestError]]:
        parsed = parse_text(text)
        if not parsed.ok:
            return None, list(parsed.errors)
        plan = build_plan(parsed.manifest, self.catalog, backend_override=backend,
                          source_digest=parsed.source_digest)
        return plan, list(plan.errors)

    def dry_run(self, text: str, *, backend: Optional[str] = None) -> Tuple[str, bool]:
        plan, errors = self.plan_text(text, backend=backend)
        if plan is None:
            return "\n".join(f"error: {e.field}: {e.message} ({e.code})" for e in errors), False
        return dry_run_report(plan), plan.ok

    @staticmethod
    def convert(text: str) -> Tuple[str, List[str]]:
        return convert_v1_text(text)


@dataclass
class CatalogService:
    state_root: Path

    @property
    def log(self) -> CatalogLog:
        return CatalogLog(self.state_root)

    def list(self) -> Dict[str, List[Any]]:
        return {"datasets": self.log.datasets(), "models": self.log.models()}

    def verify(self) -> int:
        return self.log.verify()

    def register_dataset(self, manifest_path: Path, *, update: Optional[bool] = None,
                         fingerprint: bool = True) -> Dict[str, Any]:
        """Register into this root's catalog, then fingerprint (strict-acceptable)."""
        from ..ingestion import register_from_manifest

        result = dict(register_from_manifest(str(manifest_path), update=update,
                                             state_root=self.state_root))
        if fingerprint and result.get("action") in {"inserted", "updated", "noop"}:
            result["fingerprint"] = self.fingerprint([result["slug"]])
        return result

    def register_model(self, manifest_path: Path, *, build: bool = False) -> Dict[str, Any]:
        from ..models_ingest import register_model_from_manifest

        return dict(register_model_from_manifest(str(manifest_path), build=build,
                                                 state_root=self.state_root))

    def fingerprint(self, slugs: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        from ..catalog.fingerprint import fingerprint

        return fingerprint(self.log, slugs)

    def remove_dataset(self, slug: str) -> None:
        """Hide a dataset from new plans (``dataset_deactivated``); its past
        runs, bundles and files stay. Re-registering it brings it back."""
        log = self.log
        d = log.state().datasets.get(slug)
        if d is None or d.status == "REMOVED":
            raise ValueError(f"dataset {slug!r} is not in the catalog")
        log.append("dataset_deactivated", {"slug": slug})

    def remove_model(self, slug: str, version: Optional[str] = None) -> None:
        """Hide a model (one version, or every version) from new plans
        (``model_deactivated``); its runs, images and SIFs stay."""
        log = self.log
        hit = [m for m in log.models() if m.slug == slug and version in (None, m.version)]
        if not hit:
            raise ValueError(f"model {slug!r}{' ' + version if version else ''} is not active "
                             "in the catalog")
        log.append("model_deactivated", {"slug": slug, **({"version": version} if version else {})})


@dataclass
class MigrationResult:
    appended: List[str] = field(default_factory=list)
    conflicts: List[str] = field(default_factory=list)
    dry_run: bool = False


@dataclass
class MigrationService:
    state_root: Path

    def import_registries(self, *, dry_run: bool = False,
                          legacy_state_db: Optional[Path] = None,
                          legacy_asset_db: Optional[Path] = None) -> MigrationResult:
        """Import both legacy registries into the catalog log (idempotent)."""
        out: Dict[str, Any] = import_legacy(
            CatalogLog(self.state_root),
            asset_db=legacy_asset_db or self.state_root / "asset_registry.db",
            state_db=legacy_state_db or self.state_root / "multiverse_state.db",
            dry_run=dry_run,
        )
        return MigrationResult(out["appended"], out["conflicts"], dry_run)

    def import_runs(self, *, dry_run: bool = False,
                    legacy_state_db: Optional[Path] = None) -> Dict[str, int]:
        """Legacy runs/run_metrics -> LEGACY_IMPORT journal records (idempotent).
        Run while no daemon holds this state root's journal."""
        from ..legacy_runs import import_runs

        out = import_runs(kernel_root(self.state_root),
                          legacy_state_db or self.state_root / "multiverse_state.db",
                          dry_run=dry_run)
        if out["imported"]:
            from .evaluation import MaintenanceService

            MaintenanceService(kernel_root(self.state_root)).rebuild_index()  # list them now
        return out


def legacy_registry_note(state_root: Path) -> List[str]:
    """A hint, never a write: pre-0.3.0 registries exist but were not imported.

    The catalog event log is the only source of truth; ``multiverse migrate``
    imports the legacy registries once (idempotent)."""
    from ..state_paths import find_legacy_db

    root = Path(state_root)
    if CatalogLog(root).path.exists():
        return []
    legacy = [n for n in ("asset_registry.db", "multiverse_state.db") if (root / n).is_file()]
    if legacy:
        return [f"{' and '.join(legacy)} at {root} predate the catalog and are not read; "
                "import them with `multiverse migrate`"]
    old = find_legacy_db()  # a pre-M1 install kept both next to the code
    if old is None:
        return []
    return [f"registries from a pre-M1 install at {old.parent} are not read; import them with "
            f"`multiverse migrate --state-root {root} --legacy-state-db {old} "
            f"--legacy-asset-db {old.parent / 'asset_registry.db'}`"]
