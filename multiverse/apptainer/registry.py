"""Engine-global run registry for the daemonless Apptainer engine (PLAN v2 §2.1).

One JSON file per run at ``<state_root>/apptainer/runs/<container_id>.json``.
It is engine-global, not per-workspace, because ``list_by_labels`` is a
global crash-recovery query. Entries are written atomically *before* the
wrapper is spawned and are tombstoned (not deleted) on ``remove`` because
promotion still needs the SIF digest after the process exits (§2.5).
Garbage collection deletes tombstoned entries.

Stdlib only; no subprocess.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterator, Mapping, Optional


@dataclass
class RunEntry:
    container_id: str
    labels: Dict[str, str]
    workspace: str
    exit_file: str
    log_file: str
    sif_path: Optional[str] = None
    sif_sha256: Optional[str] = None
    source_digest: Optional[str] = None
    pid: Optional[int] = None  # wrapper pid == pgid (setsid)
    started_at: Optional[str] = None
    removed: bool = False
    enforced: Dict[str, bool] = field(default_factory=dict)


class RunRegistry:
    def __init__(self, state_root: Path) -> None:
        self.root = Path(state_root) / "apptainer" / "runs"

    def path(self, container_id: str) -> Path:
        if "/" in container_id or container_id.startswith("."):
            raise ValueError(f"invalid container id {container_id!r}")
        return self.root / f"{container_id}.json"

    def write(self, entry: RunEntry) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        dest = self.path(entry.container_id)
        tmp = dest.with_suffix(f".json.tmp.{os.getpid()}")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(asdict(entry), f, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)

    def get(self, container_id: str) -> Optional[RunEntry]:
        try:
            data = json.loads(self.path(container_id).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        return RunEntry(**data)

    def entries(self) -> Iterator[RunEntry]:
        if not self.root.is_dir():
            return
        for p in sorted(self.root.glob("*.json")):
            entry = self.get(p.stem)
            if entry is not None:
                yield entry

    def find(self, labels: Mapping[str, str], *, include_removed: bool = False) -> Iterator[RunEntry]:
        for e in self.entries():
            if e.removed and not include_removed:
                continue
            if all(e.labels.get(k) == v for k, v in labels.items()):
                yield e

    def tombstone(self, container_id: str) -> None:
        entry = self.get(container_id)
        if entry is not None and not entry.removed:
            entry.removed = True
            self.write(entry)

    def purge_tombstoned(self) -> int:
        """GC hook: delete tombstoned entries. Returns the count removed."""
        n = 0
        for e in list(self.entries()):
            if e.removed:
                self.path(e.container_id).unlink(missing_ok=True)
                n += 1
        return n
