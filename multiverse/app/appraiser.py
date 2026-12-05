"""Appraiser (DEVELOPMENT-STRATEGY M3, scoped): estimate from history, or refuse.

Walltime per planned job from previously promoted bundles of the same image
on a similar dataset size (the broker-history key of architecture §9.3:
image × dataset size × task type — one task type today). Without history it
says so and recommends a calibration pilot; it never fabricates a number.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from ..artifact.manifest import read_manifest
from ..index import open_index
from ..index.sqlite_index import INDEX_FILENAME
from .plan import Plan, PlannedJob

SIZE_TOLERANCE = 0.25  # datasets within ±25% n_obs count as "similar size"


def _walltime(bundle: Path) -> Optional[float]:
    try:
        m = read_manifest(bundle)
    except Exception:
        return None
    at = {t.to_state: t.at for t in m.state_transitions}
    start, end = at.get("RUNNING"), at.get("TRAINING_SUCCEEDED")
    if not start or not end:
        return None
    if start.get("mvd_boot_id") == end.get("mvd_boot_id") and "monotonic_ns" in start:
        return (end["monotonic_ns"] - start["monotonic_ns"]) / 1e9
    try:
        return (datetime.fromisoformat(end["wall"]) - datetime.fromisoformat(start["wall"])).total_seconds()
    except (KeyError, ValueError):
        return None


def history(index_paths: Iterable[Path]) -> List[Tuple[str, int, float]]:
    """(image, n_obs, walltime seconds) of promoted bundles in the given indexes."""
    out = []
    for path in index_paths:
        if not Path(path).exists():
            continue
        with open_index(Path(path)) as idx:
            rows = idx.list_runs(primary_state="ARTIFACT_SUCCESS", include_hidden=True)
        for r in rows:
            opts = json.loads(r.get("options_json") or "{}")
            bundle = r.get("artifact_dir")
            if not bundle or not Path(bundle).is_dir():
                continue
            wall = _walltime(Path(bundle))
            if wall is not None:
                out.append((str(opts.get("image_digest") or opts.get("model_image")),
                            int(opts.get("dataset_n_obs") or 0), wall))
    return out


@dataclass
class Estimate:
    job: str
    samples: int
    median_s: Optional[float]
    low_s: Optional[float]
    high_s: Optional[float]

    def render(self) -> str:
        if not self.samples:
            return (f"  {self.job}: no history for this image at this dataset size — "
                    "run a calibration pilot (one short job) before budgeting")
        return (f"  {self.job}: ~{_fmt(self.median_s)} walltime "
                f"(range {_fmt(self.low_s)}–{_fmt(self.high_s)}, {self.samples} past run(s))")


def _fmt(seconds: Optional[float]) -> str:
    if seconds is None:
        return "?"
    return f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{seconds / 60:.1f} min" \
        if seconds >= 60 else f"{seconds:.0f} s"


def estimate(job: PlannedJob, hist: List[Tuple[str, int, float]]) -> Estimate:
    key = str(job.model.image_digest or job.model.image)
    n = int(job.dataset.n_obs or 0)
    xs = [w for img, size, w in hist
          if img == key and n and abs(size - n) <= SIZE_TOLERANCE * n]
    if not xs:
        return Estimate(job.name, 0, None, None, None)
    return Estimate(job.name, len(xs), statistics.median(xs), min(xs), max(xs))


def appraise(plan: Plan, index_paths: Iterable[Path]) -> str:
    hist = history(index_paths)
    lines = ["walltime estimates (from history; never extrapolated without it):"]
    lines += [estimate(j, hist).render() for j in plan.jobs]
    return "\n".join(lines)


def default_indexes(output: Optional[Path], kernel_state: Path) -> List[Path]:
    paths = [Path(kernel_state) / INDEX_FILENAME]
    if output is not None:
        paths.insert(0, Path(output) / ".mvd-state" / INDEX_FILENAME)
    return paths
