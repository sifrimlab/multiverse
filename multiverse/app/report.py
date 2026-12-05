"""Comparison report (DEVELOPMENT-STRATEGY M4.5, architecture §8.5/§8.8).

Joins evaluation results to their bundles, groups replicates of one
(dataset, model, parameters) cell, and reports mean ± sd per metric. A
single run is stamped "no uncertainty estimate" — its absence is always
visible, never a silent ±0. Rows computed on different dataset bytes never
share a table (the comparability predicate's data term).
"""

from __future__ import annotations

import csv
import io
import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ..artifact.manifest import read_manifest

N1 = "n=1: no uncertainty estimate"


def _flatten(metrics: Dict[str, Any], prefix: str = "") -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in metrics.items():
        key = f"{prefix}{k}"
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            out[key] = float(v)
        elif isinstance(v, dict):
            out.update(_flatten(v, key + "."))
    return out


@dataclass
class Cell:
    dataset: str
    dataset_digest: Optional[str]
    model: str
    params: str
    values: Dict[str, List[float]] = field(default_factory=dict)
    bundles: List[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.bundles)

    def stat(self, metric: str) -> Tuple[Optional[float], Optional[float], int]:
        xs = self.values.get(metric, [])
        if not xs:
            return None, None, 0
        return statistics.fmean(xs), (statistics.stdev(xs) if len(xs) > 1 else None), len(xs)


def build(members: Iterable[Tuple[Path, Dict[str, Any]]]) -> Dict[str, List[Cell]]:
    """``members``: (bundle_dir, evaluation metrics). Returns tables keyed by
    dataset content (one comparable table per distinct dataset bytes)."""
    cells: Dict[Tuple, Cell] = {}
    for bundle, metrics in members:
        m = read_manifest(bundle)
        spec_file = Path(bundle) / "job_spec.json"
        spec = json.loads(spec_file.read_text()) if spec_file.exists() else {}
        params = json.dumps(spec.get("hyperparameters") or {}, sort_keys=True)
        ds = m.dataset_fingerprint
        key = (ds.get("slug"), ds.get("content_digest"), spec.get("model_name") or m.image_identity.value,
               params)
        cell = cells.setdefault(key, Cell(ds.get("slug", "?"), ds.get("content_digest"),
                                          key[2], params))
        cell.bundles.append(str(bundle))
        for name, value in _flatten(metrics).items():
            cell.values.setdefault(name, []).append(value)
    tables: Dict[str, List[Cell]] = {}
    for c in cells.values():
        tables.setdefault(f"{c.dataset} ({c.dataset_digest or 'content not fingerprinted'})", []).append(c)
    return tables


def metric_names(cells: List[Cell]) -> List[str]:
    return sorted({k for c in cells for k in c.values})


def _fmt(cell: Cell, metric: str) -> str:
    mean, sd, n = cell.stat(metric)
    if mean is None:
        return "N/A"
    return f"{mean:.4f}" if sd is None else f"{mean:.4f} ± {sd:.4f}"


def render_text(tables: Dict[str, List[Cell]]) -> str:
    out = []
    for title, cells in tables.items():
        metrics = metric_names(cells)
        out.append(f"dataset {title}")
        for c in sorted(cells, key=lambda c: c.model):
            stamp = f"  [{N1}]" if c.n == 1 else f"  [n={c.n}]"
            out.append(f"  {c.model:<16} " + "  ".join(f"{m}={_fmt(c, m)}" for m in metrics) + stamp)
    return "\n".join(out)


def to_csv(tables: Dict[str, List[Cell]]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["dataset", "dataset_digest", "model", "params", "n", "metric", "mean", "sd", "note"])
    for cells in tables.values():
        for c in cells:
            for metric in metric_names([c]):
                mean, sd, n = c.stat(metric)
                w.writerow([c.dataset, c.dataset_digest or "", c.model, c.params, n, metric,
                            "" if mean is None else repr(mean), "" if sd is None else repr(sd),
                            N1 if n == 1 else ""])
    return buf.getvalue()


def _tex(s: str) -> str:
    return s.replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def to_latex(tables: Dict[str, List[Cell]]) -> str:
    blocks = []
    for title, cells in tables.items():
        metrics = metric_names(cells)
        head = " & ".join(["Model", *(_tex(m) for m in metrics)]) + r" \\"
        rows = []
        n1 = False
        for c in sorted(cells, key=lambda c: c.model):
            mark = r"$^\dagger$" if c.n == 1 else ""
            n1 |= c.n == 1
            vals = [(_fmt(c, m).replace("±", r"$\pm$")) for m in metrics]
            rows.append(" & ".join([_tex(c.model) + mark, *vals]) + r" \\")
        foot = (r"\multicolumn{%d}{l}{\footnotesize $^\dagger$ single run: no uncertainty estimate.} \\"
                % (len(metrics) + 1)) if n1 else ""
        blocks.append("\n".join([
            r"\begin{table}[t]", r"\centering",
            r"\begin{tabular}{l" + "r" * len(metrics) + "}", r"\toprule", head, r"\midrule",
            *rows, r"\bottomrule", *( [foot] if foot else [] ), r"\end{tabular}",
            rf"\caption{{{_tex(title)}. Bundles: {_tex(', '.join(Path(b).name for c in cells for b in c.bundles))}}}",
            r"\end{table}"]))
    return "\n\n".join(blocks) + "\n"


def from_evaluation(output_dir: Path, launch_id: Optional[str] = None) -> Dict[str, List[Cell]]:
    """Members of a launch whose evaluation is ``done``."""
    from ..evaluation.cohort import multiverse_root
    from ..evaluation.result import EVAL_STATUS_DONE, load_member_results

    if launch_id is None:
        latest = multiverse_root(Path(output_dir)) / "latest_launch.json"
        launch_id = json.loads(latest.read_text())["launch_id"]
    members = [(Path(r.artifact_dir), r.metrics) for r in load_member_results(Path(output_dir), launch_id)
               if r.status == EVAL_STATUS_DONE and r.artifact_dir]
    return build(members)


# --------------------------------------------------------------------- tests

def permutation_p(a: List[float], b: List[float], *, max_exact: int = 200_000) -> float:
    """Exact two-sided permutation p-value for a difference in means.

    Distribution-free; exact over all relabelings when there are at most
    ``max_exact`` of them (replicate counts are small), else deterministic
    Monte Carlo with a fixed seed so reports are reproducible.
    """
    import itertools
    import math
    import random

    pooled = a + b
    n, k = len(pooled), len(a)
    observed = abs(statistics.fmean(a) - statistics.fmean(b))
    total = sum(pooled)

    def stat(idx) -> float:
        sa = sum(pooled[i] for i in idx)
        return abs(sa / k - (total - sa) / (n - k))

    eps = 1e-12 * max(1.0, observed)
    if math.comb(n, k) <= max_exact:
        combos = itertools.combinations(range(n), k)
        hits = count = 0
        for idx in combos:
            count += 1
            hits += stat(idx) >= observed - eps
        return hits / count
    rng = random.Random(0)
    hits = sum(stat(rng.sample(range(n), k)) >= observed - eps for _ in range(max_exact))
    return (hits + 1) / (max_exact + 1)


def holm(pvalues: List[float]) -> List[float]:
    """Holm–Bonferroni adjusted p-values (same order as given)."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


@dataclass
class Comparison:
    metric: str
    a: str
    b: str
    delta: Optional[float]
    p: Optional[float]
    p_holm: Optional[float]
    note: str


def compare(cells: List[Cell], *, alpha: float = 0.05) -> List[Comparison]:
    """All pairwise model comparisons per metric within one comparable table.

    Unpaired: evaluators report aggregate metrics, not per-instance scores, so
    replicate scores of two cells are compared by exact permutation; the
    family per metric is Holm-corrected. Pairs with an n=1 side are listed as
    not testable — never silently dropped.
    """
    out: List[Comparison] = []
    for metric in metric_names(cells):
        family: List[Comparison] = []
        ordered = sorted(cells, key=lambda c: c.model)
        for i, ca in enumerate(ordered):
            for cb in ordered[i + 1:]:
                xa, xb = ca.values.get(metric, []), cb.values.get(metric, [])
                if len(xa) < 2 or len(xb) < 2:
                    out.append(Comparison(metric, ca.model, cb.model, None, None, None,
                                          "not testable: needs ≥2 replicates on both sides"))
                    continue
                family.append(Comparison(metric, ca.model, cb.model,
                                         statistics.fmean(xb) - statistics.fmean(xa),
                                         permutation_p(xa, xb), None, ""))
        for comp, adj in zip(family, holm([c.p for c in family])):
            comp.p_holm = adj
            comp.note = ("difference" if adj < alpha else "indistinguishable from noise") + \
                " (unpaired permutation, Holm)"
        out.extend(family)
    return out


def render_comparisons(tables: Dict[str, List[Cell]]) -> str:
    lines = []
    for title, cells in tables.items():
        comps = compare(cells)
        if not comps:
            continue
        lines.append(f"comparisons — dataset {title}")
        for c in comps:
            if c.p is None:
                lines.append(f"  {c.metric}: {c.b} vs {c.a}: {c.note}")
            else:
                lines.append(f"  {c.metric}: {c.b} − {c.a} = {c.delta:+.4f}  p={c.p:.4f}  "
                             f"p_holm={c.p_holm:.4f}  → {c.note}")
    return "\n".join(lines)
