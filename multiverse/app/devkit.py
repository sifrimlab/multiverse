"""``multiverse dev``: model onboarding checks without a kernel (DEVELOPMENT-STRATEGY M4).

Answers "will this model run, and what will strict mode say about it?"
*before* an allocation is burned:

* static — model.yaml parses, registration hardening passes, the
  hyperparameter schema is valid, no hardcoded contract paths, contract v2;
* provenance-grade lint — what the image identity grades as and how to fix it;
* ``run=True`` — executes the entrypoint on the host against a generated
  fixture under contract-v2 env vars, then validates the outputs with the
  same ModelOutputContract promotion uses.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import yaml

from ..canonical import derive_seeds, json_digest
from ..contract.layout import contract_major

HARDCODED = re.compile(r"""["'](/input/data\.h5mu|/output/job_spec\.json|/run/job_spec\.json|/input/eval/[^"']*)["']""")


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""
    level: str = "error"  # "error" fails the run; "warn" informs


@dataclass
class DevReport:
    checks: List[Check] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(c.ok or c.level == "warn" for c in self.checks)

    def add(self, name: str, ok: bool, detail: str = "", level: str = "error") -> None:
        self.checks.append(Check(name, ok, detail, level))

    def render(self) -> str:
        mark = {True: "PASS", False: "FAIL"}
        lines = [f"[{mark[c.ok] if c.ok or c.level == 'error' else 'WARN'}] {c.name}"
                 + (f" — {c.detail}" if c.detail else "") for c in self.checks]
        lines.append("conformant" if self.ok else "NOT conformant")
        return "\n".join(lines)


def write_fixture(path: Path, n_obs: int = 24, n_vars: int = 10) -> Path:
    """Tiny MuData-shaped .h5mu: one 'rna' modality, obs index, batch + label."""
    import h5py
    import numpy as np

    rng = np.random.default_rng(0)
    ids = np.array([f"cell{i}".encode() for i in range(n_obs)])
    with h5py.File(path, "w") as f:
        f.attrs["encoding-type"] = "MuData"
        for grp in (f, f.create_group("mod/rna")):
            obs = grp.create_group("obs")
            obs.create_dataset("_index", data=ids)
            obs.create_dataset("batch", data=np.array([b"b0", b"b1"] * (n_obs // 2)))
            obs.create_dataset("cell_type", data=np.array([b"t0", b"t1", b"t2"] * (n_obs // 3)))
        f["mod/rna"].create_dataset("X", data=rng.random((n_obs, n_vars)).astype("float32"))
    return path


def check(model_dir: Path, *, run: bool = False, timeout: int = 600,
          entrypoint: Optional[List[str]] = None) -> DevReport:
    model_dir = Path(model_dir)
    report = DevReport()
    manifest_file = model_dir / "model.yaml"
    if not manifest_file.is_file():
        report.add("model.yaml present", False, f"no {manifest_file}")
        return report
    raw = yaml.safe_load(manifest_file.read_text()) or {}

    from ..models_ingest import load_model_manifest
    from ..registration import audit_docker_flags, validate_paths_in_mapping

    try:
        manifest = load_model_manifest(str(manifest_file))
        report.add("model.yaml parses", True, f"{manifest.name} {manifest.version}")
    except Exception as exc:  # pydantic / yaml
        report.add("model.yaml parses", False, str(exc))
        return report
    try:
        validate_paths_in_mapping(raw, root=model_dir)
        audit = audit_docker_flags(raw)
        report.add("registration hardening", not audit.elevated,
                   "; ".join(audit.reasons) if audit.elevated else "no path escapes or elevated flags")
    except Exception as exc:
        report.add("registration hardening", False, str(exc))

    major = contract_major(manifest.contract_version)
    report.add("contract v2", major >= 2,
               "" if major >= 2 else "contract v1 runs degraded; strict mode refuses it "
               "(set contract_version: 2.0.0 and read paths via multiverse.worker)",
               level="warn")
    if major >= 2:
        report.add("contract status declared", manifest.contract_status is not None,
                   manifest.contract_status or "add `contract_status: v2-provisional` — SPEC-02 is "
                   "not frozen yet, and the marker is how affected images are found if it changes",
                   level="warn")

    types = {}
    if manifest.hyperparameters_schema:
        rel = manifest.hyperparameters_schema
        # model.yaml paths are relative to the repository root: walk upwards.
        found = next((b / rel for b in (Path.cwd(), model_dir, *model_dir.resolve().parents)
                      if (b / rel).is_file()), None)
        if found is None:
            report.add("hyperparameter schema", False, f"not found: {rel}")
        else:
            try:
                props = json.loads(found.read_text()).get("properties", {})
                types = {k: v.get("type") for k, v in props.items() if isinstance(v, dict)}
                report.add("hyperparameter schema", True, f"{len(types)} typed parameter(s)")
            except ValueError as exc:
                report.add("hyperparameter schema", False, f"invalid JSON: {exc}")
    if any(t == "number" for t in types.values()):
        report.add("decimal parameters", False,
                   "write them as strings in manifests, e.g. learning_rate: \"0.001\" (SPEC-01 §2.5)",
                   level="warn")

    hard = sorted({m.group(1) for p in model_dir.rglob("*.py")
                   for m in HARDCODED.finditer(_code_only(p.read_text(errors="replace")))})
    report.add("no hardcoded contract paths", not hard,
               ", ".join(hard) + " — use multiverse.worker paths" if hard else "")

    image = manifest.runtime.image if manifest.runtime else None
    if image and "@sha256:" in image:
        report.add("image identity", True, "pinned by digest: strict-acceptable")
    else:
        report.add("image identity", False,
                   f"{image or 'no image'} grades as an unverified local tag (grade 1); strict mode "
                   "refuses it. Fix: push the image and register it with its digest "
                   "(name@sha256:...).", level="warn")

    if run:
        _run(model_dir, manifest, report, timeout=timeout, entrypoint=entrypoint)
    return report


def _code_only(text: str) -> str:
    """Drop docstrings/comments so prose mentioning paths is not flagged."""
    text = re.sub(r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'', "", text)
    # A contract path as the fallback of os.environ.get("MVR_...") is the
    # sanctioned pattern (the executor always sets the variable).
    return "\n".join(line.split("#", 1)[0] for line in text.splitlines()
                     if 'environ.get("MVR_' not in line)


def _run(model_dir: Path, manifest, report: DevReport, *, timeout: int,
         entrypoint: Optional[List[str]]) -> None:
    from ..artifact.validation import ModelOutputContract, validate_output_bundle

    script = next(iter(sorted(model_dir.glob("container/run.py"))), None)
    argv = entrypoint or ([sys.executable, str(script)] if script else None)
    if argv is None:
        report.add("local run", False, "no container/run.py and no --entrypoint given")
        return
    with tempfile.TemporaryDirectory(prefix="mvr-dev-") as tmp:
        tmp = Path(tmp)
        data = write_fixture(tmp / "data.h5mu")
        out = tmp / "output"
        out.mkdir()
        job_id = json_digest({"v": 1, "dev": manifest.name})
        seeds = derive_seeds(0, job_id)
        spec = {"contract_version": manifest.contract_version, "model_name": manifest.name.lower(),
                "model_version": manifest.version, "dataset_slug": "fixture",
                "hyperparameters": {manifest.name.lower(): {}}, "replicate_index": 0,
                "seeds": {k: str(v) for k, v in seeds.items()}, "seed": seeds["numpy"],
                "assets": [], "batch_key": "batch", "cell_type_key": "cell_type"}
        (tmp / "job_spec.json").write_text(json.dumps(spec))
        env = {**os.environ, "MVR_CONTRACT_VERSION": "2", "MVR_INPUT_DATA_PATH": str(data),
               "MVR_JOB_SPEC_PATH": str(tmp / "job_spec.json"), "MVR_OUTPUT_DIR": str(out),
               "MVR_ASSETS_DIR": str(tmp / "assets"), "TZ": "UTC",
               "PYTHONHASHSEED": str(seeds["pythonhashseed"])}
        try:
            proc = subprocess.run(argv, cwd=out, env=env, capture_output=True, text=True,
                                  timeout=timeout)
        except subprocess.TimeoutExpired:
            report.add("local run", False, f"timed out after {timeout}s")
            return
        report.add("local run", proc.returncode == 0,
                   f"exit {proc.returncode}" + (f": {proc.stderr.strip()[-300:]}" if proc.returncode else ""))
        if proc.returncode != 0:
            return
        val = validate_output_bundle(out, ModelOutputContract.default(expected_n_obs=24, mv_contract_version="2"))
        refusals = val.refusals
        report.add("outputs satisfy the contract", not refusals,
                   "; ".join(f"{i.code}: {i.message}" for i in refusals))
