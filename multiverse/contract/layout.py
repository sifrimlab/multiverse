"""Model-run container layout per contract major version (SPEC-02).

One pure function decides every mount and every contract env var, so Docker
and Apptainer cannot disagree and the conformance test has one thing to check.
Stdlib only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Mapping, Optional

V2_JOB_SPEC = "/run/job_spec.json"
V2_DATA = "/input/eval/data.h5mu"
V2_ASSETS = "/input/assets"
V2_CHECKPOINT = "/output/checkpoint"
OUTPUT = "/output"
V1_DATA = "/input/data.h5mu"
V1_JOB_SPEC = "/output/job_spec.json"


def contract_major(version: Optional[str]) -> int:
    """``"2.0.0"`` -> 2; missing/garbage -> 1 (the legacy default)."""
    try:
        return int(str(version or "1").split(".", 1)[0])
    except ValueError:
        return 1


def contract_env(contract_version: Optional[str]) -> Dict[str, str]:
    """Contract env vars (SPEC-02 §4); depend only on the major version."""
    if contract_major(contract_version) < 2:
        return {"MVR_INPUT_DATA_PATH": V1_DATA, "MVR_OUTPUT_DIR": OUTPUT,
                "MVR_JOB_SPEC_PATH": V1_JOB_SPEC}
    return {"MVR_CONTRACT_VERSION": "2", "MVR_INPUT_DATA_PATH": V2_DATA,
            "MVR_OUTPUT_DIR": OUTPUT, "MVR_JOB_SPEC_PATH": V2_JOB_SPEC,
            "MVR_ASSETS_DIR": V2_ASSETS, "MVR_CHECKPOINT_DIR": V2_CHECKPOINT}


@dataclass(frozen=True)
class Layout:
    major: int
    targets: Dict[str, str]          # host -> container path
    env: Dict[str, str]
    job_spec_host: Path              # where the orchestrator writes the spec
    read_only: frozenset = field(default_factory=frozenset)  # container paths

    @property
    def volumes(self) -> Dict[str, Dict[str, str]]:
        """Engine form with explicit modes: everything but /output is read-only."""
        return {h: {"bind": t, "mode": "ro" if t in self.read_only else "rw"}
                for h, t in self.targets.items()}

    @property
    def name(self) -> str:
        return "v2" if self.major >= 2 else "v1-compat"


def model_run_layout(
    *,
    contract_version: Optional[str],
    dataset_path: Path,
    workspace: Path,
    run_dir: Path,
    assets: Optional[Mapping[str, Path]] = None,
) -> Layout:
    """Mounts + env for a model run.

    ``workspace`` is bound to ``/output``; ``run_dir`` holds orchestrator-written
    inputs (v2 job spec) and is never writable by the container.
    """
    data = str(Path(dataset_path).expanduser().resolve())
    out = str(Path(workspace).resolve())
    if contract_major(contract_version) < 2:
        if assets:
            raise ValueError("assets need contract v2 (/input/assets); v1 has no asset mount")
        return Layout(
            major=1,
            targets={data: V1_DATA, out: OUTPUT},
            env=contract_env(contract_version),
            job_spec_host=Path(workspace) / "job_spec.json",
            read_only=frozenset({V1_DATA}),
        )
    spec_host = Path(run_dir) / "job_spec.json"
    # Checkpoints are working state, not results: they live in the run dir
    # (never staged into a bundle) and are bound writable inside /output.
    ckpt = (Path(run_dir) / "checkpoint").resolve()
    targets = {data: V2_DATA, out: OUTPUT, str(spec_host.resolve()): V2_JOB_SPEC,
               str(ckpt): V2_CHECKPOINT}
    for name, path in sorted((assets or {}).items()):
        if "/" in name or name.startswith("."):
            raise ValueError(f"invalid asset name {name!r}")
        targets[str(Path(path).resolve())] = f"{V2_ASSETS}/{name}"
    return Layout(
        major=2,
        targets=targets,
        env=contract_env(contract_version),
        job_spec_host=spec_host,
        read_only=frozenset(t for t in targets.values() if t not in (OUTPUT, V2_CHECKPOINT)),
    )
