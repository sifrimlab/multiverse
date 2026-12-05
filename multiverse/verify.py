"""Reviewer mode: verify a promoted bundle without the kernel (DEVELOPMENT-STRATEGY M5).

Depends only on the artifact format and SPEC-01 arithmetic, so it runs on a
machine that has never seen a journal, catalog or container engine. Reports:

* integrity — manifest vs sidecar, every artifact's bytes and size;
* per-noun identity grades (SPEC-01 §4) and the claim boundary (their min);
* the dual-digest relation when the image ran as a derived SIF;
* provenance — platform version/commit, contract layout, enforced isolation;
* the payload (result) digest.

No ``--rerun`` yet (Tier-E/S attestation is post-1.0).
"""

from __future__ import annotations

import io
import json
import os
import shutil
import tarfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .artifact.checksums import sha256_file
from .artifact.image_identity import ImageIdentity, verify_runtime_identity_matches_source
from .artifact.manifest import read_manifest
from .artifact.payload import payload_digest

STRICT_MIN_GRADE = 4
_IMAGE_GRADES = {"registry_digest": 6, "build_context_hash": 5, "local_image_id": 2,
                 "unverified_local": 1}


def image_grade(identity: ImageIdentity) -> int:
    if identity.kind.value == "sif_digest":
        return 4 if identity.built_from else 3
    return _IMAGE_GRADES.get(identity.kind.value, 1)


@dataclass
class Noun:
    role: str
    kind: str
    digest: Optional[str]
    grade: int


@dataclass
class Report:
    bundle: str
    integrity_ok: bool = True
    problems: List[str] = field(default_factory=list)
    nouns: List[Noun] = field(default_factory=list)
    claim_boundary: int = 0
    payload_digest: Optional[str] = None
    provenance: Dict[str, Any] = field(default_factory=dict)

    @property
    def strict_acceptable(self) -> bool:
        return self.integrity_ok and self.claim_boundary >= STRICT_MIN_GRADE

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["strict_acceptable"] = self.strict_acceptable
        return out

    def render(self) -> str:
        lines = [f"bundle {self.bundle}",
                 f"integrity: {'OK' if self.integrity_ok else 'FAILED'}"]
        lines += [f"  ! {p}" for p in self.problems]
        lines.append("nouns:")
        lines += [f"  {n.role:<10} grade {n.grade}  {n.kind:<22} {n.digest or '-'}" for n in self.nouns]
        tag = "strict-acceptable" if self.strict_acceptable else "degraded"
        lines.append(f"claim boundary: grade {self.claim_boundary} ({tag})")
        lines.append(f"payload digest: {self.payload_digest or '-'}")
        for k, v in self.provenance.items():
            lines.append(f"{k}: {v}")
        return "\n".join(lines)


def _artifact_path(bundle: Path, name: str) -> Optional[Path]:
    for cand in (bundle / name, bundle / "outputs" / name):
        if cand.is_file():
            return cand
    return None


def verify(bundle_dir: Path) -> Report:
    bundle = Path(bundle_dir)
    report = Report(bundle=str(bundle))
    try:
        manifest = read_manifest(bundle)  # verifies the sidecar first
    except Exception as exc:
        report.integrity_ok = False
        report.problems.append(f"manifest: {type(exc).__name__}: {exc}")
        return report

    for entry in manifest.artifacts:
        path = _artifact_path(bundle, entry.name)
        if path is None:
            report.integrity_ok = False
            report.problems.append(f"{entry.name}: missing")
            continue
        if path.stat().st_size != entry.size or sha256_file(path) != entry.sha256:
            report.integrity_ok = False
            report.problems.append(f"{entry.name}: content does not match the manifest")

    image = manifest.image_identity
    runtime = manifest.runtime_image_identity
    report.nouns.append(Noun("image", image.kind.value, image.value, image_grade(image)))
    if runtime is not None:
        grade = image_grade(runtime)
        if image.kind.value in ("registry_digest", "build_context_hash"):
            try:
                verify_runtime_identity_matches_source(image, runtime)
            except ValueError as exc:
                report.integrity_ok = False
                report.problems.append(f"dual-digest: {exc}")
        report.nouns.append(Noun("runtime", runtime.kind.value, runtime.value, grade))

    ds = manifest.dataset_fingerprint
    digest = ds.get("content_digest")
    report.nouns.append(Noun("dataset", "content_digest" if digest else "unresolved_reference",
                             digest, 6 if digest else 1))
    spec_path = bundle / "job_spec.json"
    if spec_path.is_file():
        spec = json.loads(spec_path.read_text())
        for a in spec.get("assets") or []:
            report.nouns.append(Noun(f"asset:{a['name']}", "content_digest", a["digest"], 6))
        if spec.get("job_id"):
            report.provenance["job id"] = spec["job_id"]

    report.claim_boundary = min(n.grade for n in report.nouns)
    if report.integrity_ok:
        report.payload_digest = payload_digest(bundle)
    env = manifest.runtime_environment or {}
    report.provenance.update({
        "produced by": f"multiverse {manifest.produced_by.mvd_version} "
                       f"({manifest.produced_by.git_commit or 'commit unknown'})",
        "contract": (env.get("contract") or {}).get("layout", f"v{manifest.mv_contract_version}"),
    })
    if env.get("enforced") is not None:
        report.provenance["enforced isolation"] = env["enforced"]
    return report


# --------------------------------------------------------------------- export


def _reset(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
    return info


def export_bundle(bundle_dir: Path, out_file: Path) -> Path:
    """Self-contained, deterministic ``.tar.gz`` (sorted entries, zeroed metadata)."""
    bundle = Path(bundle_dir)
    report = verify(bundle)
    if not report.integrity_ok:
        raise ValueError("refusing to export a bundle that fails verification: "
                         + "; ".join(report.problems))
    import gzip

    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for path in sorted(p for p in bundle.rglob("*")):
            arc = f"{bundle.name}/{path.relative_to(bundle).as_posix()}"
            tar.add(path, arcname=arc, recursive=False, filter=_reset)
    with Path(out_file).open("wb") as fh, gzip.GzipFile(filename="", mode="wb", fileobj=fh,
                                                          mtime=0) as gz:
        gz.write(raw.getvalue())
    return Path(out_file)


def import_bundle(archive: Path, dest_root: Path) -> Report:
    """Extract (path-traversal safe) and verify; a failing bundle is removed."""
    dest_root = Path(dest_root)
    dest_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        tops = {m.name.split("/", 1)[0] for m in members}
        if len(tops) != 1:
            raise ValueError("archive must contain exactly one bundle directory")
        for m in members:
            target = (dest_root / m.name).resolve()
            if not str(target).startswith(str(dest_root.resolve()) + os.sep) \
                    or not (m.isfile() or m.isdir()):
                raise ValueError(f"unsafe archive member: {m.name}")
        target = dest_root / tops.pop()
        if target.exists():
            raise FileExistsError(f"{target} already exists")
        safe = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        tar.extractall(dest_root, members=members, **safe)
    report = verify(target)
    if not report.integrity_ok:
        shutil.rmtree(target)
    return report
