"""SPEC-01 arithmetic: canonical JSON, digests, job id, keys, seed derivation.

Normative text: ``spec/SPEC-01-canonicalization-and-identity.md``. This module
is the reference implementation; the fixture corpus under ``spec/fixtures``
is what a second implementation must agree with, not this code.

Stdlib only. Every public function raises :class:`SpecError` on input the
spec says MUST be rejected.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import stat
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

SAFE_INT = 2**53 - 1
_KEY_RE = re.compile(r"^[A-Za-z0-9_.:-]+$")
_PATH_RE = re.compile(r"^[A-Za-z0-9_.:/-]+$")
_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_DECIMAL_IN_RE = re.compile(r"^([+-])?(\d*)(?:\.(\d*))?(?:[eE]([+-]?\d+))?$")


class SpecError(ValueError):
    """Input that SPEC-01 requires a conformant implementation to reject."""


# --------------------------------------------------------------------------- §2


def jcs(value: Any) -> bytes:
    """RFC 8785 bytes of an identity-bearing JSON value, constrained per §2.2–§2.3.

    Restricted to ASCII keys and safe-range integers, Python's sorted compact
    ``json.dumps`` is byte-identical to JCS (same string escaping, byte order
    equals UTF-16 order for ASCII keys, and no float formatting is reachable).
    """
    _check_identity_value(value, "$")
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _check_identity_value(value: Any, where: str) -> None:
    if value is None or isinstance(value, (bool, str)):
        if isinstance(value, str):
            try:
                value.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise SpecError(f"{where}: string is not valid UTF-8") from exc
        return
    if isinstance(value, int):
        if not -SAFE_INT <= value <= SAFE_INT:
            raise SpecError(f"{where}: integer {value} outside the safe range")
        return
    if isinstance(value, float):
        raise SpecError(
            f"{where}: JSON number {value!r} is not an integer; decimal-typed "
            "fields MUST be canonical decimal strings (§2.3)"
        )
    if isinstance(value, Mapping):
        for k, v in value.items():
            if not isinstance(k, str) or not _KEY_RE.match(k):
                raise SpecError(f"{where}: key {k!r} is not ASCII [A-Za-z0-9_.:-]+ (§2.2)")
            _check_identity_value(v, f"{where}.{k}")
        return
    if isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            _check_identity_value(v, f"{where}[{i}]")
        return
    raise SpecError(f"{where}: {type(value).__name__} is not a JSON value")


def canonical_decimal(lexeme: str) -> str:
    """§2.4: plain-decimal canonical form by lexeme arithmetic (never via float)."""
    if not isinstance(lexeme, str):
        raise SpecError(f"decimal must be authored as a string, got {type(lexeme).__name__} (§2.5)")
    m = _DECIMAL_IN_RE.match(lexeme.strip())
    if not m or not (m.group(2) or m.group(3)):
        raise SpecError(f"not a decimal numeral: {lexeme!r}")
    sign, int_part, frac_part, exp = m.group(1), m.group(2), m.group(3) or "", m.group(4)
    digits = int_part + frac_part
    point = len(int_part) + (int(exp) if exp else 0)  # decimal point position in digits
    if point <= 0:
        digits, point = "0" * (1 - point) + digits, 1
    elif point > len(digits):
        digits += "0" * (point - len(digits))
    whole, frac = digits[:point].lstrip("0") or "0", digits[point:].rstrip("0")
    out = f"{whole}.{frac}" if frac else whole
    return "0" if out == "0" else (f"-{out}" if sign == "-" else out)


def is_canonical_decimal(s: str) -> bool:
    try:
        return canonical_decimal(s) == s
    except SpecError:
        return False


# --------------------------------------------------------------------------- §3


def blob_digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def file_digest(path: Path) -> str:
    """``blob-digest`` of a file's bytes, streamed (datasets can be large)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def json_digest(value: Any) -> str:
    return blob_digest(jcs(value))


def tree_digest(root: Path) -> str:
    """§3.4 digest of a directory of regular files."""
    root = Path(root)
    entries: List[Dict[str, str]] = []
    folded: Dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        names = dirnames + filenames
        if not names and Path(dirpath) != root:
            raise SpecError(f"empty directory in tree: {Path(dirpath).relative_to(root)}")
        for name in names:
            full = Path(dirpath) / name
            rel = full.relative_to(root).as_posix()
            mode = full.lstat().st_mode
            if stat.S_ISDIR(mode):
                continue
            if not stat.S_ISREG(mode):
                raise SpecError(f"{rel}: only regular files may appear in a tree (§3.4)")
            if not _PATH_RE.match(rel):
                raise SpecError(f"{rel}: path is not ASCII [A-Za-z0-9_.:/-]+ (§3.4)")
            key = rel.lower()
            if key in folded:
                raise SpecError(f"{rel} and {folded[key]} collide under case-folding (§3.4)")
            folded[key] = rel
            entries.append({"path": rel, "digest": file_digest(full)})
    entries.sort(key=lambda e: e["path"].encode("utf-8"))
    return json_digest({"v": 1, "entries": entries})


def _digest(value: Any, where: str) -> str:
    if not isinstance(value, str) or not _DIGEST_RE.match(value):
        raise SpecError(f"{where}: expected sha256:<64 lowercase hex>, got {value!r}")
    return value


# --------------------------------------------------------------------------- §6


def job_id(
    *,
    task_type: str,
    dataset: str,
    split: str,
    model: str,
    hyperparameters: Mapping[str, Any],
    replicate_index: int,
    assets: Iterable[Mapping[str, str]] = (),
) -> str:
    """§6 canonical job id. ``replicate_index`` is mandatory (0 when unspecified)."""
    if isinstance(replicate_index, bool) or not isinstance(replicate_index, int) or replicate_index < 0:
        raise SpecError("replicate_index MUST be a non-negative integer (§6.2)")
    asset_rows = sorted(
        ({"name": a["name"], "digest": _digest(a["digest"], f"assets.{a['name']}")} for a in assets),
        key=lambda a: a["name"].encode("utf-8"),
    )
    names = [a["name"] for a in asset_rows]
    if len(set(names)) != len(names):
        raise SpecError(f"duplicate asset name in {names} (§6)")
    for n in names:
        if not n.isascii():
            raise SpecError(f"asset name {n!r} is not ASCII (§6)")
    doc = {
        "v": 1,
        "task_type": _digest(task_type, "task_type"),
        "dataset": _digest(dataset, "dataset"),
        "split": _digest(split, "split"),
        "model": _digest(model, "model"),
        "assets": asset_rows,
        "hyperparameters": dict(hyperparameters),
        "replicate_index": replicate_index,
    }
    return json_digest(doc)


# --------------------------------------------------------------------------- §7


def hardware_class(
    *, isa_level: str, gpu: Optional[Mapping[str, str]] = None, gpu_count: int = 0
) -> Dict[str, Any]:
    """§7.3 hardware-class document (validated)."""
    if gpu is None and gpu_count != 0:
        raise SpecError("gpu_count MUST be 0 when gpu is null (§7.3)")
    if gpu is not None:
        if set(gpu) != {"model", "driver", "cuda_rt"}:
            raise SpecError("gpu MUST have exactly model, driver, cuda_rt (§7.3)")
        if not re.fullmatch(r"\d+\.\d+", gpu["cuda_rt"]):
            raise SpecError("gpu.cuda_rt MUST be <major>.<minor> (§7.3)")
        if gpu_count < 1:
            raise SpecError("gpu_count MUST be >= 1 when gpu is set")
    return {
        "v": 1,
        "gpu": dict(gpu) if gpu is not None else None,
        "gpu_count": gpu_count,
        "cpu": {"isa_level": isa_level},
    }


def _hw(doc: Mapping[str, Any]) -> Dict[str, Any]:
    return hardware_class(
        isa_level=doc["cpu"]["isa_level"], gpu=doc.get("gpu"), gpu_count=doc.get("gpu_count", 0)
    )


def model_input_key(*, job_id: str, job_spec: str, hardware: Mapping[str, Any]) -> str:
    """§7.1 input key of a model run."""
    return json_digest({
        "v": 1, "run_kind": "model",
        "job_id": _digest(job_id, "job_id"),
        "job_spec": _digest(job_spec, "job_spec"),
        "hardware_class": _hw(hardware),
    })


_MISSING = object()


def eval_input_key(
    *, evaluator: str, prediction: str, task_type: str, hardware: Mapping[str, Any],
    reference: Any = _MISSING, **per_run_config: Any,
) -> str:
    """§7.1 input key of an evaluation run.

    Evaluation runs are parameter-free: any extra keyword is per-run evaluator
    configuration and is rejected. ``reference`` MUST be passed explicitly;
    ``None`` is the canonical null (§7.4).
    """
    if per_run_config:
        raise SpecError(f"evaluation runs are parameter-free; got {sorted(per_run_config)} (§7.1)")
    if reference is _MISSING:
        raise SpecError("reference slot MUST be present; use None for no reference (§7.4)")
    if reference is not None:
        reference = _digest(reference, "reference")
    return json_digest({
        "v": 1, "run_kind": "eval",
        "evaluator": _digest(evaluator, "evaluator"),
        "prediction": _digest(prediction, "prediction"),
        "reference": reference,
        "task_type": _digest(task_type, "task_type"),
        "hardware_class": _hw(hardware),
    })


def stratum_key(
    *, image: str, task_type: str, hardware: Mapping[str, Any],
    det_relevant_hparams: Mapping[str, Any],
) -> str:
    """§7.2 stratum key (determinism-probe identity)."""
    return json_digest({
        "v": 1,
        "image": _digest(image, "image"),
        "task_type": _digest(task_type, "task_type"),
        "hardware_class": _hw(hardware),
        "det_relevant_hparams": dict(det_relevant_hparams),
    })


# --------------------------------------------------------------------------- §8

SEED_CONSUMERS = {  # label -> (bytes, mask or None)
    "pythonhashseed": (4, None),
    "python_random": (8, None),
    "numpy": (4, None),
    "torch": (8, 2**63 - 1),
    "generic": (8, None),
}
_SEED_SALT = hashlib.sha256(b"multiverse/seed/v1").digest()


def hkdf_extract(salt: bytes, ikm: bytes) -> bytes:
    return hmac.new(salt, ikm, hashlib.sha256).digest()


def hkdf_expand(prk: bytes, info: bytes, length: int) -> bytes:
    out, block, counter = b"", b"", 1
    while len(out) < length:
        block = hmac.new(prk, block + info + bytes([counter]), hashlib.sha256).digest()
        out += block
        counter += 1
    return out[:length]


def derive_seeds(global_seed: int, job_id: str) -> Dict[str, int]:
    """§8 seed table for one job: ``{label: unsigned int}``."""
    if isinstance(global_seed, bool) or not isinstance(global_seed, int) or not 0 <= global_seed <= SAFE_INT:
        raise SpecError("global_seed MUST be a non-negative safe-range integer (§8.1)")
    _digest(job_id, "job_id")
    prk = hkdf_extract(_SEED_SALT, str(global_seed).encode("ascii"))
    seeds = {}
    for label, (n, mask) in SEED_CONSUMERS.items():
        info = job_id.encode("utf-8") + b"\x1f" + f"rng:{label}".encode("utf-8")
        value = int.from_bytes(hkdf_expand(prk, info, n), "big")
        seeds[label] = value & mask if mask else value
    return seeds


_UNSIGNED_DEC_RE = re.compile(r"^(0|[1-9][0-9]*)$")


def seed_table_doc(seeds: Mapping[str, int]) -> Dict[str, str]:
    """Job-spec form of a seed table (§9 with erratum E1).

    Every seed is a canonical decimal string of an unsigned integer — an
    application of §2.3 (out-of-safe-range integers are decimal-typed), not an
    exception. All seeds use the string form, so no field's JSON type depends
    on its value.
    """
    return {label: str(int(v)) for label, v in seeds.items()}


def parse_seed_table(table: Mapping[str, Any]) -> Dict[str, int]:
    """Read a job spec's seed table (erratum E1): exact integer parsing only.

    Rejects JSON numbers (a seed written as a number is non-conformant), any
    non-canonical decimal (leading zeros, sign, fraction, exponent), and a
    table missing a normative consumer. Never goes through a float.
    """
    if not isinstance(table, Mapping):
        raise SpecError("seed table must be an object")
    out: Dict[str, int] = {}
    for label, value in table.items():
        if not isinstance(value, str) or not _UNSIGNED_DEC_RE.match(value):
            raise SpecError(
                f"seed {label!r} must be a canonical unsigned decimal string, got {value!r} (E1)")
        out[label] = int(value)
    missing = sorted(set(SEED_CONSUMERS) - set(out))
    if missing:
        raise SpecError(f"seed table missing normative consumer(s): {missing}")
    for label, (n, mask) in SEED_CONSUMERS.items():
        if out[label] >= (mask + 1 if mask else 1 << (8 * n)):
            raise SpecError(f"seed {label!r} exceeds its {n}-byte width")
    return out
