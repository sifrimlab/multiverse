"""Failure triage (DEVELOPMENT-STRATEGY M3, architecture §9.3).

Answers "my bug or the machine's?" for every failed run, deterministically
from what the journal already records (the failure reason) plus the run's
own logs. Derived, never stored: re-running triage on the same facts gives
the same answer, and improving the rules re-classifies history for free.

Classes:
* ``contract_violation`` — the model ran but its outputs broke the contract
  (validator refusal, quarantine, dual-digest mismatch). Fix the model.
* ``resource_kill`` — OOM / killed by a limit or the scheduler. Ask for more.
* ``infrastructure`` — the platform or host failed (engine, image pull,
  admission, isolation unenforceable, lost process, timeout). Retry / fix host.
* ``model_error`` — the container exited non-zero on its own. Fix the model;
  the last log lines are attached.
* ``refused`` — refused before launch by policy (strict mode, bad options).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

RULES = (  # (class, pattern over the failure reason) — first match wins
    ("resource_kill", r"OOM|out of memory|exited 137|OUT_OF_MEMORY|TIMEOUT|exceeded"),
    ("contract_violation", r"validator refused|quarantin|invalid staged artifacts|dual-digest"),
    ("refused", r"non-strict-acceptable|options error"),
    ("infrastructure", r"executor crashed|broker refused|did not exit within|ImageResolution|"
                       r"Enforceability|lost_without_exit_file|daemon|docker|apptainer pull|"
                       r"No such image|not available locally"),
    ("model_error", r"container exited -?\d+"),
)
ADVICE = {
    "contract_violation": "outputs break the contract — run `multiverse dev <model> --run`",
    "resource_kill": "killed by a resource limit — raise mem_limit / --mem-gb / walltime",
    "infrastructure": "platform or host failure — retry; check `multiverse doctor`",
    "model_error": "the model exited non-zero — see the log tail",
    "refused": "refused by policy before launch — see the reason",
    "unknown": "no rule matched — please report the reason text",
}


@dataclass
class Triage:
    failure_class: str
    reason: str
    advice: str
    log_tail: List[str] = field(default_factory=list)

    def render(self) -> str:
        out = [f"{self.failure_class}: {self.reason}", f"  → {self.advice}"]
        out += [f"  | {line}" for line in self.log_tail]
        return "\n".join(out)


def _tail(snapshot: Dict[str, Any], n: int) -> List[str]:
    ws = snapshot.get("workspace_dir")
    for root in filter(None, (ws, snapshot.get("artifact_dir"))):
        for name in ("container.log", "run.log"):
            p = Path(root) / name
            if p.is_file():
                return p.read_text(errors="replace").splitlines()[-n:]
    return []


def classify(reason: Optional[str]) -> str:
    text = reason or ""
    for cls, pattern in RULES:
        if re.search(pattern, text, re.I):
            return cls
    return "unknown"


def triage(snapshot: Dict[str, Any], *, log_lines: int = 15) -> Optional[Triage]:
    """None for runs that did not fail."""
    state = str(snapshot.get("primary_state") or "")
    if state not in {"FAILED", "RECOVERY_PENDING", "EVALUATION_FAILED", "PROMOTION_FAILED"}:
        return None
    reason = str(snapshot.get("failure_reason") or "")
    cls = classify(reason)
    if cls == "unknown" and state == "RECOVERY_PENDING":
        cls = "infrastructure"  # crash mid-promotion: the platform's problem by construction
    tail = _tail(snapshot, log_lines) if cls in {"model_error", "contract_violation", "unknown"} else []
    if cls == "model_error" and any("lost_without_exit_file" in line for line in tail):
        cls = "infrastructure"  # the engine lost the process; the model did not fail
    return Triage(cls, reason or state, ADVICE[cls], tail)
