"""AdmissionPreview: "will this fit?" answered by the broker itself (APP-LAYER-REDESIGN §3.5).

A scratch ResourceBroker (no journal, so nothing is reserved for real) is
seeded with the in-flight ledger reconstructed from the journal and asked to
admit the plan's jobs in order — the same predicate, thresholds and request
the executor will use, so the preview cannot disagree with reality.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional

from ..broker import ResourceBroker
from ..broker.broker import reconstruct_ledger_from_journal
from ..broker.observer import ResourceRequest
from ..journal import JournalLayout, JournalReader
from .compose import host_observer
from .plan import Plan

_UNITS = {"": 1, "b": 1, "k": 1024, "m": 1024**2, "g": 1024**3, "t": 1024**4}


def parse_mem(value: str) -> int:
    """Docker-style memory string (``"32g"``, ``"512m"``, ``"1024"``) -> bytes."""
    m = re.fullmatch(r"\s*(\d+)\s*([bkmgt]?)b?\s*", str(value).lower())
    if not m:
        raise ValueError(f"unparseable memory size {value!r}")
    return int(m.group(1)) * _UNITS[m.group(2)]


def request_for(options: dict) -> ResourceRequest:
    """Exactly what the executor requests at admission (docker_executor)."""
    return ResourceRequest(ram_bytes=int(options.get("ram_request_bytes") or 256 * 1024 * 1024))


@dataclass(frozen=True)
class PreviewRow:
    job: str
    admitted_now: bool
    detail: str


def preview(plan: Plan, *, state_root: Path, observer: Any = None) -> List[PreviewRow]:
    from .runs import submit_options

    layout = JournalLayout.at(Path(state_root) / "journal")
    records = JournalReader(layout).replay().records if layout.root.exists() else []
    broker = ResourceBroker(
        observer=observer if observer is not None else host_observer(),
        ledger=reconstruct_ledger_from_journal(records),
        journal=None,
    )
    rows: List[PreviewRow] = []
    for job in plan.jobs:
        decision = broker.admit(physical_attempt_id=f"preview-{job.index}",
                                request=request_for(submit_options(job, plan)))
        rows.append(PreviewRow(job.name, decision.admitted,
                               decision.detail or "starts immediately"))
    return rows
