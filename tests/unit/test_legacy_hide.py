"""Imported legacy runs can be hidden: journaled, idempotent, survives rebuild-index."""

from __future__ import annotations

import asyncio

import pytest

from multiverse.app.compose import build_kernel
from multiverse.app.evaluation import MaintenanceService
from multiverse.app.runs import RunService
from multiverse.artifact import BootContext
from multiverse.client import InProcessClient
from multiverse.docker_supervisor.client import InMemoryContainerEngine
from multiverse.journal import JournalKind, JournalLayout, JournalReader, JournalWriter


def _import_legacy(root) -> None:
    w = JournalWriter(JournalLayout.at(root / "journal").ensure(), boot_id=BootContext.new(mvd_version="t").boot_id)
    w.append(JournalKind.LEGACY_IMPORT, physical_attempt_id="legacy-7",
             payload={"legacy_run_id": 7, "status": "success"})
    w.commit()
    w.close()


def test_hide_legacy_import_is_journaled_and_survives_rebuild(tmp_path) -> None:
    _import_legacy(tmp_path)
    MaintenanceService(tmp_path).rebuild_index()
    kernel = build_kernel(backend="docker", state_root=tmp_path, accept_degraded=True,
                          engine=InMemoryContainerEngine())
    svc = RunService(InProcessClient(kernel=kernel), tmp_path)
    assert [r["physical_attempt_id"] for r in svc.list()] == ["legacy-7"]
    asyncio.run(svc.hide("legacy-7", reason="not mine"))
    asyncio.run(svc.hide("legacy-7"))  # idempotent
    tombs = [r for r in JournalReader(JournalLayout.at(tmp_path / "journal")).replay().records
             if r.kind is JournalKind.RUN_TOMBSTONED]
    assert len(tombs) == 1 and svc.list() == []
    MaintenanceService(tmp_path).rebuild_index()
    assert svc.list() == [] and len(svc.list(include_hidden=True)) == 1


def test_hide_unknown_run_still_refused(tmp_path) -> None:
    kernel = build_kernel(backend="docker", state_root=tmp_path, accept_degraded=True,
                          engine=InMemoryContainerEngine())
    with pytest.raises(Exception):
        asyncio.run(kernel.tombstone_run(physical_attempt_id="nope"))
