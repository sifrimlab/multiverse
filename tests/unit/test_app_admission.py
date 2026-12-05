"""AdmissionPreview agrees with the broker by construction (R2 exit)."""

from __future__ import annotations

import pytest

from multiverse.app.admission import parse_mem, preview, request_for
from multiverse.app.runs import submit_options
from multiverse.broker import HostMetrics, InMemoryHostObserver, ResourceBroker
from multiverse.journal import JournalKind, JournalLayout, JournalWriter
from tests.unit.test_app_runs import _plan

GiB = 1024**3


def _observer(free_gib: int):
    return InMemoryHostObserver(HostMetrics(ram_free_bytes=free_gib * GiB, ram_total_bytes=64 * GiB))


@pytest.mark.parametrize("text,expected", [("32g", 32 * GiB), ("512m", 512 * 1024**2),
                                           ("1024", 1024), ("2GB", 2 * GiB)])
def test_parse_mem(text, expected) -> None:
    assert parse_mem(text) == expected


def test_declared_memory_reaches_the_admission_request(tmp_path) -> None:
    plan = _plan(tmp_path, mem_limit="8g")
    assert request_for(submit_options(plan.jobs[0], plan)).ram_bytes == 8 * GiB


def test_preview_matches_real_broker_on_a_fixture_matrix(tmp_path) -> None:
    plan = _plan(tmp_path, mem_limit="8g", replicates=4)
    for free in (4, 8, 20, 64):
        rows = preview(plan, state_root=tmp_path / "s", observer=_observer(free))
        real = ResourceBroker(observer=_observer(free))
        actual = [real.admit(physical_attempt_id=str(i),
                             request=request_for(submit_options(j, plan))).admitted
                  for i, j in enumerate(plan.jobs)]
        assert [r.admitted_now for r in rows] == actual
    assert [r.admitted_now for r in preview(plan, state_root=tmp_path / "s",
                                            observer=_observer(20))] == [True, True, False, False]


def test_preview_accounts_for_in_flight_reservations(tmp_path) -> None:
    state = tmp_path / "s"
    journal = JournalWriter(JournalLayout.at(state / "journal").ensure(), boot_id="b")
    journal.append(JournalKind.RESERVATION_GRANTED, payload={"ram_bytes": 16 * GiB},
                   physical_attempt_id="running-1")
    journal.commit()
    journal.close()
    plan = _plan(tmp_path, mem_limit="8g")
    [row] = preview(plan, state_root=state, observer=_observer(20))
    assert not row.admitted_now and "reserved" in row.detail
