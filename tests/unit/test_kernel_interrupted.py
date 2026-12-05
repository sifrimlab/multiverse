"""A restarted daemon ends the runs a dead daemon left non-terminal.

Real failure (2026-12-04): the node session that ran the daemon ended while
two mowgli runs were RUNNING; the restarted daemon replayed them as RUNNING
and reported them active for ever, with no container behind them.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from multiverse.journal import JournalLocked
from multiverse.mvd import Kernel, KernelConfig, NullRunExecutor, PrimaryState

P = PrimaryState


class _StopsAt:
    """Drives each run along ``path`` and then hangs, like a live container."""

    name = "stops-at"

    def __init__(self, path):
        self.path = path

    async def execute(self, *, record, kernel) -> None:
        for state in self.path[record.options.get("which", "run")]:
            await kernel.transition(record.physical_attempt_id, to_state=state)
        await asyncio.Event().wait()


PATHS = {
    "run": [P.ADMITTED, P.RUNNING],
    "pending": [],
    "cancel": [P.ADMITTED, P.RUNNING, P.CANCEL_REQUESTED],
    "promote": [P.ADMITTED, P.RUNNING, P.TRAINING_SUCCEEDED, P.PROMOTING],
    "trained": [P.ADMITTED, P.RUNNING, P.TRAINING_SUCCEEDED],
    "done": [P.ADMITTED, P.RUNNING, P.TRAINING_SUCCEEDED, P.PROMOTING, P.ARTIFACT_SUCCESS],
}


def _first_boot(state_root: Path):
    """Leave one run in each state, then 'die': drop the journal lock
    without letting the executor finish (asyncio.run cancels its tasks)."""

    async def go():
        k = Kernel(KernelConfig(state_root=state_root), executor=_StopsAt(PATHS))
        ids = {w: await k.submit_run(manifest_path=f"/m/{w}.yaml", options={"which": w})
               for w in PATHS}
        for _ in range(50):
            await asyncio.sleep(0)
        k._journal.close()  # what the kernel's death does to the flock
        return ids

    return asyncio.run(go())


def test_restart_ends_interrupted_runs_by_how_far_they_got(tmp_path: Path) -> None:
    root = tmp_path / "state"
    ids = _first_boot(root)

    async def second():
        k = Kernel(KernelConfig(state_root=root), executor=NullRunExecutor())
        k.replay_from_journal()
        done = await k.reconcile_interrupted()
        states = {w: (await k.query_run(physical_attempt_id=a))["primary_state"]
                  for w, a in ids.items()}
        reason = (await k.query_run(physical_attempt_id=ids["run"]))["failure_reason"]
        again = await k.reconcile_interrupted()
        await k.shutdown()
        return done, states, reason, again

    done, states, reason, again = asyncio.run(second())
    assert states == {"run": "FAILED", "pending": "FAILED", "cancel": "CANCELLED",
                      "promote": "RECOVERY_PENDING", "trained": "TRAINING_SUCCEEDED",
                      "done": "ARTIFACT_SUCCESS"}
    assert {d["physical_attempt_id"] for d in done} == {
        ids[w] for w in ("run", "pending", "cancel", "promote")}
    assert reason.startswith("interrupted:") and "RUNNING" in reason
    assert again == []  # idempotent within a boot

    async def third():  # and durable: a later boot replays the end states
        k = Kernel(KernelConfig(state_root=root), executor=NullRunExecutor())
        k.replay_from_journal()
        assert await k.reconcile_interrupted() == []
        s = (await k.query_run(physical_attempt_id=ids["run"]))["primary_state"]
        await k.shutdown()
        return s

    assert asyncio.run(third()) == "FAILED"


def test_a_live_kernel_keeps_the_journal_so_its_runs_are_never_reconciled(tmp_path: Path) -> None:
    """The safety argument: a second kernel cannot even open a held journal."""
    root = tmp_path / "state"

    async def go():
        k1 = Kernel(KernelConfig(state_root=root), executor=_StopsAt(PATHS))
        await k1.submit_run(manifest_path="/m/run.yaml", options={"which": "run"})
        await asyncio.sleep(0)
        with pytest.raises(JournalLocked):
            Kernel(KernelConfig(state_root=root), executor=NullRunExecutor())
        await k1.shutdown()

    asyncio.run(go())


def test_orphan_containers_are_removed_best_effort(tmp_path: Path) -> None:
    root = tmp_path / "state"
    ids = _first_boot(root)
    removed = []

    class _Info:
        def __init__(self, cid):
            self.container_id = cid

    class _Engine:
        def list_by_labels(self, *, labels):
            return [_Info("c-" + labels["multiverse.run_id"][:4])]

        def remove(self, cid, *, force=False):
            assert force
            removed.append(cid)

    class _Exec(NullRunExecutor):
        supervisor = type("S", (), {"engine": _Engine()})()

    async def go():
        k = Kernel(KernelConfig(state_root=root), executor=_Exec())
        k.replay_from_journal()
        await k.reconcile_interrupted()
        await k.shutdown()

    asyncio.run(go())
    assert sorted(removed) == sorted("c-" + ids[w][:4] for w in ("run", "pending", "cancel", "promote"))
