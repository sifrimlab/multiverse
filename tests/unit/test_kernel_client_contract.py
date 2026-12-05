"""One contract, two adapters (APP-LAYER-REDESIGN §3.4).

Every test runs against both ``InProcessClient`` and the Unix-socket client,
so the two cannot drift. Includes the journaled ``tombstone_run`` verb, which
must survive ``rebuild-index`` (correctness defect 1).
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from multiverse.client import ApiError, InProcessClient, KernelSocketClient, serve_kernel
from multiverse.index import open_index, rebuild_index
from multiverse.mvd import Kernel, KernelConfig, PrimaryState, SyntheticRunExecutor
from multiverse.promotion import StoreLayout


@asynccontextmanager
async def _client(kind: str, kernel: Kernel, tmp_path: Path):
    if kind == "in_process":
        yield InProcessClient(kernel=kernel)
        return
    sock = Path("/tmp") / f"mvk-{abs(hash(str(tmp_path))) % 10**8}.sock"  # AF_UNIX path limit
    async with serve_kernel(kernel, socket_path=sock):
        client = KernelSocketClient(sock)
        await client.connect()
        try:
            yield client
        finally:
            await client.close()


@pytest.fixture(params=["in_process", "socket"])
def kind(request) -> str:
    return request.param


def _kernel(tmp_path: Path, outcome: str = "success") -> Kernel:
    return Kernel(KernelConfig(state_root=tmp_path / "state"),
                  executor=SyntheticRunExecutor(outcome))


def _run(coro):
    return asyncio.run(coro)


def test_submit_query_list(kind, tmp_path) -> None:
    kernel = _kernel(tmp_path)

    async def go():
        async with _client(kind, kernel, tmp_path) as c:
            attempt = await c.submit_run(manifest_path="/m.yaml")
            await kernel._execution_tasks[attempt]
            snap = await c.query_run(physical_attempt_id=attempt)
            assert snap["primary_state"] == PrimaryState.ARTIFACT_SUCCESS.value
            assert snap["hidden"] is False
            assert [r["physical_attempt_id"] for r in await c.list_runs()] == [attempt]
            assert (await c.health())
    _run(go())


def test_unknown_run_is_not_found(kind, tmp_path) -> None:
    async def go():
        async with _client(kind, _kernel(tmp_path), tmp_path) as c:
            with pytest.raises(ApiError) as exc:
                await c.query_run(physical_attempt_id="nope")
            assert exc.value.code == "NOT_FOUND"
    _run(go())


class _GatedExecutor(SyntheticRunExecutor):
    """Success path that waits for ``gate`` so the run is observably live."""

    def __init__(self) -> None:
        super().__init__("success")
        self.gate = asyncio.Event()

    async def execute(self, *, record, kernel) -> None:
        await self.gate.wait()
        await super().execute(record=record, kernel=kernel)


def test_tombstone_live_run_is_invalid_argument(kind, tmp_path) -> None:
    executor = _GatedExecutor()
    kernel = Kernel(KernelConfig(state_root=tmp_path / "state"), executor=executor)

    async def go():
        async with _client(kind, kernel, tmp_path) as c:
            attempt = await c.submit_run(manifest_path="/m.yaml")
            with pytest.raises(ApiError) as exc:  # still PENDING: not terminal
                await c.tombstone_run(physical_attempt_id=attempt)
            assert exc.value.code == "INVALID_ARGUMENT"
            executor.gate.set()
            await kernel._execution_tasks[attempt]
    _run(go())


def test_tombstone_is_journaled_and_survives_rebuild_index(kind, tmp_path) -> None:
    kernel = _kernel(tmp_path)
    state = tmp_path / "state"

    async def go():
        async with _client(kind, kernel, tmp_path) as c:
            keep = await c.submit_run(manifest_path="/a.yaml")
            hide = await c.submit_run(manifest_path="/b.yaml")
            for a in (keep, hide):
                await kernel._execution_tasks[a]
            await c.tombstone_run(physical_attempt_id=hide, reason="duplicate")
            await c.tombstone_run(physical_attempt_id=hide)  # idempotent
            assert (await c.query_run(physical_attempt_id=hide))["hidden"] is True
        await kernel.shutdown()
        return keep, hide

    keep, hide = _run(go())
    index = open_index(state / "index.sqlite")
    try:
        rebuild_index(index=index, state_root=state, store=StoreLayout(root=state / "store").ensure())
        listed = [r["physical_attempt_id"] for r in index.list_runs()]
        assert keep in listed and hide not in listed
        assert hide in [r["physical_attempt_id"] for r in index.list_runs(include_hidden=True)]
    finally:
        index.close()
    # A restarted kernel replays the tombstone too.
    reborn = _kernel(tmp_path)
    reborn.replay_from_journal()
    assert _run(reborn.query_run(physical_attempt_id=hide))["hidden"] is True
