"""GUI v2 at (small) scale: the seeded state root renders every view in both
runtimes. The 100 x 50 x 1000 timing budget is a manual check
(`python -m tests.fixtures.scale_state --root R --time`, docs/GUI.md)."""

from __future__ import annotations

import pytest

pytest.importorskip("streamlit")

from tests.fixtures.scale_state import VIEWS, seed, time_views  # noqa: E402


def test_seeded_state_renders_every_view_in_both_runtimes(tmp_path, gui_host_docker) -> None:
    from multiverse.app import hpc
    from multiverse.catalog import CatalogLog

    counts = seed(tmp_path, datasets=8, models=5, runs=60, workdirs=1, jobs_per_workdir=6)
    state = CatalogLog(tmp_path).state()
    assert (len(state.datasets), len(state.models)) == (8, 5)
    assert CatalogLog(tmp_path).verify() == counts["datasets"] + counts["models"]
    [w] = hpc.workdirs(tmp_path)
    assert len(hpc.status(w["workdir"])) == 6
    rows = time_views(tmp_path)
    assert [(r["runtime"], r["view"]) for r in rows if r["error"]] == []
    assert len(rows) == 2 * len(VIEWS)  # every view, both runtimes
