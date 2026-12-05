"""Appraiser: estimates only from history; refuses without it."""

from __future__ import annotations

from pathlib import Path

from multiverse.app.appraiser import Estimate, appraise, estimate, history
from multiverse.app.manifest import parse
from multiverse.app.plan import EmptyCatalog, build_plan
from multiverse.artifact import ProducedAt, StateTransition
from multiverse.index import open_index
from multiverse.index.sqlite_index import INDEX_FILENAME
from tests.unit.test_payload_digest import _manifest, _result_artifacts, _write

DIG = "sha256:" + "d" * 64


def _bundle(tmp_path: Path, name: str, seconds: float) -> Path:
    at0 = {"wall": "2026-01-01T00:00:00+00:00", "monotonic_ns": 0, "mvd_boot_id": "b"}
    at1 = {**at0, "monotonic_ns": int(seconds * 1e9)}
    m = _manifest(physical_attempt_id=name, owner_token=name, artifacts=_result_artifacts(),
                  produced_at=ProducedAt(wall="x", monotonic_ns=0, tz="UTC", mvd_boot_id="b"))
    m.state_transitions = [StateTransition("ADMITTED", "RUNNING", at0),
                           StateTransition("RUNNING", "TRAINING_SUCCEEDED", at1)]
    return _write(tmp_path, name, m)


def _plan(n_obs: int):
    doc = {"schema_version": 2, "experiment": "e", "jobs": [{
        "dataset": {"slug": "d", "path": "/d", "n_obs": n_obs},
        "model": {"slug": "m", "image": f"m@{DIG}", "image_digest": DIG}}]}
    return build_plan(parse(doc).manifest, EmptyCatalog())


def test_estimates_from_similar_history_and_refuses_without(tmp_path) -> None:
    idx_path = tmp_path / "k" / INDEX_FILENAME
    with open_index(idx_path) as idx:
        for i, secs in enumerate((600, 900, 1200)):
            b = _bundle(tmp_path, f"b{i}", secs)
            idx.upsert_run({"physical_attempt_id": f"a{i}", "primary_state": "ARTIFACT_SUCCESS",
                            "artifact_dir": str(b),
                            "options": {"image_digest": DIG, "dataset_n_obs": 1000 + i}})
    hist = history([idx_path])
    assert sorted(w for _, _, w in hist) == [600.0, 900.0, 1200.0]
    e = estimate(_plan(1100).jobs[0], hist)
    assert (e.samples, e.median_s, e.low_s, e.high_s) == (3, 900.0, 600.0, 1200.0)
    assert "15.0 min" in e.render()
    far = estimate(_plan(10_000).jobs[0], hist)  # 10x bigger: not similar
    assert far.samples == 0 and "calibration pilot" in far.render()
    text = appraise(_plan(1000), [idx_path, tmp_path / "missing.db"])
    assert "3 past run(s)" in text
    assert isinstance(e, Estimate)
