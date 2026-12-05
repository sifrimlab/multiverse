"""GUI v2 runtime switch (Docker | Apptainer): daemon control, settings, and
every view following the chosen runtime."""

from __future__ import annotations

import json
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from multiverse.app import daemon
from multiverse.app.gui_api import Gui


def _fake_python(tmp_path: Path, monkeypatch, body: str = 'echo "ran $*"') -> Path:
    fake = tmp_path / "fakepy"
    fake.write_text(f"#!/bin/sh\n{body}\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(sys, "executable", str(fake))
    return fake


def _wait_for(path: str, text: str) -> str:
    out = ""
    for _ in range(100):
        out = Gui.log_tail(path)
        if text in out:
            break
        time.sleep(0.05)
    return out


def test_start_daemon_runs_the_chosen_backend_detached(tmp_path, monkeypatch) -> None:
    _fake_python(tmp_path, monkeypatch)
    monkeypatch.setattr(Gui, "daemon_running", lambda self: False)
    r = Gui(tmp_path).start_daemon("apptainer")
    out = _wait_for(r["log"], "ran")
    assert f"-m multiverse daemon start --backend apptainer --state-root {tmp_path}" in out
    with pytest.raises(ValueError):
        Gui(tmp_path).start_daemon("slurm")
    monkeypatch.setattr(Gui, "daemon_running", lambda self: True)
    with pytest.raises(ValueError, match="stop it first"):
        Gui(tmp_path).start_daemon("docker")


def test_stop_daemon_signals_the_recorded_pid(tmp_path, monkeypatch) -> None:
    g = Gui(tmp_path)
    monkeypatch.setattr(Gui, "daemon_running", lambda self: False)
    with pytest.raises(ValueError):
        g.stop_daemon()
    proc = subprocess.Popen(["sleep", "60"])
    try:
        g.kroot.mkdir(parents=True)
        (g.kroot / daemon.INFO_NAME).write_text(json.dumps({"backend": "docker",
                                                            "pid": proc.pid}))
        monkeypatch.setattr(Gui, "daemon_running", lambda self: True)
        assert g.daemon_backend() == "docker"
        assert g.stop_daemon() == proc.pid
        assert proc.wait(timeout=10) == -15  # SIGTERM
    finally:
        if proc.poll() is None:
            proc.kill()


# --- runtime setting -------------------------------------------------------

def test_runtime_is_saved_per_state_root_and_defaults_sensibly(tmp_path, monkeypatch) -> None:
    from multiverse.app import gui_settings

    monkeypatch.setattr(gui_settings, "docker_ready", lambda: False)
    assert gui_settings.load(tmp_path) is None
    assert gui_settings.default_runtime(tmp_path) == "apptainer"  # no Docker answering
    assert gui_settings.default_runtime(tmp_path, daemon_backend="docker") == "docker"
    monkeypatch.setattr(gui_settings, "docker_ready", lambda: True)
    assert gui_settings.default_runtime(tmp_path) == "docker"
    (tmp_path / "gui.json").write_text('{"other": 1}')
    gui_settings.save(tmp_path, "apptainer")
    assert gui_settings.load(tmp_path) == "apptainer"
    assert json.loads((tmp_path / "gui.json").read_text())["other"] == 1  # kept
    assert gui_settings.default_runtime(tmp_path, daemon_backend="docker") == "apptainer"
    with pytest.raises(ValueError):
        gui_settings.save(tmp_path, "slurm")
    (tmp_path / "gui.json").write_text("not json")
    assert gui_settings.load(tmp_path) is None


def test_health_names_what_each_runtime_needs(tmp_path, monkeypatch) -> None:
    from multiverse.app import gui_settings

    monkeypatch.setenv("PATH", str(tmp_path))  # nothing on PATH
    [d] = gui_settings.health("docker")
    assert not d["ok"] and "no docker on PATH" in d["detail"]
    a, s = gui_settings.health("apptainer")
    assert not a["ok"] and not s["ok"] and "sbatch" in s["detail"]
    fake = tmp_path / "apptainer"
    fake.write_text('#!/bin/sh\necho "apptainer version 1.4.4"\n')
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    a, _ = gui_settings.health("apptainer")
    assert a == {"name": "apptainer", "ok": True, "detail": "apptainer version 1.4.4"}


# --- the GUI ---------------------------------------------------------------

st = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

GUI = Path(__file__).resolve().parents[2] / "multiverse" / "gui_v2.py"


@pytest.fixture
def fake_host(monkeypatch):
    """No real docker/apptainer probing and no daemon, whatever the host has."""
    from multiverse.app import gui_settings

    st.cache_data.clear()
    monkeypatch.setattr(gui_settings, "docker_ready", lambda: False)
    monkeypatch.setattr(gui_settings, "health", lambda rt: [
        {"name": rt, "ok": True, "detail": f"{rt} ok (fake)"}])
    yield
    st.cache_data.clear()


def _app(root: Path, tab: str = "Catalog", **state) -> AppTest:
    at = AppTest.from_file(str(GUI), default_timeout=30)
    at.session_state["v2_state_root"] = str(root)
    at.session_state["v2_tab"] = tab
    for k, v in state.items():
        at.session_state[k] = v
    return at.run()


def test_sidebar_switch_defaults_saves_and_shows_the_runtime(tmp_path, fake_host) -> None:
    from multiverse.app import gui_settings

    at = _app(tmp_path)
    assert not at.exception
    assert at.sidebar.radio(key="v2_runtime").value == "Apptainer"  # no Docker here
    assert "apptainer ok (fake)" in [c.value.lstrip("✓ ") for c in at.sidebar.caption]
    assert at.sidebar.button(key="v2_daemon_start").label == "Start Apptainer daemon"
    assert at.sidebar.checkbox(key="v2_daemon_degraded_apptainer").value is True
    assert gui_settings.load(tmp_path) is None  # nothing saved until the user switches
    at.sidebar.radio(key="v2_runtime").set_value("Docker").run()
    assert gui_settings.load(tmp_path) == "docker"
    assert at.sidebar.button(key="v2_daemon_start").label == "Start Docker daemon"
    assert at.sidebar.checkbox(key="v2_daemon_degraded_docker").value is False
    assert _app(tmp_path).sidebar.radio(key="v2_runtime").value == "Docker"  # remembered


def test_sidebar_flags_a_daemon_serving_the_other_runtime(tmp_path, fake_host,
                                                          monkeypatch) -> None:
    from multiverse.app import gui_settings

    gui_settings.save(tmp_path, "apptainer")
    monkeypatch.setattr(Gui, "daemon_running", lambda self: True)
    Gui(tmp_path).kroot.mkdir(parents=True)
    (Gui(tmp_path).kroot / daemon.INFO_NAME).write_text(json.dumps({"backend": "docker",
                                                                    "pid": 1}))
    at = _app(tmp_path)
    assert not at.exception
    [err] = at.sidebar.error
    assert "running, Docker" in err.value and "cannot run Apptainer plans" in err.value
    assert at.sidebar.button(key="v2_daemon_stop").label == "Stop daemon"
    gui_settings.save(tmp_path, "docker")
    at = _app(tmp_path)
    assert not at.sidebar.error and "running, Docker" in at.sidebar.success[0].value


# --- Apptainer mode: the Slurm target and the Slurm jobs view ---------------

def _workdir(tmp_path: Path) -> Path:
    """A workdir as `hpc submit` leaves it: one finished job, one still queued."""
    from multiverse.scheduler import EXIT_FILE

    work = tmp_path / "work"
    rows = []
    for ws, jid, done in (("0000-aaaa", "101", True), ("0001-bbbb", "102", False)):
        d = work / ws
        d.mkdir(parents=True)
        (d / "frozen.json").write_text(json.dumps(
            {"options": {"dataset_slug": "pbmc", "model_slug": "pca"}}))
        if done:
            bundle = d / "state" / "bundle"
            bundle.mkdir(parents=True)
            (d / "result.json").write_text(json.dumps(
                {"primary_state": "ARTIFACT_SUCCESS", "artifact_dir": str(bundle),
                 "physical_attempt_id": "p1"}))
            (d / EXIT_FILE).write_text("0")
        rows.append({"adapter": "fake", "id": jid, "workspace": str(d), "cluster": None})
    (work / "handles.json").write_text(json.dumps(rows))
    return work


class _FakeAdapter:
    cancelled: list = []
    polled: list = []

    def poll(self, handle):
        from multiverse.scheduler import SchedState

        _FakeAdapter.polled.append(handle.id)
        return SchedState.PENDING

    def cancel(self, handle):
        _FakeAdapter.cancelled.append(handle.id)


def test_hpc_status_polls_only_unfinished_jobs_and_cancels(tmp_path, monkeypatch) -> None:
    from multiverse.app import hpc

    monkeypatch.setitem(hpc.ADAPTERS, "fake", _FakeAdapter)
    _FakeAdapter.polled, _FakeAdapter.cancelled = [], []
    work = _workdir(tmp_path)
    rows = hpc.status(work)
    assert [(r["model"], r["scheduler_state"], r["primary_state"]) for r in rows] == [
        ("pca", "DONE", "ARTIFACT_SUCCESS"), ("pca", "PENDING", "")]
    assert _FakeAdapter.polled == ["102"]  # the finished job costs no scheduler call
    assert hpc.cancel(work, ["102"]) == ["102"] and _FakeAdapter.cancelled == ["102"]
    hpc.record_workdir(tmp_path, work)
    hpc.record_workdir(tmp_path, work)
    assert [w["workdir"] for w in hpc.workdirs(tmp_path)] == [str(work.resolve())]


def test_plan_tab_submits_to_slurm_in_apptainer_mode(tmp_path, fake_host, monkeypatch) -> None:
    from multiverse.app import gui_settings
    from tests.unit.test_gui_v2 import _state

    root = _state(tmp_path)
    gui_settings.save(root, "apptainer")
    seen = {}
    monkeypatch.setattr(Gui, "hpc_submit_detached", lambda self, text, **kw:
                        seen.update(kw) or {"pid": 7, "log": "l", "workdir": kw["workdir"]})
    at = _app(root, "Run")
    at.text_area(key="v2_manifest").set_value(
        "schema_version: 2\nexperiment: exp-1\njobs:\n  - {dataset: pbmc, model: pca}\n").run()
    at.radio(key="v2_run_on").set_value("Slurm").run()
    assert not at.exception
    assert not [b for b in at.button if b.key == "v2_submit"]  # no daemon submit here
    assert at.text_input(key="v2_hpc_workdir").value == str(root / "hpc" / "exp-1")
    assert at.checkbox(key="v2_hpc_degraded").value is True  # pca has no digest
    at.text_input(key="v2_hpc_partition").set_value("batch")
    at.text_input(key="v2_hpc_clusters").set_value("c1")
    at.button(key="v2_hpc_submit").click().run()
    assert seen["scheduler"] == "slurm" and seen["accept_degraded"] is True
    assert seen["resources"]["partition"] == "batch" and seen["resources"]["clusters"] == "c1"
    assert any("Results → Slurm jobs" in s.value for s in at.success)


def test_hpc_submit_detached_runs_hpc_submit_with_resources(tmp_path, monkeypatch) -> None:
    _fake_python(tmp_path, monkeypatch)
    r = Gui(tmp_path).hpc_submit_detached(
        "schema_version: 2\n", workdir=str(tmp_path / "w"), accept_degraded=True,
        resources={"partition": "batch", "account": "", "time_minutes": 30, "gpus": 0},
        stage_dir="$TMPDIR")
    out = _wait_for(r["log"], "ran")
    assert (f"--workdir {tmp_path / 'w'} --scheduler slurm --state-root {tmp_path} "
            "--partition batch --time-minutes 30 --stage-dir $TMPDIR --accept-degraded") in out
    assert "--account" not in out and "--gpus" not in out
    from multiverse.app import hpc
    assert [w["workdir"] for w in hpc.workdirs(tmp_path)] == [str((tmp_path / "w").resolve())]
    with pytest.raises(ValueError):
        Gui(tmp_path).hpc_submit_detached("x", workdir="", scheduler="slurm")


def test_results_lists_slurm_jobs_in_apptainer_mode_only(tmp_path, fake_host,
                                                          monkeypatch) -> None:
    from multiverse.app import gui_settings, hpc

    monkeypatch.setitem(hpc.ADAPTERS, "fake", _FakeAdapter)
    work = _workdir(tmp_path)
    hpc.record_workdir(tmp_path, work)
    at = _app(tmp_path, "Results")  # Docker mode (saved below): no Slurm section
    gui_settings.save(tmp_path, "docker")
    at = _app(tmp_path, "Results")
    assert not [s for s in at.selectbox if s.key == "v2_hpc_workdir_pick"]
    gui_settings.save(tmp_path, "apptainer")
    at = _app(tmp_path, "Results")
    assert not at.exception
    [jobs] = [d.value for d in at.dataframe if "workspace" in d.value]
    assert list(jobs["primary_state"]) == ["ARTIFACT_SUCCESS", ""]
    assert at.multiselect(key="v2_hpc_cancel_ids").options == ["102"]
    assert any("verify" in t.value.lower() or "bundle" in t.value.lower() for t in at.text)
    at.selectbox(key="v2_hpc_job").set_value("0001-bbbb").run()
    assert any("No result yet (scheduler: PENDING)" in c.value for c in at.caption)


# --- Results, Report and Status follow the runtime ---------------------------

def test_results_show_this_runtimes_runs_unless_asked(tmp_path, fake_host) -> None:
    from multiverse.app import gui_settings
    from multiverse.index import open_index
    from multiverse.index.sqlite_index import INDEX_FILENAME

    with open_index(tmp_path / "kernel" / INDEX_FILENAME) as idx:
        idx.upsert_run({"physical_attempt_id": "d1", "primary_state": "FAILED",
                        "options": {"backend": "docker", "model_image": "pca:1"}})
        idx.upsert_run({"physical_attempt_id": "a1", "primary_state": "FAILED",
                        "options": {"model_image": "/sif/pca-1.0.0.sif"}})  # pre-0.3 record
        idx.upsert_run({"physical_attempt_id": "u1", "primary_state": "FAILED"})
    gui_settings.save(tmp_path, "apptainer")
    at = _app(tmp_path, "Results")
    assert not at.exception
    table = at.dataframe[0].value
    assert sorted(table["attempt"]) == ["a1", "u1"]
    assert dict(zip(table["attempt"], table["runtime"])) == {"a1": "Apptainer", "u1": "—"}
    at.checkbox(key="v2_all_runtimes").check().run()
    assert sorted(at.dataframe[0].value["attempt"]) == ["a1", "d1", "u1"]


def test_evaluation_backend_follows_the_runtime(tmp_path, monkeypatch) -> None:
    import subprocess

    from multiverse.evaluation import cohort as cohort_mod

    monkeypatch.setattr(cohort_mod, "load_latest_cohort",
                        lambda out: {"launch_id": "L", "members": [
                            {"submitted_attempt_id": "0000-a", "artifact_dir": "/b1"},
                            {"submitted_attempt_id": "0001-b", "artifact_dir": None}]})
    monkeypatch.setattr(cohort_mod, "update_cohort_artifact_dirs", lambda **kw: None)
    seen = []

    class P:
        pid = 1

    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: seen.append(cmd) or P())
    # Everything but the GUI runs in a container: Apptainer mode evaluates in the SIF.
    for runtime, flag in (("apptainer", "apptainer"), ("docker", "docker")):
        d = Gui(tmp_path, runtime=runtime).evaluate_detached(str(tmp_path))
        assert seen[-1][seen[-1].index("--backend") + 1] == flag
        assert (d["ready"], d["members"]) == (1, 2)  # a Slurm member collect filled in counts
    Gui(tmp_path).evaluate_detached(str(tmp_path))
    assert "--backend" not in seen[-1]  # no runtime chosen: `eval` decides (auto)


def test_status_view_reports_the_runtime(tmp_path, fake_host, monkeypatch) -> None:
    from multiverse.app import gui_settings

    gui_settings.save(tmp_path, "apptainer")
    at = _app(tmp_path, "Status")
    assert not at.exception
    assert at.subheader[0].value == "Runtime: Apptainer"
    assert any("apptainer ok (fake)" in s.value for s in at.success)
    assert any("evaluation runs in the evaluation sif" in c.value.lower() for c in at.caption)
    monkeypatch.setattr(Gui, "daemon_running", lambda self: True)
    Gui(tmp_path).kroot.mkdir(parents=True, exist_ok=True)
    (Gui(tmp_path).kroot / daemon.INFO_NAME).write_text(json.dumps({"backend": "docker"}))
    at = _app(tmp_path, "Status")
    assert any("daemon: running, Docker: it cannot run Apptainer plans" in e.value
               for e in at.error)


# --- review findings (adversarial review of the runtime overhaul) ------------

def test_sidebar_shows_a_booting_daemon_instead_of_a_second_start_button(
        tmp_path, fake_host, monkeypatch) -> None:
    proc = subprocess.Popen(["sleep", "60"])
    try:
        monkeypatch.setattr(Gui, "start_daemon", lambda self, rt, **k:
                            {"pid": proc.pid, "log": "daemon.log"})
        at = _app(tmp_path)
        at.sidebar.button(key="v2_daemon_start").click().run()
        at.run()  # any rerun while it boots (daemon not answering yet)
        assert not [b for b in at.sidebar.button if b.key == "v2_daemon_start"]
        assert any(f"starting (pid {proc.pid}" in i.value for i in at.sidebar.info)
        proc.kill()
        proc.wait()
        at.run()  # it died without serving: offer Start again
        assert at.sidebar.button(key="v2_daemon_start")
    finally:
        if proc.poll() is None:
            proc.kill()


def test_slurm_jobs_view_survives_failed_submits_and_scheduler_errors(
        tmp_path, fake_host, monkeypatch) -> None:
    from multiverse.app import gui_settings, hpc

    gui_settings.save(tmp_path, "apptainer")
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "handles.json").write_text("[]")  # sbatch refused the first job
    hpc.record_workdir(tmp_path, empty)
    at = _app(tmp_path, "Results")
    assert not at.exception
    assert any("No job was submitted there" in i.value for i in at.info)

    class Boom(_FakeAdapter):
        def cancel(self, handle):
            raise RuntimeError("scancel: Invalid job id specified")

    monkeypatch.setitem(hpc.ADAPTERS, "fake", Boom)
    work = _workdir(tmp_path)
    hpc.record_workdir(tmp_path, work)
    monkeypatch.setattr(hpc, "collect_all", lambda w: (_ for _ in ()).throw(
        FileNotFoundError("sacct")))
    at = _app(tmp_path, "Results")
    at.selectbox(key="v2_hpc_workdir_pick").set_value(str(work.resolve())).run()
    at.button(key="v2_hpc_collect").click().run()
    assert not at.exception and any("collect failed" in e.value for e in at.error)
    at.multiselect(key="v2_hpc_cancel_ids").set_value(["102"]).run()
    at.button(key="v2_hpc_cancel").click().run()
    assert not at.exception and any("cancel failed" in e.value for e in at.error)


def test_only_queued_or_running_jobs_are_cancellable(tmp_path, monkeypatch) -> None:
    from multiverse.app import hpc
    from multiverse.scheduler import SchedState

    class Ended(_FakeAdapter):
        def poll(self, handle):  # Slurm ended it (timeout) without an exit file
            return SchedState.FAILED

    monkeypatch.setitem(hpc.ADAPTERS, "fake", Ended)
    rows = hpc.status(_workdir(tmp_path))
    assert [r["scheduler_state"] for r in rows] == ["DONE", "FAILED"]
    # The view offers only PENDING/RUNNING rows: none here.
    assert [r["id"] for r in rows if r["scheduler_state"] in ("PENDING", "RUNNING")] == []


def test_slurm_workdir_follows_the_manifest_until_the_user_types_one(
        tmp_path, fake_host) -> None:
    from multiverse.app import gui_settings
    from tests.unit.test_gui_v2 import _state

    root = _state(tmp_path)
    gui_settings.save(root, "apptainer")
    m = "schema_version: 2\nexperiment: {}\njobs:\n  - {{dataset: pbmc, model: pca}}\n"
    at = _app(root, "Run")
    at.text_area(key="v2_manifest").set_value(m.format("first")).run()
    at.radio(key="v2_run_on").set_value("Slurm").run()
    assert at.text_input(key="v2_hpc_workdir").value == str(root / "hpc" / "first")
    at.text_area(key="v2_manifest").set_value(m.format("second")).run()
    assert at.text_input(key="v2_hpc_workdir").value == str(root / "hpc" / "second")
    at.text_input(key="v2_hpc_workdir").set_value("/shared/mine").run()
    at.text_area(key="v2_manifest").set_value(m.format("third")).run()
    assert at.text_input(key="v2_hpc_workdir").value == "/shared/mine"  # the user's choice


def test_hpc_submit_detached_passes_an_absolute_workdir(tmp_path, monkeypatch) -> None:
    _fake_python(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    r = Gui(tmp_path).hpc_submit_detached("schema_version: 2\n", workdir="rel/w")
    assert r["workdir"] == str(tmp_path / "rel" / "w")
    assert f"--workdir {tmp_path / 'rel' / 'w'} " in _wait_for(r["log"], "ran")


def test_handles_are_rewritten_atomically(tmp_path) -> None:
    from multiverse.app import hpc
    from multiverse.scheduler import Handle

    hpc._save_handles(tmp_path, [Handle("local", "1", tmp_path / "a", None)])
    hpc._save_handles(tmp_path, [Handle("local", "2", tmp_path / "b", None)])
    assert [r["id"] for r in json.loads((tmp_path / "handles.json").read_text())] == ["1", "2"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["handles.json"]  # no temp left


def test_a_different_plan_in_the_same_workdir_records_a_new_launch(tmp_path) -> None:
    from multiverse.app import hpc
    from multiverse.app.manifest import parse
    from multiverse.app.plan import EmptyCatalog, build_plan
    from multiverse.evaluation.cohort import load_latest_cohort

    def plan(params):
        return build_plan(parse({"schema_version": 2, "experiment": "e", "jobs": [
            {"dataset": {"slug": "d", "path": "/d.h5mu", "n_obs": 4},
             "model": {"slug": "m", "image": "i"}, "params": params}]}).manifest, EmptyCatalog())

    a, b = plan({"k": 1}), plan({"k": 2})
    first = hpc.record_cohort(a, tmp_path, "a")
    assert first and hpc.record_cohort(a, tmp_path, "a") is None  # same plan: resume
    second = hpc.record_cohort(b, tmp_path, "b")
    assert second and second != first
    cohort = load_latest_cohort(tmp_path)
    assert cohort["launch_id"] == second
    assert [m["submitted_attempt_id"] for m in cohort["members"]] == [
        hpc.workspace_name(b.jobs[0])]
