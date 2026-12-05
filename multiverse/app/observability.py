"""MLflow and Optuna for the GUI: where they are, whether they answer, and
their UIs as containers (everything but the GUI runs in a container).

Both are projections: the bundles and the Optuna storage are the record, the
UIs only show them. Settings are saved per state root (``gui.json``):

- ``mlflow_tracking_uri``: the store ``mlflow-sync`` writes to. Default:
  ``$MLFLOW_TRACKING_URI``, else a SQLite store under the state root (no
  server needed; the GUI runs the MLflow UI container on it).
- ``mlflow_ui_url``: what "Open MLflow" opens. Default: the tracking URI when
  it is a server, else ``http://127.0.0.1:<MLFLOW_PORT>`` (the UI container).
- ``optuna_storage``: the study storage sweeps write to. Default: the one
  sweeps use, ``sqlite:///<kernel root>/optuna.db``.
- ``optuna_ui_url``: ``http://127.0.0.1:<OPTUNA_PORT>`` (the dashboard container).

The UIs run in the GUI runtime's containers: Docker images built from
``docker-env/{mlflow,optuna}.Dockerfile`` (as ``make services-up``), or SIFs
built from ``docker-env/{mlflow,optuna}.def`` (Apptainer shares the host
network, so they bind 127.0.0.1). On a cluster reach them with the same SSH
port forward as the GUI.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..ports import mlflow_port, optuna_port
from . import gui_settings
from .services import kernel_root

SERVICES = ("mlflow", "optuna")


def mlflow_tracking_uri(state_root: Path) -> str:
    return (gui_settings.get(state_root, "mlflow_tracking_uri")
            or os.environ.get("MLFLOW_TRACKING_URI")
            or f"sqlite:///{(Path(state_root) / 'mlflow' / 'mlflow.db').resolve()}")


def _is_server(uri: str) -> bool:
    return uri.startswith(("http://", "https://"))


def mlflow_ui_url(state_root: Path) -> str:
    saved = gui_settings.get(state_root, "mlflow_ui_url") or os.environ.get("MLFLOW_UI_URL")
    if saved:
        return str(saved).rstrip("/")
    uri = mlflow_tracking_uri(state_root)
    return uri.rstrip("/") if _is_server(uri) else f"http://127.0.0.1:{mlflow_port()}"


def optuna_storage(state_root: Path) -> str:
    """The storage sweeps write to unless a manifest names another
    (``app.sweeps.run_sweep``: ``sqlite:///<kernel root>/optuna.db``)."""
    return (gui_settings.get(state_root, "optuna_storage")
            or f"sqlite:///{kernel_root(Path(state_root)) / 'optuna.db'}")


def optuna_ui_url(state_root: Path) -> str:
    saved = gui_settings.get(state_root, "optuna_ui_url") or os.environ.get("OPTUNA_UI_URL")
    return str(saved).rstrip("/") if saved else f"http://127.0.0.1:{optuna_port()}"


def configure(state_root: Path, **values: Optional[str]) -> None:
    """Save MLflow / Optuna settings; "" or None resets one to its default."""
    allowed = {"mlflow_tracking_uri", "mlflow_ui_url", "optuna_storage", "optuna_ui_url"}
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"unknown setting(s): {', '.join(sorted(unknown))}")
    gui_settings.update(state_root, **{k: (v.strip() or None) if isinstance(v, str) else v
                                       for k, v in values.items()})


def answers(url: str, timeout: float = 1.5) -> bool:
    """The service at ``url`` answers HTTP (any status below 500)."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:  # noqa: S310 (local URL)
            return r.status < 500
    except urllib.error.HTTPError as exc:
        return exc.code < 500
    except (urllib.error.URLError, OSError, ValueError):
        return False


SPECS: Dict[str, Dict[str, Any]] = {
    "mlflow": {"image": "multiverse-mlflow:3.12.0", "sif": "multiverse-mlflow-3.12.0.sif",
               "dockerfile": "docker-env/mlflow.Dockerfile", "def": "docker-env/mlflow.def",
               "container_port": 5000, "label": "the MLflow UI"},
    "optuna": {"image": "multiverse-optuna:4.8.0", "sif": "multiverse-optuna-4.8.0.sif",
               "dockerfile": "docker-env/optuna.Dockerfile", "def": "docker-env/optuna.def",
               "container_port": 8080, "label": "the Optuna dashboard"},
}


def _checkout() -> Optional[Path]:
    """The source checkout holding ``docker-env/`` (service recipes)."""
    here = Path(__file__).resolve()
    return next((d for d in here.parents if (d / "docker-env").is_dir()
                 and (d / "pyproject.toml").is_file()), None)


def _sif_dir(state_root: Path) -> Path:
    return Path(os.environ.get("MULTIVERSE_SIF_DIR") or Path(state_root) / "sif").expanduser()


def container_ref(state_root: Path, name: str, runtime: str) -> str:
    """The Docker image tag or the SIF path of a service."""
    spec = SPECS[name]
    return spec["image"] if runtime == "docker" else str(_sif_dir(state_root) / spec["sif"])


def container_built(state_root: Path, name: str, runtime: str) -> bool:
    ref = container_ref(state_root, name, runtime)
    if runtime == "docker":
        from .preflight import image_present

        return bool(image_present(ref)[0])
    return Path(ref).is_file()


def _tool(runtime: str) -> Optional[str]:
    if runtime == "docker":
        return shutil.which("docker")
    return shutil.which("apptainer") or shutil.which("singularity")


def status(state_root: Path, runtime: str = "docker") -> Dict[str, Dict[str, Any]]:
    """``{mlflow: {...}, optuna: {...}}`` for ``runtime``: url, store, online,
    its container (``container``: image or SIF, ``built``), the one this GUI
    started (``running``, ``pid``/``container_name``, ``log``) and a build in
    progress (``building``)."""
    m_url, o_url = mlflow_ui_url(state_root), optuna_ui_url(state_root)
    out = {
        "mlflow": {"url": m_url, "store": mlflow_tracking_uri(state_root),
                   "online": answers(m_url + "/health") or answers(m_url)},
        "optuna": {"url": o_url, "store": optuna_storage(state_root),
                   "online": answers(o_url)},
    }
    for name in SERVICES:
        proc = _started(state_root, name)
        build = _building(state_root, name)
        out[name].update(
            runtime=runtime, container=container_ref(state_root, name, runtime),
            built=container_built(state_root, name, runtime),
            tool=_tool(runtime) is not None, buildable=_checkout() is not None,
            running=bool(proc), pid=(proc or {}).get("pid"),
            container_name=(proc or {}).get("container"), log=(proc or {}).get("log"),
            building=bool(build), build_log=(build or {}).get("log"),
            # kept for callers that asked "can the GUI start it?"
            startable=_tool(runtime) is not None)
    return out


def _started(state_root: Path, name: str) -> Optional[Dict[str, Any]]:
    proc = gui_settings.get(state_root, f"{name}_process")
    if not isinstance(proc, dict):
        return None
    if proc.get("runtime") == "docker":
        r = _run(["docker", "inspect", "-f", "{{.State.Running}}", str(proc.get("container"))])
        return proc if r is not None and r.returncode == 0 and r.stdout.strip() == "true" else None
    return proc if _alive(proc.get("pid")) else None


def _building(state_root: Path, name: str) -> Optional[Dict[str, Any]]:
    b = gui_settings.get(state_root, f"{name}_build")
    return b if isinstance(b, dict) and _alive(b.get("pid")) else None


def _run(cmd: List[str], timeout: float = 30) -> Optional[subprocess.CompletedProcess]:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None


def _alive(pid: Any) -> bool:
    try:
        os.kill(int(pid), 0)
    except (OSError, TypeError, ValueError):
        return False
    try:  # reap our own exited child so it does not count as alive
        done, _ = os.waitpid(int(pid), os.WNOHANG)
        return done == 0
    except ChildProcessError:
        return True
    except OSError:
        return False


def _port(url: str, default: int) -> int:
    return urllib.parse.urlparse(url).port or default


def _sqlite_file(uri: str, what: str) -> Path:
    if not uri.startswith("sqlite:///"):
        raise ValueError(f"{what} is not a sqlite:/// store ({uri}): a server store runs "
                         "where it lives; point the UI URL at it in Settings")
    return Path(uri[len("sqlite:///"):]).expanduser()


def _log(state_root: Path, stem: str) -> Path:
    log = kernel_root(Path(state_root)) / "drivers" / f"{stem}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    return log


def build(state_root: Path, name: str, runtime: str, *, force: bool = False) -> Dict[str, Any]:
    """Build a service's container in the background: ``docker build`` of its
    Dockerfile, or ``apptainer build`` of its ``.def`` into the SIF directory
    (``$MULTIVERSE_SIF_DIR`` or ``<state root>/sif``)."""
    if name not in SERVICES:
        raise ValueError(f"unknown service {name!r}")
    if _building(state_root, name):
        raise ValueError(f"{SPECS[name]['label']} is already being built")
    if container_built(state_root, name, runtime) and not force:
        raise ValueError(f"{SPECS[name]['label']} is already built "
                         f"({container_ref(state_root, name, runtime)})")
    tool = _tool(runtime)
    if tool is None:
        raise ValueError(f"no {'docker' if runtime == 'docker' else 'apptainer'} on PATH")
    root = _checkout()
    if root is None:
        raise ValueError("the service recipes (docker-env/) are not here: build from a checkout")
    spec = SPECS[name]
    env = dict(os.environ)
    if runtime == "docker":
        cmd = [tool, "build", "-f", str(root / spec["dockerfile"]), "-t", spec["image"], str(root)]
    else:
        sif = Path(container_ref(state_root, name, runtime))
        sif.parent.mkdir(parents=True, exist_ok=True)
        cmd = [tool, "build"] + (["--force"] if force else []) + [str(sif), spec["def"]]
        if not (env.get("APPTAINER_CACHEDIR") or env.get("SINGULARITY_CACHEDIR")):
            cache = Path(state_root) / "cache" / "apptainer"
            cache.mkdir(parents=True, exist_ok=True)
            env["APPTAINER_CACHEDIR"] = str(cache)
    log = _log(state_root, f"{name}-build-{runtime}")
    with open(log, "ab") as fh:
        fh.write(("$ " + " ".join(cmd) + "\n").encode())
        fh.flush()
        proc = subprocess.Popen(cmd, cwd=str(root), env=env, stdout=fh, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
    gui_settings.update(state_root, **{f"{name}_build": {"pid": proc.pid, "log": str(log),
                                                         "runtime": runtime}})
    return {"pid": proc.pid, "log": str(log), "cmd": cmd}


def _binds(*paths: Path) -> List[str]:
    """Each directory as given and resolved (``/scratch/...`` may be a link to
    ``/lustre1/...``; MLflow records artifact locations by either)."""
    out: List[str] = []
    for p in paths:
        for q in (Path(p).absolute(), Path(p).resolve()):
            if str(q) not in out:
                out.append(str(q))
    return out


def start(state_root: Path, name: str, runtime: str = "docker") -> Dict[str, Any]:
    """Start a service's container on 127.0.0.1 at the configured URL's port,
    over the configured store: ``docker run -d`` or ``apptainer run``."""
    if name not in SERVICES:
        raise ValueError(f"unknown service {name!r}")
    spec = SPECS[name]
    if _started(state_root, name):
        raise ValueError(f"{spec['label']} is already running (started from this GUI)")
    s = status(state_root, runtime)[name]
    if s["online"]:
        raise ValueError(f"{spec['label']} already answers at {s['url']}")
    if not s["tool"]:
        raise ValueError(f"no {'docker' if runtime == 'docker' else 'apptainer'} on PATH")
    if not s["built"]:
        raise ValueError(f"{spec['label']} container is not built yet "
                         f"({s['container']}): build it first")
    if name == "mlflow":
        db = _sqlite_file(mlflow_tracking_uri(state_root), "the MLflow tracking store")
        env = {"DB_PATH": str(db), "ARTIFACT_ROOT": str(db.parent / "artifacts")}
    else:
        db = _sqlite_file(optuna_storage(state_root), "the Optuna storage")
        env = {"DB_PATH": str(db)}
    db.parent.mkdir(parents=True, exist_ok=True)
    port = _port(s["url"], mlflow_port() if name == "mlflow" else optuna_port())
    log = _log(state_root, f"{name}-ui")
    tool = _tool(runtime)
    if runtime == "docker":
        import hashlib

        cname = f"mvr-{name}-{hashlib.sha1(str(Path(state_root).resolve()).encode()).hexdigest()[:8]}"
        _run([tool, "rm", "-f", cname])  # a stopped one from an earlier session
        cmd = [tool, "run", "-d", "--rm", "--name", cname,
               "-p", f"127.0.0.1:{port}:{spec['container_port']}"]
        for b in _binds(db.parent):
            cmd += ["-v", f"{b}:{b}"]
        for k, v in env.items():
            cmd += ["-e", f"{k}={v}"]
        cmd.append(spec["image"])
        r = _run(cmd, timeout=120)
        if r is None or r.returncode != 0:
            raise ValueError(f"docker run failed: {((r.stderr or r.stdout) if r else '').strip()[-400:]}")
        proc = {"runtime": "docker", "container": cname, "log": str(log), "cmd": cmd}
        pid = None
    else:
        env.update(HOST="127.0.0.1", PORT=str(port), SQLITE_WAL="0")
        cmd = [tool, "run", "--cleanenv"]
        for b in _binds(db.parent):
            cmd += ["--bind", b]
        for k, v in env.items():
            cmd += ["--env", f"{k}={v}"]
        cmd.append(container_ref(state_root, name, runtime))
        with open(log, "ab") as fh:
            p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True)
        pid = p.pid
        proc = {"runtime": "apptainer", "pid": pid, "log": str(log), "cmd": cmd}
    gui_settings.update(state_root, **{f"{name}_process": proc})
    return {"pid": pid, "container": proc.get("container"), "log": str(log), "url": s["url"],
            "cmd": cmd}


def stop(state_root: Path, name: str) -> str:
    """Stop a service container this GUI started; returns what was stopped."""
    proc = _started(state_root, name)
    if not proc:
        gui_settings.update(state_root, **{f"{name}_process": None})
        raise ValueError(f"no {SPECS[name]['label']} started from this GUI is running")
    if proc.get("runtime") == "docker":
        _run(["docker", "stop", str(proc["container"])], timeout=60)
        what = str(proc["container"])
    else:
        os.killpg(int(proc["pid"]), signal.SIGTERM)
        what = f"pid {proc['pid']}"
    gui_settings.update(state_root, **{f"{name}_process": None})
    return what


def _store_exists(state_root: Path) -> bool:
    """Reading a ``sqlite:///`` store that is not there would create it (and
    its tables: minutes on Lustre): readers return nothing until a sync has."""
    uri = mlflow_tracking_uri(state_root)
    return not uri.startswith("sqlite:///") or Path(uri[len("sqlite:///"):]).is_file()


def experiment_url(base: str, experiment_id: Optional[str], run_id: Optional[str] = None) -> str:
    if not experiment_id:
        return base
    url = f"{base}/#/experiments/{experiment_id}"
    return f"{url}/runs/{run_id}" if run_id else url


def mlflow_experiments(state_root: Path) -> List[Dict[str, Any]]:
    """Experiments in the tracking store (name, id, runs), newest first."""
    if not _store_exists(state_root):
        return []
    from ..mlflow_sdk import get_mlflow_client

    client = get_mlflow_client(tracking_uri=mlflow_tracking_uri(state_root))
    out = []
    for e in client.search_experiments():
        out.append({"name": e.name, "id": e.experiment_id,
                    "artifact_location": e.artifact_location,
                    "last_update": getattr(e, "last_update_time", None)})
    return sorted(out, key=lambda e: e["last_update"] or 0, reverse=True)


def mlflow_runs(state_root: Path, experiment: str, *, history: bool = False,
                max_runs: int = 50) -> List[Dict[str, Any]]:
    """Runs of ``experiment`` (by name): status, metrics, params, newest first;
    with ``history``, each metric's last 30 values (live metrics)."""
    if not _store_exists(state_root):
        return []
    from ..mlflow_sdk import get_mlflow_client

    client = get_mlflow_client(tracking_uri=mlflow_tracking_uri(state_root))
    exp = client.get_experiment_by_name(experiment)
    if exp is None:
        return []
    rows = []
    for r in client.search_runs([exp.experiment_id], order_by=["attribute.start_time DESC"],
                                max_results=max_runs):
        row = {"run_id": r.info.run_id, "name": r.data.tags.get("mlflow.runName")
               or r.info.run_id[:8], "status": r.info.status,
               "start_time": r.info.start_time, "metrics": dict(r.data.metrics),
               "params": dict(r.data.params),
               "attempt": r.data.tags.get("multiverse.physical_attempt_id")}
        if history:
            row["history"] = {k: [m.value for m in client.get_metric_history(r.info.run_id, k)][-30:]
                              for k in r.data.metrics}
        rows.append(row)
    return rows


def find_mlflow_run(state_root: Path, attempt: str) -> Optional[Dict[str, str]]:
    """The MLflow run synced from ``attempt``: ``{experiment_id, run_id}``."""
    if not _store_exists(state_root):
        return None
    from ..mlflow_sdk import get_mlflow_client

    client = get_mlflow_client(tracking_uri=mlflow_tracking_uri(state_root))
    ids = [e.experiment_id for e in client.search_experiments()]
    if not ids:
        return None
    hits = client.search_runs(ids, filter_string=f"tags.`multiverse.physical_attempt_id` = '{attempt}'",
                              max_results=1)
    return {"experiment_id": hits[0].info.experiment_id, "run_id": hits[0].info.run_id} \
        if hits else None


def optuna_studies(storage: str) -> List[Dict[str, Any]]:
    """Studies in ``storage``: name, direction, trial counts, best value."""
    import optuna

    if storage.startswith("sqlite:///") and not Path(storage[len("sqlite:///"):]).exists():
        return []
    out = []
    for s in optuna.get_all_study_summaries(storage=storage):
        best = s.best_trial
        out.append({"study": s.study_name,
                    "direction": s.direction.name.lower() if s.direction else "",
                    "trials": s.n_trials,
                    "best value": best.value if best is not None else None,
                    "best params": dict(best.params) if best is not None else {},
                    "started": s.datetime_start})
    return sorted(out, key=lambda r: r["started"] or 0, reverse=True)


def optuna_trials(storage: str, study: str) -> List[Dict[str, Any]]:
    """Every trial of ``study``: number, state, value, params, its run."""
    import optuna

    st = optuna.load_study(study_name=study, storage=storage)
    rows = []
    for t in st.get_trials(deepcopy=False):
        rows.append({"trial": t.number, "state": t.state.name, "value": t.value,
                     **{f"param {k}": v for k, v in t.params.items()},
                     "attempt": t.user_attrs.get("physical_attempt_id"),
                     "bundle": t.user_attrs.get("artifact_dir"),
                     "duration (s)": round(t.duration.total_seconds(), 1) if t.duration else None})
    return rows
