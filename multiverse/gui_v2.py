"""GUI v2 (APP-LAYER-REDESIGN R5): thin views over multiverse.app.

The default GUI (``make gui``). Imports nothing from multiverse except multiverse.app
(enforced in CI). Runs are submitted to the daemon, so closing the browser
never affects running work; listings come from the index only.

Every view has a route: ``?tab=<slug>`` opens it (catalog, configure, run,
results, report, analysis, status, settings) and the URL follows the view, so
a page can be bookmarked or shared. Deep links: ``?tab=results&run=<attempt>``,
``?tab=analysis&experiment=<name>`` and ``?tab=analysis&study=<name>``. GUI v1
slugs (registry, execute, mlflow, ...) still land on their successor view.
"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from multiverse.app import gui_settings
from multiverse.app.gui_api import Gui
from multiverse.app.manifest import TEMPLATES
from multiverse.app.services import state_root_or_default
from multiverse.app.triage import triage

TABS = ("Catalog", "Configure", "Run", "Results", "Report", "Analysis", "Status", "Settings")
ROUTES = {t.lower(): t for t in TABS}
SLUGS = {t: t.lower() for t in TABS}
# Old ``?tab=`` slugs (GUI v1 and the earlier v2 views) land on their successor.
TAB_REDIRECTS = {"registry": "Catalog", "jobs": "Configure", "params": "Configure",
                 "plan": "Run", "plan & run": "Run", "execute": "Run",
                 "mlflow": "Analysis", "optuna": "Analysis"}
RUNTIME_LABELS = {"docker": "Docker", "apptainer": "Apptainer"}
A_RUNTIME = {"docker": "a Docker", "apptainer": "an Apptainer"}
ACTIVE = {"PENDING", "ADMITTED", "RUNNING", "TRAINING_SUCCEEDED", "EVALUATING", "PROMOTING",
          "CANCEL_REQUESTED"}
OMICS = ["rna", "atac", "adt", "other"]


def _gui() -> Gui:
    root = st.session_state.get("v2_state_root") or str(state_root_or_default(None))
    return Gui(Path(root))


def _go(tab: str) -> None:
    """``on_click`` for "Go to …" buttons."""
    st.session_state["v2_tab"] = tab


def _go_button(label: str, tab: str, key: str) -> None:
    st.button(label, key=key, on_click=_go, args=(tab,))


# ============================================================== Catalog


def catalog_tab(gui: Gui) -> None:
    rows = gui.catalog()
    for note in gui.catalog_notes():
        st.warning(note)
    if not rows["datasets"] and not rows["models"]:
        _welcome(gui)
    st.subheader("Datasets")
    st.dataframe([{"slug": d.slug, "name": d.name, "omics": ", ".join(d.omics), "n_obs": d.n_obs,
                   "batch key": d.batch_key or "—", "cell-type key": d.cell_type_key or "—",
                   "content digest": d.content_digest or "— (run fingerprint)"}
                  for d in rows["datasets"]], hide_index=True)
    if not rows["datasets"]:
        st.info("The catalog has no datasets yet: register one below.")
    missing = gui.missing_data()
    if missing:
        slug = st.selectbox("Not preprocessed yet (processed file missing)", missing,
                            key="v2_prep_slug")
        if st.button("Preprocess", key="v2_preprocess"):
            with st.spinner(f"preprocessing {slug}…"):
                r = gui.preprocess(slug)
            (st.success if r["ok"] else st.error)("preprocessed" if r["ok"] else "preprocessing failed")
            st.code(r["output"] or "(no output)")
    unfingerprinted = [d.slug for d in rows["datasets"]
                       if not d.content_digest and d.slug not in missing]
    if unfingerprinted:
        slug = st.selectbox("Fingerprint dataset (makes it strict-acceptable)", unfingerprinted)
        if st.button("Fingerprint", key="fp"):
            for r in gui.fingerprint(slug):
                (st.error if "error" in r else st.success)(r.get("error") or f"{r['slug']}: {r['digest']}")
    with st.expander("Register a dataset or model"):
        _register(gui)
    st.subheader("Models")
    status = {(r["model"], r["version"]): r for r in gui.container_status()}
    col = "Apptainer SIF" if gui.runtime == "apptainer" else "Docker image"
    st.dataframe([{"slug": m.slug, "version": m.version, "omics": ", ".join(m.supported_omics),
                   "contract": f"{m.contract_version or '1'} {m.contract_status or ''}".strip(),
                   "image digest": m.image_digest or "— (degraded)",
                   col: (status.get((m.slug, m.version)) or {}).get("container") or "—",
                   "state": (status.get((m.slug, m.version)) or {}).get("state", "older version")}
                  for m in rows["models"]], hide_index=True)
    _container_builder(gui)
    with st.expander("Remove a dataset or model"):
        _remove(gui, rows)


def _welcome(gui: Gui) -> None:
    st.success("Welcome to Multiverse! Three steps to a first benchmark:")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**1. Register** a dataset (.h5ad / .h5mu) and the models to benchmark (here).")
    c2.markdown("**2. Configure** dataset × model jobs, hyperparameters and Optuna sweeps.")
    c3.markdown("**3. Run** them, then read **Results**, **Report** and **Analysis**.")


def _register(gui: Gui) -> None:
    kind = st.radio("Kind", ["dataset", "model", "dataset from fields", "model from fields"],
                    horizontal=True, key="v2_reg_kind")
    if kind == "dataset from fields":
        _register_fields(gui)
        return
    if kind == "model from fields":
        _register_model_fields(gui)
        return
    path = st.text_input("Path to dataset.yaml / model.yaml", key="v2_reg_path")
    update = st.checkbox("Replace if changed", key="v2_reg_update") if kind == "dataset" else False
    apptainer = gui.runtime == "apptainer"
    build = st.checkbox("Build the Apptainer SIF (in the background)" if apptainer
                        else "Build the Docker image", key="v2_reg_build") \
        if kind == "model" else False
    if st.button("Register", key="v2_register", disabled=not path):
        try:
            result = gui.register(kind, path, update=update, build=build and not apptainer)
            st.success(result.get("message") or f"{kind} registered")
            for note in result.get("notes") or []:
                st.caption(note)
            gui.track(f"{kind}_registered", source="manifest", build_local=bool(build))
            if build and apptainer and result.get("slug"):
                r = gui.build_sifs([result["slug"]])
                st.session_state.setdefault("v2_build_logs", []).insert(0, r["log"])
                st.info(f"building the SIF for {result['slug']} in the background")
        except Exception as exc:  # hardening refusals, bad manifests
            st.error(f"{type(exc).__name__}: {exc}")


def _register_fields(gui: Gui) -> None:
    """v1's "build manifest from fields": a processed file, or raw files to fuse."""
    c1, c2 = st.columns(2)
    name = c1.text_input("Dataset name", key="v2_f_name")
    slug = c2.text_input("Slug", key="v2_f_slug")
    omics = st.multiselect("Available omics", OMICS, key="v2_f_omics")
    processed_mode = st.radio("Registration mode", ["Processed file (.h5mu/.h5ad)",
                                                    "Raw files (run preprocessing)"],
                              horizontal=True, key="v2_f_mode").startswith("Processed")
    processed, raw = None, {}
    if processed_mode:
        processed = st.text_input("Path to processed .h5mu / .h5ad", key="v2_f_processed")
    else:
        for mod in omics:
            raw[mod] = st.text_input(f"Path to {mod.upper()} .h5ad", key=f"v2_f_raw_{mod}")
    c1, c2 = st.columns(2)
    batch = c1.text_input("obs batch key", value="batch", key="v2_f_batch")
    cell = c2.text_input("obs cell-type key", value="cell_type", key="v2_f_cell")
    if st.button("Register dataset", key="v2_f_register"):
        try:
            r = gui.register_dataset_fields(name=name, slug=slug, omics=omics,
                                            processed=processed or None, raw=raw or None,
                                            batch_key=batch, cell_type_key=cell)
            st.success(r.get("message") or "dataset registered")
            gui.track("dataset_registered", source="fields")
        except Exception as exc:  # validation and hardening refusals
            st.error(f"{type(exc).__name__}: {exc}")


def _register_model_fields(gui: Gui) -> None:
    """v1's model "from fields": a model.yaml with name, version, image, omics."""
    c1, c2 = st.columns(2)
    name = c1.text_input("Model name", key="v2_mf_name")
    version = c2.text_input("Version", value="0.1.0", key="v2_mf_version")
    image = st.text_input("Runtime image tag", placeholder="ghcr.io/org/model:0.1.0",
                          key="v2_mf_image")
    omics = st.multiselect("Supported omics", ["rna", "atac", "adt", "any"], key="v2_mf_omics")
    build = st.checkbox("Build the Docker image locally", key="v2_mf_build",
                        disabled=gui.runtime == "apptainer")
    if st.button("Register model", key="v2_mf_register"):
        try:
            r = gui.register_model_fields(name=name, version=version, image=image, omics=omics,
                                          build=build)
            st.success(r.get("message") or "model registered")
            gui.track("model_registered", source="fields", build_local=bool(build))
        except Exception as exc:
            st.error(f"{type(exc).__name__}: {exc}")


def _remove(gui: Gui, rows: dict) -> None:
    """v1's soft delete: hidden from new plans; runs, bundles and files stay."""
    st.caption("Removing hides a dataset or model from new plans. Past runs, bundles, images "
               "and files stay; registering it again brings it back.")
    c1, c2 = st.columns(2)
    ds = c1.selectbox("Dataset", ["—"] + [d.slug for d in rows["datasets"]], key="v2_rm_ds")
    if c1.button("Remove dataset", key="v2_rm_ds_btn", disabled=ds == "—"):
        st.session_state["v2_rm_confirm"] = ("dataset", ds, None)
    models = {f"{m.slug} {m.version}": (m.slug, m.version) for m in rows["models"]}
    mod = c2.selectbox("Model", ["—"] + list(models), key="v2_rm_model")
    if c2.button("Remove model", key="v2_rm_model_btn", disabled=mod == "—"):
        st.session_state["v2_rm_confirm"] = ("model", *models[mod])
    pending = st.session_state.get("v2_rm_confirm")
    if pending:
        kind, slug, version = pending
        st.warning(f"Remove {kind} **{slug}{' ' + version if version else ''}**? New plans "
                   "will not see it; historical runs are kept.")
        c1, c2 = st.columns(2)
        if c1.button(f"Confirm remove {kind}", key="v2_rm_yes", type="primary"):
            try:
                if kind == "dataset":
                    gui.remove_dataset(slug)
                else:
                    gui.remove_model(slug, version)
                gui.track(f"{kind}_removed")
                st.success(f"{kind} {slug} removed from the catalog")
            except ValueError as exc:
                st.error(str(exc))
            st.session_state.pop("v2_rm_confirm", None)
        if c2.button("Cancel", key="v2_rm_no"):
            st.session_state.pop("v2_rm_confirm", None)
            st.rerun()


SIF_METHODS = {"auto": None, "from pinned digest (strict)": "oci-digest",
               "Singularity/Apptainer .def (degraded)": "def-file",
               "local Docker daemon (degraded)": "docker-daemon"}


def _container_builder(gui: Gui) -> None:
    """Build the runtime's containers from the GUI (Docker images, or SIFs via
    `multiverse model build-sif`): one detached job, models one after another."""
    status = gui.container_status()
    apptainer = gui.runtime == "apptainer"
    what = "Apptainer SIFs" if apptainer else "Docker images"
    with st.expander(f"Build {what}", expanded=False):
        if not status:
            st.caption("Register a model first.")
            return
        if apptainer:
            st.caption("Auto derives the SIF from the pinned image digest when one is known "
                       "(strict-acceptable, ADR 0002); otherwise it uses the model's declared "
                       "`apptainer.build_from` / `.def` file, which runs degraded.")
        else:
            st.caption("`multiverse model build`: each model's Dockerfile, as declared in its "
                       "model.yaml.")
        names = [r["model"] for r in status]
        missing = [r["model"] for r in status if r["missing"]]
        c1, c2, c3 = st.columns(3)
        c1.button("Select all", key="v2_build_all",
                  on_click=lambda: st.session_state.update(v2_build_models=names))
        c2.button(f"Select missing ({len(missing)})", key="v2_build_missing_sel",
                  disabled=not missing,
                  on_click=lambda: st.session_state.update(v2_build_models=missing))
        c3.button("Clear", key="v2_build_none",
                  on_click=lambda: st.session_state.update(v2_build_models=[]))
        slugs = st.multiselect("Models", names, key="v2_build_models")
        method, force = None, False
        if apptainer:
            method = SIF_METHODS[st.selectbox("Method", list(SIF_METHODS), key="v2_sif_method")]
            force = st.checkbox("Overwrite an existing SIF (rebuild)", key="v2_sif_force")
        noun = "SIF" if apptainer else "image"
        label = (f"Build {noun}" if len(slugs) <= 1
                 else f"Build {len(slugs)} {noun}s (one after another)")
        if st.button(label, key="v2_build", disabled=not slugs):
            try:
                r = (gui.build_sifs(slugs, method=method, force=force) if apptainer
                     else gui.build_images_detached(slugs))
                st.session_state.setdefault("v2_build_logs", []).insert(0, r["log"])
                st.success(f"building {', '.join(slugs)} in the background (pid {r['pid']})")
            except Exception as exc:
                st.error(f"{type(exc).__name__}: {exc}")
        _build_logs(gui)


def _build_logs(gui: Gui) -> None:
    logs = st.session_state.get("v2_build_logs") or []
    if logs:
        st.button("Refresh build logs", key="v2_build_refresh")
    for log in logs[:3]:
        st.caption(log)
        st.code(gui.log_tail(log) or "(no output yet)")


# ============================================================== Configure


def _prep_overrides(defaults: dict, key: str) -> dict:
    """Per-job preprocessing overrides; blank fields keep the model's defaults."""
    with st.expander("Preprocessing overrides (optional)"):
        st.caption("Leave blank to use the model's built-in defaults.")
        c1, c2, c3, c4 = st.columns(4)
        ntg = c1.text_input("n_top_genes", str(defaults.get("n_top_genes", "") or ""),
                            key=key + "_ntg")
        nts = c2.text_input("normalization_target_sum",
                            str(defaults.get("normalization_target_sum", "") or ""), key=key + "_nts")
        logn = c3.selectbox("log_normalization", ["(model default)", "true", "false"],
                            key=key + "_log")
        scale = c4.selectbox("scale (all modalities)", ["(model default)", "true", "false"],
                             key=key + "_scale")
    prep: dict = {}
    try:
        if ntg.strip():
            prep["n_top_genes"] = int(ntg)
        if nts.strip():
            prep["normalization_target_sum"] = float(nts)
    except ValueError:
        st.error("n_top_genes must be an integer and normalization_target_sum a number")
    for name, v in (("log_normalization", logn), ("scale", scale)):
        if v != "(model default)":
            prep[name] = v == "true"
    return prep


def _field_widget(f, key: str):
    help_ = f.description or None
    if f.choices:
        opts = list(f.choices)
        return st.selectbox(f.name, opts, index=opts.index(f.default) if f.default in opts else 0,
                            key=key, help=help_)
    if f.type == "boolean":
        return st.checkbox(f.name, value=bool(f.default), key=key, help=help_)
    if f.type == "integer":
        return st.number_input(f.name, value=int(f.default) if f.default is not None else None,
                               min_value=int(f.minimum) if f.minimum is not None else None,
                               max_value=int(f.maximum) if f.maximum is not None else None,
                               step=1, key=key, help=help_)
    if f.type == "number":
        return st.number_input(f.name, value=float(f.default) if f.default is not None else None,
                               min_value=float(f.minimum) if f.minimum is not None else None,
                               max_value=float(f.maximum) if f.maximum is not None else None,
                               format="%g", key=key, help=help_)
    return st.text_input(f.name, value=str(f.default) if f.default is not None else "", key=key,
                         help=help_) or None


def _range_widget(f, key: str) -> dict:
    """The Optuna search space for one parameter: categorical choices, or a
    low/high range with a uniform or log distribution."""
    if f.choices or f.type == "boolean":
        choices = list(f.choices) if f.choices else [True, False]
        return {"type": "categorical",
                "choices": st.multiselect(f"{f.name}: choices", choices, default=choices, key=key)}
    is_int = f.type == "integer"
    base = f.default if isinstance(f.default, (int, float)) and f.default else 1
    lo_d = f.minimum if f.minimum is not None else (base / 2 if not is_int else max(1, int(base) // 2))
    hi_d = f.maximum if f.maximum is not None else base * 2
    c1, c2, c3 = st.columns(3)
    cast = int if is_int else float
    lo = c1.number_input(f"{f.name}: low", value=cast(lo_d), key=key + "_lo",
                         format=None if is_int else "%g")
    hi = c2.number_input(f"{f.name}: high", value=cast(hi_d), key=key + "_hi",
                         format=None if is_int else "%g")
    log = c3.checkbox("log scale", key=key + "_log",
                      help="Sample on a log scale (log-uniform), e.g. learning rates.")
    if lo >= hi:
        st.error(f"{f.name}: low must be below high")
    if log and lo <= 0:
        st.error(f"{f.name}: a log scale needs low > 0")
    return {"type": "int" if is_int else "float", "low": lo, "high": hi, "log": log}


def _job_form(gui: Gui, m: str, key: str, res: dict, metrics: list) -> dict:
    """One model's (or one pair's) settings: schema-driven parameters, the
    Optuna sweep, resources and preprocessing."""
    sweep_on = st.checkbox("Hyperparameter tuning (Optuna sweep; every trial is an identified "
                         "job)", key=f"{key}_sweep")
    params, space = {}, {}
    fields = gui.model_fields(m)
    for f in fields:
        if f.seed:
            st.caption(f"`{f.name}`: derived from the global seed (SPEC-01 seed table)")
            continue
        fkey = f"{key}_{f.name}"
        if sweep_on and (f.sweepable or f.type == "boolean") and st.checkbox(
                f"tune `{f.name}`", key=fkey + "_tune"):
            space[f.name] = _range_widget(f, fkey + "_range")
        else:
            params[f.name] = _field_widget(f, fkey)
    if not fields:
        st.info(f"No hyperparameter schema for {m}: give params as JSON.")
        raw = st.text_area("params (JSON; the model has no hyperparameter schema)", "{}",
                           key=f"{key}_raw")
        try:
            params = json.loads(raw or "{}")
            if not isinstance(params, dict):
                raise ValueError
        except ValueError:
            st.error("params must be a JSON object")
            params = {}
    c1, c2, c3 = st.columns(3)
    reps = c1.number_input("Replicates", min_value=1, value=1, step=1, key=f"{key}_reps")
    gpu = c2.checkbox("GPU", value=res["gpu"], key=f"{key}_gpu")
    mem = c3.text_input("Memory limit (e.g. 16g)", value=res["memory_limit"] or "",
                        key=f"{key}_mem")
    sweep = None
    if sweep_on:
        with st.container(border=True):
            st.markdown("**Sweep configuration (Optuna)**")
            if not space:
                st.warning("Tick `tune` on at least one parameter: a sweep needs a search space.")
            if metrics:
                st.selectbox("Known metrics of this model (from its bundles)", ["—"] + metrics,
                             key=f"{key}_metric_pick",
                             on_change=lambda k=key: st.session_state.update(
                                 {f"{k}_metric": st.session_state[f"{k}_metric_pick"]})
                             if st.session_state[f"{k}_metric_pick"] != "—" else None)
            s1, s2, s3 = st.columns(3)
            sweep = {"metric": s1.text_input("Metric to optimise (key in metrics.json)",
                                             metrics[0] if metrics else "model_metrics.",
                                             key=f"{key}_metric"),
                     "direction": s2.selectbox("Direction", ["maximize", "minimize"],
                                               key=f"{key}_dir"),
                     "n_trials": s3.number_input("Trials", min_value=1, value=10,
                                                 key=f"{key}_trials"),
                     "space": space}
            storage = st.text_input("Study storage (blank: this state root's optuna.db)",
                                    key=f"{key}_storage")
            if storage.strip():
                sweep["storage"] = storage.strip()
    prep = _prep_overrides(res.get("preprocessing") or {}, f"{key}_prep")
    return {"params": params, "replicates": reps, "gpu": gpu, "mem_limit": mem or None,
            "sweep": sweep, "preprocessing": prep}


def _manifest_store(text: str) -> None:
    """The manifest the Run view works on: kept outside the widget so it
    survives switching views (Streamlit drops undrawn widgets' state)."""
    st.session_state["v2_manifest_store"] = text
    st.session_state["v2_manifest"] = text


def _prefill_builder(gui: Gui, text: str) -> int:
    """Load a manifest into the builder's widgets (v1's "Load Manifest
    Settings", but keeping resources, preprocessing and sweeps)."""
    doc = gui.parse_for_builder(text)
    ss = st.session_state
    ss["v2_b_exp"] = doc["experiment"]
    ss["v2_b_seed"] = int(doc["global_seed"])
    pairs = {f"{d} × {m}" for d, m in gui.compatible_pairs()}
    chosen, per_pair = [], {}
    for j in doc["jobs"]:
        label = f"{j['dataset']} × {j['model']}"
        if label in pairs and label not in chosen:
            chosen.append(label)
        per_pair.setdefault(j["model"], []).append(j)
    ss["v2_b_pairs"] = chosen
    for m, jobs in per_pair.items():
        distinct = {json.dumps({k: v for k, v in j.items() if k != "dataset"}, sort_keys=True,
                               default=str) for j in jobs}
        if len(distinct) > 1:
            ss[f"v2_b_{m}_perpair"] = True
            for j in jobs:
                _prefill_job(gui, f"v2_b_{m}@{j['dataset']}", j)
        else:
            _prefill_job(gui, f"v2_b_{m}", jobs[0])
    return len(chosen)


def _prefill_job(gui: Gui, key: str, job: dict) -> None:
    ss = st.session_state
    fields = {f.name: f for f in gui.model_fields(job["model"])}
    for name, value in (job.get("params") or {}).items():
        f = fields.get(name)
        ss[f"{key}_{name}"] = float(value) if f is not None and f.type == "number" else value
    if not fields and job.get("params"):
        ss[f"{key}_raw"] = json.dumps(job["params"])
    ss[f"{key}_reps"] = int(job.get("replicates") or 1)
    ss[f"{key}_gpu"] = bool(job.get("gpu"))
    if job.get("mem_limit"):
        ss[f"{key}_mem"] = str(job["mem_limit"])
    prep = job.get("preprocessing") or {}
    if "n_top_genes" in prep:
        ss[f"{key}_prep_ntg"] = str(prep["n_top_genes"])
    if "normalization_target_sum" in prep:
        ss[f"{key}_prep_nts"] = str(prep["normalization_target_sum"])
    for name, short in (("log_normalization", "log"), ("scale", "scale")):
        if name in prep:
            ss[f"{key}_prep_{short}"] = "true" if prep[name] else "false"
    sweep = job.get("sweep")
    ss[f"{key}_sweep"] = bool(sweep)
    if sweep:
        ss[f"{key}_metric"] = sweep.get("metric", "")
        ss[f"{key}_dir"] = sweep.get("direction", "maximize")
        ss[f"{key}_trials"] = int(sweep.get("n_trials", 10))
        ss[f"{key}_storage"] = sweep.get("storage", "")
        for name, spec in (sweep.get("space") or {}).items():
            fk = f"{key}_{name}"
            ss[fk + "_tune"] = True
            if spec.get("type") == "categorical":
                ss[fk + "_range"] = list(spec.get("choices") or [])
            else:
                cast = int if spec.get("type") == "int" else float
                ss[fk + "_range_lo"] = cast(float(spec.get("low")))
                ss[fk + "_range_hi"] = cast(float(spec.get("high")))
                ss[fk + "_range_log"] = bool(spec.get("log"))


def configure_tab(gui: Gui) -> None:
    """v1's Configure: choose dataset × model jobs, set each model's
    hyperparameters (or an Optuna sweep), resources and preprocessing, and
    generate the run manifest."""
    pairs = gui.compatible_pairs()
    if not pairs:
        rows = gui.catalog()
        st.warning("No compatible dataset × model pairs yet: "
                   + ("register a dataset" if not rows["datasets"] else "register a model"
                      if not rows["models"] else "no model accepts these datasets' omics") + ".")
        _go_button("Go to Catalog →", "Catalog", "v2_cfg_to_catalog")
        return
    with st.expander("Load an existing manifest into the builder"):
        st.caption("Its experiment, seed, jobs, parameters, sweeps, resources and preprocessing "
                   "fill the form below (v1 or v2 manifests).")
        src = st.radio("From", ["the Run view's manifest", "a file on this host", "an upload"],
                       horizontal=True, key="v2_load_src")
        text = None
        if src == "a file on this host":
            path = st.text_input("Manifest path", key="v2_load_path")
            if path and Path(path).expanduser().is_file():
                text = Path(path).expanduser().read_text(encoding="utf-8")
            elif path:
                st.caption("no such file")
        elif src == "an upload":
            up = st.file_uploader("Manifest (YAML)", type=["yaml", "yml"], key="v2_load_up")
            text = up.getvalue().decode("utf-8") if up is not None else None
        else:
            text = st.session_state.get("v2_manifest_store")
        if st.button("Load manifest settings", key="v2_load_btn", disabled=not text):
            try:
                n = _prefill_builder(gui, text)
                st.session_state["v2_load_notice"] = f"Manifest settings loaded ({n} job(s))."
                st.rerun()
            except ValueError as exc:
                st.error(f"Could not load manifest: {exc}")
        notice = st.session_state.pop("v2_load_notice", None)
        if notice:
            st.success(notice)

    st.subheader("Run configuration")
    c1, c2 = st.columns(2)
    experiment = c1.text_input("Experiment", value="experiment", key="v2_b_exp",
                               help="Names the launch, the Optuna studies and the MLflow "
                                    "experiment.")
    seed = c2.number_input("Global seed (every job's seeds derive from it)", min_value=0,
                           value=42, step=1, key="v2_b_seed")

    st.subheader("1. Jobs")
    matrix = gui.compatibility()
    labels = [f"{d} × {m}" for d, m in pairs]
    with st.expander("Compatibility matrix (which dataset × model pairs can run)"):
        st.dataframe(matrix, hide_index=True)
        st.caption("Only Compatible pairs plan: a model needs every omics it declares.")
    b1, b2 = st.columns(2)
    b1.button("Select all compatible pairs", key="v2_b_all",
              on_click=lambda: st.session_state.update(v2_b_pairs=labels))
    b2.button("Clear", key="v2_b_none", on_click=lambda: st.session_state.update(v2_b_pairs=[]))
    chosen = [tuple(c.split(" × ")) for c in st.multiselect("Dataset × model pairs", labels,
                                                             key="v2_b_pairs")]
    if not chosen:
        st.info("Select at least one dataset × model pair.")

    st.subheader("2. Hyperparameters, sweeps and resources")
    st.caption("Fields come from each model's hyperparameter schema. Turn on hyperparameter "
               "tuning to search ranges with Optuna instead of fixing values.")
    per_job = {}
    for m in sorted({m for _, m in chosen}):
        datasets = [d for d, mm in chosen if mm == m]
        res = gui.model_resources(m)
        metrics = gui.metric_choices(m)
        with st.container(border=True):
            st.markdown(f"**{m}**  ·  {', '.join(datasets)}")
            per_pair = len(datasets) > 1 and st.checkbox(
                "Different settings per dataset", key=f"v2_b_{m}_perpair")
            if per_pair:
                for d in datasets:
                    with st.expander(f"{d} × {m}"):
                        per_job[(d, m)] = _job_form(gui, m, f"v2_b_{m}@{d}", res, metrics)
            else:
                cfg = _job_form(gui, m, f"v2_b_{m}", res, metrics)
                for d in datasets:
                    per_job[(d, m)] = cfg

    st.subheader("3. Generate")
    save = st.text_input("Also save the manifest to (optional path on this host)",
                         key="v2_b_save")
    if st.button("Generate manifest", disabled=not chosen, key="v2_b_generate", type="primary"):
        jobs = [{"dataset": d, "model": m, **per_job[(d, m)]} for d, m in chosen]
        bad = [f"{d} × {m}" for d, m in chosen
               if per_job[(d, m)]["sweep"] and not per_job[(d, m)]["sweep"]["space"]]
        if bad:
            st.error("A sweep needs at least one tuned parameter: " + ", ".join(bad))
        else:
            text = gui.build_manifest(experiment=experiment, global_seed=int(seed), jobs=jobs,
                                      backend=gui.runtime)
            _manifest_store(text)
            gui.track("manifest_generated", n_jobs=len(jobs))
            if save.strip():
                try:
                    st.session_state["v2_b_saved"] = gui.save_manifest(text, save.strip())
                except OSError as exc:
                    st.error(f"could not save: {exc}")
            st.rerun()
    if st.session_state.get("v2_manifest_store"):
        saved = st.session_state.get("v2_b_saved")
        if saved:
            st.success(f"Manifest saved to `{saved}`")
        st.text_area("Generated manifest (edit here or in Run)", height=260, key="v2_manifest",
                     on_change=lambda: st.session_state.update(
                         v2_manifest_store=st.session_state["v2_manifest"]))
        report, ok = gui.dry_run(st.session_state["v2_manifest_store"])
        (st.code if ok else st.error)(report)
        c1, c2 = st.columns(2)
        c1.download_button("Download manifest", st.session_state["v2_manifest_store"],
                           file_name="run_manifest.yaml", key="v2_b_dl")
        with c2:
            _go_button("Proceed to Run →", "Run", "v2_b_to_run")


# ============================================================== Run


def _images(gui: Gui, text: str) -> None:
    sifs = gui.sif_missing(text)
    if sifs:
        st.warning("No Apptainer SIF and no pinned digest for: " + ", ".join(sifs))
        if st.button("Build missing SIFs", key="v2_build_sifs"):
            r = gui.build_sifs(sifs)
            st.session_state.setdefault("v2_build_logs", []).insert(0, r["log"])
            st.success(f"building {len(sifs)} SIF(s) in the background, one after another")
        _build_logs(gui)
    rows = gui.image_status(text)
    missing = [r for r in rows if not r["present"]]
    if not missing:
        return
    st.warning("Missing Docker image(s): " + ", ".join(f"{r['model']} ({r['image']})" for r in missing))
    if st.button("Build missing images", key="v2_build_images"):
        with st.spinner("building…"):
            failures = gui.build_images(text)
        for slug, msg in failures:
            st.error(f"{slug}: {msg}")
        if not failures:
            st.success("images built")


def _ledger(gui: Gui, text: str) -> None:
    """v1's resource ledger, admission-wave simulation and GPU pre-flight."""
    host = gui.host_resources()
    ram = host["ram_gb"]
    with st.expander("Resources: ledger, admission waves, GPU", expanded=False):
        where = "this allocation" if ram.get("allocation") else "this host"
        st.caption(f"{where}: {ram['total']:.0f} GiB RAM ({ram['available']:.0f} GiB free), "
                   f"{host['cpus']} CPU(s)")
        cap = st.number_input("RAM cap for the simulation (GiB)", min_value=1.0,
                              max_value=max(float(ram["total"]), 1.0),
                              value=max(min(float(ram["available"]), float(ram["total"])), 1.0),
                              step=1.0, key="v2_cap",
                              help="Simulate a smaller machine: how jobs would be admitted.")
        led = gui.ledger(text, cap)
        used = ram["used"] / ram["total"] if ram["total"] else 0
        st.progress(min(used, 1.0), text=f"used RAM {ram['used']:.1f} / {ram['total']:.0f} GiB")
        st.progress(min(led["committed_gb"] / cap, 1.0),
                    text=f"committed by these jobs {led['committed_gb']:.1f} / cap {cap:.0f} GiB")
        if led["rows"]:
            st.dataframe(led["rows"], hide_index=True)
        if led["committed_gb"] > cap:
            st.warning(f"The jobs need more than the cap: they are admitted in "
                       f"{led['waves']} waves.")
        st.caption("Each job's memory is its `mem_limit`, else its model's, else 16 GiB. The "
                   "daemon's broker decides for real (Admission preview below).")
    if any(r["GPU"] for r in led["rows"]):
        (st.success if host["gpu"]["ok"] else st.warning)(
            f"GPU: {host['gpu']['detail']}" if host["gpu"]["ok"] else
            f"GPU jobs planned, but: {host['gpu']['detail']}")


def run_tab(gui: Gui) -> None:
    st.session_state.setdefault("v2_manifest_store", TEMPLATES["embedding"])
    if "v2_manifest" not in st.session_state:
        st.session_state["v2_manifest"] = st.session_state["v2_manifest_store"]
    st.caption("Build a manifest in **Configure**, load one, or edit it here.")
    up = st.file_uploader("Load a manifest (v1 or v2 YAML)", type=["yaml", "yml"], key="v2_upload")
    if up is not None and st.session_state.get("v2_upload_seen") != up.file_id:
        st.session_state["v2_upload_seen"] = up.file_id
        _manifest_store(up.getvalue().decode("utf-8"))
        st.rerun()
    text = st.text_area("Run manifest (v1 or v2)", height=320, key="v2_manifest",
                        on_change=lambda: st.session_state.update(
                            v2_manifest_store=st.session_state["v2_manifest"]))
    st.session_state["v2_manifest_store"] = text
    label = RUNTIME_LABELS[gui.runtime]
    declared = gui.declared_backend(text)
    if declared and declared != gui.runtime:
        st.info(f"This manifest names `backend: {declared}`; the GUI is in {label} mode, so it "
                f"is planned and run with {label} (switch the runtime in the sidebar to use "
                f"{RUNTIME_LABELS.get(declared, declared)}).")
        st.button(f"Write `backend: {gui.runtime}` into the manifest", key="v2_fix_backend",
                  on_click=lambda: _manifest_store(
                      gui.with_backend(st.session_state["v2_manifest"], gui.runtime)))
    report, ok = gui.dry_run(text)
    (st.code if ok else st.error)(report)
    if not ok:
        _monitor_section(gui)
        return
    c1, c2 = st.columns(2)
    c1.download_button("Download manifest", text, file_name="run_manifest.yaml",
                       key="v2_manifest_dl")
    with c2:
        _go_button("Edit in Configure →", "Configure", "v2_run_to_cfg")
    blocked = gui.blockers(text)
    if blocked:
        st.error("Pre-flight will skip:\n\n" + "\n".join(f"- **{n}**: {why}"
                                                           for n, why in blocked.items()))
    warnings = gui.label_warnings(text)
    if warnings:
        st.warning("Some evaluation metrics will be N/A:\n\n" + "\n".join(f"- {w}" for w in warnings))
    _images(gui, text)
    degraded = gui.degraded_jobs(text)
    if degraded and gui.runtime == "apptainer":
        st.caption("Degraded (strict mode refuses them): " + ", ".join(degraded) + ". Their "
                   "SIFs were built from a .def file or the Docker daemon, or their image has no "
                   "pinned digest (ADR 0002); they need a daemon that accepts degraded images.")
    _ledger(gui, text)
    if gui.runtime == "apptainer":
        target = st.radio("Run on", ["This node (daemon)", "Slurm"], horizontal=True,
                          key="v2_run_on")
        if target == "Slurm":
            _slurm_submit(gui, text, degraded)
            return
    d = gui.daemon_info()
    running = d["running"] and d["backend"] in (None, gui.runtime)
    if not d["running"]:
        st.warning(f"No daemon is running. Start {A_RUNTIME[gui.runtime]} daemon from the sidebar (or "
                   f"`multiverse daemon start --backend {gui.runtime}`): runs live there, so "
                   "closing this page never stops them.")
    elif not running:
        st.error(f"The daemon serves {RUNTIME_LABELS.get(d['backend'], d['backend'])}, not "
                 f"{label}: stop it from the sidebar and start {A_RUNTIME[gui.runtime]} daemon.")
    rows = gui.preview(text)
    if rows:
        st.caption("Admission preview — the broker's own answer for this host right now "
                   "(runner: kernel daemon).")
        st.dataframe(rows, hide_index=True)
    strict = st.checkbox("Strict (refuse degraded nouns / contract v1)", key="v2_strict")
    skip = st.checkbox("Skip completed jobs (resume)", key="v2_skip")
    sweeps = gui.has_sweeps(text)
    if sweeps:
        st.caption("This plan has sweeps: a detached `multiverse runs submit` drives the "
                   "Optuna study, every trial runs in the daemon. Follow the trials below and "
                   "in Analysis → Optuna.")
    if st.button("Submit to daemon", disabled=not running, key="v2_submit", type="primary"):
        try:
            if sweeps:
                d = gui.submit_detached(text, strict=strict, skip_completed=skip)
                st.success(f"sweep driver started (pid {d['pid']}); log: {d['log']}")
                st.session_state["v2_sweep_log"] = d["log"]
            else:
                attempts = gui.submit(text, strict=strict, skip_completed=skip)
                st.success(f"submitted {len(attempts)} run(s)")
                if gui.last_launch:
                    st.caption(f"launch {gui.last_launch} recorded — evaluate it from the "
                               "Report tab once the runs finish")
                if gui.last_launch_error:
                    st.warning(f"{gui.last_launch_error}; the runs were submitted but this "
                               "launch cannot be evaluated from the GUI")
            gui.track("run_launched", sweeps=bool(sweeps))
        except ValueError as exc:
            st.error(str(exc))
    _monitor_section(gui, text if sweeps else None)


def _slurm_submit(gui: Gui, text: str, degraded: list) -> None:
    """Apptainer mode's Slurm target: `multiverse hpc submit`, detached."""
    import re

    st.caption("Every job is frozen on this host (SIF checksum, seeds, isolation probe) and "
               "runs as one Slurm job through `multiverse run-local`. The workdir, the data "
               "and the SIFs must be on a filesystem the compute nodes see.")
    exp = re.sub(r"[^A-Za-z0-9_.-]+", "_", str((gui.declared_experiment(text) or "run")))
    default = str(gui.state_root / "hpc" / exp)
    # Follow the manifest's experiment (and the state root) until the user
    # types their own workdir: a stale default would mix two manifests' jobs.
    if st.session_state.get("v2_hpc_workdir") in (None, st.session_state.get("v2_hpc_default")):
        st.session_state["v2_hpc_workdir"] = default
    st.session_state["v2_hpc_default"] = default
    workdir = st.text_input("Workdir (shared filesystem)", key="v2_hpc_workdir")
    c1, c2, c3, c4 = st.columns(4)
    res = {"partition": c1.text_input("Partition", key="v2_hpc_partition"),
           "account": c2.text_input("Account", key="v2_hpc_account"),
           "clusters": c3.text_input("Clusters (-M)", key="v2_hpc_clusters"),
           "qos": c4.text_input("QOS", key="v2_hpc_qos")}
    c1, c2, c3, c4 = st.columns(4)
    res.update(time_minutes=c1.number_input("Time (min)", min_value=1, value=60,
                                            key="v2_hpc_time"),
               mem_gb=c2.number_input("Memory (GB)", min_value=1, value=16, key="v2_hpc_mem"),
               cpus_per_task=c3.number_input("CPUs", min_value=1, value=4, key="v2_hpc_cpus"),
               gpus=c4.number_input("GPUs", min_value=0, value=0, key="v2_hpc_gpus"))
    st.caption("A manifest's `slurm:` blocks override these per job; `gpu: true` asks for a GPU.")
    stage = st.text_input("Stage SIFs to node-local scratch (optional, e.g. $TMPDIR)",
                          key="v2_hpc_stage")
    scheduler = st.selectbox("Scheduler", ["slurm", "local-batch"], key="v2_hpc_scheduler",
                             help="local-batch runs the same frozen jobs on this node "
                                  "(no Slurm), as the equivalence check does.")
    accept = st.checkbox("Accept degraded images", value=bool(degraded), key="v2_hpc_degraded",
                         help="Needed for SIFs built from a .def file or the Docker daemon.")
    if st.button("Submit to Slurm" if scheduler == "slurm" else "Submit (local-batch)",
                 key="v2_hpc_submit", disabled=not workdir, type="primary"):
        try:
            r = gui.hpc_submit_detached(text, workdir=workdir, scheduler=scheduler,
                                        accept_degraded=accept, resources=res,
                                        stage_dir=stage or None)
            st.session_state["v2_hpc_open"] = r["workdir"]
            st.success(f"submitting from this host (pid {r['pid']}); log: {r['log']}. "
                       "Follow the jobs under Results → Slurm jobs.")
            gui.track("run_launched", target="slurm")
        except ValueError as exc:
            st.error(str(exc))
    _go_button("Results → Slurm jobs", "Results", "v2_hpc_to_results")


def _monitor_section(gui: Gui, sweep_text=None) -> None:
    """v1's Launch & Monitor: the latest launch's jobs with their state, an
    event log of state changes, cancel, and live MLflow metrics."""
    st.subheader("Monitor")
    live = st.toggle("Live (refresh every 3 s)", key="v2_run_live")
    if live:
        st.fragment(run_every=3)(_launch_monitor)(gui)
    else:
        _launch_monitor(gui)
    log = st.session_state.get("v2_sweep_log")
    if log:
        with st.expander("Sweep driver log"):
            st.code(gui.log_tail(log) or "(no output yet)")
    _live_metrics(gui)


def _launch_monitor(gui: Gui) -> None:
    m = gui.launch_members()
    if not m["launch"]:
        st.caption("No launch from this GUI yet.")
        return
    rows = m["rows"]
    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    st.caption(f"Launch `{m['launch']}` — " + ", ".join(f"{n} {k}" for k, n in sorted(counts.items())))
    st.dataframe([{k: r[k] for k in ("job", "dataset", "model", "status", "state", "reason")}
                  for r in rows], hide_index=True,
                 column_config={"state": st.column_config.TextColumn(
                     help="The kernel state: PENDING → ADMITTED → RUNNING → PROMOTING → "
                          "ARTIFACT_SUCCESS, or FAILED / CANCELLED / RECOVERY_PENDING.")})
    # Event log: state changes seen between refreshes of this page.
    seen = st.session_state.setdefault("v2_seen_states", {})
    events = st.session_state.setdefault("v2_events", [])
    import time as _t

    for r in rows:
        a = r["attempt"]
        if a and seen.get(a) != r["state"]:
            if a in seen:
                events.append(f"{_t.strftime('%H:%M:%S')}  {r['job']}: {r['state']}"
                              + (f" — {r['reason']}" if r["reason"] else ""))
            seen[a] = r["state"]
    del events[:-1000]
    if events:
        st.code("\n".join(events[-40:]))
        st.download_button("Download pipeline events", "\n".join(events),
                           file_name="pipeline_events.log", key=f"v2_events_dl_{len(events)}")
    active = [r["attempt"] for r in rows if r["status"] == "Running" and r["attempt"]]
    if active:
        if st.button(f"Cancel the {len(active)} active run(s)", key="v2_cancel_launch"):
            st.session_state["v2_cancel_confirm"] = active
        pending = st.session_state.get("v2_cancel_confirm")
        if pending:
            st.warning("Cancel these runs? In-flight work is terminated.")
            c1, c2 = st.columns(2)
            if c1.button("Confirm cancel", key="v2_cancel_yes", type="primary"):
                try:
                    gui.cancel(pending)
                    st.info("Cancellation requested — the runs stop shortly.")
                except (ConnectionError, OSError, ValueError) as exc:
                    st.error(f"cancel failed: {exc}")
                st.session_state.pop("v2_cancel_confirm", None)
            if c2.button("Keep running", key="v2_cancel_no"):
                st.session_state.pop("v2_cancel_confirm", None)


def _live_metrics(gui: Gui) -> None:
    """v1's Live MLflow Metrics: the experiment's runs with sparklines,
    refreshed every 5 s while on (opening the store costs ~2 s, so it is
    loaded only when asked for)."""
    exp = gui.declared_experiment(st.session_state.get("v2_manifest_store") or "")
    if not exp:
        return
    if st.toggle(f"Live MLflow metrics — {exp} (refresh every 5 s)", key="v2_live_metrics"):
        st.fragment(run_every=5)(_live_metrics_table)(gui, exp)


def _live_metrics_table(gui: Gui, exp: str) -> None:
    try:
        runs = gui.mlflow_runs(exp, history=True)
    except Exception as exc:  # store not created yet / unreachable server
        st.caption(f"MLflow store not readable ({type(exc).__name__}); sync results from "
                   "Results, or configure MLflow in Settings.")
        return
    if not runs:
        st.caption(f"No MLflow runs in `{exp}` yet: models that stream epochs show up "
                   "here; finished bundles appear after **Sync to MLflow** (Results).")
        return
    keys = sorted({k for r in runs for k in r["history"]})[:8]
    table = [{"run": r["name"], "status": r["status"],
              **{k: r["history"].get(k) or None for k in keys}} for r in runs]
    st.dataframe(table, hide_index=True,
                 column_config={k: st.column_config.LineChartColumn(k) for k in keys})
    st.caption(f"{len(runs)} run(s)")


# ============================================================== Results


def _artifact_tree(gui: Gui, bundle: str) -> None:
    with st.expander("Bundle files (outputs, logs, manifests)"):
        files = gui.bundle_files(bundle)
        st.dataframe(files, hide_index=True)
        if files:
            rel = st.selectbox("File", [f["path"] for f in files], key=f"v2_file_{bundle}")
            try:
                data = gui.bundle_file(bundle, rel)
                st.download_button("Download", data, file_name=Path(rel).name,
                                   key=f"v2_dl_{bundle}_{rel}")
                if rel.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                    st.image(data)
                elif rel.endswith((".log", ".txt", ".json", ".yaml", ".md", ".csv", ".jsonl")) \
                        and len(data) < 200_000:
                    st.code(data.decode("utf-8", errors="replace"))
            except ValueError as exc:
                st.caption(str(exc))


def results_tab(gui: Gui) -> None:
    if gui.runtime == "apptainer":
        st.subheader("Runs on this node")
    _daemon_runs(gui)
    if gui.runtime == "apptainer":
        st.subheader("Slurm jobs")
        _slurm_jobs(gui)


def _slurm_jobs(gui: Gui) -> None:
    """Scheduled runs (`multiverse hpc submit`): each job keeps its own state
    root in its workspace, so they are listed per workdir, not in the index."""
    known = [w["workdir"] for w in gui.hpc_workdirs()]
    opened = st.session_state.get("v2_hpc_open")
    choices = known + ([opened] if opened and opened not in known else [])
    other = st.text_input("Open another workdir", key="v2_hpc_other")
    if other and other not in choices:
        choices.append(other)
    if not choices:
        st.info("No Slurm submissions from this state root yet (Run → Run on → Slurm).")
        return
    workdir = st.selectbox("Workdir", choices[::-1], key="v2_hpc_workdir_pick")
    if not (Path(workdir) / "handles.json").exists():
        st.info("Nothing submitted there yet (the submitter may still be freezing jobs: "
                "see its log).")
        return
    try:
        rows = gui.hpc_status(workdir)
    except (OSError, ValueError) as exc:  # being rewritten by the submitter, unreadable
        st.warning(f"Cannot read {workdir} right now: {exc}")
        return
    if not rows:
        st.info("No job was submitted there (the submitter may have failed on the first "
                "job: see its log under the state root's kernel/drivers).")
        return
    st.dataframe([{k: r[k] for k in ("workspace", "dataset", "model", "id", "scheduler_state",
                                     "primary_state", "artifact_dir", "failure_reason")}
                  for r in rows], hide_index=True)
    c1, c2 = st.columns(2)
    if c1.button("Collect (release finished jobs' reservations)", key="v2_hpc_collect"):
        try:
            done = [r for r in gui.hpc_collect(workdir) if not r.get("pending")]
        except (OSError, RuntimeError, ValueError) as exc:
            st.error(f"collect failed: {exc}")
            done = None
        if done is not None:
            st.success(f"collected {len(done)} finished job(s); the workdir's launch can be "
                       "evaluated from Report")
    # Only what the scheduler still has queued or running: a job Slurm ended
    # without an exit file (timeout, OOM kill) is not cancellable.
    pending = [r["id"] for r in rows if r["scheduler_state"] in ("PENDING", "RUNNING")]
    cancel = c2.multiselect("Cancel jobs", pending, key="v2_hpc_cancel_ids")
    if c2.button("Cancel selected", key="v2_hpc_cancel", disabled=not cancel):
        try:
            st.info(f"cancelled {', '.join(gui.hpc_cancel(workdir, cancel))}")
        except (OSError, RuntimeError) as exc:
            st.error(f"cancel failed: {exc}")
    ws = st.selectbox("Job", [r["workspace"] for r in rows], key="v2_hpc_job")
    row = next(r for r in rows if r["workspace"] == ws)
    snap = row["snapshot"]
    if not snap:
        st.caption(f"No result yet (scheduler: {row['scheduler_state']}).")
        return
    t = triage(snap)
    if t is not None:
        st.error(f"**{t.failure_class.replace('_', ' ')}** — {t.reason}\n\n{t.advice}")
        if t.log_tail:
            st.code("\n".join(t.log_tail))
    if row["artifact_dir"] and Path(row["artifact_dir"]).is_dir():
        _drilldown(gui, row["artifact_dir"], f"hpc_{ws}", snap)


def _monitor(gui: Gui) -> None:
    active = [r for r in gui.runs() if r["primary_state"] in ACTIVE]
    if active:
        st.caption(f"{len(active)} active run(s)")
        st.dataframe([{"attempt": r["physical_attempt_id"], "state": r["primary_state"]}
                      for r in active], hide_index=True)


def _opts(row: dict) -> dict:
    try:
        o = json.loads(row.get("options_json") or "{}")
    except ValueError:
        return {}
    return o if isinstance(o, dict) else {}


def _daemon_runs(gui: Gui) -> None:
    if st.checkbox("Live monitor (refresh every 3 s)", key="v2_live"):
        st.fragment(run_every=3)(_monitor)(gui)
    else:
        _monitor(gui)
    if st.sidebar.button("Rebuild index from journal", key="v2_rebuild"):
        try:
            summary = gui.rebuild_index()
            st.sidebar.success(f"rebuilt: {summary['total_runs']} run(s)")
        except ValueError as exc:
            st.sidebar.error(str(exc))
    c1, c2, c3 = st.columns(3)
    show_hidden = c1.checkbox("Show hidden runs", key="v2_hidden")
    state = c2.selectbox("State", ["(all)", "ARTIFACT_SUCCESS", "FAILED", "CANCELLED",
                                   "RECOVERY_PENDING", "RUNNING", "PENDING"], key="v2_state")
    c3.button("Refresh", key="v2_results_refresh")
    rows = gui.runs(include_hidden=show_hidden, state=None if state == "(all)" else state)
    label = RUNTIME_LABELS[gui.runtime]
    if not st.checkbox("Show runs of every runtime", key="v2_all_runtimes"):
        rows = [r for r in rows if gui.run_runtime(r) in (gui.runtime, None)]
    if not rows:
        st.info(f"No runs in the index yet for this runtime ({label}).")
        _go_button("Go to Run →", "Run", "v2_results_to_run")
        return
    st.dataframe([{"attempt": r["physical_attempt_id"],
                   "dataset": _opts(r).get("dataset_slug") or "",
                   "model": _opts(r).get("model_slug") or "",
                   "state": r["primary_state"],
                   "runtime": RUNTIME_LABELS.get(gui.run_runtime(r) or "", "—"),
                   "bundle": r.get("artifact_dir") or "", "reason": r.get("failure_reason") or ""}
                  for r in rows], hide_index=True)
    ids = [r["physical_attempt_id"] for r in rows]
    wanted = st.session_state.pop("v2_deeplink_run", None)
    if wanted in ids:
        st.session_state["v2_run"] = wanted
    attempt = st.selectbox("Run", ids, key="v2_run")
    st.query_params["run"] = attempt
    row = next(r for r in rows if r["physical_attempt_id"] == attempt)
    opts = _opts(row)
    legacy = str(row["primary_state"]).startswith("LEGACY_")
    st.markdown(f"### Run `{attempt[:8]}` — {opts.get('dataset_slug') or '?'} × "
                f"{opts.get('model_slug') or '?'}  ·  {row['primary_state']}")
    t = triage(row)
    if t is not None:
        st.error(f"**{t.failure_class.replace('_', ' ')}** — {t.reason}\n\n{t.advice}")
        if t.log_tail:
            st.code("\n".join(t.log_tail))
    if legacy:
        st.caption("Imported from the pre-kernel runs table: degraded provenance, no bundle to verify.")
    _run_actions(gui, row, legacy)
    if not legacy and row.get("artifact_dir") and Path(row["artifact_dir"]).is_dir():
        _drilldown(gui, row["artifact_dir"], attempt, row)
    with st.expander("Run options (as submitted)"):
        st.json(opts, expanded=False)


def _run_actions(gui: Gui, row: dict, legacy: bool) -> None:
    attempt = row["physical_attempt_id"]
    bundle = row.get("artifact_dir")
    has_bundle = bool(bundle and Path(bundle).is_dir() and not legacy)
    c1, c2, c3, c4 = st.columns(4)
    if c1.button("Hide (not acceptable as my result)", key="v2_hide"):
        st.session_state["v2_hide_confirm"] = attempt
    if st.session_state.get("v2_hide_confirm") == attempt:
        st.warning("Hide this run? It is journaled (survives rebuild-index) and treated as not "
                   "acceptable: `--skip-completed` re-runs it. Its files are not deleted.")
        h1, h2 = st.columns(2)
        if h1.button("Confirm hide", key="v2_hide_yes", type="primary"):
            try:
                gui.hide(attempt, reason="hidden from GUI v2")
                st.success("hidden — journaled, survives rebuild-index; `--skip-completed` re-runs it")
            except (ConnectionError, ValueError) as exc:
                st.error(str(exc))
            st.session_state.pop("v2_hide_confirm", None)
        if h2.button("Cancel", key="v2_hide_no"):
            st.session_state.pop("v2_hide_confirm", None)
            st.rerun()
    if row["primary_state"] in ACTIVE:
        if c2.button("Cancel run", key="v2_cancel_run"):
            try:
                gui.cancel([attempt])
                st.info("cancellation requested")
            except (ConnectionError, OSError, ValueError) as exc:
                st.error(f"cancel failed: {exc}")
    elif not legacy and _opts(row).get("manifest_text"):
        if c2.button("Re-run this job", key="v2_rerun",
                     help="Submit the same job again as a new attempt (this one stays)."):
            try:
                st.success(f"submitted {', '.join(a[:8] for a in gui.rerun(row))}")
            except (ConnectionError, OSError, ValueError) as exc:
                st.error(str(exc))
    if has_bundle:
        exp = gui.run_experiment(row)
        link = gui.mlflow_link(attempt)
        if not link and c3.button(
                "Sync to MLflow", key="v2_mlflow",
                help=f"Push this bundle to the MLflow store (experiment `{exp or 'multiverse'}`)."):
            with st.spinner("syncing to MLflow…"):
                r = gui.sync_to_mlflow(bundle, experiment=exp)
            (st.success if r.get("ok") else st.warning)(
                f"MLflow: {r.get('outcome')} {r.get('failure_reason') or ''}")
            link = gui.mlflow_link(attempt) if r.get("ok") else None
        if link:
            c3.caption("in MLflow")
            c4.link_button("Open in MLflow", link)
        if exp:
            c4.button("Open in Analysis →", key="v2_to_analysis",
                      on_click=lambda: st.session_state.update(v2_tab="Analysis",
                                                               v2_an_exp_pick=exp))


def _drilldown(gui: Gui, bundle: str, key: str, row: dict) -> None:
    """v1's drill-down: verify, metrics, images, logs, provenance, files."""
    st.text(gui.verify(bundle).render())
    d = gui.run_detail(bundle)
    tabs = st.tabs(["Metrics", "Plots", "Logs", "Provenance", "Files"])
    with tabs[0]:
        if d["metrics"]:
            table = [{"metric": k, "value": v} for k, v in d["metrics"].items()]
            st.dataframe(table, hide_index=True)
            st.bar_chart({k: v for k, v in d["metrics"].items()})
        elif d["metrics_raw"] is not None:
            st.warning("metrics.json has no numeric values")
            st.json(d["metrics_raw"]) if isinstance(d["metrics_raw"], (dict, list)) \
                else st.code(str(d["metrics_raw"]))
        else:
            st.caption("No metrics.json in this bundle.")
    with tabs[1]:
        if not d["images"]:
            st.caption("No plots in this bundle.")
        for rel in d["images"]:
            data = gui.bundle_file(bundle, rel)
            st.caption(rel)
            if rel.lower().endswith(".svg"):
                st.image(data.decode("utf-8", errors="replace"))
            else:
                st.image(data)
    with tabs[2]:
        if not d["logs"]:
            st.caption("No logs in this bundle.")
        else:
            rel = st.selectbox("Log", d["logs"], key=f"v2_log_{key}")
            c1, c2 = st.columns(2)
            tail = c1.number_input("Lines", min_value=20, value=200, step=20, key=f"v2_tail_{key}")
            pat = c2.text_input("Filter (case-insensitive)", key=f"v2_grep_{key}")
            try:
                lines = gui.log_lines(bundle, rel, tail=int(tail), pattern=pat)
                st.caption(f"Showing {len(lines['lines'])} of {lines['matching']} matching "
                           f"line(s) ({lines['total']} total)")
                st.code("\n".join(lines["lines"]) or "(empty)")
                st.download_button("Download log", gui.bundle_file(bundle, rel),
                                   file_name=Path(rel).name, key=f"v2_logdl_{key}_{rel}")
            except ValueError as exc:
                st.caption(str(exc))
    with tabs[3]:
        st.caption(f"Bundle: {bundle}")
        if d["job_spec"] is not None:
            st.download_button("Download job_spec.json",
                               json.dumps(d["job_spec"], indent=2)
                               if isinstance(d["job_spec"], dict) else str(d["job_spec"]),
                               file_name="job_spec.json", key=f"v2_spec_{key}")
            st.json(d["job_spec"]) if isinstance(d["job_spec"], dict) else st.code(d["job_spec"])
        else:
            st.caption("No job_spec.json in this bundle.")
    with tabs[4]:
        _artifact_tree(gui, bundle)


# ============================================================== Report


def report_tab(gui: Gui) -> None:
    dirs = gui.launch_dirs()
    st.session_state.setdefault("v2_report_out", str(gui.launches_dir))
    st.selectbox("Launches", [d["label"] for d in dirs] + ["another directory…"],
                        key="v2_report_pick",
                        on_change=lambda: st.session_state.update(v2_report_out=next(
                            (d["path"] for d in dirs if d["label"] == st.session_state["v2_report_pick"]),
                            st.session_state.get("v2_report_out", ""))))
    out = st.text_input("Launch directory (this GUI's launches, a Slurm workdir, or the "
                        "`--output` of `multiverse run`)", key="v2_report_out")
    if not out:
        return
    c1, c2, c3 = st.columns(3)
    force = c1.checkbox("Re-evaluate completed members", key="v2_eval_force")
    every = c2.checkbox("Evaluate every member (also unfinished)", key="v2_eval_all")
    rebuild = c3.checkbox("Rebuild the evaluation container", key="v2_eval_build",
                          help="Evaluation runs in a container: the multiverse-evaluate "
                               "Docker image, or its Apptainer SIF (built on first use).")
    if st.button("Evaluate the latest launch", key="v2_evaluate", type="primary"):
        try:
            d = gui.evaluate_detached(out, force=force, all_members=every, force_build=rebuild)
            st.success(f"evaluating launch {d['launch']} ({d['ready']}/{d['members']} member(s) "
                       f"with a bundle; pid {d['pid']}); log: {d['log']}")
            st.session_state["v2_eval_log"] = d["log"]
        except ValueError as exc:
            st.warning(str(exc))
    log = st.session_state.get("v2_eval_log")
    if log:
        with st.expander("Evaluation log"):
            st.button("Refresh", key="v2_eval_refresh")
            st.code(gui.log_tail(log) or "(no output yet)")
    try:
        rep = gui.report(out)
    except (FileNotFoundError, KeyError) as exc:
        st.warning(f"No evaluation results there ({exc}); run `multiverse eval` first.")
        return
    st.code(rep["text"] or "no evaluated members")
    if rep["comparisons"]:
        st.code(rep["comparisons"])
    c1, c2 = st.columns(2)
    c1.download_button("CSV", rep["csv"], file_name="comparison.csv", key="v2_csv")
    c2.download_button("LaTeX", rep["latex"], file_name="comparison.tex", key="v2_tex")
    for svg in gui.report_plots(out):
        st.caption(svg)
        st.image(Path(svg).read_text(encoding="utf-8", errors="replace"))


# ============================================================== Analysis


def analysis_tab(gui: Gui) -> None:
    """MLflow (experiments, runs, the UI) and Optuna (studies, trials, the
    dashboard): the two projections, browsable without leaving the GUI."""
    svc = _svc(gui)
    st.subheader("MLflow")
    m = svc["mlflow"]
    st.caption(f"Store: `{m['store']}` · UI: {m['url']} "
               f"({'online' if m['online'] else 'offline'}) — change both in Settings.")
    try:
        exps = gui.mlflow_experiments()
    except Exception as exc:
        exps = []
        st.caption(f"The store is not readable yet ({type(exc).__name__}): sync a run from "
                   "Results to create it.")
    if exps:
        names = [e["name"] for e in exps]
        wanted = st.session_state.pop("v2_deeplink_exp", None)
        if wanted in names:
            st.session_state["v2_an_exp_pick"] = wanted
        if st.session_state.get("v2_an_exp_pick") not in names:
            st.session_state["v2_an_exp_pick"] = names[0]
        name = st.selectbox("Experiment", names, key="v2_an_exp_pick")
        st.query_params["experiment"] = name
        exp = next(e for e in exps if e["name"] == name)
        runs = gui.mlflow_runs(name)
        if runs:
            metric_keys = sorted({k for r in runs for k in r["metrics"]})
            st.dataframe([{"run": r["name"], "status": r["status"],
                           "attempt": (r["attempt"] or "")[:8],
                           **{k: r["metrics"].get(k) for k in metric_keys},
                           **{f"param {k}": v for k, v in r["params"].items()
                              if k not in ("params_hash",)}} for r in runs], hide_index=True)
        else:
            st.caption("No runs in this experiment yet.")
        url = gui.mlflow_experiment_url(exp["id"])
    else:
        url = m["url"]
        st.caption("No MLflow experiments yet. Sync bundles from Results (**Sync to MLflow**).")
    c1, c2 = st.columns(2)
    c1.link_button("Open MLflow (new tab)", url, disabled=not m["online"])
    if not m["online"]:
        _service_start_button(gui, "mlflow", c2, "v2_an_mlflow_start")
    if m["online"] and st.toggle("Embed the MLflow UI here", key="v2_an_embed"):
        st.caption("The browser loads it directly: it must reach "
                   f"{m['url']} (e.g. the same SSH port forward as this GUI).")
        _embed(url)

    st.subheader("Optuna")
    o = svc["optuna"]
    st.caption(f"Storage: `{o['store']}` · dashboard: {o['url']} "
               f"({'online' if o['online'] else 'offline'})")
    storage = st.text_input("Study storage (blank: the one sweeps use by default)",
                            key="v2_an_storage")
    try:
        studies = gui.optuna_studies(storage.strip() or None)
    except Exception as exc:
        studies = []
        st.warning(f"Cannot read the storage: {type(exc).__name__}: {exc}")
    if not studies:
        st.caption("No Optuna studies yet: turn on hyperparameter tuning in Configure and run "
                   "the manifest.")
    else:
        st.dataframe([{k: v for k, v in s.items() if k != "started"} for s in studies],
                     hide_index=True)
        names = [s["study"] for s in studies]
        wanted = st.session_state.pop("v2_deeplink_study", None)
        if wanted in names:
            st.session_state["v2_an_study"] = wanted
        study = st.selectbox("Study", names, key="v2_an_study")
        st.query_params["study"] = study
        trials = gui.optuna_trials(study, storage.strip() or None)
        st.dataframe(trials, hide_index=True)
        done = [t for t in trials if t["value"] is not None]
        if done:
            st.line_chart({"value": [t["value"] for t in done]})
            params = sorted({k for t in done for k in t if k.startswith("param ")})
            num = [p for p in params if all(isinstance(t.get(p), (int, float)) for t in done)]
            if num:
                p = st.selectbox("Parameter vs value", num, key="v2_an_param")
                st.scatter_chart([{p: t[p], "value": t["value"]} for t in done], x=p, y="value")
    c1, c2 = st.columns(2)
    c1.link_button("Open the Optuna dashboard (new tab)", o["url"], disabled=not o["online"])
    if not o["online"]:
        _service_start_button(gui, "optuna", c2, "v2_an_optuna_start")


def _embed(url: str) -> None:
    import streamlit.components.v1 as components

    components.iframe(url, height=900, scrolling=True)


# ============================================================== Status and Settings


def status_tab(gui: Gui) -> None:
    s = gui.status()
    label = RUNTIME_LABELS[gui.runtime]
    st.subheader(f"Runtime: {label}")
    for h in _health(gui.runtime):
        (st.success if h["ok"] else st.warning)(f"{h['name']}: {h['detail']}")
    served = RUNTIME_LABELS.get(s["daemon_backend"] or "", "backend unknown")
    if not s["daemon"]:
        st.warning(f"daemon: not running (`multiverse daemon start --backend {gui.runtime}`)")
    elif s["daemon_backend"] not in (None, gui.runtime):
        st.error(f"daemon: running, {served}: it cannot run {label} plans")
    else:
        st.success(f"daemon: running, {served}")
    host = gui.host_resources()
    st.info(f"resources: {host['ram_gb']['total']:.0f} GiB RAM, {host['cpus']} CPU(s); GPU: "
            f"{host['gpu']['detail']}")
    st.caption("Evaluation runs " + ("in the evaluation SIF (`multiverse eval --backend "
                                     "apptainer`, built on first use)." if gui.runtime == "apptainer"
                                     else "in the multiverse-evaluate Docker container."))
    p = s["projection"]
    (st.error if p["probe"] == "fail" else st.info)(
        f"index projection: {p['probe']} — {p['detail'] or 'consistent with the journal'}")
    st.info(f"MLflow tracking URI: {s['mlflow_tracking_uri'] or 'not set (MLFLOW_TRACKING_URI)'}"
            " — MLflow is a projection; sync bundles from Results.")
    svc = _svc(gui)
    for name, label_ in (("mlflow", "MLflow UI"), ("optuna", "Optuna dashboard")):
        v = svc[name]
        (st.success if v["online"] else st.warning)(
            f"{label_}: {'online' if v['online'] else 'offline'} at {v['url']} (store {v['store']}); "
            f"container {v['container']} ({'built' if v['built'] else 'not built'})")


def settings_tab(gui: Gui) -> None:
    """Where MLflow and Optuna live (saved per state root), and, in Docker
    mode, v1's Docker data-root setting."""
    svc = gui.services()
    st.subheader("MLflow")
    st.caption("`Sync to MLflow` writes to the tracking store; **Open MLflow** opens the UI. A "
               "`sqlite:///` store needs no server: the sidebar builds and starts the MLflow UI "
               "container (Docker image or Apptainer SIF, by the runtime) over it.")
    st.session_state.setdefault("v2_set_mlflow_uri", svc["mlflow"]["store"])
    st.session_state.setdefault("v2_set_mlflow_url", svc["mlflow"]["url"])
    uri = st.text_input("Tracking store (sqlite:///…, http://…)", key="v2_set_mlflow_uri")
    url = st.text_input("UI URL", key="v2_set_mlflow_url")
    st.subheader("Optuna")
    st.session_state.setdefault("v2_set_optuna_storage", svc["optuna"]["store"])
    st.session_state.setdefault("v2_set_optuna_url", svc["optuna"]["url"])
    storage = st.text_input("Study storage (where the dashboard and Analysis look)",
                            key="v2_set_optuna_storage")
    o_url = st.text_input("Dashboard URL", key="v2_set_optuna_url")
    c1, c2 = st.columns(2)
    if c1.button("Save", key="v2_set_save", type="primary"):
        try:
            gui.configure_services(mlflow_tracking_uri=uri, mlflow_ui_url=url,
                                   optuna_storage=storage, optuna_ui_url=o_url)
            st.success("saved for this state root")
        except ValueError as exc:
            st.error(str(exc))
    if c2.button("Reset to defaults", key="v2_set_reset"):
        gui.configure_services(mlflow_tracking_uri=None, mlflow_ui_url=None,
                               optuna_storage=None, optuna_ui_url=None)
        for k in ("v2_set_mlflow_uri", "v2_set_mlflow_url", "v2_set_optuna_storage",
                  "v2_set_optuna_url"):
            st.session_state.pop(k, None)
        st.rerun()
    if gui.runtime == "docker":
        _docker_settings(gui)
    st.subheader("This GUI")
    st.caption(f"State root: `{gui.state_root}` (sidebar). Runtime and these settings are saved "
               "in its `gui.json`. Usage telemetry is local-only "
               "(`~/.multiverse/gui_events.jsonl`); turn it off with "
               "`MULTIVERSE_GUI_TELEMETRY=0`.")


def _docker_settings(gui: Gui) -> None:
    st.subheader("Docker data root")
    d = gui.docker_settings()
    st.caption(f"Default: `{d['default']}` · current: `{d['current']}`")
    if d["disk"]:
        k = d["disk"]
        st.caption(f"disk: {k['used_gb']:.0f} / {k['total_gb']:.0f} GB used, {k['free_gb']:.0f} GB "
                   "free" + ("" if k["exists"] else " (Docker creates it on first use)"))
    path = st.text_input("Docker data root path", value=d["current"], key="v2_docker_root",
                         help="Absolute path where Docker stores images and containers.")
    if st.button("Save configuration", key="v2_docker_save"):
        if not path or not Path(path).is_absolute():
            st.error("give an absolute path")
        else:
            st.session_state["v2_docker_pending"] = path
    pending = st.session_state.get("v2_docker_pending")
    if pending:
        st.warning("Saving restarts the Docker daemon: running containers are interrupted.")
        if st.button("Save and restart Docker", key="v2_docker_restart", type="primary"):
            try:
                r = gui.set_docker_data_root(pending)
                (st.success if r["restarted"] else st.warning)(
                    "Docker restarted" if r["restarted"] else
                    f"saved, but Docker did not come back: {r['detail'] or 'no answer'}")
            except (ValueError, OSError) as exc:
                st.error(str(exc))
            st.session_state.pop("v2_docker_pending", None)


# ============================================================== sidebar


@st.cache_data(ttl=60, show_spinner=False)
def _health(runtime: str) -> list:
    return gui_settings.health(runtime)


def _save_runtime(root: str) -> None:
    label = st.session_state["v2_runtime"]
    rt = next(k for k, v in RUNTIME_LABELS.items() if v == label)
    gui_settings.save(Path(root), rt)


def _runtime_switch(gui: Gui) -> str:
    """The top-level Docker | Apptainer switch, saved per state root."""
    root = str(gui.state_root)
    if st.session_state.get("v2_runtime_root") != root:
        st.session_state["v2_runtime_root"] = root
        st.session_state["v2_runtime"] = RUNTIME_LABELS[
            gui_settings.default_runtime(gui.state_root, gui.daemon_backend())]
    label = st.sidebar.radio("Runtime", tuple(RUNTIME_LABELS.values()), key="v2_runtime",
                             horizontal=True, on_change=_save_runtime, args=(root,),
                             help="Every view follows this: which images are built, "
                                  "where runs go, how results are evaluated.")
    return next(k for k, v in RUNTIME_LABELS.items() if v == label)


def _runtime_health(gui: Gui) -> None:
    rt = gui.runtime
    for h in _health(rt):
        st.sidebar.caption(("✓ " if h["ok"] else "✗ ") + h["detail"])
    d = gui.daemon_info()
    label = RUNTIME_LABELS[rt]
    starting = st.session_state.get("v2_daemon_starting")
    if not d["running"] and starting and gui.process_alive(starting["pid"]):
        st.sidebar.info(f"Kernel daemon: starting (pid {starting['pid']}; replaying the "
                        f"journal). Log: {starting['log']}")
        st.sidebar.button("Refresh", key="v2_daemon_refresh")
        return
    st.session_state.pop("v2_daemon_starting", None)
    if not d["running"]:
        st.sidebar.warning(f"Kernel daemon: not running. Runs on this node need {A_RUNTIME[rt]} daemon.")
        accept = st.sidebar.checkbox(
            "Accept degraded images", value=rt == "apptainer", key=f"v2_daemon_degraded_{rt}",
            help="SIFs built from a .def file or the Docker daemon have no pinned digest "
                 "(ADR 0002); a daemon that refuses them cannot run those models.")
        if st.sidebar.button(f"Start {label} daemon", key="v2_daemon_start"):
            try:
                r = gui.start_daemon(rt, accept_degraded=accept)
                st.session_state["v2_daemon_starting"] = {"pid": r["pid"], "log": r["log"]}
                st.sidebar.success(f"starting (pid {r['pid']}); log: {r['log']}")
            except ValueError as exc:
                st.sidebar.error(str(exc))
        return
    other = d["backend"] and d["backend"] != rt
    text = (f"Kernel daemon: running, {RUNTIME_LABELS.get(d['backend'], 'backend unknown')}"
            + (", accepts degraded images" if d["accept_degraded"] else ""))
    if other:
        st.sidebar.error(f"{text}. It cannot run {label} plans: stop it, then start "
                         f"{A_RUNTIME[rt]} daemon.")
    else:
        st.sidebar.success(text)
    active = [r for r in gui.runs() if r["primary_state"] in ACTIVE]
    if st.sidebar.button("Stop daemon", key="v2_daemon_stop", disabled=bool(active),
                         help="Disabled while runs are active." if active else None):
        try:
            st.sidebar.info(f"stopping daemon (pid {gui.stop_daemon()})")
        except (ValueError, OSError) as exc:
            st.sidebar.error(str(exc))


@st.cache_data(ttl=10, show_spinner=False)
def _services(root: str, runtime: str) -> dict:
    return Gui(Path(root), runtime=runtime).services()


def _svc(gui: Gui) -> dict:
    return _services(str(gui.state_root), gui.runtime or "docker")


SERVICE_LABELS = {"mlflow": "the MLflow UI", "optuna": "the Optuna dashboard"}


def _service_start_button(gui: Gui, name: str, where, key: str) -> None:
    """Build, then start, the service's container for the GUI's runtime."""
    v = _svc(gui)[name]
    kind = "Docker image" if gui.runtime == "docker" else "Apptainer SIF"
    if not v["tool"]:
        where.caption(f"no {'docker' if gui.runtime == 'docker' else 'apptainer'} here")
        return
    if v["building"]:
        where.caption(f"building its {kind}… log: {v['build_log']}")
        where.button("Refresh", key=key + "_refresh", on_click=_services.clear)
        return
    if v["running"]:
        where.caption("starting…" if not v["online"] else "running")
        return
    if not v["built"]:
        if where.button(f"Build {SERVICE_LABELS[name]} ({kind})", key=key + "_build",
                        disabled=not v["buildable"],
                        help=f"Builds {v['container']} from the checkout's docker-env/ recipe, "
                             "in the background."):
            try:
                r = gui.build_service(name)
                _services.clear()
                where.success(f"building (pid {r['pid']}); log: {r['log']}")
            except ValueError as exc:
                where.error(str(exc))
        return
    if where.button(f"Start {SERVICE_LABELS[name]}", key=key,
                    help=f"Runs {v['container']} on 127.0.0.1 over {v['store']}"):
        try:
            r = gui.start_service(name)
            _services.clear()
            where.success(f"started ({r.get('container') or 'pid ' + str(r['pid'])}) at {r['url']}")
        except ValueError as exc:
            where.error(str(exc))


def _services_sidebar(gui: Gui) -> None:
    """v1's sidebar Services: MLflow and Optuna, online or not, open, and
    their containers built / started / stopped from here."""
    sb = st.sidebar
    sb.subheader("Services")
    svc = _svc(gui)
    for name, label in (("mlflow", "MLflow"), ("optuna", "Optuna")):
        v = svc[name]
        sb.caption(f"{'🟢' if v['online'] else '⚪'} {label}: "
                   f"{'online' if v['online'] else 'offline'}")
        c1, c2 = sb.columns(2)
        url = v["url"] + ("" if name == "mlflow" else "/dashboard")
        c1.link_button(f"Open {label}", url, disabled=not v["online"])
        if v["running"]:
            if c2.button("Stop", key=f"v2_svc_stop_{name}"):
                try:
                    gui.stop_service(name)
                except (ValueError, OSError) as exc:
                    sb.error(str(exc))
                _services.clear()
                st.rerun()
        elif not v["online"]:
            _service_start_button(gui, name, c2, f"v2_svc_start_{name}")
    sb.button("Refresh services", key="v2_svc_refresh", on_click=_services.clear)


def _route() -> None:
    """``?tab=`` opens a view (current, legacy and v1 slugs); deep links
    ``run=``, ``experiment=`` and ``study=`` preselect a run, an MLflow
    experiment or an Optuna study. Applied when the URL changes, not on
    every rerun, so the sidebar choice wins afterwards."""
    q = st.query_params
    slug = (q.get("tab") or "").strip().lower()
    target = ROUTES.get(slug) or TAB_REDIRECTS.get(slug)
    if not target or slug == st.session_state.get("v2_route"):
        return
    st.session_state["v2_tab"] = target
    for param, key in (("run", "v2_deeplink_run"), ("experiment", "v2_deeplink_exp"),
                       ("study", "v2_deeplink_study")):
        if q.get(param):
            st.session_state[key] = q.get(param)


def main() -> None:
    st.set_page_config(page_title="Multiverse", layout="wide")
    st.title("Multiverse")
    st.session_state.setdefault("v2_state_root", str(state_root_or_default(None)))
    st.sidebar.text_input("State root", key="v2_state_root")
    gui = _gui()
    gui.runtime = _runtime_switch(gui)
    _runtime_health(gui)
    _route()
    if st.session_state.get("v2_tab") not in TABS:
        st.session_state["v2_tab"] = TAB_REDIRECTS.get(
            str(st.session_state.get("v2_tab", "")).lower(), "Catalog")
    tab = st.sidebar.radio("View", TABS, key="v2_tab")
    if st.session_state.get("v2_last_tab") != tab:
        if st.session_state.get("v2_last_tab"):
            gui.track("tab_switched", tab=SLUGS[tab], from_tab=SLUGS.get(
                st.session_state["v2_last_tab"], ""))
            for p in ("run", "experiment", "study"):  # deep-link params belong to their view
                if p in st.query_params:
                    del st.query_params[p]
        st.session_state["v2_last_tab"] = tab
    st.query_params["tab"] = SLUGS[tab]
    st.session_state["v2_route"] = SLUGS[tab]
    _services_sidebar(gui)
    {"Catalog": catalog_tab, "Configure": configure_tab, "Run": run_tab, "Results": results_tab,
     "Report": report_tab, "Analysis": analysis_tab, "Status": status_tab,
     "Settings": settings_tab}[tab](gui)


if __name__ == "__main__":
    main()
