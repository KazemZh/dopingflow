"""Standalone system-specific MLIP benchmark setup and results."""
from pathlib import Path
import json
import tempfile

import pandas as pd
import streamlit as st
import toml
from dopingflow.gpaw_xc import xc_input, normalize_xc

from dopingflow.mlip_benchmark import BACKENDS, recommend, run_benchmark, prepare_benchmark, status_sections
from dopingflow.benchmark_plots import figures, grouped_figures
from dopingflow.benchmark_energies import ENERGY_METRICS, OPTIONAL
from dopingflow.environments import discover_conda_environments, run_worker
from dopingflow.benchmark_catalog import (FAMILY_LABELS, CUSTOM, DEFAULTS, fallback_choices,
    task_choices, initial_queue, add_selections, pack_queue, checkpoint_label, choices_for_device, move_entry, queue_order)

st.set_page_config(page_title="MLIP Benchmarking", layout="wide")
st.title("MLIP Benchmarking & Model Selection")
st.caption("Run isolated ML environments against the same DFT structures. Sequential timing avoids resource contention.")
root = Path(st.sidebar.text_input("Project root", str(Path.cwd()))).expanduser().resolve()
path = root / st.sidebar.text_input("Benchmark TOML", "benchmark.toml")
default_models = [
    dict(name="MACE MH-1", backend="mace", model="mh-1", task="omat_pbe", environment="mace", device="cpu"),
    dict(name="GRACE 1L", backend="grace", model="GRACE-1L-OMAT", task="", environment="grace", device="cpu"),
    dict(name="UMA-S", backend="uma", model="uma-s-1p2", task="omat", environment="uma", device="cpu"),
    dict(name="M3GNet", backend="m3gnet", model="", task="", environment="m3gnet", device="cpu"),
    dict(name="DPA-4", backend="dpa4", model="DPA4-Neo-OMat24-v20260805", task="", environment="dpa4", device="cpu"),
]
cfg = toml.load(path).get("mlip_benchmark", {}) if path.exists() else {}
st.subheader("1. Benchmark dataset and DFT")
structures = st.text_input("Structure file or directory (all frames; EXTXYZ, VASP, CIF, TRAJ)", cfg.get("structures", "benchmark_structures"))
output_dir = st.text_input("Output directory", cfg.get("output_dir", "00_mlip_benchmark"))
dft = cfg.get("dft", {})
mode = st.selectbox("Reference mode", ["import","hybrid","run"], index=["import","hybrid","run"].index(dft.get("mode","import")))
ref = st.text_input("Separate labeled DFT file or directory (optional; otherwise use inline labels)", dft.get("reference_file",""))
st.warning("Imported energies, forces and stresses must be DFT labels with consistent settings and matching atom order. No automatic functional or energy-reference correction is applied.")
a,b,c = st.columns(3)
xc = xc_input(a, dft.get("xc", "PBE"), key="benchmark_xc:"+str(path), label="GPAW XC functional")
if mode != "run":
    st.caption("Imported DFT labels are not recalculated or converted by selecting XC. In hybrid mode, missing labels use this functional; ensure imported labels match it.")
cutoff = b.number_input("Cutoff (eV)", min_value=1.0, value=float(dft.get("cutoff",500)))
kpts = c.text_input("k-point mesh", " ".join(map(str,dft.get("kpts",[2,2,2]))))
smearing = a.number_input("Smearing (eV)", min_value=0.0, value=float(dft.get("smearing",.05)))
spin = b.selectbox("Spin polarization", ["auto","true","false"], index=["auto","true","false"].index(str(dft.get("spinpol","auto")).lower()))
st.subheader("2. Environment mapping")
env_rows = []
for name in (*BACKENDS,"dft"):
    default = ("dopingflow-dpa-dev" if name == "dpa4c" else
               "dopingflow-dpa" if name == "dpa4" else f"dopingflow-{name}")
    e = cfg.get("environments",{}).get(name, {"manager":"conda","name":default})
    manager = e.get("manager","current")
    env_rows.append(dict(key=name, manager="conda-prefix" if manager=="conda" and e.get("prefix") else manager,
                         target=e.get("name",e.get("python",e.get("prefix","")))))
env_df = st.data_editor(pd.DataFrame(env_rows), hide_index=True, num_rows="fixed",
    column_config={"key":st.column_config.TextColumn(disabled=True),
                   "manager":st.column_config.SelectboxColumn(options=["conda","conda-prefix","venv","current"])},
    key="benchmark_envs")
st.caption("Conda: environment name; conda-prefix: full environment directory; venv: full Python executable path; current: GUI Python. DPA4/DPA4C may share an environment.")
if st.button("Auto-detect Conda environments"):
    try:
        st.session_state["benchmark_detected_envs"] = discover_conda_environments()
    except Exception as exc:
        st.warning(str(exc))
if "benchmark_detected_envs" in st.session_state:
    if st.session_state["benchmark_detected_envs"]:
        st.code("\n".join(st.session_state["benchmark_detected_envs"]))
        st.caption("Use these names or full prefixes in the environment mapping above.")
    else:
        st.info("No Conda environments detected; enter paths manually.")
st.subheader("3. Models and timing")
# The editor is a draft; only the Add button changes the benchmark list.
scope = "benchmark_queue:" + str(path.resolve())
state_key = scope + ":items"
if state_key not in st.session_state:
    st.session_state[state_key] = initial_queue(cfg, default_models)

def mapped_environments():
    result = {}
    for r in env_df.to_dict("records"):
        e = dict(cfg.get("environments", {}).get(r["key"], {}))
        for key in ("name", "prefix", "python"):
            e.pop(key, None)
        e["manager"] = "conda" if r["manager"] == "conda-prefix" else r["manager"]
        if r["manager"] != "current":
            e[{"conda":"name", "conda-prefix":"prefix", "venv":"python"}[r["manager"]]] = str(r["target"])
        result[r["key"]] = e
    return result

envs_now = mapped_environments()
catalog_key = scope + ":catalogs"
if catalog_key not in st.session_state:
    st.session_state[catalog_key] = {}
catalogs = st.session_state[catalog_key]

st.caption("Choose a model family, select one or more checkpoints and their individual heads, then add them to the benchmark list below.")
with st.container(border=True):
    backend = st.selectbox("Model family", list(FAMILY_LABELS),
                           format_func=FAMILY_LABELS.get, key=scope+":family")
    key = scope + ":draft:" + backend
    left, right = st.columns(2)
    env_options = list(envs_now)
    environment = right.selectbox("Environment", env_options,
        index=env_options.index(backend), key=key+":environment")
    catalog_id = (backend, environment, json.dumps(envs_now.get(environment, {}), sort_keys=True))
    if backend in ("mace", "dpa4", "dpa4c"):
        if right.button("Refresh checkpoint list", key=key+":refresh"):
            try:
                with st.spinner("Reading model catalog in the selected environment…"):
                    with tempfile.TemporaryDirectory() as temp:
                        target = Path(temp)/"catalog.json"
                        log = Path(temp)/"catalog.log"
                        code = run_worker(envs_now[environment], path.parent,
                            "dopingflow.benchmark_catalog", [backend, str(target)], log)
                        if code or not target.is_file():
                            raise RuntimeError(log.read_text(errors="replace")[-4000:] if log.exists()
                                               else "Catalog worker failed")
                        catalogs[catalog_id] = tuple(json.loads(target.read_text()))
            except Exception as exc:
                right.warning(f"Could not refresh model catalog: {exc}")
        right.caption("Initial catalog: workflow-known checkpoints. Refresh to query the mapped environment.")
    device = right.selectbox("Execution device", ["cpu","cuda"],
        format_func=lambda v: "CPU" if v=="cpu" else "GPU (CUDA)", key=key+":device")
    gpu_id = right.number_input("GPU index", min_value=0, step=1, value=0,
                                disabled=device!="cuda", key=key+":gpu")
    choices = list(choices_for_device(catalogs.get(catalog_id, fallback_choices(backend)), device))
    if backend == "dpa4c":
        right.caption("Originals and available device-matched exports. Prepare missing archives with python -m dopingflow.dpa_models --prepare cpu (or cuda) in a compatible DeePMD environment.")
    checkpoints = []
    heads_by_model = {}
    if backend == "m3gnet":
        left.caption("M3GNet uses the built-in pretrained model.")
        checkpoints = [""]
        heads_by_model[""] = [""]
    else:
        if backend in ("mace","dpa4","dpa4c"):
            choices.append(CUSTOM)
        choices = list(dict.fromkeys(choices))
        default = DEFAULTS[backend][0]
        defaults = [default] if default in choices else ([choices[0]] if choices and choices[0]!=CUSTOM else [])
        picked = left.multiselect("Checkpoint / sub-model", choices, default=defaults,
                                  key=key+":checkpoints:"+device if backend == "dpa4c" else key+":checkpoints",
                                  format_func=checkpoint_label)
        for model in picked:
            custom = model == CUSTOM
            actual = model
            if custom:
                actual = left.text_input("Local checkpoint path", key=key+":custom").strip()
            checkpoints.append(actual)
            heads = list(task_choices(backend, actual))
            multihead = (backend=="mace" and (heads != [""] or custom)) or (backend in ("dpa4","dpa4c") and custom)
            if multihead or backend=="uma":
                head_options = list(dict.fromkeys(heads))
                if multihead:
                    head_options.append("(Custom head)")
                chosen = left.multiselect(f"Task / head — {model}", head_options,
                    default=[head_options[0]], format_func=lambda h: h or "Automatic / default",
                    key=key+":heads:"+model)
                if "(Custom head)" in chosen:
                    extra = left.text_input(f"Additional head names — {model} (comma-separated)",
                                            key=key+":custom_heads:"+model)
                    chosen = [h for h in chosen if h!="(Custom head)"]
                    chosen.extend(h.strip() for h in extra.split(",") if h.strip())
                heads_by_model[actual] = chosen
                if multihead:
                    left.caption("Head compatibility depends on the checkpoint; validate with Test environments.")
            else:
                heads_by_model[actual] = [""]
                left.caption(f"{model}: automatic/default head.")
    count = sum(len(heads_by_model.get(m, [])) for m in checkpoints)
    st.caption(f"{count} checkpoint/head combinations will be added on {device.upper()}.")
    if st.button("＋ Add model", type="primary", key=scope+":add"):
        try:
            updated, added, skipped = add_selections(st.session_state[state_key], backend,
                checkpoints, heads_by_model, environment, device, gpu_id)
            st.session_state[state_key] = updated
            if added:
                st.success(f"Added {added} model configuration(s).")
            if skipped:
                st.info(f"Skipped {skipped} already-selected configuration(s).")
        except ValueError as exc:
            st.error(str(exc))

def remove_entry(index):
    st.session_state[state_key] = [row for i,row in enumerate(st.session_state[state_key]) if i != index]


def reorder_entry(index, offset):
    st.session_state[state_key] = move_entry(st.session_state[state_key], index, offset)


def clear_entries():
    st.session_state[state_key] = []


selected_models = st.session_state[state_key]
st.markdown(f"**Selected benchmark models ({len(selected_models)})**")
if selected_models:
    st.caption("Use ↑ / ↓ to change the execution order. DFT references are prepared first.")
    headers = st.columns([.5,1.1,2.4,1.2,1.1,.8,1.9])
    for col, label in zip(headers, ("Order","Model family","Checkpoint / sub-model","Task / head","Environment","Device","Actions")):
        col.markdown("**" + label + "**")
    for i, row in enumerate(selected_models):
        cols = st.columns([.5,1.1,2.4,1.2,1.1,.8,1.9])
        cols[0].write(i + 1)
        cols[1].write(FAMILY_LABELS[row["backend"]])
        cols[2].write(checkpoint_label(row["model"]) or "Default")
        cols[3].write(row["task"] or "Default")
        cols[4].write(row["environment"])
        cols[5].write(row["devices"][0].upper() + (f":{row.get('gpu_id',0)}" if row["devices"][0]=="cuda" else ""))
        up, down, remove = cols[6].columns([1,1,2])
        up.button("↑", key=scope+f":up:{i}", on_click=reorder_entry, args=(i,-1),
                  disabled=i == 0, help="Move model up")
        down.button("↓", key=scope+f":down:{i}", on_click=reorder_entry, args=(i,1),
                    disabled=i == len(selected_models)-1, help="Move model down")
        remove.button("Remove", key=scope+f":remove:{i}", on_click=remove_entry, args=(i,))
    st.button("Clear all models", key=scope+":clear", on_click=clear_entries)
else:
    st.info("No ML models selected. Use the panel above to add models. DFT is configured separately.")
a,b,c = st.columns(3)
threads = a.number_input("CPU threads per worker", min_value=1, value=int(cfg.get("cpu_threads",1)))
warmup = b.number_input("Warm-up calls", min_value=0, value=int(cfg.get("warmup_runs",2)))
repeats = c.number_input("Timed calls", min_value=1, value=int(cfg.get("timing_repeats",5)))
a.caption("GPU index is relative to the scheduler-visible allocation.")
stress = b.checkbox("Include stress (periodic cells)", cfg.get("stress",False))
resume = c.checkbox("Reuse completed results", cfg.get("resume",True))
scale = st.text_input("Optional supercell repeats of first structure; separate with semicolons",
    "; ".join(" ".join(map(str,r)) for r in cfg.get("scaling_repeats",[])), placeholder="1 1 1; 2 2 1; 2 2 2")


# Commit metric choices immediately, outside the launch form. The submitted
# action then uses the persistent choices and the advanced reference settings.
st.subheader("Energy accuracy metrics")
st.caption("Relative energy is always evaluated for identical compositions. Raw energy is diagnostic only.")
st.caption("Configuration: " + str(path.resolve()))
from dopingflow import mlip_benchmark as benchmark_controller
st.caption("Benchmark controller: " + str(Path(benchmark_controller.__file__).resolve()))
ec = cfg.get("energy_metrics", {})
energy_scope = "benchmark_energy_form:" + str(path.resolve())
labels = {k: ENERGY_METRICS[k+"_energy_mae"][0] for k in OPTIONAL}
# Stable state independent of changing TOML defaults and previous pages.
def form_value(field, widget, label, *args, initial, **kwargs):
    key = energy_scope + ":" + field
    if key not in st.session_state:
        st.session_state[key] = ec.get(field, initial)
    return widget(label, *args, key=key, **kwargs)

# Unlike a multiselect inside a form, each checkbox commits its change
# immediately. The draft is not a widget key, so navigation cannot clean it up.
metric_draft_key = energy_scope + ":selected_metrics_v2"
if metric_draft_key not in st.session_state:
    st.session_state[metric_draft_key] = list(ec.get("enabled", ["atomization"]))
def remember_metric(metric, widget_key):
    selected = set(st.session_state[metric_draft_key])
    if st.session_state[widget_key]:
        selected.add(metric)
    else:
        selected.discard(metric)
    st.session_state[metric_draft_key] = [k for k in OPTIONAL if k in selected]

st.markdown("**Additional energy metrics**")
metric_columns = st.columns(2)
for i, metric in enumerate(OPTIONAL):
    widget_key = energy_scope + ":metric_v2:" + metric
    if widget_key not in st.session_state:
        st.session_state[widget_key] = metric in st.session_state[metric_draft_key]
    metric_columns[i % 2].checkbox(labels[metric], key=widget_key,
        on_change=remember_metric, args=(metric, widget_key))
enabled = list(st.session_state[metric_draft_key])
st.caption("Selected for next benchmark: " + (", ".join(labels[k] for k in enabled) or "None"))
st.caption("Atomization and cohesive energies automatically generate isolated atoms for every element; no reference directory is needed.")

with st.form(energy_scope, clear_on_submit=False):
    with st.expander("Advanced energy reference settings (optional)"):
        atomic_mode = form_value("atomic_reference_mode", st.radio, "Isolated atom references",
                                 ["automatic","manual"],
                                 initial="manual" if ec.get("atomic_references") else "automatic",
                                 format_func=lambda v: "Generate automatically from benchmark structures" if v=="automatic" else "Use my own atomic references")
        atomic_box = form_value("atomic_box_A", st.number_input, "Cubic atomic reference box (Å)",
                                initial=20., min_value=10., step=1.)
        atomic_path = form_value("atomic_references", st.text_input, "Isolated atom reference structures (manual mode only)", initial="")
        atomic_dft = form_value("calculate_missing_atomic_dft", st.checkbox,
                               "Calculate missing isolated-atom DFT references with GPAW in import mode",
                               initial=False)
        st.caption("GPAW uses spin polarization and gamma-point sampling for atomic references; automatic atoms use Hund initialization. Verify vacuum convergence and compatibility with imported DFT.")
        alignment_path = form_value("alignment_structures", st.text_input, "Separate alignment calibration structures (file or directory)", initial="")
        elemental_path = form_value("elemental_references", st.text_input, "Elemental reference structures (file or directory)", initial="")
        reaction_path = form_value("reaction_references", st.text_input, "Additional reaction reference structures (optional)", initial="")
        reaction_manifest = form_value("reaction_manifest", st.text_input, "Balanced reaction CSV", initial="")
        st.caption("Alignment needs independent calibration geometries. Formation energy needs one elemental phase per element. Vacancy/adsorption need balanced reactions using filename:frame identifiers.")
    cols = st.columns(4)
    save_clicked = cols[0].form_submit_button("Save configuration")
    preview_clicked = cols[1].form_submit_button("Preview dataset")
    probe_clicked = cols[2].form_submit_button("Test environments")
    run_clicked = cols[3].form_submit_button("Run benchmark", type="primary")
energy_options = {"enabled": list(enabled)}
if "aligned" in enabled:
    energy_options["alignment_structures"] = alignment_path
if "formation" in enabled:
    energy_options["elemental_references"] = elemental_path
if "atomization" in enabled or "cohesive" in enabled:
    energy_options["atomic_reference_mode"] = atomic_mode
    if atomic_mode == "automatic":
        energy_options["atomic_box_A"] = atomic_box
    else:
        energy_options["atomic_references"] = atomic_path
    if mode == "import":
        energy_options["calculate_missing_atomic_dft"] = atomic_dft
if "vacancy" in enabled or "adsorption" in enabled:
    energy_options.update(reaction_references=reaction_path, reaction_manifest=reaction_manifest)
st.download_button("Download reaction CSV example", "reaction_id,kind,structure_id,coefficient,normalize_by\nvac1,vacancy,defect.vasp:0,1,1\nvac1,vacancy,pristine.vasp:0,-1,1\nvac1,vacancy,O2.xyz:0,0.5,1\nads1,adsorption,adsorbed.vasp:0,1,1\nads1,adsorption,clean.vasp:0,-1,1\nads1,adsorption,molecule.xyz:0,-1,1\n", "reactions_example.csv", "text/csv")

def save():
    envs = mapped_environments()
    model_list = pack_queue(selected_models)
    dc = dict(mode=mode, backend="gpaw", environment="dft", xc=normalize_xc(xc), cutoff=cutoff,
              kpts=[int(x) for x in kpts.split()], smearing=smearing)
    if spin != "auto":
        dc["spinpol"] = spin == "true"
    if ref:
        dc["reference_file"] = ref
    new = dict(structures=structures, output_dir=output_dir, environments=envs,
               models=model_list, model_order=queue_order(selected_models), dft=dc, cpu_threads=int(threads),
               warmup_runs=int(warmup), timing_repeats=int(repeats), stress=stress,
               energy_metrics=energy_options, resume=resume, scaling_repeats=[[int(x) for x in line.split()] for line in scale.split(";") if line.strip()])
    full = toml.load(path) if path.exists() else {}
    full["mlip_benchmark"] = new
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(toml.dumps(full))
    saved_energy = toml.load(path)["mlip_benchmark"].get("energy_metrics", {})
    if saved_energy != energy_options:
        raise ValueError("Saved energy metrics differ from the selected settings; benchmark not started")
    return new

action = "save" if save_clicked else "preview" if preview_clicked else "probe" if probe_clicked else "run" if run_clicked else ""
if action:
    try:
        submitted = save()
        st.write("Submitted energy metrics:", ", ".join(labels[k] for k in submitted["energy_metrics"]["enabled"]) or "None")
        if action in ("preview", "run"):
            _, _, _, _, plan = prepare_benchmark(path, config_snapshot=submitted, required_metrics=enabled)
            st.write(f"Prepared {len(plan['structures'])} structures; no calculator is needed for preparation.")
            st.dataframe(plan["structures"], hide_index=True, use_container_width=True)
        if action in ("run","probe"):
            with st.spinner("Running isolated workers. See worker logs in output directory."):
                result_dir = run_benchmark(path, probe=action=="probe", config_snapshot=submitted, required_metrics=enabled)
            status = json.loads((result_dir/("probe_status.json" if action=="probe" else "status.json")).read_text())
            incomplete = any(r["returncode"] or r.get("incomplete") for r in status)
            if action=="run":
                result_rows = json.loads((result_dir/"summary.json").read_text())
                incomplete = incomplete or any(not r["complete"] or any(
                    r.get(k+"_energy_mae") is None or r.get(k+"_count",0) != r.get(k+"_expected",0)
                    for k in enabled) for r in result_rows)
            if incomplete:
                st.warning("Finished with incomplete results. Inspect worker logs and coverage below.")
            else:
                st.success("All selected workers completed.")
        elif action=="preview":
            st.success("Dataset preview complete. No DFT or ML calculations were started.")
        else:
            st.success("Configuration saved.")
    except Exception as exc:
        st.exception(exc)
output = (path.parent / Path(output_dir).expanduser()).resolve()
st.subheader("4. Results")
def render_status(label, status_path, latest):
    from datetime import datetime
    timestamp = datetime.fromtimestamp(status_path.stat().st_mtime).astimezone()
    st.caption(f"{label} — {timestamp:%Y-%m-%d %H:%M:%S %Z}")
    status_rows = json.loads(status_path.read_text())
    failures = [r for r in status_rows if r.get("returncode") or r.get("incomplete")]
    if latest:
        if failures:
            st.warning(f"{len(failures)} of {len(status_rows)} workers failed or are incomplete in the latest operation.")
        elif status_rows:
            st.success(f"All {len(status_rows)} workers in the latest operation completed successfully.")
    else:
        st.caption("Earlier operation; these diagnostics do not describe the latest operation.")
    st.dataframe(status_rows, use_container_width=True)
    for i, worker in enumerate(status_rows):
        if worker.get("returncode") or worker.get("incomplete"):
            with st.expander(f"Worker log: {label} — {worker['name']} / {worker['device']} ({i+1})"):
                st.write(worker.get("error") or "Worker failed or was incomplete.")
                logpath = Path(worker.get("log", ""))
                if logpath.is_file():
                    with logpath.open("rb") as handle:
                        handle.seek(max(0, logpath.stat().st_size - 24000))
                        st.code(handle.read().decode("utf-8", errors="replace"))
                    st.caption(str(logpath))
                else:
                    st.info("Worker did not create a log. Check environment mapping.")


def render_worker_statuses():
    for label, status_path, latest in status_sections(output):
        if latest:
            st.markdown("**Latest operation: " + label + "**")
            render_status(label, status_path, latest)
        else:
            with st.expander("Earlier " + label.lower() + " results (historical)"):
                render_status(label, status_path, latest)

if not (output/"summary.json").exists():
    render_worker_statuses()
    st.info("Run a benchmark to view results.")
    st.stop()
rows = json.loads((output/"summary.json").read_text())
from datetime import datetime
summary_time = datetime.fromtimestamp((output/"summary.json").stat().st_mtime).astimezone()
st.caption(f"Benchmark summary generated: {summary_time:%Y-%m-%d %H:%M:%S %Z}. Environment tests do not update this summary.")
manifest_path = output / "benchmark_config.json"
if manifest_path.is_file():
    previous_config = json.loads(manifest_path.read_text())
    previous_energy = previous_config.get("energy_metrics", {}).get("enabled", [])
    st.caption("Additional energy metrics used in these results: " + (", ".join(labels.get(k,k) for k in previous_energy) if previous_energy else "None"))
    if set(previous_energy) != set(enabled):
        st.warning("The displayed results use different energy metrics from the current selection. Run the benchmark to update them.")
    previous_dft = previous_config.get("dft", {})
    previous_mode = previous_dft.get("mode", "import")
    if previous_mode == "import":
        st.caption("DFT reference mode: imported labels (XC not independently verified).")
    else:
        st.caption(f"DFT reference mode: {previous_mode}; GPAW XC: {previous_dft.get('xc', 'PBE')}. Imported labels, if any, are not independently verified.")
plot_set = figures(output)
show_raw = st.checkbox("Show raw total energy diagnostics", value=False)
if not plot_set:
    st.warning("No plottable metrics are available. Review the per-structure results and worker logs below.")
for heading, items in grouped_figures(plot_set, show_raw=show_raw):
    st.markdown("### " + heading)
    for key, fig in items:
        st.plotly_chart(fig,use_container_width=True, key="benchmark_plot_"+key)
        file = output/"plots"/(key+".html")
        if file.exists():
            st.download_button("Download interactive plot",file.read_bytes(),file_name=file.name,key=key)
st.markdown("### Summary and model recommendation")
notes_file = output / "energy_diagnostics.json"
if notes_file.is_file():
    with st.expander("Energy reference coverage and alignment diagnostics"):
        st.json(json.loads(notes_file.read_text()))
energy_file = output / "energy_details.csv"
if energy_file.is_file():
    with st.expander("Additional energy metrics — individual samples"):
        st.dataframe(pd.read_csv(energy_file), use_container_width=True)
        st.download_button("Download energy comparison CSV", energy_file.read_bytes(), file_name=energy_file.name)
st.caption("Only models with a DFT reference and successful prediction for every benchmark structure qualify for recommendations. Relative errors require at least two structures of the same composition.")
st.dataframe(rows, use_container_width=True, column_config={
    "peak_ram_mib": st.column_config.NumberColumn("Peak RAM (MiB)", format="%.1f"),
    "peak_gpu_mib": st.column_config.NumberColumn("Peak VRAM sampled (MiB)", format="%.1f"),
    "peak_torch_reserved_mib": st.column_config.NumberColumn("Peak PyTorch reserved VRAM (MiB)", format="%.1f"),
})
st.caption("Peak RAM is the worker process's lifetime maximum resident memory (including initialization, warm-up, repeats and scaling). GPU process VRAM is sampled; short peaks can be missed. PyTorch reserved VRAM is an allocator high-water mark, not total VRAM. Missing readings are unavailable, not zero. Reused evaluations retain their recorded peaks.")
if not any(r.get("peak_ram_mib") is not None or r.get("peak_gpu_mib") is not None for r in rows):
    st.info("No memory measurements in these results. Run the benchmark with the updated workflow.")
refs_file = output/"dft_reference.json"
if refs_file.exists():
    refs = json.loads(refs_file.read_text())
    valid_refs = sum(r.get("status")=="ok" for r in refs.values())
    if not valid_refs:
        st.error("No valid DFT reference results. Accuracy plots cannot be calculated. Check reference mode, imported labels or GPAW worker logs.")
    errors = [{"structure":k,"error":v.get("error","missing")} for k,v in refs.items() if v.get("status")!="ok"]
    if errors:
        with st.expander("DFT structure errors"):
            st.dataframe(errors, use_container_width=True)
if not any((r.get("ml_success_count", r.get("matched", 0)) or 0) > 0 for r in rows):
    st.warning("No successful ML predictions are recorded in this summary. Check worker logs; older summaries may omit successful predictions without DFT.")
detail_file = output/"structures.csv"
if detail_file.exists():
    with st.expander("Per-structure results and errors"):
        st.dataframe(pd.read_csv(detail_file), use_container_width=True)
relative_available = any(r.get("relative_count",0)>0 for r in rows)
if not relative_available:
    st.info("Relative energy accuracy is unavailable: at least two successfully matched structures with the same composition are needed. Force and raw energy comparisons do not require multiple structures.")
a,b,c = st.columns(3)
available_energy = [k for k in ENERGY_METRICS if k != "raw_energy_mae" and any(r.get(k) is not None for r in rows)]
energy_choice = a.selectbox("Energy requirement", [*available_energy, "None"],
    format_func=lambda k: f"{ENERGY_METRICS[k][0]} MAE" if k != "None" else k)
energy_metric = energy_choice if energy_choice != "None" else "relative_energy_mae"
unit = ENERGY_METRICS[energy_metric][1]
elimit = a.number_input(f"Maximum energy MAE ({unit})", min_value=0.,value=25.,disabled=energy_choice=="None")
require_force = b.checkbox("Require force accuracy",value=True)
flimit = b.number_input("Maximum force RMSE (eV/Å)", min_value=0.,value=.1,format="%.3f",disabled=not require_force)
device = c.selectbox("Recommendation device", ["cpu","cuda"])
best = recommend(rows, None if energy_choice=="None" else elimit, flimit if require_force else None, device, energy_metric)
if best:
    st.success(f"Fastest qualifying model: {best['name']} ({best['median_seconds']:.4g} s/evaluation)")
    manifest = output/"benchmark_config.json"
    if manifest.exists():
        model = next((m for m in json.loads(manifest.read_text()).get("models",[]) if m["name"]==best["name"]),None)
        if model:
            st.code(toml.dumps({"relax":dict(backend=model["backend"],model=model.get("model",""),
                task=model.get("task",""),device=device,gpu_id=model.get("gpu_id",0))}),language="toml")
            st.caption("Example relaxation settings; copy manually and use the selected model's environment. This does not modify other workflow stages.")
else:
    st.info("No complete model meets the selected accuracy requirements. Review coverage and errors above; plots are independent of these thresholds.")
st.download_button("Download summary CSV",(output/"summary.csv").read_bytes(),file_name="summary.csv")
st.markdown("### Worker status and logs")
render_worker_statuses()
