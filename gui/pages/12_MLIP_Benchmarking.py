"""Standalone system-specific MLIP benchmark setup and results."""
from pathlib import Path
import json
import sys

import pandas as pd
import streamlit as st
import toml

from dopingflow.mlip_benchmark import BACKENDS, recommend, run_benchmark, status_sections
from dopingflow.benchmark_plots import figures
from dopingflow.environments import discover_conda_environments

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
xc = a.text_input("GPAW XC", dft.get("xc","PBE"))
cutoff = b.number_input("Cutoff (eV)", min_value=1.0, value=float(dft.get("cutoff",500)))
kpts = c.text_input("k-point mesh", " ".join(map(str,dft.get("kpts",[2,2,2]))))
smearing = a.number_input("Smearing (eV)", min_value=0.0, value=float(dft.get("smearing",.05)))
spin = b.selectbox("Spin polarization", ["auto","true","false"], index=["auto","true","false"].index(str(dft.get("spinpol","auto")).lower()))
st.subheader("2. Environment mapping")
env_rows = []
for name in (*BACKENDS,"dft"):
    default = "dopingflow-dpa" if name.startswith("dpa") else f"dopingflow-{name}"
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
models = cfg.get("models")
if models is None:
    models = [dict(m, gpu_id=0) for m in default_models]
else:
    models = [dict(name=m["name"],backend=m["backend"],model=m.get("model",""),task=m.get("task",""),
                   environment=m.get("environment",m["backend"]),device=device,gpu_id=m.get("gpu_id",0))
              for m in models for device in m.get("devices",cfg.get("devices",["cpu"]))]
table = st.data_editor(pd.DataFrame(models), num_rows="dynamic", hide_index=True,
    column_config={"backend":st.column_config.SelectboxColumn(options=list(BACKENDS)),
                   "environment":st.column_config.SelectboxColumn(options=list(BACKENDS)),
                   "device":st.column_config.SelectboxColumn(options=["cpu","cuda"]),
                   "gpu_id":st.column_config.NumberColumn("GPU index",min_value=0,step=1)}, key="benchmark_models")
a,b,c = st.columns(3)
threads = a.number_input("CPU threads per worker", min_value=1, value=int(cfg.get("cpu_threads",1)))
warmup = b.number_input("Warm-up calls", min_value=0, value=int(cfg.get("warmup_runs",2)))
repeats = c.number_input("Timed calls", min_value=1, value=int(cfg.get("timing_repeats",5)))
a.caption("GPU index is relative to the scheduler-visible allocation.")
stress = b.checkbox("Include stress (periodic cells)", cfg.get("stress",False))
resume = c.checkbox("Reuse completed results", cfg.get("resume",True))
scale = st.text_input("Optional supercell repeats of first structure; separate with semicolons",
    "; ".join(" ".join(map(str,r)) for r in cfg.get("scaling_repeats",[])), placeholder="1 1 1; 2 2 1; 2 2 2")

def save():
    envs = {}
    for r in env_df.to_dict("records"):
        e = {"manager":"conda" if r["manager"]=="conda-prefix" else r["manager"]}
        if r["manager"] != "current":
            e[{"conda":"name","conda-prefix":"prefix","venv":"python"}[r["manager"]]] = str(r["target"])
        envs[r["key"]] = e
    combined = {}
    for r in table.fillna("").to_dict("records"):
        name = str(r["name"]).strip()
        if not name:
            continue
        m = {k:str(r[k]) for k in ("name","backend","model","task","environment")}
        m["gpu_id"] = int(r.get("gpu_id") or 0)
        if name in combined:
            old = combined[name]
            if any(old[k] != m[k] for k in m):
                raise ValueError("Use unique names for different checkpoints or environments")
            old["devices"].append(r["device"])
        else:
            combined[name] = dict(m, devices=[r["device"]])
    dc = dict(mode=mode, backend="gpaw", environment="dft", xc=xc, cutoff=cutoff,
              kpts=[int(x) for x in kpts.split()], smearing=smearing)
    if spin != "auto":
        dc["spinpol"] = spin == "true"
    if ref:
        dc["reference_file"] = ref
    new = dict(structures=structures, output_dir=output_dir, environments=envs,
               models=list(combined.values()), dft=dc, cpu_threads=int(threads),
               warmup_runs=int(warmup), timing_repeats=int(repeats), stress=stress,
               resume=resume, scaling_repeats=[[int(x) for x in line.split()] for line in scale.split(";") if line.strip()])
    full = toml.load(path) if path.exists() else {}
    full["mlip_benchmark"] = new
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(toml.dumps(full))

cols = st.columns(3)
# Render every button on every Streamlit rerun before selecting an action.
save_clicked = cols[0].button("Save configuration", key="benchmark_save")
probe_clicked = cols[1].button("Test environments", key="benchmark_probe")
run_clicked = cols[2].button("Run benchmark", type="primary", key="benchmark_run")
action = "save" if save_clicked else "probe" if probe_clicked else "run" if run_clicked else ""
if action:
    try:
        save()
        if action != "save":
            with st.spinner("Running isolated workers. See worker logs in output directory."):
                result_dir = run_benchmark(path, probe=action=="probe")
            status = json.loads((result_dir/("probe_status.json" if action=="probe" else "status.json")).read_text())
            incomplete = any(r["returncode"] or r.get("incomplete") for r in status)
            if action=="run":
                incomplete = incomplete or any(not r["complete"] for r in json.loads((result_dir/"summary.json").read_text()))
            if incomplete:
                st.warning("Finished with incomplete results. Inspect worker logs and coverage below.")
            else:
                st.success("All selected workers completed.")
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


for label, status_path, latest in status_sections(output):
    if latest:
        st.markdown("**Latest operation: " + label + "**")
        render_status(label, status_path, latest)
    else:
        with st.expander("Earlier " + label.lower() + " results (historical)"):
            render_status(label, status_path, latest)
if not (output/"summary.json").exists():
    st.info("Run a benchmark to view results.")
    st.stop()
rows = json.loads((output/"summary.json").read_text())
from datetime import datetime
summary_time = datetime.fromtimestamp((output/"summary.json").stat().st_mtime).astimezone()
st.caption(f"Benchmark summary generated: {summary_time:%Y-%m-%d %H:%M:%S %Z}. Environment tests do not update this summary.")
st.caption("Only models with a DFT reference and successful prediction for every benchmark structure qualify for recommendations. Relative errors require at least two structures of the same composition.")
st.dataframe(rows, use_container_width=True)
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
energy_choice = a.selectbox("Energy requirement", ["Relative energy MAE", "Raw energy MAE", "None"], index=0 if relative_available else 2)
energy_metric = "raw_energy_mae" if energy_choice=="Raw energy MAE" else "relative_energy_mae"
elimit = a.number_input("Maximum energy MAE (meV/atom)", min_value=0.,value=25.,disabled=energy_choice=="None")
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
st.subheader("5. Benchmark plots")
plot_set = figures(output)
if not plot_set:
    st.warning("No plottable metrics are available. Review the per-structure results and worker logs above. Rerun older benchmarks to generate the new coverage and timing summaries.")
for key, fig in plot_set.items():
    st.plotly_chart(fig,use_container_width=True, key="benchmark_plot_"+key)
    file = output/"plots"/(key+".html")
    if file.exists():
        st.download_button("Download interactive plot",file.read_bytes(),file_name=file.name,key=key)
st.download_button("Download summary CSV",(output/"summary.csv").read_bytes(),file_name="summary.csv")
