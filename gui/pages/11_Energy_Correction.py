"""Independent energy corrections and optional missing-energy single points."""
from pathlib import Path
import json
import sys
import hashlib

import pandas as pd
import streamlit as st
import toml
from dopingflow.correction_batch import discover_directory_targets, run_corrections_apply
from dopingflow.corrections import backend_signature_from_reference
from dopingflow.ml_backends import get_mace_model_choices, get_mace_head_choices

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gui_config import BACKEND_CHOICES, UMA_MODEL_CHOICES, UMA_TASK_CHOICES, GRACE_MODEL_CHOICES
from dopingflow.correction_workflow import run_corrections_fit_from_toml

st.set_page_config(page_title="Energy Correction", layout="wide")
st.title("Independent Energy Correction")
st.caption("Import periodic bulk structures, optionally calculate missing energies, and compare M0, M1 and CCE.")
root = Path(st.sidebar.text_input("Project root", str(Path.cwd()))).expanduser().resolve()
config = root / st.sidebar.text_input("TOML configuration", "input.toml")
if not config.is_file():
    st.error(f"Missing configuration: {config}")
    st.stop()
raw = toml.load(str(config))
batch = dict(raw.get("energy_correction_batch", {}))
st.subheader("1. Experimental reference data")
st.caption("Select the experimental formation enthalpies used to fit M0, M1 and CCE.")
source_options = ["kingsbury", "kingsbury+custom", "custom"]
source_default = batch.get("experimental_source", raw.get("energy_correction", {}).get("experimental_source", "kingsbury"))
source = st.radio("Experimental data source", source_options,
    index=source_options.index(source_default) if source_default in source_options else 0,
    format_func=lambda v: {"kingsbury": "Kingsbury database", "kingsbury+custom": "Kingsbury + user experimental references", "custom": "User experimental references only"}[v],
    key="batch_experimental_source_visible")
experimental_data = ""
if source != "kingsbury":
    experimental_data = st.text_input("Path to experimental enthalpy CSV",
        batch.get("experimental_data", raw.get("energy_correction", {}).get("experimental_data", "")))
    st.download_button("Download experimental data template",
        "formula,formation_enthalpy,uncertainty,units,phase,temperature,source\n",
        "experimental_enthalpies.csv", "text/csv")
    st.caption("Use phase-specific experimental formation enthalpies, typically at 298 K. The units and uncertainty columns are required.")
st.subheader("2. Import structures and model")
calculate_missing = st.checkbox("Calculate missing energies (single-point calculation / SPC)",
                                value=bool(batch.get("calculate_missing_energies", False)))
st.caption("Existing energies are retained. If enabled, missing energies are calculated using the exact backend/model/head from Reference Build, without relaxation.")
mode = st.radio("Input source", ["Structures directory", "CSV manifest (advanced)"],
                index=0, horizontal=True)
entries = []
source_error = ""
if mode == "Structures directory":
    directory = st.text_input("Structures directory", batch.get("structures_dir", "external_structures"))
    st.caption("Put each structure and its matching energy file in this directory. Example: Ce32O63.vasp + Ce32O63.energy (one total energy in eV, e.g. -1490.5). .txt is also accepted; XYZ/TRAJ can contain their own energy.")
    batch.pop("manifest", None)
    batch["structures_dir"] = directory
    try:
        entries = discover_directory_targets((root / Path(directory).expanduser()).resolve(), allow_missing_energy=calculate_missing)
        st.write(f"Found {len(entries)} structure files")
        st.dataframe(pd.DataFrame([{
            "Structure": Path(row["structure_path"]).name,
            "Energy file": Path(row["energy_source"]).name if row.get("energy_source") else "",
            "Total energy (eV)": row.get("energy_total_eV") or ("SPC required" if row.get("needs_spc") else "Check stored energy"),
            "Status": row.get("import_error") or ("SPC required" if row.get("needs_spc") else "Ready"),
        } for row in entries]), use_container_width=True, hide_index=True)
    except Exception as exc:
        source_error = str(exc)
        st.info(source_error)
else:
    batch.pop("structures_dir", None)
    manifest = st.text_input("Energy manifest CSV", batch.get("manifest", "external_structures/energies.csv"))
    batch["manifest"] = manifest
    try:
        entries = pd.read_csv((root / Path(manifest).expanduser()).resolve()).fillna("").to_dict("records")
    except Exception as exc:
        source_error = str(exc)
        st.info(source_error)

st.markdown("**Model used for imported energies and optional SPC**")
ref_path = root / "reference_structures/reference_energies.json"
signature = {}
if ref_path.is_file():
    try:
        signature = backend_signature_from_reference(json.loads(ref_path.read_text()), root=root)
    except Exception as exc:
        st.error(f"Cannot read reference provenance: {exc}")
else:
    st.warning("Run Reference Build first to create compatible reference energies.")
saved = batch.get("provenance", {})
reference_backend = signature.get("backend", raw.get("references", {}).get("backend", "mace"))

def choose(label, choices, preferred, key, **kwargs):
    choices = list(dict.fromkeys(choices))
    return st.selectbox(label, choices, index=choices.index(preferred) if preferred in choices else 0,
                        key=key, **kwargs)

c1, c2, c3 = st.columns(3)
with c1:
    backend = choose("Backend", BACKEND_CHOICES, saved.get("backend", reference_backend), "batch_backend")
model_lists = {"mace": list(get_mace_model_choices()), "uma": list(UMA_MODEL_CHOICES),
               "grace": list(GRACE_MODEL_CHOICES), "m3gnet": ["default"]}
if backend in ("dpa4", "dpa4c"):
    from dopingflow.dpa_models import get_dpa_model_choices, available_dpa_deployments
    model_lists[backend] = [*get_dpa_model_choices(backend), *available_dpa_deployments(backend)]
choices = model_lists[backend]
if backend == reference_backend and signature.get("model") and signature["model"] not in choices:
    # A custom or older checkpoint is selectable if already registered in the reference cache.
    choices.append(signature["model"])
with c2:
    model = choose("Model", choices or [""], saved.get("model") if saved.get("backend") == backend else signature.get("model"), f"batch_model_{backend}")
with c3:
    heads = list(get_mace_head_choices(model)) if backend == "mace" else list(UMA_TASK_CHOICES) if backend == "uma" else []
    if backend == reference_backend and model == signature.get("model") and signature.get("task") and signature["task"] not in heads:
        if backend == "mace" and get_mace_head_choices(model):
            st.warning("The saved reference head is not in the current released head catalogue. Verify the reference checkpoint.")
        else:
            heads.append(signature["task"])
    if heads:
        task = choose("Head / task", heads, saved.get("task") if saved.get("model") == model else signature.get("task"), f"batch_task_{backend}_{model}")
    else:
        st.selectbox("Head / task", ["Not required"], disabled=True, key=f"batch_no_task_{backend}_{model}")
        task = ""
matches = bool(signature) and (backend, model, task) == tuple(str(signature.get(k) or "") for k in ("backend", "model", "task"))
prov = {"backend": backend, "model": model, "task": task}
if matches:
    for key in ("backend_package", "backend_package_version", "model_checkpoint_sha256"):
        if signature.get(key):
            prov[key] = signature[key]
    st.caption(f"Reference calculator: {signature.get('backend_package')} {signature.get('backend_package_version')}.")
else:
    st.error("The selected backend/model/head must match Reference Build. Rebuild and refit the references if necessary.")
confirmation_context = hashlib.sha256(json.dumps({"input": batch.get("structures_dir") or batch.get("manifest"), "entries": entries, "reference": signature}, sort_keys=True, default=str).encode()).hexdigest()[:16]
confirmed = st.checkbox(
    "I confirm that any supplied energies use the selected model/head, package version and checkpoint of Reference Build and belong to the supplied geometries. If no energies are supplied, I confirm the SPC model selection.",
    value=False, key=f"confirm_batch_{backend}_{model}_{task}_{confirmation_context}",
    help="Plain energy files do not contain historical calculation provenance. This is your explicit attestation, not automatic verification.",
)
methods = st.multiselect("Correction methods", ["m0", "m1", "cce"],
                         default=batch.get("methods", ["m0", "m1", "cce"]),
                         format_func=str.upper)
st.subheader("3. Calibration and corrections")
auto = st.checkbox("Automatically identify references and fit correction models", value=bool(batch.get("auto_calibrate", True)))
st.caption("Automatic calibration reuses phase-matched Reference Build energies by default.")
if auto and any(m in ("m0", "m1") for m in methods):
    strategy = choose("M0/M1 calibration strategy", ["general", "system_specific"],
                      batch.get("composition_calibration_strategy", "general"), "batch_comp_strategy",
                      format_func=lambda v: {"general": "General / transferable (strict validation)",
                                             "system_specific": "System-specific (limited references)"}[v])
    batch["composition_calibration_strategy"] = strategy
    if strategy == "system_specific":
        st.warning("System-specific M0/M1 fits use only references in the target chemistry. "
                   "Full rank and conditioning are required; independent validation may be unavailable. "
                   "An exact fit does not demonstrate predictive accuracy. CCE is unchanged.")
ids = [str(row["structure_id"]) for row in entries if row.get("structure_id") and not row.get("import_error")]
parent = choose("Pristine parent (optional, for vacancy formation energies)", ["", *ids],
                batch.get("parent_id", ""), "batch_parent",
                format_func=lambda v: v or "None — formation enthalpies only")
with st.expander("Advanced settings"):
    if calculate_missing:
        batch["spc_device"] = choose("SPC device", ["cpu", "cuda"], batch.get("spc_device", "cpu"), "batch_spc_device")
        batch["spc_gpu_id"] = int(st.number_input("SPC GPU ID", min_value=0, value=int(batch.get("spc_gpu_id", 0)), step=1))
        batch["spc_omp_threads"] = int(st.number_input("SPC CPU threads", min_value=1, value=int(batch.get("spc_omp_threads", 1)), step=1))
    if auto:
        comp_choices = ["references", "directory", "manifest"]
        if batch.get("composition_calibration_strategy", "general") != "system_specific":
            comp_choices.append("phase_resolved")
        batch["composition_calibration_selection"] = choose("M0/M1 calibration structures", comp_choices, batch.get("composition_calibration_selection", "references"), "batch_comp_calibration_" + batch.get("composition_calibration_strategy", "general"))
        batch["cce_calibration_selection"] = choose("CCE calibration structures", ["references", "directory", "manifest", "phase_resolved"], batch.get("cce_calibration_selection", "references"), "batch_cce_calibration")
        st.caption("Non-reference modes can evaluate new calibration structures; phase_resolved can access online structure databases. Existing calibration paths are taken from the Energy correction configuration.")
    else:
        fit_config = root / st.text_input("Calibration TOML (same project directory)", config.name)
        if st.button("Fit / archive configured family"):
            try:
                if fit_config.resolve().parent != root:
                    raise ValueError("Calibration TOML must be in the project root")
                fitted = run_corrections_fit_from_toml(fit_config)
                if fitted:
                    st.success(f"Fitted model: {fitted}")
                else:
                    st.warning("Energy correction disabled")
            except Exception as exc:
                st.error(str(exc))
    delta_mu = st.number_input("Physical oxygen chemical potential shift (eV/O)", value=float(batch.get("delta_mu_O_eV", 0.0)), format="%.6f")
    outdir = st.text_input("Results directory", batch.get("output_dir", "energy_correction_batch"))
    paths = dict(batch.get("model_paths", {}))
    for method in methods:
        paths[method] = st.text_input(f"{method.upper()} parameter JSON (optional)", paths.get(method, ""))
    batch["model_paths"] = paths
batch.update(auto_calibrate=auto, experimental_source=source, experimental_data=experimental_data,
             calculate_missing_energies=calculate_missing,
             methods=methods, provenance=prov, parent_id=parent, delta_mu_O_eV=delta_mu,
             output_dir=outdir, allow_unverified_energy_binding=confirmed)
raw["energy_correction_batch"] = batch
st.download_button("Download updated TOML", toml.dumps(raw), "input_energy_correction.toml", "text/plain", disabled=not confirmed or not matches)
if st.button("RUN — calibrate and apply" if auto else "Apply selected corrections", type="primary", disabled=not methods or not matches or not confirmed or bool(source_error) or not ids or (auto and source != "kingsbury" and not experimental_data)):
    try:
        with st.spinner("Calibrating and applying selected corrections" if auto else "Applying fitted corrections to stored energies"):
            result = run_corrections_apply(raw, root)
        st.success(f"Results written to {result}")
    except Exception as exc:
        st.error(str(exc))
st.subheader("4. Compare results")
csv_path = (root / outdir / "corrected_energies.csv").resolve()
if csv_path.is_file():
    df = pd.read_csv(csv_path)
    st.dataframe(df, use_container_width=True)
    st.download_button("Download CSV", csv_path.read_bytes(), csv_path.name, "text/csv")
    report = csv_path.with_suffix(".json")
    if report.is_file():
        st.download_button("Download provenance JSON", report.read_bytes(), report.name, "application/json")
        for family, item in json.loads(report.read_text())["models"].items():
            if "error" in item:
                st.warning(f"{family.upper()}: {item['error']}")
            elif item.get("calibration_formulas"):
                st.success(f"{family.upper()}: {', '.join(item['calibration_formulas'])}")
            if item.get("warning"):
                st.warning(f"{family.upper()}: {item['warning']}")
            for scope, detail in item.get("scopes", {}).items():
                if "error" in detail:
                    st.warning(f"{family.upper()} {scope}: {detail['error']}")
                else:
                    st.success(f"{family.upper()} {scope}: {detail.get('fit_id')} — {', '.join(detail.get('calibration_formulas', []))}")
                    if detail.get("warning"):
                        st.warning(f"{family.upper()} {scope}: {detail['warning']}")
    for title, suffix, raw_col in (
        ("Formation enthalpy (eV/atom)", "formation_eV_per_atom", "formation_raw_eV_per_atom"),
        ("Vacancy formation energy (eV/supercell)", "vacancy_eV", "vacancy_raw_eV"),
        ("Total energy (eV/atom)", "energy_eV_per_atom", "energy_raw_eV_per_atom"),
    ):
        cols = [c for c in [raw_col, *[f"{m}_{suffix}" for m in methods]] if c in df and df[c].notna().any()]
        if cols:
            st.write(title)
            st.line_chart(df.set_index("structure_id")[cols])
else:
    st.info("Run batch application to produce the comparison.")
