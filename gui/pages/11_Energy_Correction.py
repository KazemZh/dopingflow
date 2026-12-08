"""Independent energy-correction postprocessing, without target recalculation."""
from pathlib import Path
import json

import pandas as pd
import streamlit as st
import toml
from dopingflow.correction_batch import run_corrections_apply
from dopingflow.correction_workflow import run_corrections_fit_from_toml

st.set_page_config(page_title="Energy Correction", layout="wide")
st.title("Independent Energy Correction")
st.caption("Import already evaluated periodic bulk structures and compare fitted M0, M1 and CCE.")
root = Path(st.sidebar.text_input("Project root", str(Path.cwd()))).expanduser().resolve()
config = root / st.sidebar.text_input("TOML configuration", "input.toml")
if not config.is_file():
    st.error(f"Missing configuration: {config}")
    st.stop()
raw = toml.load(str(config))
batch = dict(raw.get("energy_correction_batch", {}))
st.subheader("1. Calibration")
st.write("Fit each family with the existing Energy correction settings and the same reference cache. Successful fits are archived automatically. M0/M1 retain their calibration coverage checks.")
fit_config = root / st.text_input("Calibration TOML (same project directory)", config.name)
if st.button("Fit / archive configured family"):
    try:
        if fit_config.resolve().parent != root:
            raise ValueError("Calibration TOML must be in the project root")
        with st.spinner("Fitting or reusing the configured correction model"):
            fitted = run_corrections_fit_from_toml(fit_config)
        if fitted is None:
            st.warning("Energy correction is disabled in this calibration TOML.")
        else:
            st.success(f"Fitted and archived: {fitted}")
    except Exception as exc:
        st.error(str(exc))
st.subheader("2. Import and apply")
manifest = st.text_input("Energy manifest CSV", batch.get("manifest", "external_structures/energies.csv"))
st.download_button("Download manifest template",
    "structure_id,structure_path,energy_total_eV,parent_id,structure_sha256,oxidation_states_path,frame\n"
    "pristine,pristine.POSCAR,,pristine,,,\ndefect,defect.POSCAR,,pristine,,,\n",
    "energies_template.csv", "text/csv")
st.caption("Paths inside the manifest are relative to the CSV. Use POSCAR/CIF plus total energy, or ASE XYZ/trajectory with stored total energy. Optional oxidation-state JSON contains one formal valence per atomic site.")
methods = st.multiselect("Correction methods", ["m0", "m1", "cce"], default=batch.get("methods", ["m0", "m1", "cce"]))
prov = dict(batch.get("provenance", {}))
with st.expander("External energy provenance (same calculator/model; row-specific CSV values override)"):
    for key in ("backend", "model", "task", "backend_package", "backend_package_version", "model_checkpoint_sha256"):
        prov[key] = st.text_input(key, str(prov.get(key) or ""))
    allow = st.checkbox("Explicitly adopt energies lacking an original geometry hash", value=bool(batch.get("allow_unverified_energy_binding", False)))
    st.caption("Known mismatches are always rejected. Adoption cannot establish the historical energy/geometry binding.")
parent = st.text_input("Default pristine parent ID (optional)", batch.get("parent_id", ""))
delta_mu = st.number_input("Physical oxygen chemical potential shift (eV/O)", value=float(batch.get("delta_mu_O_eV", 0.0)), format="%.6f")
outdir = st.text_input("Results directory", batch.get("output_dir", "energy_correction_batch"))
batch.update(manifest=manifest, methods=methods, provenance=prov, parent_id=parent,
             delta_mu_O_eV=delta_mu, output_dir=outdir, allow_unverified_energy_binding=allow)
with st.expander("Optional explicitly selected model files"):
    paths = dict(batch.get("model_paths", {}))
    for method in methods:
        paths[method] = st.text_input(f"{method.upper()} parameter JSON", paths.get(method, ""))
    batch["model_paths"] = paths
raw["energy_correction_batch"] = batch
st.download_button("Download updated TOML", toml.dumps(raw), "input_energy_correction.toml", "text/plain")
if st.button("Apply selected corrections", type="primary", disabled=not methods):
    try:
        with st.spinner("Applying fitted corrections to stored energies"):
            result = run_corrections_apply(raw, root)
        st.success(f"Results written to {result}")
    except Exception as exc:
        st.error(str(exc))
st.subheader("3. Compare results")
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
