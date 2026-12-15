"""Independent conformer preparation and transfer to Surface Pourbaix."""

import hashlib
import json
from pathlib import Path
import re
import tempfile
import toml
import streamlit as st
import plotly.graph_objects as go
from ase.data import covalent_radii
from dopingflow.conformer_preparation import prepare, xyz_text
from dopingflow.surface_pourbaix_adsorbates import parse_adsorbates

st.set_page_config(page_title="Molecule preparation", layout="wide")
st.title("Molecule preparation")
root = (
    Path(
        st.sidebar.text_input(
            "Project root", st.session_state.get("molecular_root", str(Path.cwd()))
        )
    )
    .expanduser()
    .resolve()
)
st.session_state.molecular_root = str(root)
path = root / "input.toml"
st.caption(
    "Save selected conformers for Automatic Adsorption. You can also use them directly in Surface Pourbaix."
)
if not path.exists():
    st.warning(
        "Choose a project containing input.toml to save. Preview is available without a project."
    )
existing = (
    toml.load(path).get("surface_pourbaix", {}).get("adsorbates", {})
    if path.exists()
    else {}
)
if existing:
    st.write("Configured species", list(existing))
st.subheader("1. Supply a molecule")
name = st.text_input("Species name", "HCOOH")
mode = st.radio(
    "Input", ["SMILES", "Upload structure", "Project file"], horizontal=True
)
charge = 0
if mode == "SMILES":
    source = "smiles"
    data = st.text_input("SMILES", "O=CO")
else:
    if mode == "Upload structure":
        f = st.file_uploader("Molecular structure", type=["xyz", "mol", "sdf"])
        if not f:
            st.stop()
        source = Path(f.name).suffix.lower()[1:]
        data = f.getvalue().decode("utf-8-sig")
    else:
        filename = st.text_input("XYZ, MOL or SDF path relative to project or absolute")
        if not filename:
            st.stop()
        file = root / Path(filename).expanduser()
        if not file.is_file():
            st.error("File not found")
            st.stop()
        source = file.suffix.lower()[1:]
        data = file.read_text()
    st.caption(
        "Keep coordinates preserves XYZ frames or the first 3D MOL/SDF record. Include explicit H. Regeneration uses the first geometry to infer the molecule and replaces its coordinates."
    )
st.subheader("2. Find and select isolated conformers")
method = st.selectbox(
    "Preparation method",
    ([] if source == "smiles" else ["Keep coordinates"]) + ["MMFF94", "UFF"],
)
options = {}
if method != "Keep coordinates":
    st.caption(
        "RDKit ETKDGv3 generates conformers. The selected force field relaxes and ranks them. Only converged structures are retained. Keep several because adsorption can change their order."
    )
    a, b, c = st.columns(3)
    options = dict(
        trials=a.number_input("Embedding attempts", 1, 5000, 100),
        limit=b.number_input("Maximum retained", 1, 500, 10),
        window=c.number_input("Energy above minimum (eV)", 0.0, value=0.5),
        heavy_only=c.checkbox(
            "Ignore H in RMSD",
            help="Leave off to distinguish acidic hydrogen orientations.",
        ),
        rms=a.number_input("RMSD cutoff (Å)", 0.0, value=0.35),
        seed=b.number_input("Random seed", 0, 2147483647, 42),
    )
    if source == "xyz":
        options["charge"] = c.number_input("Charge for XYZ bond inference", -10, 10, 0)
        st.caption(
            "Check inferred chemistry carefully. Use MOL or SMILES when bond orders are ambiguous."
        )
key = hashlib.sha256(repr((source, data, method, options)).encode()).hexdigest()
if st.button("Prepare conformers", type="primary"):
    try:
        st.session_state.prepared = (key, prepare(source, data, method, **options))
    except Exception as exc:
        st.error(str(exc))
        st.stop()
if st.session_state.get("prepared", [None])[0] != key:
    st.stop()
frames, energies = st.session_state.prepared[1]
ids = list(range(len(frames)))
st.write(f"{len(ids)} retained geometries")
left, right = st.columns(2)
left.dataframe(
    [{"ID": i, "Relative energy (eV)": e} for i, e in enumerate(energies)],
    hide_index=True,
)
chosen = left.multiselect(
    "Send these conformers to adsorption", ids, default=ids, key="keep" + key
)
i = left.selectbox("Inspect geometry", ids, key="show" + key)
atoms = frames[i]
labels = [f"{s}{j}" for j, s in enumerate(atoms.get_chemical_symbols())]
fig = go.Figure()
for j in range(len(atoms)):
    for k in range(j):
        if atoms.get_distance(j, k) < 1.25 * sum(covalent_radii[atoms.numbers[[j, k]]]):
            x, y, z = atoms.positions[[j, k]].T
            fig.add_scatter3d(
                x=x, y=y, z=z, mode="lines", line=dict(color="gray", width=6)
            )
x, y, z = atoms.positions.T
fig.add_scatter3d(
    x=x,
    y=y,
    z=z,
    text=labels,
    mode="markers+text",
    marker=dict(size=10, color=atoms.numbers),
)
fig.update_layout(
    showlegend=False, scene_aspectmode="data", margin=dict(l=0, r=0, b=0, t=0)
)
right.plotly_chart(fig)
if not chosen:
    st.stop()
payload = xyz_text([frames[j] for j in sorted(chosen)])
st.download_button("Download selected XYZ", payload, file_name="conformers.xyz")
st.subheader("3. Define adsorption and references")
a, b = st.columns(2)
ids = list(range(len(atoms)))
single = a.multiselect(
    "Single binding atoms",
    ids,
    default=[0],
    format_func=labels.__getitem__,
    key="single" + key,
)
pairs = [(j, k) for j in ids for k in ids if j < k]
dual = a.multiselect(
    "Two-atom binding pairs",
    pairs,
    format_func=lambda p: " + ".join(labels[j] for j in p),
    key="pair" + key,
)
sites = a.multiselect("Surface sites", ["ontop", "bridge", "hollow"], default=["ontop"])
counts = b.multiselect(
    "Molecules per slab (absence included automatically)",
    list(range(1, 101)),
    default=[1],
)
height = b.number_input("Starting height (Å)", 0.1, value=2.0)
random = b.slider("Fraction of random single-anchor orientations", 0.0, 1.0, 0.15)
with st.expander("Orientation sampling"):
    tilts = st.multiselect(
        "Tilts (degrees)", list(range(-180, 181, 15)), default=[0, 30, 60, 90]
    )
    rotations = st.multiselect(
        "Rotations (degrees)", list(range(0, 360, 15)), default=list(range(0, 360, 60))
    )
ref = st.selectbox(
    "Thermodynamic reference",
    [
        "First selected geometry",
        "Another neutral molecule (SMILES)",
        "Water and CHE only",
    ],
)
st.caption(
    "For formate use neutral formic acid as reference. Match activities and corrections across species sharing a reservoir. Isolated conformer energies are only used for screening."
)
spec = dict(
    ensemble=True,
    counts=counts,
    anchors=[[j] for j in single] + [list(p) for p in dual],
    site_types=sites,
    height_A=height,
    random_fraction=random,
    tilts_deg=tilts,
    rotations_deg=rotations,
)
if ref.startswith("Another"):
    spec["reference"] = dict(smiles=st.text_input("Neutral reference SMILES", "O=CO"))
if ref.startswith("Water"):
    spec["reference_copies"] = 0
else:
    spec["activity"] = st.number_input("Reference activity", value=1.0, format="%.8g")
    spec["free_energy_correction_eV"] = st.number_input(
        "Reference correction (eV)", value=0.0
    )
replace = name not in existing or st.checkbox(
    f"Replace all existing settings for {name}"
)
if st.button(
    "Save selected conformers to project", disabled=not path.exists() or not replace
):
    try:
        if not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]*", name) or not spec["anchors"]:
            raise ValueError(
                "Choose a valid species name and at least one binding mode."
            )
        report = dict(
            source=source,
            input=data,
            method=method,
            options=options,
            selected=sorted(chosen),
            relative_eV=energies,
        )
        metadata = json.dumps(report, indent=2)
        stem = hashlib.sha256((metadata + payload).encode()).hexdigest()[:16]
        dest = root / "molecular_conformers" / name
        dest.mkdir(parents=True, exist_ok=True)
        xyz = dest / (stem + ".xyz")
        xyz.write_text(payload)
        xyz.with_suffix(".json").write_text(metadata)
        spec["xyz"] = xyz.relative_to(root).as_posix()
        parse_adsorbates({name: spec}, root)
        config = toml.load(path)
        section = config.setdefault("surface_pourbaix", {})
        if "state_families" not in section.get("coverage", {}):
            section.setdefault("state_families", ["clean"])
        section.setdefault("adsorbates", {})[name] = spec
        encoded = toml.dumps(config)
        toml.loads(encoded)
        with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as tmp:
            tmp.write(encoded)
        Path(tmp.name).replace(path)
        st.session_state[f"prepared_species:{root}"] = name
        st.success(
            f"Saved {name} with {len(chosen)} geometries. Open Automatic Adsorption to search with this ensemble."
        )
    except Exception as exc:
        st.error(str(exc))
