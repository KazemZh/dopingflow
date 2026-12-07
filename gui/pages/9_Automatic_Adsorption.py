"""Run a single-molecule search before setting coverages or electrode conditions."""

from pathlib import Path
import tempfile
import json
import pandas as pd
import streamlit as st
import toml
from dopingflow.automatic_adsorption import automatic_entry, run, BUDGETS
from dopingflow.surface_pourbaix_config import (
    parse_surface_pourbaix_config,
    discover_surface_pourbaix_targets,
)

st.set_page_config(page_title="Automatic adsorption", layout="wide")
st.title("Automatic adsorption search")
st.caption(
    "Find low-energy binding geometries on each slab. Coverage and electrode conditions can be chosen later."
)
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
if not path.exists():
    st.info("Choose a project containing input.toml.")
    st.stop()
raw = toml.load(path)
section = raw.setdefault("surface_pourbaix", {})
entries = section.setdefault("adsorbates", {})


def save():
    text = toml.dumps(raw)
    toml.loads(text)
    with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as f:
        f.write(text)
    Path(f.name).replace(path)


st.subheader("1. Molecule and surfaces")
a, b = st.columns(2)
name = a.text_input("Species name", "HCOOH")
mode = b.radio("Molecular input", ["SMILES", "Upload", "File path"], horizontal=True)
data = ""
source = "smiles"
if mode == "SMILES":
    data = st.text_input("SMILES", "O=CO")
elif mode == "Upload":
    file = st.file_uploader("XYZ, MOL or SDF", type=["xyz", "mol", "sdf"])
    if file:
        source = Path(file.name).suffix.lower()[1:]
        data = file.getvalue().decode("utf-8-sig")
else:
    file = root / Path(st.text_input("Molecule file")).expanduser()
    if file.is_file():
        source = file.suffix.lower()[1:]
        data = file.read_text()
slabs = st.text_area(
    "Optional slab paths, one per line",
    "\n".join(section.get("slab_files", [])),
    help="Leave blank to discover previous surface results.",
)
section["slab_files"] = [s.strip() for s in slabs.splitlines() if s.strip()]
if "placement_side" not in section.get("placement", {}):
    section.setdefault("placement_side", "top")
if "state_families" not in section.get("coverage", {}):
    section.setdefault("state_families", ["clean"])
section["enabled"] = True
section.setdefault("screen", {})["relax"] = True
try:
    cfg = parse_surface_pourbaix_config(raw, root)
    targets = discover_surface_pourbaix_targets(cfg)
    screen = cfg["screen"]
    st.write("Selected surfaces", [t.surface_id for t in targets])
    st.caption(
        f"Using {screen['backend']} / {screen['model']} / {screen['task']} on {screen['device']}. Face selection is {cfg['placement_side']}. Change these in Surface Pourbaix if needed."
    )
except Exception as exc:
    targets = []
    st.warning(str(exc))
st.subheader("2. Search")
a, b, c = st.columns(3)
effort = a.selectbox("Search effort", list(BUDGETS), index=1)
retain = b.number_input("Distinct motifs to retain", 1, 100, 5)
split = c.checkbox(
    "Try single H dissociation",
    help="Seed O–H, N–H, S–H and C–H cleavage with H remaining on the slab.",
)
st.caption(
    f"Up to {BUDGETS[effort]} relaxations per slab. Automatic choices include conformers, binding atoms, pairs, sites, heights and orientations. Results are sampled minima."
)
with st.expander("Advanced search settings"):
    methods = ["Automatic", "MMFF94", "UFF"] + (
        [] if source == "smiles" else ["Keep coordinates"]
    )
    method = st.selectbox(
        "Isolated conformers",
        methods,
        help="Automatic tries MMFF94, then UFF, then supplied file coordinates if needed. Regeneration uses the first file geometry. Keep coordinates accepts precomputed XYZ ensembles or the first 3D MOL/SDF record.",
    )
    window = st.number_input("Retain motifs within (eV)", 0.0, value=0.5)
    seed = st.number_input("Placement seed", 0, value=42)
    st.caption(
        "For single atoms or externally optimized conformers use Keep coordinates. For manual anchors use Molecule Preparation."
    )
overwrite = name not in entries or st.checkbox(
    f"Update existing {name} geometry and search settings. Keep coverage and reservoir settings."
)
a, b = st.columns(2)
preview = a.button(
    "Preview and save search", disabled=not targets or not data or not overwrite
)
launch = b.button(
    "Run automatic adsorption search",
    type="primary",
    disabled=not targets or not data or not overwrite,
)
if preview or launch:
    try:
        spec = automatic_entry(
            root,
            name,
            source,
            data,
            method,
            effort=effort,
            retain=retain,
            dissociate=split,
            window_eV=window,
            seed=seed,
        )
        preparation = json.loads(
            (root / spec["xyz"]).with_name("preparation.json").read_text()
        )
        st.info(
            f"Preparation used {preparation['method']} and retained {len(preparation['relative_eV'])} geometries."
        )
        for k, v in entries.get(name, {}).items():
            if k in (
                "counts",
                "reference",
                "reference_copies",
                "activity",
                "free_energy_correction_eV",
            ) or k.startswith("reference_energy_eV_"):
                spec[k] = v
        entries[name] = spec
        cfg = parse_surface_pourbaix_config(raw, root)
        save()
        bar = st.progress(0)
        reports = run(
            raw,
            root,
            only=name,
            dry_run=preview,
            progress=lambda i, n, s: bar.progress(i / n, text=f"{s} · {i+1} of {n}"),
        )
        bar.empty()
        st.dataframe(reports)
        st.success(
            "Search saved. Run adsorption-search before coverage."
            if preview
            else "Search complete. Selected motifs are available to Surface Pourbaix."
        )
    except Exception as exc:
        st.error(str(exc))
st.subheader("3. Ranked relaxed structures")
from dopingflow.automatic_adsorption import slab_key
from dopingflow.surface_pourbaix_sampling import resolve_placement_side
from pymatgen.core import Structure

for species, spec in (cfg["adsorbates"] if targets else {}).items():
    if not spec.get("motif_dir"):
        continue
    for target in targets:
        slab = Structure.from_file(target.structure_path)
        side, _ = resolve_placement_side(slab, cfg)
        folder = root / spec["motif_dir"] / slab_key(slab, side)
        if not (folder / "ranking.csv").exists():
            continue
        st.markdown(f"**{species} on {target.surface_id}**")
        table = pd.read_csv(folder / "ranking.csv")
        with st.expander("All trials, rejected structures and starting poses"):
            st.dataframe(table)
        if not (folder / "selected.json").exists():
            continue
        ranked = table.dropna(subset=["file"]).sort_values("rank")
        st.caption(
            "Relative electronic energy within this slab and composition. Rank 1 is the lowest eligible sampled structure."
        )
        best = ranked.iloc[0]
        st.success(
            f"Recommended sampled geometry · {best['product']} · {best['binding']}"
        )
        st.caption(
            "Binding labels estimate coordination from relaxed distances. Adsorption energies use the isolated neutral molecule and clean slab. Review references for charged fragments."
        )
        st.dataframe(
            ranked[
                [
                    "rank",
                    "product",
                    "binding",
                    "relative_eV",
                    "adsorption_eV",
                    "starting_sites",
                ]
            ],
            hide_index=True,
        )
        key = species + target.safe_id
        file = folder / st.selectbox(
            "Inspect retained structure", ranked.file.tolist(), key=key
        )
        st.download_button(
            "Download POSCAR", file.read_bytes(), file_name="POSCAR", key="dl" + key
        )
        from view_structure import show_structure

        try:
            show_structure(file, title=file.stem, viewer_mode="surface")
        except ImportError as exc:
            st.warning(str(exc))
