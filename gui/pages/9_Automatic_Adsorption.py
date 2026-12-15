"""Run a single-molecule search before setting coverages or electrode conditions."""

from pathlib import Path
import tempfile
import json
import pandas as pd
import streamlit as st
import toml
from surface_calculator import screening_inputs
from dopingflow.automatic_adsorption import (
    automatic_entry,
    run,
    result_folder,
    current_selection,
)
from dopingflow.placement_generators import GENERATORS, BUDGETS, INSTALL
from dopingflow.placement_worker import PACKAGES, TARGET
from importlib import metadata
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
prepared = [k for k, v in entries.items() if v.get("ensemble") and v.get("xyz")]
choice = None
if prepared:
    recent = st.session_state.get(f"prepared_species:{root}")
    preferred = recent if recent in prepared else prepared[0]
    choice = a.selectbox(
        "Prepared species",
        [*prepared, "Enter another species"],
        index=prepared.index(preferred),
        key=f"adsorption_species:{root}:{preferred}",
    )
    if choice == "Enter another species":
        choice = None
name = choice or a.text_input("Species name", "" if prepared else next(iter(entries), "HCOOH"))
saved = entries.get(name, {})
inputs = ["SMILES", "Upload", "File path"]
if name in prepared:
    if (root / saved["xyz"]).is_file():
        inputs.insert(0, "Saved ensemble")
    else:
        st.warning(f"Missing conformer file for {name}. Restore {saved['xyz']} or supply a replacement.")
mode = b.radio("Molecular input", inputs, horizontal=True, key=f"molecular_input:{root}:{name}:{saved.get('xyz', '')}")
data = ""
source = "smiles"
if mode == "Saved ensemble":
    data = saved["xyz"]
    st.caption(f"Using all selected conformers from {data} with the saved binding settings.")
    st.caption(f"Binding atoms {saved.get('anchors', [])} · Sites {', '.join(saved.get('site_types', ['ontop']))}")
elif mode == "SMILES":
    data = st.text_input(
        "SMILES", saved.get("smiles", "O=CO" if name == "HCOOH" else "")
    )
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
surface_controls = st.container()
st.subheader("2. Search")
engine = st.radio(
    "Generate starting structures with",
    list(GENERATORS),
    index=(
        list(GENERATORS).index(saved["generator"])
        if saved.get("generator") in GENERATORS
        else 0
    ),
    format_func=GENERATORS.get,
    horizontal=True,
)
st.caption(
    {
        "native": "Samples individual anchors, matched site pairs and random orientations.",
        "dockonsurf": "Uses DockOnSurf Euler rotations around automatically chosen atoms and group centers.",
        "adsorbml": "Uses Open Catalyst heuristic and random placements from FAIR-Chem. Your selected calculator performs relaxation. Optional DFT runs later in Surface Pourbaix.",
        "hybrid": "Shares one relaxation budget across all three generators and ranks their structures together.",
    }[engine]
)
required = (
    list(PACKAGES) if engine == "hybrid" else ([engine] if engine != "native" else [])
)
missing = []
for key in required:
    package = PACKAGES[key].split("==")[0]
    if not any(metadata.distributions(name=package, path=[str(TARGET / key)])):
        try:
            metadata.version(package)
        except metadata.PackageNotFoundError:
            missing.append(key)
if missing:
    st.warning(
        "Install the missing placement libraries once in the DopingFlow environment, then refresh."
    )
    st.code(INSTALL + " " + " ".join(missing), language="bash")
a, b, c = st.columns(3)
efforts = list(BUDGETS) + ["Custom", "Adaptive"]
if engine in ("native", "dockonsurf"):
    efforts.append("Exhaustive")
previous = saved.get("effort", "Standard")
effort = a.selectbox(
    "Search effort",
    efforts,
    index=efforts.index(previous) if previous in efforts else 1,
)
options = dict(generator=engine)
retain = b.number_input(
    "Distinct motifs to retain", 1, 100, int(saved.get("retain", 5))
)
split = c.checkbox(
    "Try single H dissociation",
    value=bool(saved.get("dissociate", False)),
    help="Seed O–H, N–H, S–H and C–H cleavage with H remaining on the slab.",
)
if effort in BUDGETS:
    st.caption(
        f"Up to {BUDGETS[effort]} adsorption relaxations per slab, plus reference calculations."
    )
elif effort == "Exhaustive":
    st.warning(
        "Enumerates the full discrete placement grid without a relaxation cap. Preview the count first. A finer grid can be very expensive."
    )
else:
    options["max_candidates"] = st.number_input(
        "Maximum adsorption relaxations per slab",
        min_value=1,
        value=int(saved.get("max_candidates", 1024)),
    )
    if effort == "Adaptive":
        st.caption(
            "Stop when the lowest eligible energy stops improving across batches. Check the convergence plot and repeat with another seed."
        )
with st.expander("Advanced search settings"):
    if engine in ("dockonsurf", "hybrid"):
        options["euler_points"] = st.number_input(
            "DockOnSurf samples per Euler angle",
            1,
            8,
            int(saved.get("euler_points", 3)),
        )
    if engine in ("adsorbml", "hybrid"):
        options["oc_gap_A"] = st.number_input(
            "Open Catalyst initial gap (Å)",
            0.0,
            4.99,
            float(saved.get("oc_gap_A", 0.1)),
        )
    if effort == "Adaptive":
        options["batch_size"] = st.number_input(
            "Trials per batch", min_value=1, value=int(saved.get("batch_size", 24))
        )
        options["patience"] = st.number_input(
            "Batches without improvement",
            min_value=1,
            value=int(saved.get("patience", 5)),
        )
        options["improvement_eV"] = st.number_input(
            "Minimum improvement (eV)",
            min_value=0.0,
            value=float(saved.get("improvement_eV", 0.01)),
            format="%.4f",
        )
    if effort == "Exhaustive":
        options["grid_heights"] = st.text_input(
            "Starting heights (Å)",
            ", ".join(map(str, saved.get("heights_A", [saved["height_A"]] if "height_A" in saved else [1.6, 1.95, 2.3]))),
        )
        if engine == "native":
            options["grid_tilts"] = st.text_input(
                "Tilts (degrees)",
                ", ".join(map(str, saved.get("tilts_deg", [0, 30, 60, 90]))),
            )
            options["grid_rotations"] = st.text_input(
                "Single-anchor rotations (degrees)",
                ", ".join(map(str, saved.get("rotations_deg", range(0, 360, 60)))),
            )
        st.caption(
            "For additional orientations use a finer grid. Paired native anchors rotate around their shared axis using the tilt list."
        )
    if mode != "Saved ensemble":
        methods = ["Automatic", "MMFF94", "UFF"] + (
            [] if source == "smiles" else ["Keep coordinates"]
        )
        method = st.selectbox(
            "Isolated conformers",
            methods,
            help="Automatic tries MMFF94, then UFF, then supplied file coordinates if needed. Regeneration uses the first file geometry. Keep coordinates accepts precomputed XYZ ensembles or the first 3D MOL/SDF record.",
        )
    window = st.number_input(
        "Retain motifs within (eV)", 0.0, value=float(saved.get("window_eV", 0.5))
    )
    seed = st.number_input("Placement seed", 0, value=int(saved.get("seed", 42)))
    st.caption(
        "For single atoms or externally optimized conformers use Keep coordinates. For manual anchors use Molecule Preparation."
    )
st.subheader("3. ML calculator for relaxation")
st.caption(
    "The generator chooses starting positions. This calculator relaxes and ranks them. "
    "Preview or run to save these settings for Surface Pourbaix."
)
section["screen"] = screening_inputs(raw, "adsorption", root)
# Show the slab picker above the search, but parse only after applying calculator edits.
with surface_controls:
    try:
        cfg = parse_surface_pourbaix_config(raw, root)
        targets = discover_surface_pourbaix_targets(cfg)
        # Show the available surfaces even when a previous run saved a filter.
        # The selected IDs are persisted below as exact surface_include entries.
        available_raw = dict(raw)
        available_section = dict(section)
        available_section["surface_include"] = []
        available_raw["surface_pourbaix"] = available_section
        available_cfg = parse_surface_pourbaix_config(available_raw, root)
        available_targets = discover_surface_pourbaix_targets(available_cfg)
        defaults = [t.surface_id for t in targets]
        if not cfg["surface_include"]:
            defaults = [t.surface_id for t in available_targets]
        selected_surface_ids = st.multiselect(
            "Surfaces to search",
            options=[t.surface_id for t in available_targets],
            default=defaults,
            help="Choose the previously generated Pd surfaces to include. This saves exact surface IDs in input.toml.",
            key=f"automatic_adsorption_surfaces:{root}",
        )
        section["surface_include"] = selected_surface_ids
        cfg = parse_surface_pourbaix_config(raw, root)
        targets = discover_surface_pourbaix_targets(cfg)
        st.caption(f"Selected face: {cfg['placement_side']}. Change the face in Surface Pourbaix.")
    except Exception as exc:
        targets = []
        st.warning(str(exc))

overwrite = (
    mode == "Saved ensemble"
    or name not in entries
    or st.checkbox(
        f"Update existing {name} geometry and search settings. Keep coverage and reservoir settings."
    )
)
a, b = st.columns(2)
preview = a.button(
    "Preview and save search",
    disabled=bool(missing) or not name.strip() or not targets or not data or not overwrite,
)
launch = b.button(
    "Run automatic adsorption search",
    type="primary",
    disabled=bool(missing) or not name.strip() or not targets or not data or not overwrite,
)
if preview or launch:
    try:
        options.update(
            effort=effort, retain=retain, dissociate=split, window_eV=window, seed=seed
        )
        if mode == "Saved ensemble":
            spec = dict(saved, **options)
            # Only promote a manual ensemble when its search is requested.
            if not spec.get("motif_dir"):
                spec["motif_dir"] = (
                    Path("molecular_conformers") / name / Path(data).stem / "motifs"
                ).as_posix()
        else:
            spec = automatic_entry(root, name, source, data, method, **options)
        for field, key in [
            ("grid_heights", "heights_A"),
            ("grid_tilts", "tilts_deg"),
            ("grid_rotations", "rotations_deg"),
        ]:
            if field in spec:
                spec[key] = [float(x) for x in spec.pop(field).split(",")]
        if mode != "Saved ensemble":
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
                "reservoir_species",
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
            progress=lambda i, n, s: bar.progress(
                i / n if n else 0, text=f"{s} · {i+1} of {n or 'full grid'}"
            ),
        )
        bar.empty()
        st.dataframe(reports)
        st.success(
            "Preview saved. Click Run automatic adsorption search before setting coverage."
            if preview
            else "Search complete. Repeat for other species, then open Surface Pourbaix → Adsorbates and mixtures."
        )
    except Exception as exc:
        st.error(str(exc))
st.subheader("4. Ranked relaxed structures")

from dopingflow.surface_pourbaix_sampling import resolve_placement_side
from pymatgen.core import Structure

for species, spec in (cfg["adsorbates"] if targets else {}).items():
    if not spec.get("motif_dir"):
        continue
    for target in targets:
        slab = Structure.from_file(target.structure_path)
        side, _ = resolve_placement_side(slab, cfg)
        folder = result_folder(root, spec, slab, side)
        if not (folder / "ranking.csv").exists():
            continue
        st.markdown(f"**{species} on {target.surface_id}**")
        table = pd.read_csv(folder / "ranking.csv")
        if "best_so_far_eV" in table:
            details = json.loads((folder / "settings.json").read_text())
            previous_calc = details.get("calculator", {})
            if previous_calc and any(
                previous_calc.get(k) != cfg["screen"].get(k)
                for k in ("backend", "model", "task", "optimizer", "fmax", "max_steps")
            ):
                st.warning(
                    f"These results used {previous_calc.get('backend')} / "
                    f"{previous_calc.get('model')} with different calculator or relaxation "
                    "settings. Run the search again to update the ranking."
                )
                continue
            st.caption(
                f"{GENERATORS[details['placement']['generator']]} · {len(table)} trials · {details['stop_reason']}"
            )
            with st.expander("Search convergence"):
                history = table.sort_values("trial").set_index("trial")[
                    "best_so_far_eV"
                ]
                if history.notna().any():
                    st.line_chart(
                        (history - history.min()).rename(
                            "Best energy above final minimum (eV)"
                        ),
                        x_label="Trial",
                    )
                st.dataframe(
                    table.groupby(["generator", "status"])
                    .size()
                    .rename("Trials")
                    .reset_index(),
                    hide_index=True,
                )
        with st.expander("All trials, rejected structures and starting poses"):
            st.dataframe(table)
        if not (folder / "selected.json").exists():
            continue
        if not current_selection(
            json.loads((folder / "selected.json").read_text()), spec
        ):
            st.warning(
                "These trials used earlier search settings. Run the search again before using these motifs."
            )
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
                    *(["generator"] if "generator" in ranked else []),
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
