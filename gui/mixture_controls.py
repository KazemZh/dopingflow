"""Species and composition controls for Surface Pourbaix."""

from copy import deepcopy
from itertools import islice
import re

import streamlit as st
import toml
from ase.build import molecule
from dopingflow.molecular_search import compositions, composition_label


def _preset(name):
    atoms = molecule(name)
    indices = [i for i, atom in enumerate(atoms) if atom.symbol != "H"] or [0]
    return dict(molecule=name, counts=[1], anchors=[[i] for i in indices],
                site_types=["ontop", "bridge", "hollow"],
                heights_A=[1.0, 1.5] if name == "H" else [1.6, 2.0, 2.3],
                reference_copies=0 if name in {"H", "O", "OH", "H2O"} else 1)


def _values(column, label, values, cast=float):
    raw = column.text_input(label, ", ".join(map(str, values)))
    try:
        result = list(dict.fromkeys(cast(x.strip()) for x in raw.split(",") if x.strip()))
        if result:
            return result
    except ValueError:
        pass
    st.error(f"Enter a comma-separated list of numbers for {label}.")
    st.stop()


def mixture_controls(saved):
    st.subheader("Adsorbates and mixtures")
    st.caption("Select species to combine on each slab. Each may also be absent. "
               "The clean slab and individual species are included automatically.")
    library = deepcopy(saved.get("adsorbates", {}))
    with st.expander("Advanced · edit molecular definitions"):
        try:
            library = toml.loads(st.text_area("Adsorbate tables", toml.dumps(library), height=200))
        except ValueError as exc:
            st.error(str(exc))
            st.stop()
    presets = ["H", "O", "OH", "H2O", "CO", "CO2"]
    available = list(dict.fromkeys([*library, *presets]))
    active = st.multiselect("Species to include", available,
        default=[k for k in library if k not in saved.get("excluded_adsorbates", [])],
        help="For other species, save conformers in Molecule Preparation or run Automatic Adsorption.")
    for name in active:
        if name not in library:
            library[name] = _preset(name)
    settings = dict(excluded_adsorbates=[k for k in library if k not in active])
    specs = {}
    for name in active:
        spec = library[name]
        imported = bool(spec.get("automatic") or spec.get("motif_dir"))
        mode = "ranked motifs" if imported else "direct placement"
        with st.expander(f"{name} · {mode}", expanded=len(active) == 1):
            if "counts" not in spec and not imported:
                if not st.checkbox(f"Include {name} in mixtures using molecule counts",
                                   value="coverages_pct" not in spec):
                    st.info("Percentage mode generates separate single-species states.")
                    continue
            specs[name] = spec
            a, b = st.columns(2)
            counts = _values(a, f"{name} counts per slab", spec.get("counts", [1]), int)
            if min(counts) < 1:
                st.error("Enter positive counts. Zero is included automatically.")
                st.stop()
            spec["counts"] = sorted(set(counts) | {1})
            if 1 not in counts:
                st.caption("One molecule is included as a parent for higher counts.")
            spec["min_spacing_A"] = b.number_input(f"{name} minimum anchor spacing (Å)",
                min_value=0.01, value=float(spec.get("min_spacing_A", 1.5)))
            if imported:
                st.caption("Uses retained geometries and saved placement settings. "
                           "Change anchors and orientations before rerunning Automatic Adsorption.")
            else:
                spec["site_types"] = st.multiselect(f"{name} site types", ["ontop","bridge","hollow"],
                    default=spec.get("site_types", ["ontop"]))
                if not spec["site_types"]:
                    st.error(f"Select binding sites for {name}.")
                    st.stop()
                if spec.get("molecule"):
                    st.caption("Atom indices · " + " · ".join(
                        f"{i} {atom.symbol}" for i, atom in enumerate(molecule(spec["molecule"]))))
                groups = spec.get("anchors", [[spec.get("anchor_index", 0)]])
                anchors = st.text_input(f"{name} binding atoms", ", ".join(
                    "+".join(map(str, group)) for group in groups),
                    help="Zero-based indices. For example, 0, 2, 0+2 tries both single atoms and a paired anchor.")
                if not re.fullmatch(r"[0-9]+(?:[+][0-9]+)?(?:,[0-9]+(?:[+][0-9]+)?)*", anchors.replace(" ", "")):
                    st.error("Use individual indices or pairs joined by +.")
                    st.stop()
                spec["anchors"] = [[int(i) for i in group.split("+")] for group in anchors.split(",")]
                spec["heights_A"] = _values(a, f"{name} heights (Å)", spec.get("heights_A", [spec.get("height_A", 1.8)]))
                spec["tilts_deg"] = _values(b, f"{name} tilts (°)", spec.get("tilts_deg", [0,30,60,90]))
                spec["rotations_deg"] = _values(st, f"{name} rotations (°)", spec.get("rotations_deg", range(0,360,60)))
            others = [k for k in active if k != name]
            if others:
                shared = spec.get("reservoir_species", "")
                choices = [""] + others
                owner = st.selectbox(f"{name} reference source", choices,
                    index=choices.index(shared) if shared in choices else 0,
                    format_func=lambda k: f"Share reservoir with {k}" if k else "Define here")
                if owner:
                    spec["reservoir_species"] = owner
                    spec["reference_copies"] = 1
                    st.caption(f"Uses the neutral reservoir of {owner}. Water and proton–electron pairs balance any O and H difference.")
                    continue
            spec.pop("reservoir_species", None)
            options = ["Same molecule", "Other neutral molecule (SMILES)", "Water and CHE only"]
            ref = spec.get("reference", {})
            if ref and "smiles" not in ref:
                options.append("Saved reference geometry")
            idx = 2 if spec.get("reference_copies", 1) == 0 else (1 if "smiles" in ref else 3 if ref else 0)
            choice = st.selectbox(f"{name} reservoir", options, index=idx)
            if choice == options[1]:
                spec["reference"] = {"smiles": st.text_input(f"{name} neutral reference SMILES", ref.get("smiles", "")).strip()}
            elif choice in (options[0], options[2]):
                spec.pop("reference", None)
            if idx != options.index(choice) or ref != spec.get("reference", {}):
                for field in ("reference_energy_eV_ml", "reference_energy_eV_dft"):
                    spec.pop(field, None)
            spec["reference_copies"] = 0 if choice == options[2] else max(1, spec.get("reference_copies", 1))
            if spec["reference_copies"]:
                x,y = st.columns(2)
                spec["activity"] = x.number_input(f"{name} activity", min_value=1e-30,
                    value=float(spec.get("activity",1.)),format="%.8g")
                spec["free_energy_correction_eV"] = y.number_input(f"{name} reference correction (eV)",
                    value=float(spec.get("free_energy_correction_eV",0.)),format="%.6f")
    if specs:
        st.markdown("**Mixture limits**")
        a,b = st.columns(2)
        settings["max_mixture_species"] = a.number_input("Maximum different species together · 0 for all", 0,
            value=int(saved.get("max_mixture_species", 0)))
        settings["max_molecules_per_slab"] = b.number_input("Maximum molecules per slab · 0 for no extra limit", 0,
            value=int(saved.get("max_molecules_per_slab", 0)))
        settings["mixture_attempts"] = st.number_input("Placement attempts per composition", 1,
            value=int(saved.get("mixture_attempts", 500)),
            help="Stops sooner when the candidate pool fills. Also limited by the global raw pattern cap.")
        first = next(iter(specs.values()))
        a,b,c = st.columns(3)
        settings["mixture_seed"] = a.number_input("Mixture seed", 0, value=int(saved.get("mixture_seed", first.get("coverage_seed",42))))
        settings["mixture_pool_factor"] = b.number_input("Candidate pool multiplier", 1, 50, int(saved.get("mixture_pool_factor",3)),
            help="Generate extra placements to sample different conformers, sites and distances before relaxation.")
        parents = c.number_input("Extra relaxed parent starts per composition", 0, value=int(first.get("parent_trials",4)))
        for spec in specs.values():
            spec["parent_trials"] = parents
        plan = list(islice(compositions(specs, settings), 10001))
        if any(n > 1 and n - 1 not in spec["counts"] for spec in specs.values() for n in spec["counts"]):
            st.caption("Include intermediate counts to build higher coverages from relaxed parents.")
        if len(plan) > 10000:
            st.warning("Over 10,000 compositions per slab. Only the first 10,000 are shown. Set limits above to reduce the search.")
            plan = plan[:10000]
        mixed = sum(len(set(group)) > 1 for group in plan)
        st.info(f"Preview · {len(plan)} compositions per slab · {mixed} mixtures · {len(plan)-mixed} single-species compositions, plus clean.")
        with st.expander("Review requested compositions"):
            st.dataframe([{"Composition":composition_label(group), **{k:group.count(k) for k in specs}}
                          for group in plan], hide_index=True)
            st.caption("Counts are per slab. Reported molecular coverage is molecules per exposed atom, not the fraction of blocked sites.")
        st.caption("Use Dry run to check which placements fit. Use the same activity, energy and correction for a shared reservoir.")
    return library, settings
