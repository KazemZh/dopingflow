"""Single-molecule search, independent of the potential and reservoir grid."""

from itertools import combinations
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from ase.data import covalent_radii
from pymatgen.core import Structure
from pymatgen.io.vasp import Poscar

from dopingflow.conformer_preparation import prepare, xyz_text
from dopingflow.placement_generators import BUDGETS, placements, settings
from dopingflow.surface_pourbaix_metal import _site_pool
from dopingflow.surface_pourbaix_sampling import symmetry_permutations


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, default=str).encode()
    ).hexdigest()[:20]


def binding_groups(atoms):
    # Include H-facing starts, with paired anchors limited to non-H atoms.
    heavy = [i for i, s in enumerate(atoms) if s.symbol != "H"]
    pairs = [
        [i, j]
        for i, j in combinations(heavy, 2)
        if 1.4 <= atoms.get_distance(i, j) <= 4.5
    ]
    anchors = [[i] for i in range(len(atoms))] + pairs
    return anchors


def automatic_entry(root, name, source, data, method=None, **options):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("Use a simple alphanumeric species name.")
    if method is None:
        method = "MMFF94" if source == "smiles" else "Keep coordinates"
    if method == "Automatic":
        errors = []
        for choice in ["MMFF94", "UFF"] + (
            [] if source == "smiles" else ["Keep coordinates"]
        ):
            try:
                frames, energies = prepare(source, data, choice)
                method = choice
                break
            except (ValueError, RuntimeError, IndexError) as exc:
                errors.append(str(exc))
        else:
            raise ValueError("Could not prepare molecule. " + " / ".join(errors))
    else:
        frames, energies = prepare(source, data, method)
    anchors = binding_groups(frames[0])
    text = xyz_text(frames)
    folder = Path("molecular_conformers") / name / digest([text, method, options])
    dest = Path(root) / folder
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "ensemble.xyz").write_text(text)
    (dest / "preparation.json").write_text(
        json.dumps(dict(source=source, input=data, method=method, relative_eV=energies))
    )
    return dict(
        xyz=(folder / "ensemble.xyz").as_posix(),
        ensemble=True,
        counts=[1],
        anchors=anchors,
        site_types=["ontop", "bridge", "hollow"],
        heights_A=[1.6, 1.95, 2.3],
        tilts_deg=[0, 30, 60, 90],
        motif_dir=(folder / "motifs").as_posix(),
        **options,
    )


def slab_key(slab, side):
    return digest(
        [
            slab.lattice.matrix.round(8).tolist(),
            list(map(str, slab.species)),
            slab.frac_coords.round(8).tolist(),
            side,
        ]
    )


def representatives(slab, pool, normal, cfg):
    # Mark each site type separately so a symmetry cannot exchange site types.
    markers = slab.copy()
    sites = []
    for kind, sign, point in pool:
        sites.append((len(markers), sign))
        markers.append(
            {"ontop": "He", "bridge": "Ne", "hollow": "Ar"}[kind],
            point + sign * normal * 2,
            coords_are_cartesian=True,
        )
    permutations = symmetry_permutations(
        markers,
        sites,
        enabled=cfg["symmetry_reduce"],
        symprec_A=cfg["symmetry_symprec_A"],
        mapping_tolerance_A=cfg["symmetry_mapping_tolerance_A"],
        angle_tolerance_deg=cfg["symmetry_angle_tolerance_deg"],
    )
    return [i for i in range(len(pool)) if i == min(p[i] for p in permutations)]


def singleton(common, name, spec, outer, structure, info, number, prefix):
    return dict(
        common,
        family=f"ads:{name}-1",
        state_id=f"{prefix}_{name}_{number}",
        adsorbate_name=name + "-1",
        components=[name],
        poses_json=json.dumps([info]),
        molecule_count=1,
        eligible_binding_sites=len(outer),
        coverage_json=json.dumps({name: 1 / len(outer)}),
        actual_coverage_pct=100 / len(outer),
        arrangement_id=number,
        delta_n_H=spec["symbols"].count("H"),
        delta_n_O=spec["symbols"].count("O"),
        proton_electron_pairs=spec["pairs"],
        water_count=spec["water"],
        site_indices=[info["sites"][0]],
        site_sides=[info["side"]],
        structure=structure,
    )


def starts(slab, outer, normal, tangent, cfg, common, name, spec):
    pool = _site_pool(slab, outer, normal, spec["site_types"])
    reps = representatives(slab, pool, normal, cfg)
    if not reps:
        raise ValueError("No exposed adsorption sites found")
    rng = np.random.default_rng(spec.get("seed", 42))
    config = settings(spec)
    budget = config["limit"]
    seen = set()
    radii = covalent_radii[list(slab.atomic_numbers)]
    from ase.data import atomic_numbers

    mr = covalent_radii[[atomic_numbers[s] for s in spec["symbols"]]]
    for xyz, info in placements(slab, outer, pool, reps, normal, tangent, spec, rng):
        if xyz.shape != (len(mr), 3) or not np.isfinite(xyz).all():
            raise ValueError("Placement returned invalid molecular coordinates")
        variants = [(xyz, info)]
        if spec.get("dissociate"):
            # Preserve all atoms. Seed a separate surface H for each X-H bond.
            for h, symbol in enumerate(spec["symbols"]):
                if symbol != "H":
                    continue
                neighbors = [
                    j
                    for j, s in enumerate(spec["symbols"])
                    if s in ("O", "N", "S", "C")
                    and np.linalg.norm(xyz[h] - xyz[j]) < 1.2 * (mr[h] + mr[j])
                ]
                if len(neighbors) != 1:
                    continue
                for j in (
                    range(len(pool))
                    if config["exhaustive"]
                    else rng.permutation(len(pool))
                ):
                    kind, sign, point = pool[j]
                    if sign != info["side"]:
                        continue
                    split = xyz.copy()
                    split[h] = point + sign * normal * (
                        1.55 if kind == "ontop" else 1.1
                    )
                    f = slab.lattice.get_fractional_coords(split)
                    d = slab.lattice.get_all_distances(f[h : h + 1], f)[0]
                    if any(
                        d[k] < max(1.55, 1.25 * (mr[h] + mr[k]))
                        for k in range(len(d))
                        if k != h
                    ):
                        continue
                    variants.append(
                        (
                            split,
                            dict(
                                info,
                                split_H=h,
                                donor=neighbors[0],
                                hydrogen_site=int(j),
                            ),
                        )
                    )
                    if not config["exhaustive"]:
                        break
        for coords, details in variants:
            frac = slab.lattice.get_fractional_coords(coords)
            if np.any(
                slab.lattice.get_all_distances(frac, slab.frac_coords)
                < 0.65 * (mr[:, None] + radii)
            ):
                continue
            key = tuple(np.round(frac % 1, 5).flat)
            if key in seen:
                continue
            seen.add(key)
            candidate = slab.copy()
            props = (
                {"selective_dynamics": [True] * 3}
                if "selective_dynamics" in slab.site_properties
                else {}
            )
            for symbol, pos in zip(spec["symbols"], frac):
                candidate.append(symbol, pos, properties=props)
            yield singleton(
                common, name, spec, outer, candidate, details, len(seen), "auto"
            )
            if budget is not None and len(seen) >= budget:
                return


def result_folder(root, spec, slab, side):
    folder = Path(root) / spec["motif_dir"]
    engine = settings(spec)["generator"]
    # Preserve pre-existing native paths and separate cross-generator comparisons.
    if engine != "native":
        folder = folder / engine
    return folder / slab_key(slab, side)


def selection_key(spec):
    """Coverage counts and reservoir edits do not change the placement search."""
    keys = (
        "symbols",
        "frames",
        "anchors",
        "site_types",
        "tilts_deg",
        "rotations_deg",
        "pair_tolerance_A",
        "random_fraction",
        "dissociate",
        "retain",
        "window_eV",
        "batch_size",
        "patience",
        "improvement_eV",
    )
    return digest([settings(spec), {k: spec.get(k) for k in keys}])


def current_selection(selected, spec):
    return bool(
        selected
        and selected[0]["geometry"] == digest(spec["frames"])
        and (
            "selection_key" not in selected[0]
            or selected[0]["selection_key"] == selection_key(spec)
        )
    )


def imported(slab, side, outer, cfg, common, name, spec):
    path = result_folder(cfg["root"], spec, slab, side) / "selected.json"
    if not path.exists():
        raise ValueError(
            f"Run adsorption-search for {name} on this slab and face first. Missing {path}"
        )
    selected = json.loads(path.read_text())
    if not current_selection(selected, spec):
        raise ValueError(
            f"Repeat adsorption-search for {name}. Missing or outdated motifs."
        )
    for i, item in enumerate(selected, 1):
        structure = Structure.from_file(path.parent / item["file"])
        yield singleton(common, name, spec, outer, structure, item["pose"], i, "motif")


def signature(structure, n):
    # Periodic element-resolved distances distinguish local sites and molecular shape.
    d = structure.distance_matrix
    groups = {}
    for i in range(n, len(structure)):
        for j in range(i):
            key = (str(structure[i].specie), str(structure[j].specie), j < n)
            groups.setdefault(key, []).append(min(6.0, d[i, j]))
    return np.array([v for k in sorted(groups) for v in sorted(groups[k])])


def identify_product(slab, relaxed, info, enabled):
    """Recognize one detached H while rejecting other changes in the molecular graph."""
    from ase.data import covalent_radii

    first = len(slab)
    atoms = range(first, len(relaxed))
    single = []
    for i in atoms:
        if relaxed[i].specie.symbol != "H":
            continue
        if not any(
            relaxed.get_distance(i, j)
            <= 1.2
            * (
                covalent_radii[relaxed[i].specie.Z]
                + covalent_radii[relaxed[j].specie.Z]
            )
            for j in atoms
            if i != j
        ):
            single.append(i - first)
    if enabled and len(single) == 1 and len(atoms) > 1:
        info["split_H"] = single[0]
    return info


def reference_baseline(pb, clean, spec, cfg, calc, fixed, work):
    """Electronic reference with the lowest converged isolated geometry sampled."""
    from pymatgen.core import Lattice

    result = pb.screen_state(clean, cfg, calc, fixed, work)
    if not result.get("converged"):
        return None
    energies = []
    for i, frame in enumerate(spec["frames"]):
        coords = np.asarray(frame)
        box = max(
            float(cfg["reference_box_A"]), float(np.ptp(coords, axis=0).max()) + 12
        )
        molecule = Structure(
            Lattice.cubic(box),
            spec["symbols"],
            coords - coords.mean(axis=0) + box / 2,
            coords_are_cartesian=True,
        )
        state = dict(clean, state_id=f"isolated_{i}", structure=molecule)
        ref = pb.screen_state(state, cfg, calc, [], work)
        if ref.get("converged") and np.isfinite(ref["energy_eV"]):
            energies.append(ref["energy_eV"])
    return result["energy_eV"] + min(energies) if energies else None


def run(raw, root, only=None, dry_run=False, progress=None):
    from dopingflow import surface_pourbaix as pb

    cfg = pb.parse_surface_pourbaix_config(raw, root)
    targets = pb.discover_surface_pourbaix_targets(cfg)
    specs = {
        k: v
        for k, v in cfg["adsorbates"].items()
        if v.get("motif_dir") and (not only or k == only)
    }
    if not targets or not specs:
        raise ValueError("Select a surface and an automatic species.")
    cfg.update(
        state_families=["clean"],
        automatic_search=True,
        postprocess_validate_relaxed_states=True,
    )
    if not cfg["screen"]["relax"]:
        raise ValueError("Enable screening relaxation for automatic adsorption.")
    calc = None
    reports = []
    for target in targets:
        slab = Structure.from_file(target.structure_path)
        fixed = (
            pb._select_fixed_atom_indices(slab, pb.parse_surface_config(raw))
            if cfg["inherit_surface_fixed_atoms"]
            else []
        )
        for name, spec in specs.items():
            cfg["adsorbates"] = {name: spec}
            from dopingflow.surface_pourbaix_states import _inplane_unit
            from dopingflow.surface_pourbaix_sampling import (
                surface_normal,
                exposed_sites,
            )

            clean = pb.enumerate_surface_states(slab, dict(cfg, adsorbates={}))[0]
            normal = surface_normal(slab)
            outer = exposed_sites(
                slab,
                {s.specie.symbol for s in slab},
                normal=normal,
                placement_side=clean["resolved_placement_side"],
                window_A=cfg["surface_window_A"],
                selection_mode=cfg["surface_site_selection"],
                layer_gap_A=cfg["surface_layer_gap_A"],
            )
            states = starts(
                slab, outer, normal, _inplane_unit(slab, normal), cfg, {}, name, spec
            )
            config = settings(spec)
            limit = config["limit"]
            adaptive = config["effort"] == "Adaptive"
            batch = spec.get("batch_size", 24)
            patience = spec.get("patience", 5)
            tolerance = spec.get("improvement_eV", 0.01)
            best = np.inf
            stale = 0
            reason = "placement stream exhausted"
            folder = result_folder(root, spec, slab, clean["resolved_placement_side"])
            reports.append(
                dict(
                    surface=target.surface_id,
                    species=name,
                    generator=config["generator"],
                    candidates=0,
                    folder=str(folder),
                )
            )
            if dry_run:
                count = sum(1 for _ in states)
                if not count:
                    raise ValueError(f"No valid placements for {name}")
                reports[-1]["candidates"] = count
                continue
            # Exercise the selected generator before loading expensive models
            # or invalidating an earlier completed selection.
            from itertools import chain

            first = next(states, None)
            if first is None:
                raise ValueError(f"No valid placements for {name}")
            folder.mkdir(parents=True, exist_ok=True)
            manifest = folder / "selected.json"
            manifest.unlink(missing_ok=True)
            if calc is None:
                calc = pb._prepare_calculator(cfg["screen"], "Automatic adsorption")
            rows = []
            valid = []
            work = folder / "screen" / digest(cfg["screen"])
            baseline = reference_baseline(pb, clean, spec, cfg, calc, fixed, work)
            for i, state in enumerate(chain([first], states)):
                if adaptive and i and i % batch == 0 and valid:
                    current = min(r["energy_eV"] for r in valid)
                    if best - current > tolerance:
                        best = current
                        stale = 0
                    elif any(r.get("contacts") for r in rows[-batch:]):
                        stale += 1
                    if stale >= patience:
                        reason = "energy plateau"
                        break
                if progress:
                    progress(i, limit, target.surface_id)
                result = pb.screen_state(state, cfg, calc, fixed, work)
                info = json.loads(state["poses_json"])[0]
                row = dict(
                    trial=i + 1,
                    generator=info["generator"],
                    package_version=info.get("version", ""),
                    state=state["state_id"],
                    pose=json.dumps(info),
                    status=result.get("status"),
                    energy_eV=result.get("energy_eV"),
                    path=result.get("structure_path", ""),
                )
                row["error"] = result.get("error", "")
                rows.append(row)
                if row["status"] != "ok":
                    continue
                if not result.get("converged") or not np.isfinite(row["energy_eV"]):
                    row["status"] = "unconverged"
                    continue
                relaxed = Structure.from_file(row["path"])
                info = identify_product(slab, relaxed, info, spec.get("dissociate"))
                row["pose"] = json.dumps(info)
                state["poses_json"] = json.dumps([info])
                initial = state["structure"]
                check = pb.analyze_relaxed_surface_state_path(
                    slab, initial, row["path"], state, cfg
                )
                row["product"] = check["state_status"]
                row["adsorption_eV"] = (
                    row["energy_eV"] - baseline if baseline is not None else None
                )
                if not check["pourbaix_eligible"]:
                    row["status"] = check["postprocess_reason"]
                    continue
                row["contacts"] = check.get("relaxed_contacts_json", "")
                bonds = json.loads(row["contacts"])[0]["bonds"]
                contacts = {}
                for atom, metal in bonds:
                    contacts.setdefault(atom, []).append(str(relaxed[metal].specie))
                labels = {1: "top", 2: "bridge", 3: "threefold", 4: "fourfold"}
                row["binding"] = (
                    " + ".join(
                        f"{spec['symbols'][i]}{i} {labels.get(len(v),'multi')} ({','.join(v)})"
                        for i, v in sorted(contacts.items())
                    )
                    or "weak or unresolved"
                )
                row["starting_sites"] = "+".join(info["types"])
                valid.append(row)
            states.close()
            if not rows:
                raise ValueError(f"No valid placements for {name}")
            if limit is not None and len(rows) >= limit:
                reason = "candidate limit"
            reports[-1].update(candidates=len(rows), stop_reason=reason)
            minimum = np.inf
            for row in rows:
                if row.get("contacts"):
                    minimum = min(minimum, row["energy_eV"])
                row["best_so_far_eV"] = minimum if np.isfinite(minimum) else None
            valid.sort(key=lambda r: r["energy_eV"])
            unique = []
            selected = []
            for row in valid:
                structure = Structure.from_file(row["path"])
                vector = signature(structure, len(slab))
                energy = row["energy_eV"]
                row["relative_eV"] = energy - valid[0]["energy_eV"]
                if any(
                    abs(energy - e) < 0.02 and np.max(abs(vector - v)) < 0.12
                    for e, v in unique
                ):
                    row["status"] = "duplicate"
                    continue
                unique.append((energy, vector))
                row["rank"] = len(unique)
                if len(selected) >= spec.get("retain", 5) or row[
                    "relative_eV"
                ] > spec.get("window_eV", 0.5):
                    continue
                file = f"rank_{len(unique):03d}.vasp"
                Poscar(structure).write_file(folder / file)
                row["file"] = file
                selected.append(
                    dict(
                        file=file,
                        pose=json.loads(row["pose"]),
                        geometry=digest(spec["frames"]),
                        selection_key=selection_key(spec),
                    )
                )
            (folder / "settings.json").write_text(
                json.dumps(
                    dict(
                        placement=config,
                        stop_reason=reason,
                        calculator=cfg["screen"],
                        fixed=fixed,
                        source=str(target.structure_path),
                        species=name,
                        reference_sum_eV=baseline,
                        search={
                            k: spec.get(k)
                            for k in (
                                "generator",
                                "batch_size",
                                "patience",
                                "improvement_eV",
                                "effort",
                                "retain",
                                "seed",
                                "dissociate",
                                "window_eV",
                                "anchors",
                            )
                        },
                    ),
                    default=str,
                    indent=2,
                )
            )
            pd.DataFrame(rows).sort_values("energy_eV").to_csv(
                folder / "ranking.csv", index=False
            )
            if not selected:
                raise RuntimeError(
                    f"No eligible converged motifs. Inspect {folder/'ranking.csv'}"
                )
            manifest.write_text(json.dumps(selected, indent=2))
            reports[-1].update(retained=len(selected), best_eV=valid[0]["energy_eV"])
    return reports
