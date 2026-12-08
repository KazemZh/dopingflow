"""Seeded rigid placement before unconstrained adsorbate relaxation."""

from collections import Counter
from itertools import product
import json
import warnings

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, covalent_radii
from scipy.spatial.transform import Rotation
from dopingflow.surface_pourbaix_metal import _site_pool


def conformers(entry):
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except ImportError as exc:
        raise ValueError("Install dopingflow[molecular] for SMILES input") from exc
    mol = Chem.MolFromSmiles(entry["smiles"])
    if not mol or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("Expected a single connected SMILES molecule")
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.pruneRmsThresh = 0.25
    ids = list(
        AllChem.EmbedMultipleConfs(mol, int(entry.get("conformers", 20)), params)
    )
    if not ids:
        raise ValueError("No embedded conformers. Supply XYZ coordinates.")
    if AllChem.MMFFHasAllMoleculeParams(mol):
        energies = AllChem.MMFFOptimizeMoleculeConfs(mol)
        ids = [i for _, i in sorted(zip([e for _, e in energies], ids))]
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    return [Atoms(symbols, positions=mol.GetConformer(i).GetPositions()) for i in ids]


def align(a, b):
    # A single vector leaves the twist free. Sample it separately.
    if np.linalg.norm(a) < 1e-9:
        return Rotation.identity()
    return Rotation.align_vectors([b / np.linalg.norm(b)], [a / np.linalg.norm(a)])[0]


def pose(slab, pool, spec, rng, normal, tangent, frame=None, site=None, partner=None):
    i = int(rng.integers(len(pool))) if site is None else site
    kind, sign, point = pool[i]
    n = sign * normal
    anchors = spec.get("anchors", [[spec["anchor_index"]]])
    group = anchors[int(rng.integers(len(anchors)))]
    frames = spec["frames"]
    if frame is None:
        frame = int(rng.integers(len(frames)))
    xyz = np.asarray(frames[frame])
    center = xyz[group].mean(axis=0)
    xyz = xyz - center
    height = float(rng.choice(spec.get("heights_A", [spec["height_A"]])))
    tilt = float(rng.choice(spec.get("tilts_deg", [0, 30, 60, 90])))
    twist = float(rng.choice(spec.get("rotations_deg", list(range(0, 360, 60)))))
    sites = [i]
    if len(group) == 2:
        axis = xyz[group[1]] - xyz[group[0]]
        choices = []
        for j, (_, side, other) in enumerate(pool):
            if j == i or side != sign or (partner is not None and j != partner):
                continue
            f = slab.lattice.get_fractional_coords(other - point)
            d, image = slab.lattice.get_distance_and_image(np.zeros(3), f)
            if abs(d - np.linalg.norm(axis)) <= spec.get("pair_tolerance_A", 0.85):
                choices.append((j, slab.lattice.get_cartesian_coords(f + image)))
        if not choices:
            return None
        j, vector = choices[int(rng.integers(len(choices)))]
        sites.append(j)
        point = point + vector / 2
        axis = vector / np.linalg.norm(vector)
        xyz = align(xyz[group[1]] - xyz[group[0]], axis).apply(xyz)
        v = xyz.mean(axis=0)
        v -= axis * np.dot(v, axis)
        up = n - axis * np.dot(n, axis)
        angle = np.arctan2(axis @ np.cross(v, up), v @ up)
        xyz = Rotation.from_rotvec(axis * (angle + np.radians(tilt))).apply(xyz)
        twist = None
    elif rng.random() < spec.get("random_fraction", 0.15):
        xyz = Rotation.random(random_state=rng).apply(xyz)
        tilt = twist = None
    else:
        xyz = align(xyz.mean(axis=0), n).apply(xyz)
        xyz = Rotation.from_rotvec(tangent * np.radians(tilt)).apply(xyz)
        xyz = Rotation.from_rotvec(n * np.radians(twist)).apply(xyz)
    return xyz + point + height * n, dict(
        sites=sites,
        side=int(sign),
        anchors=group,
        types=[pool[k][0] for k in sites],
        frame=frame,
        height=height,
        tilt=tilt,
        rotation=twist,
    )


def search(slab, outer, normal, tangent, cfg, common, specs):
    first = next(iter(specs.values()))
    rng = np.random.default_rng(int(first.get("coverage_seed", first.get("seed", 42))))
    pools = {}
    for name, spec in specs.items():
        exposed = [
            (i, s)
            for i, s in outer
            if not spec["binding_species"]
            or slab[i].specie.symbol in spec["binding_species"]
        ]
        pools[name] = (
            _site_pool(slab, exposed, normal, spec["site_types"]) if exposed else []
        )
    budget = cfg["max_raw_configurations_per_stoichiometry"]
    cap = cfg["max_arrangements_per_stoichiometry"]
    sizes = [[0, *dict.fromkeys(s["counts"])] for s in specs.values()]
    for counts in product(*sizes):
        names = [k for k, c in zip(specs, counts) for _ in range(c)]
        if len(names) == 1 and specs[names[0]].get("motif_dir"):
            continue
        if not names or any(not pools[k] for k in names):
            continue
        label = "+".join(f"{k}-{v}" for k, v in Counter(names).items())
        seen = set()
        ensemble = len(names) == 1 and specs[names[0]].get("ensemble")
        pending = list(range(len(specs[names[0]]["frames"]))) if ensemble else []
        for trial in range(budget):
            candidate = slab.copy()
            poses = []
            signatures = []
            centers = []
            for name in names:
                spec = specs[name]
                # Rotate through unseen conformers first. Periodic random trials
                # allow feasible poses even if one geometry never fits.
                frame = None
                if pending and (trial < len(spec["frames"]) or trial % 5 != 4):
                    frame = pending.pop(0)
                    pending.append(frame)
                result = pose(slab, pools[name], spec, rng, normal, tangent, frame)
                if result is None:
                    break
                xyz, info = result
                frac = slab.lattice.get_fractional_coords(xyz)
                center = frac[info["anchors"]].mean(axis=0)
                if any(
                    slab.lattice.get_distance_and_image(center, p)[0]
                    < max(limit, spec["min_spacing_A"])
                    for p, limit in centers
                ):
                    break
                centers.append((center, spec["min_spacing_A"]))
                radii = covalent_radii[[atomic_numbers[s] for s in spec["symbols"]]]
                existing = covalent_radii[list(candidate.atomic_numbers)]
                if np.any(
                    slab.lattice.get_all_distances(frac, candidate.frac_coords)
                    < 0.65 * (radii[:, None] + existing)
                ):
                    break
                props = (
                    {"selective_dynamics": [True] * 3}
                    if "selective_dynamics" in slab.site_properties
                    else {}
                )
                for symbol, pos in zip(spec["symbols"], frac):
                    candidate.append(symbol, pos, properties=props)
                signatures.append((name, tuple(np.round(frac % 1, 5).flat)))
                poses.append(dict(info, name=name))
            else:
                key = tuple(sorted(signatures))
                if key in seen:
                    continue
                seen.add(key)
                if poses[0]["frame"] in pending:
                    pending.remove(poses[0]["frame"])
                symbols = sum((specs[k]["symbols"] for k in names), [])
                yield dict(
                    common,
                    family="ads:" + label,
                    state_id=f"search_{label}_arr{len(seen)}",
                    adsorbate_name=label,
                    components=names,
                    poses_json=json.dumps(poses),
                    molecule_count=len(names),
                    eligible_binding_sites=len(outer),
                    coverage_json=json.dumps(
                        {k: v / len(outer) for k, v in Counter(names).items()}
                    ),
                    actual_coverage_pct=100 * len(names) / len(outer),
                    arrangement_id=len(seen),
                    delta_n_H=symbols.count("H"),
                    delta_n_O=symbols.count("O"),
                    proton_electron_pairs=sum(specs[k]["pairs"] for k in names),
                    water_count=sum(specs[k]["water"] for k in names),
                    site_indices=[p["sites"][0] for p in poses],
                    site_sides=[p["side"] for p in poses],
                    structure=candidate,
                )
                if len(seen) >= cap:
                    break
        if pending:
            warnings.warn(
                f"{label} has unsampled conformers {pending}. Check placement settings and increase budgets."
            )
        if not seen:
            warnings.warn(f"No accepted placements for {label} in {budget} trials")


def extend_parents(slab, planned, records, cfg):
    """Combine relaxed low-energy prefixes with independently relaxed singletons.

    The caller appends each evaluated child to records before resuming iteration.
    """
    from pymatgen.core import Structure

    groups = {}
    for state in planned:
        if state.get("components"):
            groups.setdefault(tuple(state["components"]), state)
    if not groups:
        return
    cap = int(
        next(iter(s for s in cfg["adsorbates"].values() if "counts" in s)).get(
            "parent_trials", 4
        )
    )
    if cap <= 0:
        return

    def ranked(names):
        if names not in groups:
            return []
        rows = [
            r
            for r in records
            if r["family"] == groups[names]["family"]
            and r.get("pourbaix_eligible")
            and r.get("ml_structure_path")
            and r.get("ml_energy_eV") is not None
        ]
        return sorted(rows, key=lambda r: r["ml_energy_eV"])[:cap]

    # Translate only by genuine in-plane symmetries of this decorated slab.
    translations = [np.zeros(3)]
    if any(s.get("motif_dir") for s in cfg["adsorbates"].values()):
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

        for op in SpacegroupAnalyzer(slab, symprec=0.01).get_symmetry_operations():
            t = op.translation_vector % 1
            if (
                np.allclose(op.rotation_matrix, np.eye(3))
                and abs(t[2] - round(t[2])) < 1e-7
                and not np.allclose(t, 0)
            ):
                translations.append(t)
    for names, template in sorted(groups.items(), key=lambda item: len(item[0])):
        if len(names) < 2:
            continue
        accepted = 0
        for left, right, shift in product(
            ranked(names[:-1]), ranked(names[-1:]), translations
        ):
            a, b = [Structure.from_file(r["ml_structure_path"]) for r in (left, right)]
            added = b.frac_coords[len(slab) :] + shift
            radii = covalent_radii[list(a.atomic_numbers)]
            other = covalent_radii[list(b.atomic_numbers)[len(slab) :]]
            if np.any(
                a.lattice.get_all_distances(a.frac_coords, added)
                < 0.65 * (radii[:, None] + other)
            ):
                continue
            for site in list(b)[len(slab) :]:
                a.append(
                    site.species, site.frac_coords + shift, properties=site.properties
                )
            poses = json.loads(left["poses_json"]) + json.loads(right["poses_json"])
            poses[-1]["translation_fractional"] = shift.tolist()
            accepted += 1
            yield dict(
                template,
                structure=a,
                state_id=template["state_id"].rsplit("_arr", 1)[0]
                + f"_parent{accepted}",
                arrangement_id=cfg["max_arrangements_per_stoichiometry"] + accepted,
                parents_json=json.dumps([left["state_id"], right["state_id"]]),
                poses_json=json.dumps(poses),
                site_indices=[p["sites"][0] for p in poses],
                site_sides=[p["side"] for p in poses],
            )
            if accepted >= cap:
                break
