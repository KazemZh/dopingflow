"""Seeded rigid placement before unconstrained adsorbate relaxation."""

from collections import Counter
from itertools import product, zip_longest
import hashlib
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


def compositions(specs, cfg):
    """Enumerate the requested nonempty count vectors without traversing excluded branches."""
    keys = list(specs)
    max_types = int(cfg.get("max_mixture_species", 0)) or len(keys)
    max_total = int(cfg.get("max_molecules_per_slab", 0))
    if max_types < 0 or max_total < 0:
        raise ValueError("Mixture limits must be nonnegative")

    def visit(start, names, types):
        for i in range(start, len(keys)):
            key = keys[i]
            for count in sorted(set(specs[key]["counts"])):
                if max_total and len(names) + count > max_total:
                    break
                group = names + (key,) * count
                yield group
                if types + 1 < max_types and (not max_total or len(group) < max_total):
                    yield from visit(i + 1, group, types + 1)

    yield from visit(0, (), 0)


def composition_label(names):
    return "+".join(f"{k}-{v}" for k, v in Counter(names).items())


def mixture_state(common, names, specs, nsites):
    label = composition_label(names)
    symbols = [symbol for k in names for symbol in specs[k]["symbols"]]
    return dict(
        common, family="ads:" + label, adsorbate_name=label, components=list(names),
        molecule_count=len(names), eligible_binding_sites=nsites,
        coverage_json=json.dumps({k: v / nsites for k, v in Counter(names).items()}),
        actual_coverage_pct=100 * len(names) / nsites,
        delta_n_H=symbols.count("H"), delta_n_O=symbols.count("O"),
        proton_electron_pairs=sum(specs[k]["pairs"] for k in names),
        water_count=sum(specs[k]["water"] for k in names),
    )


def search(slab, outer, normal, tangent, cfg, common, specs):
    first = next(iter(specs.values()))
    seed = int(cfg.get("mixture_seed", first.get("coverage_seed", first.get("seed", 42))))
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
    budget = min(cfg["max_raw_configurations_per_stoichiometry"],
                 int(cfg.get("mixture_attempts", cfg["max_raw_configurations_per_stoichiometry"])))
    if budget < 1:
        raise ValueError("mixture_attempts must be positive")
    cap = cfg["max_arrangements_per_stoichiometry"]
    for names in compositions(specs, cfg):
        if len(names) == 1 and specs[names[0]].get("motif_dir"):
            continue
        label = composition_label(names)
        if any(not pools[k] for k in names):
            warnings.warn(f"No eligible binding sites for {label}")
            continue
        # A species added elsewhere must not change this composition's random stream.
        signature = composition_label(sorted(names))
        streams = {k: np.random.default_rng(int.from_bytes(
            hashlib.sha256(f"{seed}/{signature}/{k}".encode()).digest()[:8], "big"))
            for k in set(names)}
        template = mixture_state(common, names, specs, len(outer))
        seen = set()
        pending = {k: list(range(len(specs[k]["frames"]))) for k in set(names)}
        # Prefer new combinations of sites, conformers and separations before repeats.
        buckets = {}
        pool_limit = min(budget, cap * int(cfg.get("mixture_pool_factor", 3)))
        for trial in range(budget):
            candidate = slab.copy()
            poses = []
            signatures = []
            centers = []
            features = []
            for index, name in enumerate(names):
                spec = specs[name]
                queue = pending[name]
                frame = queue[(trial + names[:index].count(name)) % len(queue)] if queue and trial % 5 != 4 else None
                result = pose(slab, pools[name], spec, streams[name], normal, tangent, frame)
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
                distances = [round(slab.lattice.get_distance_and_image(center, p)[0] * 2)
                             for p, _ in centers]
                features.append((name, info["frame"], tuple(info["anchors"]),
                                 tuple(info["types"]), info["side"], tuple(distances)))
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
                for item in poses:
                    queue = pending[item["name"]]
                    if item["frame"] in queue:
                        queue.remove(item["frame"])
                buckets.setdefault(tuple(features), []).append((candidate, poses))
                if len(seen) >= pool_limit:
                    break
        represented = {k: set() for k in names}
        # Round-robin across geometry classes, prioritizing missing conformers.
        selected = 0
        for layer in zip_longest(*buckets.values()):
            remaining = [pair for pair in layer if pair is not None]
            while remaining and selected < cap:
                idx = max(range(len(remaining)), key=lambda i: sum(
                    item["frame"] not in represented[item["name"]] for item in remaining[i][1]))
                candidate, poses = remaining.pop(idx)
                for item in poses:
                    represented[item["name"]].add(item["frame"])
                selected += 1
                yield dict(
                    template, state_id=f"search_{label}_arr{selected}",
                    poses_json=json.dumps(poses), arrangement_id=selected,
                    raw_arrangements_examined=trial + 1,
                    site_indices=[p["sites"][0] for p in poses],
                    site_sides=[p["side"] for p in poses], structure=candidate,
                )
            if selected >= cap:
                break
        for name, frames in represented.items():
            missing = sorted(set(range(len(specs[name]["frames"]))) - frames)
            if missing:
                warnings.warn(f"{label} has unsampled conformers {missing} for {name}. Check placement settings and increase budgets.")
        if not seen:
            warnings.warn(f"No accepted placements for {label} in {budget} trials")


def extend_parents(slab, planned, records, cfg):
    """Try each distinct last addition to a relaxed lower coverage parent.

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
    if len(groups) > 1 or any(max(s.get("counts", [1])) > 1 for s in cfg["adsorbates"].values()):
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

        try:
            operations = SpacegroupAnalyzer(slab, symprec=0.01).get_symmetry_operations()
        except (ValueError, RuntimeError) as exc:
            warnings.warn(f"Could not identify slab translations: {exc}")
            operations = []
        for op in operations:
            t = op.translation_vector % 1
            if (
                np.allclose(op.rotation_matrix, np.eye(3))
                and abs(t[2] - round(t[2])) < 1e-7
                and not np.allclose(t, 0)
            ):
                translations.append(t)
    specs = {k: v for k, v in cfg["adsorbates"].items() if "counts" in v}
    # Recover a composition even when independent placement failed entirely.
    example = next(iter(groups.values()))
    common = {k: v for k, v in planned[0].items() if k.startswith(
        ("resolved_", "requested_placement", "surface_", "side_", "eligible_surface_"))}
    for names in compositions(specs, cfg):
        if len(names) > 1 and names not in groups:
            groups[names] = mixture_state(common, names, specs, example["eligible_binding_sites"])

    def additions(names):
        streams = []
        for name in sorted(set(names)):
            others = list(names)
            others.remove(name)
            parents, singles = ranked(tuple(others)), ranked((name,))
            if parents and singles:
                streams.append(product(translations, parents, singles))
        for batch in zip_longest(*streams):
            for triple in batch:
                if triple is not None:
                    yield triple

    by_family = {state["family"]: names for names, state in groups.items()}
    for names, template in sorted(groups.items(), key=lambda item: len(item[0])):
        if len(names) < 2:
            continue
        accepted = 0
        seen = set()
        for shift, left, right in additions(names):
            a, b = [Structure.from_file(r["ml_structure_path"]) for r in (left, right)]
            added = b.frac_coords[len(slab):] + shift
            radii = covalent_radii[list(a.atomic_numbers)]
            other = covalent_radii[list(b.atomic_numbers)[len(slab):]]
            if np.any(a.lattice.get_all_distances(a.frac_coords, added)
                      < 0.65 * (radii[:, None] + other)):
                continue
            poses = json.loads(left["poses_json"]) + json.loads(right["poses_json"])
            poses[-1]["translation_fractional"] = shift.tolist()
            # Preserve the association of each atom block, pose and species even
            # when the last addition belongs first in the canonical formula.
            blocks = []
            for row, structure, offset in ((left, a, np.zeros(3)), (right, b, shift)):
                start = len(slab)
                for name in by_family[row["family"]]:
                    end = start + len(specs[name]["symbols"])
                    blocks.append((name, list(structure)[start:end], offset, poses[len(blocks)]))
                    start = end
            blocks.sort(key=lambda block: names.index(block[0]))
            result = a.copy()
            result.remove_sites(range(len(slab), len(a)))
            centers = []
            for name, sites, offset, info in blocks:
                coords = np.array([site.frac_coords + offset for site in sites])
                anchors = info.get("anchors") or [0]
                origin = coords[anchors[0]]
                center = np.mean([coords[i] + slab.lattice.get_distance_and_image(origin, coords[i])[1]
                                  for i in anchors], axis=0)
                spacing = specs[name]["min_spacing_A"]
                if any(slab.lattice.get_distance_and_image(center, x)[0] < max(spacing, d)
                       for x, d in centers):
                    break
                centers.append((center, spacing))
                for site, xyz in zip(sites, coords):
                    result.append(site.species, xyz, properties=site.properties)
            else:
                key = tuple(sorted((name, tuple(np.round(
                    (np.asarray([site.frac_coords for site in sites]) + offset) % 1, 5).flat))
                    for name, sites, offset, _ in blocks))
                if key in seen:
                    continue
                seen.add(key)
                poses = [block[3] for block in blocks]
                accepted += 1
                yield dict(
                    template, structure=result,
                    state_id=f"search_{composition_label(names)}_parent{accepted}",
                    arrangement_id=cfg["max_arrangements_per_stoichiometry"] + accepted,
                    parents_json=json.dumps([left["state_id"], right["state_id"]]),
                    poses_json=json.dumps(poses),
                    site_indices=[p["sites"][0] for p in poses],
                    site_sides=[p["side"] for p in poses],
                )
                if accepted >= cap:
                    break
