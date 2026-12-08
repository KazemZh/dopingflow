"""Optional upstream placement libraries run in a separate Python process.

DockOnSurf 0.0.1 imports a sibling as top-level 'utilities'. FAIR-Chem's
placement routines use the global NumPy RNG. Neither should affect the GUI.
"""

import sys

if (
    __name__ == "__main__"
    and not __package__
    and not getattr(sys.flags, "safe_path", False)
):
    sys.path.pop(0)  # Avoid shadowing stdlib logging when invoked by filename.
from contextlib import redirect_stdout
from importlib import metadata
from itertools import product, zip_longest, islice
import json
from pathlib import Path
import types

import numpy as np
from ase import Atoms

PACKAGES = {"dockonsurf": "dockonsurf==0.0.1", "adsorbml": "fairchem-data-oc==1.0.2"}
TARGET = Path.home() / ".local" / "share" / "dopingflow" / "placement"


def install():
    import subprocess

    choices = sys.argv[2:] or list(PACKAGES)
    if set(choices) - PACKAGES.keys():
        raise SystemExit("Choose dockonsurf, adsorbml or omit names for both.")
    for key in choices:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--upgrade",
                "--target",
                str(TARGET / key),
                PACKAGES[key],
            ],
            check=True,
        )


def frame_matrix(normal, tangent, sign):
    z = sign * np.array(normal)
    return np.array([tangent, np.cross(z, tangent), z])


def oriented_slab(data, sign):
    basis = frame_matrix(data["normal"], data["tangent"], sign)
    cell = np.asarray(data["cell"]) @ basis.T
    # Keep a right-handed local cell and a positive outward z for either face.
    if np.cross(*cell[:2])[2] < 0:
        cell[1] *= -1
    if cell[2, 2] < 0:
        cell[2] *= -1
    slab = Atoms(
        data["slab_symbols"],
        positions=np.asarray(data["positions"]) @ basis.T,
        cell=cell,
        pbc=[True, True, False],
    )
    slab.set_tags([int([i, sign] in data["outer"]) for i in range(len(slab))])
    return slab, basis


def dock(data):
    import dockonsurf

    sys.path.insert(0, str(Path(dockonsurf.__file__).parent))
    from dockonsurf import screening

    spec = data["spec"]
    rng = np.random.default_rng(spec["seed"])
    points = spec["euler_points"]
    surfaces = {s: oriented_slab(data, s) for s in data["sides"]}
    groups = list(spec["anchors"])
    rng.shuffle(groups)
    # Interleave the first orientations across frames, sites and binding centers.
    # Bound buffered batches independently of the size of the full search.
    jobs = product(
        range(len(spec["heights_A"])),
        range(len(groups)),
        enumerate(data["reps"]),
        range(len(spec["frames"])),
    )
    while batch := list(islice(jobs, 12)):
        blocks = []
        for h, g, (j, site), f in batch:
            # Cycle heights across sites even when the budget truncates the grid.
            height = spec["heights_A"][(h + g + j + f) % len(spec["heights_A"])]
            group = groups[(g + j + f) % len(groups)]
            kind, sign, point = data["pool"][site]
            slab, basis = surfaces[sign]
            mol = Atoms(spec["symbols"], positions=spec["frames"][f])
            center = mol.positions[group].mean(axis=0)
            target = np.asarray(point) @ basis.T
            z = np.array([0.0, 0.0, 1.0])
            if len(mol) == 1:
                placed = slab.copy()
                screening.add_adsorbate(
                    placed, mol, target, center, height, norm_vect=z
                )
                structures = [placed]
            else:
                # The shared periodic overlap test runs after placement.
                structures = screening.ads_euler(
                    mol,
                    slab,
                    center,
                    target,
                    points,
                    min_coll_height=False,
                    coll_coeff=False,
                    norm_vect=z,
                    slab_nghbs=0,
                    molec_nghbs=0,
                    h_donor=False,
                    h_acceptor=False,
                    height=height,
                    excl_atom=False,
                )
            if not spec["exhaustive"]:
                rng.shuffle(structures)
            blocks.append(
                [
                    (
                        a.positions[len(slab) :] @ basis,
                        dict(
                            frame=f,
                            sites=[site],
                            side=sign,
                            types=[kind],
                            anchors=group,
                            height=height,
                            euler_points=points,
                            orientation=k,
                        ),
                    )
                    for k, a in enumerate(structures)
                ]
            )
        for group in zip_longest(*blocks):
            yield from (item for item in group if item is not None)


def oc_classes():
    # The wheel eagerly imports Bulk, which needs the separate model downloader
    # in fairchem-core. Load the installed placement submodules alone. No model,
    # bulk database, downloaded pickle or replacement placement code is used.
    import fairchem.data.oc as oc

    key = "fairchem.data.oc.core"
    if key not in sys.modules:
        package = types.ModuleType(key)
        package.__path__ = [str(Path(oc.__file__).parent / "core")]
        package.__package__ = key
        sys.modules[key] = package
    from fairchem.data.oc.core.adsorbate import Adsorbate
    from fairchem.data.oc.core.adsorbate_slab_config import AdsorbateSlabConfig
    from fairchem.data.oc.core.slab import Slab

    return Adsorbate, AdsorbateSlabConfig, Slab


def adsorbml(data):
    from ase.constraints import FixAtoms

    Adsorbate, Config, Slab = oc_classes()
    spec = data["spec"]
    np.random.seed(spec["seed"] % 2**32)
    surfaces = {}
    for sign in data["sides"]:
        atoms, basis = oriented_slab(data, sign)
        # Temporary OC tags and constraints for placement only. The caller
        # reconstructs candidates on the original slab with its own fixed atoms.
        atoms.set_constraint(FixAtoms(mask=atoms.get_tags() == 0))
        surfaces[sign] = (Slab(slab_atoms=atoms, min_ab=0), basis)
    anchors = sorted({i for group in spec["anchors"] for i in group})
    for cycle in range(max(2, spec["limit"])):
        blocks = []
        for f, sign, mode in product(
            range(len(spec["frames"])), data["sides"], ["heuristic", "random"]
        ):
            slab, basis = surfaces[sign]
            mol = Atoms(spec["symbols"], positions=spec["frames"][f])
            anchor = anchors[cycle % len(anchors)]
            direction = mol.get_center_of_mass() - mol.positions[anchor]
            if mode == "heuristic" and np.linalg.norm(direction) > 1e-8:
                mol.rotate(direction, [0.0, 0.0, 1.0], center=mol.positions[anchor])
            ads = Adsorbate(adsorbate_atoms=mol, adsorbate_binding_indices=[anchor])
            result = Config(
                slab,
                ads,
                num_sites=6,
                num_augmentations_per_site=1,
                interstitial_gap=spec["oc_gap_A"],
                mode=mode,
            )
            block = []
            for a, meta in zip(result.atoms_list, result.metadata_list):
                point = np.asarray(meta["site"]) @ basis
                # OC chooses its own continuous positions. Preserve them exactly.
                block.append(
                    (
                        a.positions[len(slab.atoms) :] @ basis,
                        dict(
                            frame=f,
                            sites=[-1],
                            side=sign,
                            types=["oc-" + mode],
                            anchors=[anchor] if mode == "heuristic" else [],
                            site_cartesian_A=point.tolist(),
                            oc_gap_A=spec["oc_gap_A"],
                        ),
                    )
                )
            blocks.append(block)
        for group in zip_longest(*blocks):
            yield from (item for item in group if item is not None)


def main():
    if sys.argv[1] == "install":
        return install()
    key = sys.argv[1]
    sys.path.insert(0, str(TARGET / key))
    distribution = PACKAGES[key].split("==")[0]
    version = metadata.version(distribution)
    data = json.loads(sys.stdin.readline())
    out = sys.stdout
    with redirect_stdout(sys.stderr):
        for xyz, info in {"dockonsurf": dock, "adsorbml": adsorbml}[key](data):
            info.update(generator=key, package=distribution, version=version)
            print(
                json.dumps([xyz.tolist(), info], allow_nan=False), file=out, flush=True
            )


if __name__ == "__main__":
    main()
