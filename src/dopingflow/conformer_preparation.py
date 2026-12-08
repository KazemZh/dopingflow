"""Prepare isolated molecules independently of the slab calculator."""

from io import StringIO
import numpy as np
from ase import Atoms
from ase.io import read, write


def xyz_text(frames):
    out = StringIO()
    write(out, frames, format="xyz")
    return out.getvalue()


def check_frames(frames):
    if (
        not frames
        or not len(frames[0])
        or any(
            not np.array_equal(f.numbers, frames[0].numbers)
            or not np.isfinite(f.positions).all()
            for f in frames
        )
    ):
        raise ValueError(
            "Supply finite coordinates with the same atoms in the same order in every frame."
        )
    return frames


def prepare(
    source,
    data,
    method="MMFF94",
    trials=100,
    seed=42,
    rms=0.35,
    window=0.5,
    limit=10,
    charge=0,
    heavy_only=False,
):
    """Return retained ASE geometries and relative eV, or None for unranked input."""
    if source == "xyz" and method == "Keep coordinates":
        frames = check_frames(read(StringIO(data), index=":", format="xyz"))
        return frames, [None] * len(frames)
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem, rdDetermineBonds, rdMolAlign
    except ImportError as exc:
        raise ValueError(
            "Install dopingflow[molecular] for conformer generation."
        ) from exc
    if source == "smiles":
        mol = Chem.MolFromSmiles(data.strip())
    elif source == "xyz":
        frames = check_frames(read(StringIO(data), index=":", format="xyz"))
        mol = Chem.MolFromXYZBlock(xyz_text(frames[:1]))
        rdDetermineBonds.DetermineBonds(mol, charge=charge)
    elif source in ("mol", "sdf"):
        mol = Chem.MolFromMolBlock(data.split("$$$$")[0], removeHs=False)
    else:
        raise ValueError("Choose SMILES, XYZ, MOL or SDF.")
    if mol is None or not mol.GetNumAtoms() or len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("Supply a single connected molecule with valid bonds.")
    if method == "Keep coordinates":
        if source == "smiles" or not mol.GetConformer().Is3D():
            raise ValueError("Keeping coordinates requires a 3D structure.")
    else:
        mol = Chem.AddHs(mol)
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]

    def atoms(i):
        return Atoms(symbols, positions=mol.GetConformer(i).GetPositions())

    if method == "Keep coordinates":
        return check_frames([atoms(0)]), [None]
    if (
        method not in ("MMFF94", "UFF")
        or trials < 1
        or limit < 1
        or min(window, rms, seed) < 0
    ):
        raise ValueError("Invalid conformer search settings.")
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.pruneRmsThresh = rms if heavy_only else -1.0
    ids = list(AllChem.EmbedMultipleConfs(mol, int(trials), params))
    if not ids:
        raise ValueError(
            "Embedding failed. Try a different seed or provide a 3D geometry."
        )
    # Seed both acidic O-H orientations. Heavy-atom embedding alone can miss one.
    from rdkit.Chem import rdMolTransforms

    acid = Chem.MolFromSmarts("[O]=[C]-[O]-[H]")
    for match in mol.GetSubstructMatches(acid):
        for angle in (0.0, 180.0):
            conf = Chem.Conformer(mol.GetConformer(ids[0]))
            rdMolTransforms.SetDihedralDeg(conf, *match, angle)
            ids.append(mol.AddConformer(conf, assignId=True))
    mmff = method == "MMFF94"
    supported = (
        AllChem.MMFFHasAllMoleculeParams if mmff else AllChem.UFFHasAllMoleculeParams
    )
    if not supported(mol):
        raise ValueError(
            f"{method} lacks parameters. Choose another method or keep coordinates."
        )
    optimize = (
        AllChem.MMFFOptimizeMoleculeConfs if mmff else AllChem.UFFOptimizeMoleculeConfs
    )
    ranked = sorted(
        (energy, i)
        for i, (status, energy) in zip(ids, optimize(mol, maxIters=1000))
        if status == 0 and np.isfinite(energy)
    )
    if not ranked:
        raise ValueError(
            "No converged conformer. Change force field or supply coordinates."
        )
    heavy = Chem.RemoveHs(mol) if heavy_only and any(s != "H" for s in symbols) else mol
    selected = []
    energies = []
    for energy, i in ranked:
        delta = (energy - ranked[0][0]) / 23.06055
        if delta > window or len(selected) >= limit:
            break
        if any(
            rdMolAlign.GetBestRMS(heavy, heavy, prbId=i, refId=j, maxMatches=10000)
            < rms
            for j in selected
        ):
            continue
        selected.append(i)
        energies.append(delta)
    return check_frames([atoms(i) for i in selected]), energies
