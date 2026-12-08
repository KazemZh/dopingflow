from pathlib import Path

import pytest
from pymatgen.core import Lattice, Structure

from dopingflow.correction_batch import (
    elemental_energies, read_target, validate_external, vacancy_count,
)


def test_external_provenance_no_optimizer_requirement():
    signature = {"backend": "mace", "model": "small", "backend_package": "mace-torch",
                 "backend_package_version": "0.3.15", "optimizer": "BFGS"}
    row = {**signature, "optimizer": "FIRE", "structure_sha256": "abc"}
    assert validate_external(row, signature, "abc", False) == "hash_verified"
    with pytest.raises(ValueError, match="SHA256"):
        validate_external(row, signature, "other", True)
    with pytest.raises(ValueError, match="model mismatch"):
        validate_external({**row, "model": "different"}, signature, "abc", True)
    row.pop("structure_sha256")
    with pytest.raises(ValueError, match="Missing original"):
        validate_external(row, signature, "abc", False)
    assert validate_external(row, signature, "abc", True) == "user_attested_unverified_binding"


def test_vacancy_parent_and_raw_energy():
    parent = Structure(Lattice.cubic(5), ["Ce", "O", "O"], [[0,0,0],[.25,.25,.25],[.75,.75,.75]])
    defect = parent.copy()
    defect.remove_sites([2])
    assert vacancy_count(parent, defect) == 1
    assert vacancy_count(parent, parent) == 0
    with pytest.raises(ValueError):
        vacancy_count(defect, parent)
    ref = {"references": {"Ce": {"E_per_atom_eV": -4}, "O2": {"E_per_molecule_eV": -10}}}
    assert elemental_energies(ref) == {"Ce": -4., "O": -5.}


def test_read_poscar_without_calculator(tmp_path):
    structure = Structure(Lattice.cubic(5), ["Ce", "O", "O"], [[0,0,0],[.25,.25,.25],[.75,.75,.75]])
    path = tmp_path / "POSCAR"
    structure.to(filename=str(path), fmt="poscar")
    loaded, energy = read_target(path, "", "-20.5")
    assert len(loaded) == 3 and energy == -20.5
    with pytest.raises(ValueError):
        read_target(path, "", "nan")


def test_read_saved_ase_energy(tmp_path):
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write
    atoms = Atoms("CeO2", positions=[[0,0,0],[1,1,1],[2,2,2]], cell=[5,5,5], pbc=True)
    atoms.calc = SinglePointCalculator(atoms, energy=-20.5)
    path = tmp_path / "test.traj"
    write(path, atoms)
    structure, energy = read_target(path, "", "")
    assert len(structure) == 3 and energy == -20.5
    with pytest.raises(ValueError, match="disagrees"):
        read_target(path, "", "-22")
