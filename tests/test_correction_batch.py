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


@pytest.mark.parametrize("directory_mode", [False, True])
def test_ceria_batch_three_families_and_reaction_covariance(tmp_path, monkeypatch, directory_mode):
    import csv
    import json
    from dopingflow import correction_batch as batch
    from dopingflow.corrections import CorrectionModel

    parent = Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(5.41), ["Ce", "O"],
        [[0, 0, 0], [.25, .25, .25]])
    defect = parent.copy()
    defect.remove_sites([next(i for i, site in enumerate(defect) if site.specie.symbol == "O")])
    for name, structure in (("parent", parent), ("defect", defect)):
        structure.to(filename=str(tmp_path / f"{name}.vasp"), fmt="poscar")
    defect = Structure.from_file(str(tmp_path / "defect.vasp"))
    # One oxygen vacancy -> two reduced Ce ions. Formal labels are supplied
    # explicitly; this test does not assert that bond valence localizes charge.
    states = []
    reduced = 0
    for site in defect:
        if site.specie.symbol == "O":
            states.append(-2)
        elif reduced < 2:
            states.append(3)
            reduced += 1
        else:
            states.append(4)
    (tmp_path / "states.json").write_text(json.dumps(states))

    reference = tmp_path / batch.REFERENCE_FILE
    reference.parent.mkdir()
    reference.write_text(json.dumps({"references": {
        "Ce": {"E_per_atom_eV": -4}, "O2": {"E_per_molecule_eV": -10}
    }}))
    signature = {"backend": "mace", "model": "small",
                 "backend_package": "mace-torch", "backend_package_version": "test"}
    monkeypatch.setattr(batch, "validate_reference_energy_provenance", lambda ref: None)
    monkeypatch.setattr(batch, "backend_signature_from_reference", lambda ref, **kwargs: signature)

    def model(family, terms, coefficients):
        n = len(terms)
        return CorrectionModel(
            schema_version=1, method="synthetic", fit_id=family,
            backend_signature=signature, correction_terms=terms,
            coefficients_eV_per_term=coefficients,
            covariance_eV2=tuple(tuple(.04 if i == j else 0. for j in range(n)) for i in range(n)),
            coefficient_uncertainties_eV_per_term=(.2,)*n,
            experimental_dataset="synthetic", experimental_dataset_version="1",
            fit_input_hash="test", units={}, calibration_formulas=(), fit_metrics={},
            model_family=family, target_elements=("Ce",),
        )

    models = {
        "m0": model("m0", ("oxide",), (-.2,)),
        "m1": model("m1", ("oxide", "oxide_cation:Ce"), (-.3, .25)),
        "cce": model("cce", ("bond:Ce3+", "bond:Ce4+"), (-.1, -.2)),
    }
    monkeypatch.setattr(batch, "_load_batch_model",
                        lambda root, ref, family, explicit: (models[family], {"fit_id": family}))
    manifest = tmp_path / "energies.csv"
    manifest.write_text(
        "structure_id,structure_path,energy_total_eV,parent_id,oxidation_states_path\n"
        "parent,parent.vasp,-100,parent,\n"
        "defect,defect.vasp,-93,parent,states.json\n"
        "invalid,missing.vasp,-10,parent,\n")
    source = {"manifest": "energies.csv"}
    if directory_mode:
        (tmp_path / "parent.energy").write_text("-100")
        (tmp_path / "defect.energy").write_text("-93")
        (tmp_path / "defect.oxidation_states.json").write_text(json.dumps(states))
        (tmp_path / "invalid.vasp").write_text("invalid geometry")
        source = {"structures_dir": ".", "parent_id": "parent"}
    output = batch.run_corrections_apply({"energy_correction_batch": {
        **source, "provenance": signature,
        "allow_unverified_energy_binding": True,
        "isotherm": {"enabled": True, "parent_id": "parent", "include_o2": False, "pressure_points": 5},
    }}, tmp_path)
    isotherm = json.loads((output.parent / "corrected_x_vs_pO2.json").read_text())
    assert isotherm["status"] == "ok", isotherm.get("error")
    assert all(isotherm["methods"][m]["status"] == "ok" for m in ("raw", "m0", "m1", "cce"))
    assert isotherm["excluded_ids"] == ["invalid"]
    assert len(isotherm["rows"]) == 5
    rows = json.loads(output.with_suffix(".json").read_text())["rows"]
    by_id = {row["structure_id"]: row for row in rows}
    p, d, bad = (by_id[name] for name in ("parent", "defect", "invalid"))
    assert d["n_vacancies"] == 1
    assert d["vacancy_raw_eV"] == pytest.approx(2)
    assert d["m0_vacancy_eV"] == pytest.approx(2.2)
    assert d["m1_vacancy_eV"] == pytest.approx(2.3)
    assert d["m1_vacancy_uncertainty_eV"] == pytest.approx(.2)
    assert d["m1_formation_eV"] == pytest.approx(d["formation_raw_eV"] + 7*(-.3) + 4*.25)
    assert d["cce_status"] == "ok", d.get("cce_error")
    assert d["cce_vacancy_eV"] == pytest.approx(
        2 + d["cce_correction_eV"] - p["cce_correction_eV"])
    assert p["cce_vacancy_eV"] == 0
    assert bad["status"] == "error"
    with output.open() as handle:
        assert len(list(csv.DictReader(handle))) == 3


def test_directory_matching_energy_files(tmp_path):
    import json
    from dopingflow.correction_batch import discover_directory_targets

    for name in ("Ce32O64.vasp", "Ce32O63.POSCAR", "missing.cif", "bad.vasp", "ambiguous.vasp", "stored.extxyz"):
        (tmp_path / name).write_text("geometry")
    (tmp_path / "Ce32O64.energy").write_text("-1500.0\n")
    (tmp_path / "Ce32O63.POSCAR.txt").write_text("-1490.5")
    (tmp_path / "Ce32O63.oxidation_states.json").write_text("[]")
    (tmp_path / "bad.energy").write_text("not a number")
    (tmp_path / "ambiguous.energy").write_text("-1")
    (tmp_path / "ambiguous.txt").write_text("-2")
    rows = {r["structure_id"]: r for r in discover_directory_targets(tmp_path)}
    assert rows["Ce32O64"]["energy_total_eV"] == "-1500.0"
    assert rows["Ce32O63"]["energy_total_eV"] == "-1490.5"
    assert rows["Ce32O63"]["oxidation_states_path"].endswith(".json")
    assert rows["Ce32O64"]["energy_source_sha256"]
    assert "Missing energy" in rows["missing"]["import_error"]
    assert "import_error" in rows["bad"]
    assert "Multiple" in rows["ambiguous"]["import_error"]
    assert rows["stored"]["energy_total_eV"] == ""
    assert "import_error" not in rows["stored"]


def test_directory_json_provenance(tmp_path):
    import json
    from dopingflow.correction_batch import discover_directory_targets
    (tmp_path / "ceria.vasp").write_text("geometry")
    (tmp_path / "ceria.energy.json").write_text(json.dumps({
        "energy_total_eV": -123.4, "model": "mh-1", "task": "matpes_r2scan",
        "structure_sha256": "original-hash",
    }))
    row = discover_directory_targets(tmp_path)[0]
    assert row["energy_total_eV"] == "-123.4"
    assert row["model"] == "mh-1"
    assert row["task"] == "matpes_r2scan"
    assert row["structure_sha256"] == "original-hash"


def test_auto_calibration_mixed_chemistry_isolates_missing_coverage(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from dopingflow import correction_batch_auto as auto
    from pymatgen.core import Lattice, Structure

    ceria = Structure(Lattice.cubic(5), ["Ce", "O", "O"], [[0,0,0],[.25,.25,.25],[.75,.75,.75]])
    titania = Structure(Lattice.cubic(5), ["Ti", "O", "O"], [[0,0,0],[.25,.25,.25],[.75,.75,.75]])
    ref = {"host": {"name": "CeO2"}, "references": {"Ce2O3": {}}}
    targets = {"ceria": (ceria, -20, None), "titania": (titania, -20, None)}
    rows = {key: {} for key in targets}
    calls = []

    def fit_scope(raw, root, ref, signature, family, elements, states=()):
        calls.append((family, elements, states))
        if family != "cce":
            raise ValueError("Insufficient independent oxide formulas")
        if "Ti" in elements:
            raise ValueError("Missing Ti4+ reference")
        return {"cce": (SimpleNamespace(fit_id="ceria"), {"fit_id": "ceria"})}

    monkeypatch.setattr(auto, "fit_scope", fit_scope)
    selected, info, decorated = auto.prepare_automatic_models(
        {}, tmp_path, ref, {}, ("m0", "m1", "cce"), targets, rows)
    assert selected["ceria", "cce"].fit_id == "ceria"
    assert ("titania", "cce") not in selected
    assert "Missing Ti4+" in rows["titania"]["cce_calibration_error"]
    assert rows["ceria"]["cce_required_states"] == "Ce4+"
    assert "error" in info["m0"] and "error" in info["m1"]
    assert len(calls) == 3


def test_auto_cce_formal_state_detection(tmp_path):
    import json
    from dopingflow.correction_batch_auto import infer_target_states
    from pymatgen.core import Lattice, Structure

    structure = Structure(Lattice.cubic(5), ["Ce", "Ce", "O", "O", "O"],
                          [[0,0,0],[.5,.5,.5],[.25,.25,.25],[.75,.75,.75],[.5,0,0]])
    labels = tmp_path / "states.json"
    labels.write_text(json.dumps([3,3,-2,-2,-2]))
    decorated, states = infer_target_states(structure, labels, {})
    assert states == ("Ce3+",)
    assert decorated[0].specie.oxi_state == 3
    labels.write_text(json.dumps([4,3,-2,-2,-2]))
    with pytest.raises(ValueError, match="charge-neutral"):
        infer_target_states(structure, labels, {})


def test_missing_energy_spc_only_and_cache(tmp_path, monkeypatch):
    import json
    from ase.calculators.calculator import Calculator, all_changes
    from dopingflow import correction_batch as batch
    from dopingflow import correction_batch_spc as spc_module
    from dopingflow.corrections import CorrectionModel

    structure = Structure.from_spacegroup("Fm-3m", Lattice.cubic(5.41),
                                          ["Ce", "O"], [[0,0,0],[.25,.25,.25]])
    directory = tmp_path / "external"
    directory.mkdir()
    for name in ("supplied", "missing", "invalid"):
        structure.to(filename=str(directory / f"{name}.vasp"), fmt="poscar")
    (directory / "supplied.energy").write_text("-90")
    (directory / "invalid.energy").write_text("bad")
    ref = tmp_path / batch.REFERENCE_FILE
    ref.parent.mkdir()
    ref.write_text(json.dumps({"references": {"Ce": {"E_per_atom_eV": -4},
                                               "O2": {"E_per_molecule_eV": -10}}}))
    signature = {"backend": "mace", "model": "mh-1", "task": "matpes_r2scan",
                 "backend_package": "mace-torch", "backend_package_version": "test"}
    monkeypatch.setattr(batch, "validate_reference_energy_provenance", lambda ref: None)
    monkeypatch.setattr(batch, "backend_signature_from_reference", lambda ref, **kwargs: signature)
    monkeypatch.setattr(batch, "_load_batch_model", lambda *a: (_ for _ in ()).throw(ValueError("no fit")))
    monkeypatch.setattr(spc_module, "backend_runtime_provenance",
                        lambda *a, **k: {"backend_package": "mace-torch", "backend_package_version": "test"})
    calls = []
    class FakeCalculator(Calculator):
        implemented_properties = ["energy"]
        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            calls.append(atoms.positions.copy())
            self.results["energy"] = -100.
    monkeypatch.setattr(spc_module.ReferenceSinglePoints, "_build", lambda self: FakeCalculator())
    cfg = {"energy_correction_batch": {"structures_dir": "external",
           "methods": ["m0"], "provenance": signature,
           "allow_unverified_energy_binding": True, "calculate_missing_energies": True}}
    for repeat in (False, True):
        output = batch.run_corrections_apply(cfg, tmp_path)
        rows = {r["structure_id"]: r for r in json.loads(output.with_suffix(".json").read_text())["rows"]}
        assert rows["supplied"]["energy_raw_eV"] == -90
        assert rows["supplied"]["energy_origin"] == "imported"
        assert rows["missing"]["energy_raw_eV"] == -100
        assert rows["missing"]["energy_origin"] == "single_point"
        assert rows["missing"]["spc_reused"] is repeat
        assert rows["invalid"]["status"] == "error"
        assert len(calls) == 1
    assert not (directory / "missing.energy").exists()


def test_spc_rejects_runtime_version_mismatch(tmp_path, monkeypatch):
    from dopingflow import correction_batch_spc as spc
    signature = {"backend": "mace", "model": "mh-1", "backend_package": "mace-torch",
                 "backend_package_version": "reference-version"}
    monkeypatch.setattr(spc, "backend_runtime_provenance", lambda *a, **k: {
        "backend_package": "mace-torch", "backend_package_version": "other-version"})
    calc = spc.ReferenceSinglePoints(tmp_path, tmp_path, signature, {})
    with pytest.raises(ValueError, match="backend_package_version mismatch"):
        calc._runtime()


def test_system_specific_batch_fits_separately_and_isolates_failures(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from dopingflow import correction_batch_auto as auto
    from pymatgen.core import Lattice, Structure
    def oxide(cation):
        return Structure(Lattice.cubic(5), [cation, "O", "O"], [[0,0,0],[.25,.25,.25],[.75,.75,.75]])
    targets = {"ceria": (oxide("Ce"), -20, None), "titania": (oxide("Ti"), -20, None)}
    rows = {key: {} for key in targets}
    calls = []
    def fit_scope(raw, root, ref, signature, family, elements, states=()):
        calls.append((family, elements))
        if family == "m1" and elements == ("Ti",):
            raise ValueError("rank deficient")
        return {family: (SimpleNamespace(fit_id=family + elements[0]), {"fit_id": family + elements[0]})}
    monkeypatch.setattr(auto, "fit_scope", fit_scope)
    selected, info, _ = auto.prepare_automatic_models(
        {"energy_correction_batch": {"composition_calibration_strategy": "system_specific"}},
        tmp_path, {}, {}, ("m0", "m1"), targets, rows)
    assert set(calls) == {("m0", ("Ce",)), ("m0", ("Ti",)), ("m1", ("Ce",)), ("m1", ("Ti",))}
    assert selected["ceria", "m1"].fit_id == "m1Ce"
    assert selected["titania", "m0"].fit_id == "m0Ti"
    assert ("titania", "m1") not in selected
    assert rows["titania"]["m1_calibration_error"] == "rank deficient"
    assert info["m1"]["scopes"]["Ti"]["error"] == "rank deficient"


def test_system_specific_batch_model_rejects_outside_chemistry():
    from types import SimpleNamespace
    from dopingflow.correction_batch import correction_application
    from pymatgen.core import Lattice, Structure
    model = SimpleNamespace(model_family="m0", target_elements=("Ce",),
                            selection_metadata={"calibration_strategy": "system_specific"})
    titania = Structure(Lattice.cubic(5), ["Ti", "O", "O"], [[0,0,0],[.25,.25,.25],[.75,.75,.75]])
    with pytest.raises(ValueError, match="outside system-specific"):
        correction_application(model, titania, None)
