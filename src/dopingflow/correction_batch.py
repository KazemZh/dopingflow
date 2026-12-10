"""Independent energy corrections with optional missing-energy single points."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

from pymatgen.core import Composition, Structure
from dopingflow.corrections import (
    _validate_active_model_semantics,
    apply_energy_correction,
    backend_signature_from_reference,
    combine_feature_vectors,
    content_hash,
    evaluate_feature_vector,
    load_correction_model,
    model_directory,
    model_path,
    validate_applicability_compatibility,
    validate_backend_compatibility,
    validate_reference_energy_provenance,
)

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

FAMILIES = ("m0", "m1", "cce")
REFERENCE_FILE = Path("reference_structures/reference_energies.json")


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def _path(root: Path, value: str | Path) -> Path:
    return (root / Path(value).expanduser()).resolve()


def _sha(path: Path) -> str:
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _number(value: Any, label: str) -> float:
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"{label} must be finite")
    return x


def archive_fitted_models(root: Path, active_path: Path) -> None:
    """Archive only successful fits; never change the legacy active model."""
    ref = _json(root / REFERENCE_FILE)
    active = load_correction_model(active_path)
    if active.model_family not in FAMILIES:
        return
    signature = backend_signature_from_reference(ref, root=root)
    models = [active]
    # The M0/M1 fit may have produced another admitted candidate in the
    # same selection run. Never archive leftover candidates from older runs.
    if active.model_family in ("m0", "m1"):
        report_path = active_path.parent / "correction_model_selection.json"
        if report_path.is_file():
            report = _json(report_path)
            if content_hash(report) == (active.selection_metadata or {}).get("selection_report_hash"):
                for family, item in report.get("candidate_models", {}).items():
                    if family not in ("m0", "m1") or family == active.model_family:
                        continue
                    candidate = load_correction_model(active_path.parent / "candidate_models" / f"{family}.json")
                    if (candidate.fit_id == item.get("fit_id")
                            and candidate.selection_run_hash == active.selection_run_hash
                            and candidate.model_family == family):
                        models.append(candidate)
    for model in models:
        validate_backend_compatibility(model, signature)
        _validate_active_model_semantics(model)
        folder = model_directory(root, signature) / "batch_models" / model.model_family
        # Hash includes parameters and provenance, not just a user-supplied ID.
        digest = content_hash(model.to_dict())
        record = {"model": model.to_dict(), "reference_hash": content_hash(ref),
                  "model_hash": digest}
        snapshot = folder / f"{digest}.json"
        if not snapshot.exists():
            _write_json(snapshot, record)
        _write_json(folder / "latest.json", {"snapshot": snapshot.name})


def _load_batch_model(root: Path, ref: Mapping[str, Any], family: str,
                      explicit: str | None):
    signature = backend_signature_from_reference(ref, root=root)
    if explicit:
        path = _path(root, explicit)
        model = load_correction_model(path)
        # Explicit historical parameter files are user-selected, not claimed
        # to have an archived reference fingerprint.
        binding = "explicit_model_reference_fingerprint_unavailable"
    else:
        folder = model_directory(root, signature) / "batch_models" / family
        latest = folder / "latest.json"
        if latest.is_file():
            name = _json(latest)["snapshot"]
            if Path(name).name != name:
                raise ValueError("Invalid archived model pointer")
            path = folder / name
            record = _json(path)
            if record["reference_hash"] != content_hash(ref):
                raise ValueError("Archived model reference set changed; refit this family")
            if record["model_hash"] != content_hash(record["model"]):
                raise ValueError("Archived model parameters changed")
            from dopingflow.corrections import CorrectionModel, _validate_model_arrays
            model = CorrectionModel.from_dict(record["model"])
            _validate_model_arrays(model)
            if model.schema_version != 1:
                raise ValueError("Unsupported archived correction model schema")
            binding = "archived_reference_hash_verified"
        else:
            path = model_path(root, signature)
            model = load_correction_model(path)
            binding = "legacy_active_model_reference_fingerprint_unavailable"
    if model.model_family != family:
        raise ValueError(f"No fitted {family.upper()} model available (found {model.model_family}); fit it first")
    validate_backend_compatibility(model, signature)
    validate_applicability_compatibility(model)
    _validate_active_model_semantics(model)
    return model, {"path": str(path), "fit_id": model.fit_id, "binding": binding,
                   "model_hash": content_hash(model.to_dict()),
                   "terms": list(model.correction_terms),
                   "calibration_formulas": list(model.calibration_formulas),
                   **({"calibration_strategy": (model.selection_metadata or {}).get("calibration_strategy", "general"),
                       "warning": (model.selection_metadata or {}).get("warning")} if family in ("m0", "m1") else {})}


def read_target(path: Path, frame: str, supplied_energy: str, *, allow_missing: bool = False):
    """Read geometry and stored energy, or return None for an opted-in missing energy."""
    energy = supplied_energy
    if path.suffix.lower() in {".xyz", ".extxyz", ".traj"}:
        from ase.io import read
        from pymatgen.io.ase import AseAtomsAdaptor
        frames = read(str(path), index=":")
        if not frames:
            raise ValueError("Empty trajectory")
        if not frame and len(frames) != 1:
            raise ValueError("Multi-frame file requires a zero-based frame index")
        index = int(frame or "0")
        if index < 0 or index >= len(frames):
            raise ValueError("Frame index outside trajectory")
        atoms = frames[index]
        if not all(atoms.pbc):
            raise ValueError("Batch correction requires a periodic bulk structure")
        structure = AseAtomsAdaptor.get_structure(atoms)
        stored = atoms.info.get("energy")
        if atoms.calc is not None:
            stored = atoms.calc.results.get("energy", stored)
        if not energy:
            if stored is None and not allow_missing:
                raise ValueError("No stored total energy; provide energy_total_eV")
            energy = stored
        elif stored is not None and not math.isclose(float(energy), float(stored), abs_tol=1e-6, rel_tol=0):
            raise ValueError("Manifest energy disagrees with stored frame energy")
    else:
        if frame:
            raise ValueError("frame is only supported for ASE trajectory/XYZ files")
        structure = Structure.from_file(str(path))
    if not structure.is_ordered:
        raise ValueError("Disordered structures are not supported")
    if allow_missing and (energy is None or energy == ""):
        return structure, None
    return structure, _number(energy, "Total energy (eV)")


def validate_external(row: Mapping[str, Any], signature: Mapping[str, Any],
                      actual_sha: str, allow_unverified: bool) -> str:
    """Require the same Hamiltonian; the external optimizer may differ."""
    for key in ("backend", "model", "task", "backend_package", "backend_package_version",
                "model_checkpoint_sha256"):
        expected = signature.get(key)
        supplied = row.get(key)
        if expected in (None, "") and supplied in (None, ""):
            continue
        if str(supplied or "") != str(expected or ""):
            raise ValueError(f"External {key} mismatch or missing: expected {expected!r}, got {supplied!r}")
    stored = str(row.get("structure_sha256") or "").strip().lower()
    if stored and stored != actual_sha:
        raise ValueError("Structure SHA256 differs from the energy provenance")
    if not stored and not allow_unverified:
        raise ValueError("Missing original structure_sha256; explicitly permit unverified energy/geometry binding to adopt it")
    return "hash_verified" if stored else "user_attested_unverified_binding"


def elemental_energies(ref: Mapping[str, Any]) -> dict[str, float]:
    result = {}
    for name, entry in ref.get("references", {}).items():
        if not isinstance(entry, Mapping):
            continue
        try:
            comp = Composition(name)
        except Exception:
            continue
        if len(comp.elements) != 1:
            continue
        symbol = comp.elements[0].symbol
        if "E_per_atom_eV" in entry:
            value = entry["E_per_atom_eV"]
        elif "E_per_molecule_eV" in entry:
            value = float(entry["E_per_molecule_eV"]) / comp.num_atoms
        elif "E_total_eV" in entry and entry.get("n_atoms"):
            value = float(entry["E_total_eV"]) / float(entry["n_atoms"])
        else:
            continue
        value = _number(value, f"Elemental energy {name}")
        if symbol in result and not math.isclose(result[symbol], value, rel_tol=0, abs_tol=1e-8):
            raise ValueError(f"Ambiguous elemental references for {symbol}")
        result[symbol] = value
    return result


def vacancy_count(parent: Structure, defect: Structure) -> int:
    p, d = parent.composition.get_el_amt_dict(), defect.composition.get_el_amt_dict()
    if {k: v for k, v in p.items() if k != "O"} != {k: v for k, v in d.items() if k != "O"}:
        raise ValueError("Vacancy parent and defect must have identical non-oxygen counts")
    n = p.get("O", 0) - d.get("O", 0)
    if n < 0 or not float(n).is_integer() or not p.get("O"):
        raise ValueError("Vacancy parent must contain at least as many oxygen atoms")
    return int(n)


def correction_application(model, structure: Structure, states_path: Path | None):
    if (model.selection_metadata or {}).get("calibration_strategy") == "system_specific":
        counts = structure.composition.get_el_amt_dict()
        if "O" not in counts or set(counts) - {"O"} != set(model.target_elements):
            raise ValueError("Target chemistry outside system-specific fitted oxide scope")
    if model.model_family == "cce":
        from dopingflow.cce import _site_states
        structure = structure.copy()
        states = _json(states_path) if states_path else _site_states(structure, model.correction_terms)
        if not isinstance(states, (tuple, list)) or len(states) != len(structure):
            raise ValueError("Oxidation state JSON must contain one number per atomic site")
        states = [_number(v, "Oxidation state") for v in states]
        if not math.isclose(sum(states), 0.0, abs_tol=1e-6):
            raise ValueError("CCE requires charge-neutral formal oxidation states")
        structure.add_oxidation_state_by_site(states)
    return apply_energy_correction(model, structure.composition.element_composition, structure=structure)


STRUCTURE_SUFFIXES = {".vasp", ".poscar", ".cif", ".xyz", ".extxyz", ".traj"}


def discover_directory_targets(directory: Path, *, allow_missing_energy: bool = False) -> list[dict[str, Any]]:
    """One structure per file, optional matching scalar energy / metadata file.

    A plain energy file holds exactly one finite number in eV per whole cell.
    Never infer a number from an arbitrary calculation log.
    """
    if not directory.is_dir():
        raise FileNotFoundError(f"Structures directory not found: {directory}")
    structures = sorted(p for p in directory.iterdir() if p.is_file() and
                        (p.name.upper() == "POSCAR" or p.suffix.lower() in STRUCTURE_SUFFIXES))
    if not structures:
        raise ValueError(f"No supported structure files in {directory}")
    rows = []
    stems = [p.stem for p in structures]
    for path in structures:
        sid = path.stem
        row = {"structure_id": sid if stems.count(sid) == 1 else path.name,
               "structure_path": str(path.resolve()), "energy_total_eV": ""}
        rows.append(row)
        try:
            # Accept both CeO2.energy and CeO2.vasp.energy (also .txt).
            candidates = set()
            for base in (path.stem, path.name):
                for suffix in (".energy", ".txt", ".energy.txt", ".energy.json"):
                    candidate = directory / (base + suffix)
                    if candidate.is_file():
                        candidates.add(candidate)
            if len(candidates) > 1:
                raise ValueError("Multiple matching energy files: " + ", ".join(sorted(p.name for p in candidates)))
            if candidates:
                energy_path = next(iter(candidates))
                if stems.count(sid) > 1 and energy_path.name.startswith(sid + ".") and not energy_path.name.startswith(path.name + "."):
                    raise ValueError("Ambiguous shared basename; use the full structure filename for each energy file")
                sha = _sha(energy_path)
                if energy_path.name.endswith(".energy.json"):
                    data = _json(energy_path)
                    if not isinstance(data, dict):
                        raise ValueError("Energy JSON must be an object")
                    row["energy_total_eV"] = str(_number(data["energy_total_eV"], "Total energy"))
                    for key in ("structure_sha256", "backend", "model", "task", "backend_package",
                                "backend_package_version", "model_checkpoint_sha256", "frame"):
                        if data.get(key) is not None:
                            row[key] = str(data[key])
                else:
                    value = energy_path.read_text(encoding="utf-8-sig").strip()
                    row["energy_total_eV"] = str(_number(value, "Total energy"))
                if _sha(energy_path) != sha:
                    raise ValueError("Energy file changed while being read")
                row.update(energy_source=str(energy_path.resolve()), energy_source_sha256=sha)
            elif path.suffix.lower() not in {".xyz", ".extxyz", ".traj"}:
                if not allow_missing_energy:
                    raise ValueError(f"Missing energy file; expected {sid}.energy or {sid}.txt")
                row["needs_spc"] = True
            states = directory / (path.stem + ".oxidation_states.json")
            if states.is_file():
                if stems.count(sid) > 1:
                    raise ValueError("Ambiguous oxidation state file for shared basename")
                row["oxidation_states_path"] = str(states.resolve())
        except Exception as exc:
            row["import_error"] = str(exc)
    return rows


def run_corrections_apply(raw: Mapping[str, Any], root: Path) -> Path:
    cfg = raw.get("energy_correction_batch", {})
    directory_mode = bool(cfg.get("structures_dir"))
    if not directory_mode and not cfg.get("manifest"):
        raise ValueError("[energy_correction_batch].structures_dir or manifest is required")
    methods = tuple(str(x).lower() for x in cfg.get("methods", FAMILIES))
    if not methods or len(set(methods)) != len(methods) or any(x not in FAMILIES for x in methods):
        raise ValueError("methods must be a nonempty unique list of m0, m1, cce")
    root = root.resolve()
    manifest = None if directory_mode else _path(root, cfg["manifest"])
    source_dir = _path(root, cfg["structures_dir"]) if directory_mode else manifest.parent
    out = _path(root, cfg.get("output_dir", "energy_correction_batch"))
    ref = _json(root / REFERENCE_FILE)
    validate_reference_energy_provenance(ref)
    signature = backend_signature_from_reference(ref, root=root)
    elements = elemental_energies(ref)
    delta_mu = _number(cfg.get("delta_mu_O_eV", 0.0), "Physical oxygen chemical potential shift")
    mu_o = elements.get("O")
    if mu_o is not None:
        mu_o += delta_mu
    allow = bool(cfg.get("allow_unverified_energy_binding", False))
    defaults = cfg.get("provenance", {})
    calculate_missing = bool(cfg.get("calculate_missing_energies", False))
    spc = None
    models, model_info = {}, {}
    automatic = bool(cfg.get("auto_calibrate", False))
    for family in methods:
        if automatic and not cfg.get("model_paths", {}).get(family):
            continue
        try:
            models[family], model_info[family] = _load_batch_model(
                root, ref, family, cfg.get("model_paths", {}).get(family))
        except Exception as exc:
            model_info[family] = {"error": str(exc)}
    manifest_sha = _sha(manifest) if manifest else None
    if directory_mode:
        entries = discover_directory_targets(source_dir, allow_missing_energy=calculate_missing)
    else:
        with manifest.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if not {"structure_id", "structure_path"}.issubset(reader.fieldnames or []):
                raise ValueError("Manifest requires structure_id and structure_path")
            entries = list(reader)
    ids = [str(row.get("structure_id") or "").strip() for row in entries]
    if not ids or any(not x for x in ids) or len(set(ids)) != len(ids):
        raise ValueError("Manifest must contain nonempty unique structure IDs")
    targets, rows = {}, {}
    for sid, row in zip(ids, entries):
        result = {"structure_id": sid, "structure_path": row.get("structure_path"),
                  "frame": row.get("frame") or "", "status": "ok"}
        rows[sid] = result
        try:
            if row.get("import_error"):
                raise ValueError(row["import_error"])
            if row.get("energy_source"):
                result.update(energy_source=row["energy_source"], energy_source_sha256=row["energy_source_sha256"])
                if _sha(Path(row["energy_source"])) != row["energy_source_sha256"]:
                    raise ValueError("Energy file changed after directory discovery")
            path = _path(source_dir, row["structure_path"])
            sha = _sha(path)
            metadata = dict(defaults)
            metadata.update({k: v for k, v in row.items() if v not in (None, "")})
            structure, energy = read_target(path, row.get("frame") or "", row.get("energy_total_eV") or "", allow_missing=calculate_missing)
            if energy is None:
                # Only absent energies reach SPC; malformed or contradictory
                # supplied energies remain explicit errors.
                if spc is None:
                    from dopingflow.correction_batch_spc import ReferenceSinglePoints
                    spc = ReferenceSinglePoints(root, out, signature, cfg)
                energy, spc_info = spc.evaluate(structure, sha, row.get("frame") or "")
                binding = "calculated_same_reference_backend"
                result.update(energy_origin="single_point", **spc_info)
            else:
                binding = validate_external(metadata, signature, sha, allow)
                result["energy_origin"] = "imported"
            if _sha(path) != sha:
                raise ValueError("Input file changed while being read")
            counts = structure.composition.get_el_amt_dict()
            n_atoms = len(structure)
            parent = (row.get("parent_id") or ("" if cfg.get("auto_match_parents",False) else cfg.get("parent_id")) or "").strip()
            result["series_id"] = str(row.get("series_id") or "").strip()
            result["parent_assignment_source"] = "manifest" if row.get("parent_id") else "global" if parent else "none"
            states = row.get("oxidation_states_path") or ""
            states_path = _path(source_dir, states) if states else None
            n_cations = sum(v for k, v in counts.items() if k != "O")
            result.update(structure_path=str(path), structure_sha256=sha, provenance=binding,
                          formula=structure.composition.reduced_formula, n_atoms=n_atoms,
                          n_oxygen=counts.get("O", 0), parent_id=parent,
                          composition=json.dumps(counts, sort_keys=True), n_cations=n_cations,
                          energy_raw_eV=energy, energy_raw_eV_per_atom=energy/n_atoms)
            missing = sorted(set(counts) - set(elements))
            if missing:
                result["formation_status"] = "missing_elemental_references:" + ",".join(missing)
            else:
                h = energy - sum(elements[k] * v for k, v in counts.items())
                result.update(formation_status="ok", formation_raw_eV=h,
                              formation_raw_eV_per_atom=h/n_atoms)
                if n_cations:
                    result["formation_raw_eV_per_cation"] = h/n_cations
            targets[sid] = (structure, energy, states_path)
        except Exception as exc:
            result.update(status="error", error=str(exc))
    if cfg.get("auto_match_parents",False):
        from dopingflow.corrected_vacancy_isotherm import matching_parent_ids
        for sid,pid in matching_parent_ids(list(rows.values())).items():
            if rows[sid]["parent_assignment_source"]!="manifest":
                rows[sid].update(parent_id=pid,parent_assignment_source="named_series")
    automatic_models, decorated = {}, {}
    if automatic:
        from dopingflow.correction_batch_auto import prepare_automatic_models
        automatic_models, auto_info, decorated = prepare_automatic_models(raw, root, ref, signature, methods, targets, rows)
        model_info.update(auto_info)
    selected_models = {}
    applications = {}
    for sid, (structure, energy, states) in targets.items():
        result = rows[sid]
        for family in methods:
            prefix = family + "_"
            model = automatic_models.get((sid, family), models.get(family))
            if model is None:
                result[prefix+"status"] = "unavailable"
                result[prefix+"error"] = result.get(prefix+"calibration_error") or model_info.get(family, {}).get("error") or "No supported calibration model"
                continue
            try:
                if family == "m1":
                    cations = set(structure.composition.get_el_amt_dict()) - {"O"}
                    supported = set(model.target_elements)
                    if supported and not cations <= supported:
                        raise ValueError("Target chemistry outside fitted M1 scope")
                app = correction_application(model, decorated.get(sid, structure) if family == "cce" else structure, states)
                selected_models[sid, family] = model
                if (model.selection_metadata or {}).get("calibration_strategy") == "system_specific":
                    result[prefix+"calibration_strategy"] = "system_specific"
                    result[prefix+"calibration_warning"] = (model.selection_metadata or {}).get("warning")
                if family == "cce":
                    result["cce_oxidation_state_source"] = str(states) if states else "automatic_or_structure_decorated"
                    if states:
                        result["cce_oxidation_states_sha256"] = _sha(states)
                applications[sid, family] = app
                c = app.correction_eV
                result.update({prefix+"status": "ok", prefix+"fit_id": model.fit_id,
                               prefix+"correction_eV": c,
                               prefix+"uncertainty_eV": app.uncertainty_eV,
                               prefix+"features": json.dumps(dict(zip(model.correction_terms, app.feature_vector))),
                               prefix+"energy_eV": energy+c,
                               prefix+"energy_eV_per_atom": (energy+c)/len(structure)})
                if result.get("formation_status") == "ok":
                    h = result["formation_raw_eV"] + c
                    result.update({prefix+"formation_eV": h,
                                   prefix+"formation_eV_per_atom": h/len(structure)})
                    if result["n_cations"]:
                        result[prefix+"formation_eV_per_cation"] = h/result["n_cations"]
            except Exception as exc:
                result.update({prefix+"status": "error", prefix+"error": str(exc)})
    for sid, (structure, energy, _) in targets.items():
        result = rows[sid]
        parent = result["parent_id"]
        if not parent:
            continue
        try:
            if parent not in targets:
                raise ValueError("Parent ID missing or invalid")
            pstruct, penergy, _ = targets[parent]
            n = vacancy_count(pstruct, structure)
            if mu_o is None:
                raise ValueError("Missing elemental oxygen reference")
            raw_v = energy - penergy + n*mu_o
            result.update(vacancy_status="ok", n_vacancies=n, vacancy_raw_eV=raw_v)
            if n:
                result["vacancy_raw_eV_per_vacancy"] = raw_v/n
            for family in methods:
                if (sid, family) not in applications:
                    result[family+"_vacancy_status"] = "missing_target_correction"
                    continue
                model = selected_models[sid, family]
                try:
                    if (parent, family) in applications and selected_models[parent, family].fit_id == model.fit_id:
                        parent_app = applications[parent, family]
                    else:
                        parent_app = correction_application(model, decorated.get(parent, pstruct) if family == "cce" else pstruct, targets[parent][2])
                except Exception as exc:
                    result[family+"_vacancy_status"] = "missing_compatible_parent_correction"
                    result[family+"_vacancy_error"] = str(exc)
                    continue
                vector = combine_feature_vectors(model.correction_terms, (
                    (1.0, applications[sid, family].feature_vector),
                    (-1.0, parent_app.feature_vector)))
                reaction = evaluate_feature_vector(model, vector)
                result.update({family+"_vacancy_status": "ok",
                               family+"_vacancy_eV": raw_v+reaction.correction_eV,
                               family+"_vacancy_fit_id": model.fit_id,
                               family+"_vacancy_correction_eV": reaction.correction_eV,
                               family+"_vacancy_uncertainty_eV": reaction.uncertainty_eV})
                if n:
                    result[family+"_vacancy_eV_per_vacancy"] = (raw_v+reaction.correction_eV)/n
        except Exception as exc:
            result.update(vacancy_status="error", vacancy_error=str(exc))
    if manifest and _sha(manifest) != manifest_sha:
        raise ValueError("Manifest changed during batch processing")
    output_rows = list(rows.values())
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "corrected_energies.csv"
    fieldnames = list(dict.fromkeys(k for row in output_rows for k in row))
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)
    report_path = out / "corrected_energies.json"
    _write_json(report_path, {
        "reference_hash": content_hash(ref), "manifest_sha256": manifest_sha,
        "structures_dir": str(source_dir) if directory_mode else None,
        "directory_input_hash": content_hash(entries) if directory_mode else None,
        "backend_signature": signature, "models": model_info,
        "calculate_missing_energies": calculate_missing,
        "composition_calibration_strategy": cfg.get("composition_calibration_strategy", "general"),
        "elemental_energies_eV_per_atom": elements, "mu_O_eV": mu_o,
        "delta_mu_O_eV": delta_mu, "rows": output_rows,
        "uncertainty_scope": "fitted parameter covariance only",
        "formation_convention": "raw elemental references; empirical 298 K formation enthalpy estimate",
        "isotherm_calibration_inputs": {"experimental_source": cfg.get("experimental_source", raw.get("energy_correction", {}).get("experimental_source", "kingsbury")),
            "experimental_data": cfg.get("experimental_data") or raw.get("energy_correction", {}).get("experimental_data")},
    })
    settings = cfg.get("isotherm", {})
    if settings.get("enabled", False):
        from dopingflow.corrected_vacancy_isotherm import generate_corrected_isotherm
        options = dict(settings)
        options.setdefault("parent_id", "" if cfg.get("auto_match_parents",False) else cfg.get("parent_id", ""))
        if options.get("all_series",False):
            from dopingflow.corrected_vacancy_isotherm import generate_all_corrected_isotherms
            generate_all_corrected_isotherms(report_path,root,options,_json(report_path)["isotherm_calibration_inputs"])
        else:
            generate_corrected_isotherm(report_path, root, options, _json(report_path)["isotherm_calibration_inputs"])
    return csv_path


def run_corrections_apply_from_toml(config_path: Path) -> Path:
    raw = tomllib.loads(config_path.read_text(encoding="utf-8"))
    return run_corrections_apply(raw, config_path.resolve().parent)
