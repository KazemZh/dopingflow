"""Select existing refs-build calculations for CCE calibration."""

from pathlib import Path

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Composition, Structure

from dopingflow.calibration_expansion import fetch_optimade_structure
from dopingflow.phase_structure_fallback import phase_matches_structure
from dopingflow.refs import _file_sha256


def _state_formulas(term, experimental):
    state = term.removeprefix("bond:").removesuffix("+")
    element = state.rstrip("0123456789")
    valence = int(state[len(element):])
    formulas = set()
    for record in experimental:
        comp = Composition(record.reduced_formula)
        if len(comp) == 2 and element in comp and "O" in comp and 2 * comp["O"] == valence * comp[element]:
            formulas.add(record.reduced_formula)
    return sorted(formulas)


def require_coverage(config, experimental, accepted, rejected):
    """Report all unsupported states after phase and quality filtering."""
    if config.model_family != "cce" or config.calibration_selection not in {"directory", "references"}:
        return
    matrix = np.array([item["vector"] for item in accepted])
    gaps = []
    for i, term in enumerate(config.correction_terms):
        if len(matrix) and matrix[:, i].any():
            continue
        formulas = _state_formulas(term, experimental)
        if formulas:
            details = [f"{r['formula']} ({r['reason']})" for r in rejected if r["formula"] in formulas]
            message = ("Check the measured phase and add a matching structure under [references], "
                       "then rerun refs-build and corrections-fit. Candidates: " + ", ".join(formulas))
            if config.calibration_selection == "directory":
                message = f"Add a phase-matched structure to {config.calibration_dir} and rerun corrections-fit. Candidates: " + ", ".join(formulas)
            if details:
                message += ". Details: " + ", ".join(details)
        else:
            message = ("No matching single-valence binary measurement found. Supply a phase-specific "
                       "298 K enthalpy via kingsbury+custom and its matching reference structure.")
        gaps.append(f"{term[5:]}: {message}")
    if gaps:
        raise ValueError("CCE calibration is missing reference coverage:\n" + "\n".join(gaps))
    if np.linalg.matrix_rank(matrix) < len(config.correction_terms):
        raise ValueError("CCE reference bond counts are linearly dependent. Add independent "
                         "phase-matched binary references for " + ", ".join(config.correction_terms))


def select_references(data, experimental, config, signature, output_dir, *, scope_elements=None):
    from dopingflow.correction_calibration import _automatic_manifest_record, _generic_phase
    from dopingflow.corrections import content_hash

    host = data["host"]
    inventory = [(host.get("name"), host, "relaxed_unit_poscar", "E_unit_total_eV")]
    inventory.extend((name, entry, "relaxed_poscar", "E_total_eV")
                     for name, entry in data["references"].items() if entry.get("type") == "oxide")
    selected, rejected = [], []
    matcher = StructureMatcher(ltol=0.1, stol=0.2, angle_tol=5, attempt_supercell=True)
    endpoint = config.optimade_base_url.rstrip("/")
    if not endpoint.endswith("/structures"):
        endpoint += "/structures"
    elements = {term[5:].rstrip("0123456789+") for term in config.correction_terms} if config.model_family == "cce" else None
    seen = set()
    for name, entry, path_key, energy_key in inventory:
        if not name or energy_key not in entry:
            continue
        formula = Composition(name).reduced_formula
        if scope_elements is not None:
            cations = set(Composition(formula).get_el_amt_dict()) - {"O"}
            if not cations or not cations <= set(scope_elements):
                rejected.append(dict(formula=formula, reason="outside_system_specific_scope"))
                continue
        if formula in seen:
            continue
        if elements is not None and not elements.intersection(Composition(formula).get_el_amt_dict()):
            continue
        records = [r for r in experimental if r.reduced_formula == formula]
        if not records or len(Composition(formula)) != 2 or "O" not in Composition(formula):
            continue
        source = Path(entry.get("source_poscar") or "")
        path = Path(entry[path_key])
        if (entry.get("relaxation_signature") != signature or not source.is_file()
                or _file_sha256(source) != entry.get("source_sha256")):
            rejected.append(dict(formula=formula, reason="stale reference provenance; rerun refs-build"))
            continue
        initial, relaxed = (Structure.from_file(str(p)) for p in (source, path))
        if relaxed.composition.reduced_formula != formula or not matcher.fit(initial, relaxed):
            rejected.append(dict(formula=formula, reason="reference composition or relaxed phase changed"))
            continue
        matches = []
        for record in records:
            if _generic_phase(record.phase):
                continue
            # Mineral names in the Sn/Sb examples have distinct space groups
            # among the ambient polymorphs of their respective compositions.
            label = {("SnO2", "rutile"): "P4_2/mnm",
                     ("Sb2O3", "senarmontite"): "Fd-3m",
                     ("Sb2O3", "valentinite"): "Pccn"}.get(
                         (formula, record.phase.lower()), record.phase)
            if not all(phase_matches_structure(label, s) for s in (initial, relaxed)):
                continue
            if record.likely_mpid:
                try:
                    geometry = fetch_optimade_structure(record.likely_mpid, formula,
                        output_dir / "phase_structures", base_url=endpoint)
                except Exception as exc:
                    rejected.append(dict(formula=formula, reason=f"could not verify {record.likely_mpid}: {exc}"))
                    continue
                if not matcher.fit(initial, Structure.from_file(str(geometry.structure_path))):
                    continue
            matches.append(record)
        if len(matches) != 1:
            labels = ", ".join(sorted({r.phase for r in records}))
            rejected.append(dict(formula=formula, reason=f"expected one phase match for {labels}; found {len(matches)}"))
            continue
        record = _automatic_manifest_record(matches[0], path, {})
        record.update(energy_total_eV=entry[energy_key], backend=data["backend"], model=data["model"],
                      task=data.get("task", ""), backend_version=signature["backend_package_version"],
                      calculation_settings=f"refs-build: {path}", calculation_settings_hash=content_hash(signature),
                      converged=True, selection_source="phase_resolved_refs_build")
        selected.append(record)
        seen.add(formula)
    return selected, rejected
