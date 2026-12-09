"""Automatic calibration for imported structures; never evaluate target energies."""

from __future__ import annotations

import copy
import math
import json
from pathlib import Path
from typing import Any, Mapping

from pymatgen.core import Composition, Element, Structure

from dopingflow.cce import _site_states, bond_term
from dopingflow.corrections import (
    content_hash, load_correction_model, validate_backend_compatibility,
    validate_applicability_compatibility, _validate_active_model_semantics,
)


def cation_symbols(structure: Structure) -> tuple[str, ...]:
    return tuple(sorted(set(structure.composition.get_el_amt_dict()) - {"O"}))


def infer_target_states(structure: Structure, supplied: Path | None,
                        ref: Mapping[str, Any]) -> tuple[Structure, tuple[str, ...]]:
    """Decorate a copy with charge-neutral formal states; never invent site labels."""
    from dopingflow.correction_batch import _number

    if "O" not in structure.composition or not cation_symbols(structure):
        raise ValueError("Automatic CCE requires an ordinary oxide")
    candidates = set()
    for symbol in cation_symbols(structure):
        for valence in Element(symbol).common_oxidation_states:
            if valence > 0:
                candidates.add(f"{symbol}{valence}+")
    names = [ref.get("host", {}).get("name"), *ref.get("references", {})]
    for name in names:
        if not name:
            continue
        try:
            comp = Composition(name)
        except Exception:
            continue
        counts = comp.get_el_amt_dict()
        if len(counts) != 2 or "O" not in counts:
            continue
        symbol = next(k for k in counts if k != "O")
        if symbol not in cation_symbols(structure):
            continue
        valence = 2 * counts["O"] / counts[symbol]
        if valence > 0 and float(valence).is_integer():
            candidates.add(f"{symbol}{int(valence)}+")
    states = json.loads(supplied.read_text()) if supplied else _site_states(
        structure, tuple(bond_term(s) for s in sorted(candidates)))
    if not isinstance(states, (tuple, list)) or len(states) != len(structure):
        raise ValueError("Supply one formal oxidation state per atomic site")
    states = [_number(v, "Oxidation state") for v in states]
    if not math.isclose(sum(states), 0.0, abs_tol=1e-6):
        raise ValueError("CCE requires charge-neutral formal oxidation states")
    required = set()
    for site, value in zip(structure, states):
        symbol = site.specie.symbol
        if symbol == "O":
            if value != -2:
                raise ValueError("CCE requires ordinary O(2-) oxide sites")
        else:
            if value <= 0 or not value.is_integer():
                raise ValueError(f"Unsupported formal oxidation state: {symbol} {value}")
            required.add(f"{symbol}{int(value)}+")
    decorated = structure.copy()
    decorated.add_oxidation_state_by_site(states)
    return decorated, tuple(sorted(required))


def fit_scope(raw: Mapping[str, Any], root: Path, ref: Mapping[str, Any],
              signature: Mapping[str, Any], family: str, elements: tuple[str, ...],
              states: tuple[str, ...] = ()):
    """Use the existing checked calibration engine in an isolated cache."""
    # Load the public workflow first so all existing phase/convergence guards
    # are installed, then use its underlying fit without activating the model.
    from dopingflow.correction_workflow import _run_corrections_fit as run_corrections_fit
    from dopingflow.oxygen_thermodynamics import parse_oxygen_thermodynamics_config
    from dopingflow.corrections import MODEL_SELECTION_FILENAME

    cfg = copy.deepcopy(dict(raw))
    batch = cfg.get("energy_correction_batch", {})
    correction = dict(cfg.get("energy_correction", {}))
    correction.update(enabled=True, model_family=family, correction_terms=["oxide"],
                      calibration_target_elements=list(elements), m1_elements=list(elements),
                      allow_phase_mismatch=False, reuse_fitted=True)
    if family == "cce":
        correction["cce_states"] = list(states)
        correction["calibration_selection"] = batch.get("cce_calibration_selection", "references")
    else:
        correction["calibration_selection"] = batch.get("composition_calibration_selection", "references")
    correction["auto_fetch_phase_structures"] = correction["calibration_selection"] == "phase_resolved"
    correction["experimental_source"] = batch.get("experimental_source", correction.get("experimental_source", "kingsbury"))
    if batch.get("experimental_data"):
        correction["experimental_data"] = batch["experimental_data"]
    cfg["energy_correction"] = correction
    cache_payload = {"family": family, "elements": elements,
        "states": states, "correction": correction, "reference": signature}
    if family in ("m0", "m1") and batch.get("composition_calibration_strategy") == "system_specific":
        cache_payload["composition_calibration_strategy"] = "system_specific"
    cfg["_batch_correction_cache_key"] = content_hash(cache_payload)
    parse_oxygen_thermodynamics_config(cfg)
    output = run_corrections_fit(cfg, root)
    if output is None:
        raise ValueError("Automatic calibration did not produce a model")
    active = load_correction_model(output)
    models = {active.model_family: (active, output)}
    if family == "auto":
        report_path = output.parent / MODEL_SELECTION_FILENAME
        report = json.loads(report_path.read_text())
        if content_hash(report) != (active.selection_metadata or {}).get("selection_report_hash"):
            raise ValueError("Automatic calibration selection report mismatch")
        for name, info in report.get("candidate_models", {}).items():
            if name in models or name not in ("m0", "m1"):
                continue
            path = output.parent / "candidate_models" / f"{name}.json"
            candidate = load_correction_model(path)
            if candidate.fit_id != info["fit_id"] or candidate.selection_run_hash != active.selection_run_hash:
                raise ValueError("Automatic calibration candidate provenance mismatch")
            models[name] = (candidate, path)
    result = {}
    for name, (model, path) in models.items():
        validate_backend_compatibility(model, signature)
        validate_applicability_compatibility(model)
        _validate_active_model_semantics(model)
        result[name] = (model, {"path": str(path), "fit_id": model.fit_id,
            "terms": list(model.correction_terms), "calibration_formulas": list(model.calibration_formulas),
            "experimental_dataset": model.experimental_dataset, "fit_metrics": dict(model.fit_metrics),
            **({"calibration_strategy": (model.selection_metadata or {}).get("calibration_strategy", "general"),
                "warning": (model.selection_metadata or {}).get("warning"),
                "target_elements": list(model.target_elements)} if name in ("m0", "m1") else {})})
    return result


def prepare_automatic_models(raw, root, ref, signature, methods, targets, rows):
    """Fit once per scope; isolate CCE failures by chemistry and state coverage."""
    chosen, info, decorated = {}, {}, {}
    batch = raw.get("energy_correction_batch", {})
    explicit = batch.get("model_paths", {})
    automatic = [m for m in methods if not explicit.get(m)]
    composition = [m for m in automatic if m in ("m0", "m1")]
    strategy = batch.get("composition_calibration_strategy", "general")
    if strategy not in ("general", "system_specific"):
        raise ValueError("composition_calibration_strategy must be general or system_specific")
    if composition and targets and strategy == "system_specific":
        groups = {}
        for sid, (structure, _, _) in targets.items():
            groups.setdefault(cation_symbols(structure), []).append(sid)
        for name in composition:
            scopes = {}
            for elements, ids in groups.items():
                scope = "+".join(elements)
                try:
                    model, item = fit_scope(raw, root, ref, signature, name, elements)[name]
                    scopes[scope] = item
                    for sid in ids:
                        chosen[sid, name] = model
                except Exception as exc:
                    scopes[scope] = {"error": str(exc)}
                    for sid in ids:
                        rows[sid][name + "_calibration_error"] = str(exc)
            info[name] = next(iter(scopes.values())) if len(scopes) == 1 else {"scopes": scopes}
    elif composition and targets:
        elements = tuple(sorted({e for s, _, _ in targets.values() for e in cation_symbols(s)}))
        try:
            family = "auto" if "m1" in composition else "m0"
            fits = fit_scope(raw, root, ref, signature, family, elements)
            for name in composition:
                if name not in fits:
                    info[name] = {"error": "Insufficient independent calibration coverage for M1; see model selection report"}
                    continue
                model, item = fits[name]
                info[name] = item
                for sid, (structure, _, _) in targets.items():
                    if name == "m1":
                        fitted = {t.split(":", 1)[1] for t in model.correction_terms if t.startswith("oxide_cation:")}
                        missing = set(cation_symbols(structure)) - fitted
                        if missing:
                            rows[sid]["m1_calibration_error"] = "Missing validated M1 cation terms: " + ", ".join(sorted(missing))
                            continue
                    chosen[sid, name] = model
        except Exception as exc:
            for name in composition:
                info[name] = {"error": str(exc)}
    if "cce" in automatic:
        requirements, groups, cache, reports = {}, {}, {}, {}
        for sid, (structure, _, states_path) in targets.items():
            try:
                decorated[sid], requirements[sid] = infer_target_states(structure, states_path, ref)
                rows[sid]["cce_required_states"] = ",".join(requirements[sid])
                groups.setdefault(cation_symbols(structure), []).append(sid)
            except Exception as exc:
                rows[sid]["cce_calibration_error"] = str(exc)
        def attempt(elements, states):
            key = (elements, states)
            if key not in cache:
                try:
                    model, item = fit_scope(raw, root, ref, signature, "cce", elements, states)["cce"]
                    cache[key] = (model, item)
                except Exception as exc:
                    cache[key] = (None, {"error": str(exc)})
                reports["+".join(elements) + ":" + ",".join(states)] = cache[key][1]
            return cache[key]
        for elements, ids in groups.items():
            union = tuple(sorted({state for sid in ids for state in requirements[sid]}))
            common, common_info = attempt(elements, union)
            for sid in ids:
                model, item = common, common_info
                if model is None:
                    model, item = attempt(elements, requirements[sid])
                if model is None:
                    rows[sid]["cce_calibration_error"] = item["error"]
                else:
                    chosen[sid, "cce"] = model
        info["cce"] = {"scopes": reports}
    return chosen, info, decorated
