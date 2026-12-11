"""Pressure isotherms from standalone correction outputs (no target calculator)."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping

from dopingflow.corrections import content_hash, validate_reference_energy_provenance
from dopingflow.vacancy_analysis import (
    K_B_EV_PER_K, KJ_PER_MOL_PER_EV, NIST_O2_H0_MINUS_H298_KJ_PER_MOL,
    NIST_O2_SHOMATE_SOURCE, nist_o2_standard_state_delta_mu_eV_per_O,
    oxygen_pressure_delta_mu_eV_per_O,
)

from dopingflow.isotherm_solid_models import (
    redox_capacity, validate_capacity, end_member_vacancies, end_member_derivative,
    sampled_log_multiplicity, hull_diagnostics, entropy_over_kb,
    end_member_entropy_over_kb, reference_entropy_slope, ENTROPY_REFERENCES,
)

STEM = "corrected_x_vs_pO2"
END_MEMBER_WARNING = (
    "Linear end-member enthalpy, common oxygen lattice and independent ideal sites; "
    "intermediate structures and defect interactions are not explicitly calculated. "
    "Assumes one solid solution; real phase changes and solid vibrational/electronic terms are omitted."
)
LABELS = {"raw": "Raw", "o2": "O₂ correction", "m0": "M0 correction",
          "m1": "M1 correction", "cce": "CCE correction"}
APPROXIMATION = (
    "Finite sampled supercell ensemble: one lowest-energy representative per oxygen count, "
    "unit weight for each representative. No configurational multiplicities, solid vibrational, "
    "electronic or other thermal free-energy terms. Not a converged bulk equilibrium prediction."
)


def _finite(value, label):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite")
    return value


def _counts(row):
    counts = json.loads(row["composition"]) if isinstance(row["composition"], str) else row["composition"]
    if any(not math.isfinite(float(v)) or float(v) <= 0 or not float(v).is_integer() for v in counts.values()):
        raise ValueError("Isotherms require positive integer atom counts")
    return tuple(sorted((str(k), int(v)) for k, v in counts.items() if k != "O")), int(counts.get("O", 0))


def named_series(rows):
    """Explicit manifest series_id or verified CeO1.5_bulk_... naming convention.

    Never group by cation count alone when a geometry/size label is available.
    Names are hints, not proof of structural equivalence.
    """
    groups = {}
    for r in rows:
        if r.get("status") != "ok" or "energy_raw_eV" not in r:
            continue
        cations,n = _counts(r)
        if not cations:
            continue
        label = str(r.get("series_id") or "").strip()
        if not label and len(cations)==1:
            m = re.fullmatch(r"([A-Z][a-z]?)O(\d+(?:\.\d+)?)_((?:bulk|nano|\([0-9-]+\))_.+)", str(r["structure_id"]), re.IGNORECASE)
            if m and m[1].lower()==cations[0][0].lower() and math.isclose(float(m[2]),n/cations[0][1],abs_tol=1e-6,rel_tol=0):
                label = cations[0][0]+": "+m[3]
        if label:
            key=label+" | "+", ".join(f"{e}={count}" for e,count in cations)
            groups.setdefault(key,[]).append(r)
    return {k:v for k,v in sorted(groups.items()) if len({_counts(r)[1] for r in v})>=2}


def matching_parent_ids(rows):
    """Infer a separate oxygen-rich reference for each named compatible series."""
    result={}
    for group in named_series(rows).values():
        parent=max(group,key=lambda r:(_counts(r)[1],-float(r["energy_raw_eV"]),str(r["structure_id"])))
        result.update({r["structure_id"]:parent["structure_id"] for r in group})
    return result


def select_series(rows, parent_id="", series_id=""):
    """Never mix different cation inventories or differently sized supercells."""
    valid = [r for r in rows if r.get("status") == "ok" and "energy_raw_eV" in r]
    if not valid:
        raise ValueError("No valid imported energies")
    named = named_series(valid)
    if series_id:
        if series_id not in named:
            raise ValueError("Selected structure series not present in the saved energy results")
        group = named[series_id]
        if parent_id:
            parent = next((r for r in group if r["structure_id"]==parent_id),None)
            if parent is None:
                raise ValueError("Selected parent is outside the chosen structure series")
        else:
            parent = max(group,key=lambda r:(_counts(r)[1],-float(r["energy_raw_eV"]),str(r["structure_id"])))
        cations,n_parent=_counts(parent)
        if n_parent<=0 or any(_counts(r)[1]>n_parent for r in group):
            raise ValueError("Select an oxygen-rich parent in the structure series")
        return cations,group,parent["structure_id"],n_parent
    if parent_id:
        for key, group in named.items():
            if any(r["structure_id"]==parent_id for r in group):
                return select_series(valid,parent_id,key)
    elif named:
        if len(named)==1 and len(next(iter(named.values())))==len(valid):
            return select_series(valid,series_id=next(iter(named)))
        raise ValueError("Multiple geometry/size series or unassigned structures: select a structure series explicitly")
    groups = {}
    for row in valid:
        cations, n_o = _counts(row)
        if cations:
            groups.setdefault(cations, []).append(row)
    if parent_id:
        parent = next((r for r in valid if r["structure_id"] == parent_id), None)
        if parent is None:
            raise ValueError("Selected isotherm parent has no valid energy")
        cations, n_parent = _counts(parent)
        series = groups.get(cations, [])
        # Distinguish explicitly assigned parent series when several exist.
        series = [r for r in series if r["structure_id"] == parent_id
                  or not r.get("parent_id") or r["parent_id"] == parent_id]
        if any(_counts(r)[1] > n_parent for r in series):
            raise ValueError("Selected parent has fewer oxygen atoms than a member of its series")
    else:
        if len(groups) != 1:
            raise ValueError("Select a pristine parent to isolate one fixed cation inventory")
        cations, series = next(iter(groups.items()))
        # Honor an unambiguous stored parent even when no new parent is selected.
        assigned = {r["parent_id"] for r in series if r.get("parent_id")}
        if len(assigned) > 1:
            raise ValueError("Multiple parent series found; select the desired pristine parent")
        if assigned:
            return select_series(rows, next(iter(assigned)))
        parent = max(series, key=lambda r: (_counts(r)[1], -float(r["energy_raw_eV"]), str(r["structure_id"])))
        n_parent = _counts(parent)[1]
        parent_id = parent["structure_id"]
    if len({_counts(r)[1] for r in series}) < 2:
        raise ValueError("At least two distinct oxygen counts in the same cation inventory are required")
    if n_parent <= 0:
        raise ValueError("The oxygen-rich reference must contain oxygen")
    return cations, series, parent_id, n_parent


def oxygen_standard_delta(temperature, calibrated):
    """Match the existing vacancy workflow's 0 K / 298 K gas conventions."""
    delta = nist_o2_standard_state_delta_mu_eV_per_O(temperature)
    if calibrated:
        delta += NIST_O2_H0_MINUS_H298_KJ_PER_MOL / (2 * KJ_PER_MOL_PER_EV)
    return delta


def minima_for_method(series, method):
    """Require the same imported candidate set for every plotted correction."""
    column = "energy_raw_eV" if method in ("raw", "o2") else method + "_energy_eV"
    if method not in ("raw", "o2"):
        missing = [r["structure_id"] for r in series if r.get(method + "_status") != "ok"
                   or column not in r or not r.get(method + "_fit_id")]
        if missing:
            raise ValueError("Incomplete correction coverage: " + ", ".join(missing))
        ids = {r[method + "_fit_id"] for r in series}
        if len(ids) != 1:
            raise ValueError("Different correction fits within this series; cannot compare their absolute energies")
    minima = {}
    for row in series:
        n = _counts(row)[1]
        energy = _finite(row[column], column)
        previous = minima.get(n)
        if previous is None or (energy, str(row["structure_id"])) < previous:
            minima[n] = (energy, str(row["structure_id"]))
    return minima


def evaluate_isotherm(minima, temperature, log_pressures, mu_reference, n_parent, n_cations,
                      calibrated=False, mode="boltzmann", entropy="none", n_redox=0, z=1,
                      entropy_reference="absolute_ideal"):
    """Use total supercell energies; subtract a common reference before exponentiating."""
    if mode not in ("boltzmann", "ground_state", "end_member"):
        raise ValueError("Unknown isotherm population mode")
    if not minima or temperature <= 0 or n_cations <= 0 or n_parent <= 0:
        raise ValueError("Invalid isotherm inputs")
    baseline = minima[n_parent][0]
    standard = oxygen_standard_delta(temperature, calibrated)
    counts = sorted(minima)
    n_min = counts[0]
    validate_capacity(n_parent,n_min,entropy,n_redox,z)
    if entropy_reference not in ENTROPY_REFERENCES:
        raise ValueError("Unknown entropy reference convention")
    if mode!="end_member" and entropy_reference!="absolute_ideal":
        raise ValueError("Endpoint-normalized entropy is available only for the continuous end-member model")
    if mode=="end_member" and len(counts)!=2:
        raise ValueError("End-member model requires exactly two oxygen counts; use explicit sampled mode for intermediate structures")
    kbt=K_B_EV_PER_K*temperature
    slope=(minima[n_min][0]-baseline)/(n_parent-n_min)
    log_mult = ([sampled_log_multiplicity(n_parent-n,n_parent,entropy,n_redox,z) for n in counts]
                if mode!="end_member" else [])
    output = []
    for logp in log_pressures:
        pressure_delta = oxygen_pressure_delta_mu_eV_per_O(temperature, 10.0**logp, 1.0)
        mu = mu_reference + standard + pressure_delta
        if mode=="end_member":
            mean_o=n_parent-end_member_vacancies(mu,n_parent,n_min,slope,kbt,entropy,n_redox,z,entropy_reference)
        else:
            grand = [minima[n][0]-baseline+(n_parent-n)*mu-kbt*mult for n,mult in zip(counts,log_mult)]
            lowest = min(grand)
            if mode == "ground_state":
                tied = [n for n, g in zip(counts, grand) if abs(g-lowest) <= 1e-10]
                mean_o = sum(tied)/len(tied)
            else:
                weights = [math.exp(-(g-lowest)/kbt) for g in grand]
                mean_o = sum(n*w for n,w in zip(counts,weights))/sum(weights)
        output.append({"x": mean_o/n_cations, "vacancies": n_parent-mean_o,
                       "vacancy_fraction": (n_parent-mean_o)/n_parent, "mu_O_eV": mu})
    return output


def experiment_temperatures(path):
    with path.open(newline="",encoding="utf-8-sig") as handle:
        reader=csv.DictReader(handle)
        if not {"temperature_K","log10_pO2_over_p0","x"}.issubset(reader.fieldnames or []):
            raise ValueError("Experiment CSV requires temperature_K, log10_pO2_over_p0, x")
        return sorted({_finite(r["temperature_K"],"experimental temperature") for r in reader})


def read_experiment(path, temperature):
    """Require a single experimental isotherm; caller resolves nearest temperature."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not {"temperature_K", "log10_pO2_over_p0", "x"}.issubset(reader.fieldnames or []):
            raise ValueError("Experiment CSV requires temperature_K, log10_pO2_over_p0, x")
        points = []
        for row in reader:
            t = _finite(row["temperature_K"], "experimental temperature")
            if math.isclose(t, temperature, abs_tol=0.01, rel_tol=0):
                p = _finite(row["log10_pO2_over_p0"], "experimental log pressure")
                x = _finite(row["x"], "experimental O/cation ratio")
                if x < 0:
                    raise ValueError("Experimental x cannot be negative")
                points.append({"log10_pO2_over_p0": p, "x": x})
    if not points:
        raise ValueError("No experimental points at the selected temperature")
    return sorted(points, key=lambda r: r["log10_pO2_over_p0"])


def _plot(path, points, available, experiment, n_parent, n_cations, temperature, mode, cations, series_label=""):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(8, 5.4), constrained_layout=True)
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    styles = {"raw": ("#777777", "--"), "o2": ("#377ef0", "-"),
              "m0": ("#f39c35", "-"), "m1": ("#df3838", "-"), "cce": ("#159a68", "-")}
    for method in available:
        color, style = styles[method]
        ax.plot([p["log10_pO2_over_p0"] for p in points],
                [p["x_"+method] for p in points], label=LABELS[method],
                color=color, linestyle=style, linewidth=1.8)
    if experiment:
        ax.plot([p["log10_pO2_over_p0"] for p in experiment], [p["x"] for p in experiment],
                "o-", color="black", markerfacecolor="white", label="Experiment", markersize=4)
    ax.set_xlabel(r"$\log_{10}(p_{O_2}/p^\circ)$ ($p^\circ=1$ bar)")
    label = cations[0][0] + r"O$_x$" if len(cations) == 1 else "oxide (O per cation)"
    ax.set_ylabel("x in "+label)
    ax.set_title(f"Oxygen nonstoichiometry | {temperature:g} K | {mode.replace('_', ' ')}" + ("\n"+series_label if series_label else ""))
    ax.grid(alpha=.22)
    ax.legend(loc="best")
    second = ax.secondary_yaxis("right", functions=(lambda x: n_parent-n_cations*x,
                                                    lambda v: (n_parent-v)/n_cations))
    second.set_ylabel("Vacancies per sampled supercell")
    fig.savefig(path, dpi=220)


def generate_corrected_isotherm(report_path: Path, root: Path, settings: Mapping[str, Any],
                                calibration_cfg: Mapping[str, Any] | None = None, *, output_dir: Path | None = None):
    """Generate from stored results, without refitting solid correction models or rerunning SPC."""
    report_path = report_path.resolve()
    out = output_dir or report_path.parent
    out.mkdir(parents=True,exist_ok=True)
    output = out / (STEM + ".json")
    source_bytes = report_path.read_bytes()
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    report = json.loads(source_bytes)
    result = {"source_sha256": source_hash, "status": "error", "approximation": APPROXIMATION}
    try:
        temperature = _finite(settings.get("temperature_K", 1500), "Temperature")
        low = _finite(settings.get("log10_p_min", -20), "Minimum log pressure")
        high = _finite(settings.get("log10_p_max", 1), "Maximum log pressure")
        steps = int(settings.get("pressure_points", 211))
        if not 100 <= temperature <= 6000 or not -100 <= low < high <= 100 or not 2 <= steps <= 5001:
            raise ValueError("Use 100–6000 K, -100 <= log pressure min < max <= 100 and 2–5001 points")
        mode = settings.get("population_mode", "boltzmann")
        entropy = settings.get("entropy_model","none")
        entropy_reference=settings.get("entropy_reference","absolute_ideal")
        parent = str(settings.get("parent_id") or "")
        series_id = str(settings.get("series_id") or "")
        cations, series, parent_id, n_parent = select_series(report["rows"], parent, series_id)
        stored_parent = any(r.get("parent_id") == parent_id for r in series)
        if mode not in ("boltzmann", "ground_state", "end_member"):
            raise ValueError("Unknown population mode")
        if not series_id:
            series_id=next((key for key, group in named_series(report["rows"]).items()
                            if any(r["structure_id"]==parent_id for r in group)), "")
        n_cations = sum(v for _, v in cations)
        n_min=min(_counts(r)[1] for r in series)
        n_counts=len({_counts(r)[1] for r in series})
        if mode=="end_member" and n_counts!=2:
            raise ValueError("End-member model requires exactly two oxygen counts; choose a sampled model")
        n_redox,z=redox_capacity(cations,entropy,settings.get("redox_cation",""),settings.get("cation_charge_change",1))
        validate_capacity(n_parent,n_min,entropy,n_redox,z)
        if entropy_reference not in ENTROPY_REFERENCES:
            raise ValueError("Unknown entropy reference convention")
        if mode!="end_member" and entropy_reference!="absolute_ideal":
            raise ValueError("Endpoint-normalized entropy is available only for the continuous end-member model")
        ref_slope=reference_entropy_slope(n_parent,n_min,entropy,n_redox,z,entropy_reference)
        warnings=[]
        if entropy_reference=="end_member_normalized":
            warnings.append("Endpoint-normalized ideal sublattice model (Sai Gautam et al. 2020, Eq. 23 without excess terms for ceria). "
                            "Assumes calculated end-member energies approximate endpoint Gibbs energies; "
                            "L0/L1 interactions and competing phases are not included.")
        if n_counts==2 and mode!="end_member":
            warnings.append("Only two sampled compositions: a sharp two-state transition is expected; intermediate compositions are absent.")
        if series_id:
            warnings.append("Structure series is inferred from the name or manifest label; confirm same lattice, morphology and size.")
        if entropy=="oxygen_cation":
            warnings.append("Assumes every selected redox cation starts in its high valence state and accepts 2 electrons per removed O collectively; no defect association.")
        if mode=="end_member" and entropy=="none":
            warnings.append("Linear enthalpy with no mixing entropy gives an end-member transition, not continuous nonstoichiometry.")
        mu_raw = _finite(report["elemental_energies_eV_per_atom"]["O"], "Raw oxygen reference")
        pressures = [low+(high-low)*i/(steps-1) for i in range(steps)]
        points = [{"log10_pO2_over_p0": p, "pO2_bar": 10.0**p, "temperature_K": temperature} for p in pressures]
        methods = ["raw"] + [m for m in ("m0", "m1", "cce") if m in report.get("models", {})]
        if settings.get("include_o2", True):
            methods.insert(1, "o2")
        available, diagnostics = [], {}
        calibration_cfg = dict(calibration_cfg or {})
        for method in methods:
            try:
                minima = minima_for_method(series, method)
                mu_ref = mu_raw
                oxygen_fit = None
                if method == "o2":
                    from dopingflow.oxygen_calibration import OxygenCalibrationRequest, fit_oxygen_reference
                    reference = root / "reference_structures/reference_energies.json"
                    ref_data = json.loads(reference.read_text(encoding="utf-8"))
                    if content_hash(ref_data) != report["reference_hash"]:
                        raise ValueError("Reference Build changed since the saved energy corrections")
                    validate_reference_energy_provenance(ref_data)
                    exp_data = calibration_cfg.get("experimental_data")
                    request = OxygenCalibrationRequest(
                        reference_file=reference, scope="chemistry-specific",
                        target_elements=tuple(e for e, _ in cations),
                        experimental_source=calibration_cfg.get("experimental_source", "kingsbury"),
                        experimental_data=(root / Path(exp_data).expanduser()).resolve() if exp_data else None,
                        min_references=2)
                    signature = report["backend_signature"]
                    oxygen_fit = fit_oxygen_reference(request, backend=signature["backend"],
                                    model=signature["model"], task=signature.get("task", ""))
                    mu_ref = _finite(oxygen_fit["mu_O_reference_eV"], "Calibrated oxygen reference")
                values = evaluate_isotherm(minima, temperature, pressures, mu_ref, n_parent,
                                           n_cations, calibrated=method != "raw", mode=mode,
                                           entropy=entropy,n_redox=n_redox,z=z,
                                           entropy_reference=entropy_reference)
                detail = {"status": "ok", "mu_O_reference_eV": mu_ref,
                    "thermal_reference": "298 K enthalpy" if method != "raw" else "0 K electronic",
                    "minima": [{"n_oxygen": n, "energy_eV": e, "structure_id": sid}
                               for n,(e,sid) in sorted(minima.items())],
                    "fit_id": series[0].get(method+"_fit_id"),
                    "oxygen_calibration": oxygen_fit,
                    "oxygen_removal_eV_per_O_at_reference":
                        (minima[n_min][0]-minima[n_parent][0])/(n_parent-n_min)+mu_ref,
                    "free_energy_diagnostics": hull_diagnostics(minima,n_parent,n_cations,K_B_EV_PER_K*temperature,
                        entropy,n_redox,z,continuous=mode=="end_member",entropy_reference=entropy_reference)}
                if mode=="end_member":
                    # Report the assumed continuous free energy separately from actual calculated points.
                    slope=(minima[n_min][0]-minima[n_parent][0])/(n_parent-n_min)
                    kbt=K_B_EV_PER_K*temperature
                    grid=[]
                    for i in range(101):
                        v=(n_parent-n_min)*i/100
                        h=(slope+mu_ref)*v
                        s=end_member_entropy_over_kb(v,n_parent,n_min,entropy,n_redox,z,entropy_reference)
                        derivative=end_member_derivative(v,n_parent,slope,kbt,entropy,n_redox,z,
                            n_min=n_min,entropy_reference=entropy_reference)
                        pressure=(-derivative-mu_ref-oxygen_standard_delta(temperature,method!="raw"))/(0.5*kbt*math.log(10))
                        grid.append(dict(x=(n_parent-v)/n_cations,
                            relative_removal_enthalpy_eV_per_cation=h/n_cations,
                            minus_T_S_eV_per_cation=-kbt*s/n_cations,
                            minus_T_S_ideal_eV_per_cation=-kbt*entropy_over_kb(v,n_parent,entropy,n_redox,z)/n_cations,
                            entropy_reference_term_eV_per_cation=kbt*v*ref_slope/n_cations,
                            relative_removal_free_energy_eV_per_cation=(h-kbt*s)/n_cations,
                            mu_O_solid_eV=-derivative if math.isfinite(derivative) else None,
                            equilibrium_log10_pO2=pressure if math.isfinite(pressure) else None))
                    detail["assumed_continuous_free_energy"]=grid
                for point, value in zip(points, values):
                    for key, val in value.items():
                        point[key+"_"+method] = val
                diagnostics[method]=detail
                available.append(method)
            except Exception as exc:
                diagnostics[method] = {"status": "unavailable", "error": str(exc)}
        if not available:
            raise ValueError("No complete energy method available for the selected series")
        experiment, experiment_error, experiment_source = [], None, None
        matched_temperature=None
        if settings.get("experiment_csv"):
            try:
                experiment_path = (root / Path(settings["experiment_csv"]).expanduser()).resolve()
                experiment_source = {"path": str(experiment_path),
                                     "sha256": hashlib.sha256(experiment_path.read_bytes()).hexdigest()}
                temps=experiment_temperatures(experiment_path)
                tolerance=_finite(settings.get("experiment_temperature_tolerance_K",0.5),"Temperature tolerance")
                if tolerance<0 or not temps:
                    raise ValueError("Invalid temperature tolerance or no experimental temperatures")
                matched_temperature=min(temps,key=lambda t:(abs(t-temperature),t))
                if abs(matched_temperature-temperature)>tolerance:
                    raise ValueError(f"No experimental points within {tolerance:g} K; available: {temps}")
                experiment = read_experiment(experiment_path, matched_temperature)
                if abs(matched_temperature-temperature)>1e-9:
                    warnings.append(f"Experimental overlay uses {matched_temperature:g} K, calculation uses {temperature:g} K.")
                if series_id and (": nano_" in series_id or re.search(r": \([0-9-]+\)_",series_id)):
                    warnings.append("Verify that experimental measurements describe this surface/particle, not bulk.")
                if mode=="end_member" and entropy!="none":
                    kbt=K_B_EV_PER_K*temperature
                    for method in available:
                        d=diagnostics[method]
                        errors=[]
                        slope=d["oxygen_removal_eV_per_O_at_reference"]-d["mu_O_reference_eV"]
                        for point in experiment:
                            v=n_parent-point["x"]*n_cations
                            if not 0<v<n_parent-n_min:
                                continue
                            mu=-end_member_derivative(v,n_parent,slope,kbt,entropy,n_redox,z,
                                n_min=n_min,entropy_reference=entropy_reference)
                            predicted=(mu-d["mu_O_reference_eV"]-oxygen_standard_delta(temperature,method!="raw"))/(0.5*kbt*math.log(10))
                            if math.isfinite(predicted):
                                errors.append(abs(predicted-point["log10_pO2_over_p0"]))
                        d["experiment_pressure_mae_log10"]=sum(errors)/len(errors) if errors else None
                        d["experiment_pressure_points"]=len(errors)
            except Exception as exc:
                experiment_error = str(exc)
        result.update(status="ok", temperature_K=temperature, population_mode=mode, parent_id=parent_id,
                      series_id=series_id,entropy_model=entropy,entropy_reference=entropy_reference,
                      entropy_reference_slope_kB_per_O=ref_slope,
                      entropy_reference_energy_eV_per_O=K_B_EV_PER_K*temperature*ref_slope,
                      entropy_reference_pressure_shift_log10=-2*ref_slope/math.log(10),
                      redox_cation=settings.get("redox_cation","") if n_redox else None,
                      redox_site_count=n_redox,cation_charge_change=z if n_redox else None,
                      sampled_oxygen_counts=n_counts,warnings=warnings,experiment_temperature_K=matched_temperature,
                      settings=dict(settings),
                      parent_inferred=not bool(parent or stored_parent), n_parent_oxygen=n_parent, cation_counts=dict(cations),
                      n_cations=n_cations, standard_pressure_bar=1.0, methods=diagnostics,
                      series_ids=[r["structure_id"] for r in series],
                      excluded_ids=[r["structure_id"] for r in report["rows"] if r not in series],
                      gas_thermochemistry=NIST_O2_SHOMATE_SOURCE,
                      fixed_batch_delta_mu_ignored=True, experiment=experiment,
                      experiment_error=experiment_error, experiment_source=experiment_source, rows=points,
                      approximation=(END_MEMBER_WARNING if mode=="end_member" else
                          APPROXIMATION if mode=="boltzmann" and entropy=="none" else
                          "Sampled minima only; optional independent-site combinatorial weights assign the minimum energy to every arrangement. "
                          "Ground-state ties use the mean tied count. No solid vibrational/electronic terms."))
        csv_path = out / (STEM + ".csv")
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(points[0]))
            writer.writeheader()
            writer.writerows(points)
        if experiment:
            with (out / (STEM + "_experiment.csv")).open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["temperature_K", "log10_pO2_over_p0", "x"])
                writer.writeheader()
                writer.writerows({"temperature_K": matched_temperature, **point} for point in experiment)
        try:
            _plot(out / (STEM + ".png"), points, available, experiment, n_parent, n_cations,
                  temperature, mode, cations,series_id or parent_id)
            result["png_available"] = True
        except Exception as exc:
            result["png_available"] = False
            result["png_error"] = str(exc)
    except Exception as exc:
        result.update(status="error", error=str(exc))
    # Status and source fingerprint prevent a stale plot being presented as new.
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(output)
    return result


def generate_all_corrected_isotherms(report_path, root, settings, calibration_cfg=None):
    """Separate result folders, never a Boltzmann sum over unlike morphologies."""
    report=json.loads(report_path.read_text(encoding="utf-8"))
    groups=named_series(report["rows"])
    folder=report_path.parent/"isotherm_series"
    folder.mkdir(parents=True,exist_ok=True)
    index=[]
    if not groups:
        index.append(dict(series_id="",status="error",error="No named compatible structure series found"))
    for key in groups:
        name=hashlib.sha256(key.encode()).hexdigest()[:16]
        options=dict(settings,series_id=key,parent_id="")
        result=generate_corrected_isotherm(report_path,root,options,calibration_cfg,output_dir=folder/name)
        index.append(dict(series_id=key,directory=name,status=result["status"],error=result.get("error"),
                          temperature_K=result.get("temperature_K"),source_sha256=result["source_sha256"]))
    (folder/"index.json").write_text(json.dumps(index,indent=2),encoding="utf-8")
    return index
