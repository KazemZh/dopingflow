"""Read-only, joint oxide correction research audit (not an activation path).

Models here are deliberately distinct from production M0/M1/CCE. Run with
python -m dopingflow.extended_correction_audit --help.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import itertools
import json
import math
from pathlib import Path
import shutil
from typing import Mapping

import numpy as np

TARGETS = frozenset("Ce In Mn Nb Ru Sb Sn Ta Ti".split())
MODELS = ("raw", "M0", "M1", "M2", "M3")
# Predetermined, not tuned against the validation results. Smaller systems
# are kept in the comparison by explicitly withholding unsupported features.
MIN_SUPPORT = 2
RIDGE = 0.01
# Source-block exclusions: shared experimental binary anchors and explicitly
# linked series. An exhaustive experimental covariance matrix is unavailable.
ANCHORS = {
    "stannates": "La2O3 Nd2O3 Sm2O3 Eu2O3 Dy2O3 Yb2O3 SnO2",
    "tantalates": "La2O3 Sm2O3 Eu2O3 Gd2O3 Dy2O3 Tb2O3 Ho2O3 Ta2O5",
    "antimonates_2024": "Sb2O5 BaO CaO CdO SrO ZnO Na2O",
    "bismuth_antimonates": "Bi2O3 Sb2O3 Sb2O4 Sb2O5",
    "iron_antimonates": "FeO Fe2O3 Fe3O4 Sb2O3 Sb2O5",
    "zinc_indates": "ZnO In2O3",
    "copper_indate": "CuO Cu2O In2O3",
    "cerates": "BaO SrO CeO2",
    "lanthanum_indate": "La2O3 In2O3",
    "magnesium_antimonate": "MgO Sb2O5",
    "magnesium_stannate": "MgO SnO2",
}
LINKED = (
    frozenset(("stannates", "tantalates")),
    frozenset(("antimonates_2024", "zinc_indates")),
    frozenset(("magnesium_antimonate", "magnesium_stannate")),
)
# Conservative nominal-state hypotheses. Where charge balance does not give
# exactly one assignment, require site-resolved BV or a phase-specific rule.
STATES = {
    "Li": (1,), "Na": (1,), "K": (1,), "Cs": (1,), "Mg": (2,),
    "Ca": (2,), "Sr": (2,), "Ba": (2,), "Zn": (2,), "Cd": (2,),
    "Al": (3,), "Y": (3,), "La": (3,), "Nd": (3,), "Sm": (3,),
    "Eu": (2, 3), "Gd": (3,), "Tb": (3, 4), "Dy": (3,), "Ho": (3,),
    "Yb": (2, 3), "Zr": (4,), "In": (3,), "Ce": (3, 4),
    "Sb": (3, 5), "Sn": (2, 4), "Mn": (2, 3, 4, 7),
    "Nb": (2, 3, 4, 5), "Ta": (3, 4, 5), "Ru": (3, 4, 6, 8),
    "Ti": (2, 3, 4), "Cr": (2, 3, 4, 6), "Fe": (2, 3),
    "Co": (2, 3), "Cu": (1, 2), "Bi": (3, 5),
}
# Explicit nominal hypotheses from previously audited structures; not
# electronic charge measurements. Mixed-valence alpha Sb2O4 is separate.
NOMINAL = {
    "CeAlO3": {"Ce": 3, "Al": 3}, "CeCrO3": {"Ce": 3, "Cr": 3},
    "BaCeO3": {"Ba": 2, "Ce": 4}, "SrCeO3": {"Sr": 2, "Ce": 4},
    "FeSb2O4": {"Fe": 2, "Sb": 3}, "BiSbO4": {"Bi": 3, "Sb": 5},
    "Bi3SbO7": {"Bi": 3, "Sb": 5},
}

def need(test, message):
    if not test:
        raise ValueError(message)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def rows(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))

def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")

def csvout(path, data):
    data = list(data)
    names = sorted(set().union(*(row.keys() for row in data))) if data else ["status"]
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        for row in data:
            writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list, tuple)) else v
                             for k, v in row.items()})

def comp(formula):
    from pymatgen.core import Composition
    return Composition(formula).element_composition.reduced_composition

def key(formula):
    return comp(formula).reduced_formula

def group(row):
    # Use the known shared-study group first; otherwise exact source.
    for formula, known_group in (("LaInO3", "lanthanum_indate"),
                                 ("MgSb2O6", "magnesium_antimonate"),
                                 ("Mg2SnO4", "magnesium_stannate")):
        if key(row["formula"]) == key(formula):
            return known_group
    return row.get("source_group") or row.get("source") or "unknown_source"

@dataclass
class Entry:
    formula: str
    composition: dict[str, float]
    experimental: float  # eV per reduced formula
    calculated: float
    uncertainty: float
    group: str
    source: str
    features: dict[str, dict[str, float]]  # per atom
    assignment: str = ""

    @property
    def n(self):
        return sum(self.composition.values())

    @property
    def y(self):
        return (self.experimental - self.calculated) / self.n

    @property
    def oxygen(self):
        return self.composition["O"] / self.n

def states_for_structure(s):
    from pymatgen.analysis.bond_valence import BVAnalyzer
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    amounts = s.composition.element_composition.get_el_amt_dict()
    els = sorted(set(amounts) - {"O"})
    symbols = [site.specie.symbol for site in s]
    if key(s.composition) == key("Sb2O4"):
        need(SpacegroupAnalyzer(s, symprec=0.05).get_space_group_number() == 33,
             "Only phase-verified alpha-Sb2O4 can use the special mixed-valence assignment")
        values = []
        for site in s:
            if site.specie.symbol == "O":
                values.append(-2)
                continue
            ds = sorted(n.nn_distance for n in s.get_neighbors(site, 4.0)
                        if n.specie.symbol == "O")
            need(len(ds) >= 7, "Incomplete Sb oxygen shell")
            if 1.90 <= ds[0] <= 2.10 and ds[3] <= 2.35 and ds[4] >= 2.50 and ds[4]-ds[3] >= .25:
                values.append(3)
            elif 1.85 <= ds[0] <= 2.10 and ds[5] <= 2.20 and ds[6] >= 3.00:
                values.append(5)
            else:
                raise ValueError("Ambiguous alpha-Sb2O4 coordination")
        need(values.count(3) == values.count(5) > 0, "Sb(III)/Sb(V) populations differ")
        method = "alpha_Sb2O4_phase_specific"
    else:
        explicit = next((v for f, v in NOMINAL.items() if key(f) == key(s.composition)), None)
        if explicit is not None:
            solutions = [explicit]
        elif all(el in STATES for el in els):
            solutions = [dict(zip(els, v)) for v in itertools.product(*(STATES[e] for e in els))
                         if abs(sum(amounts[e]*z for e, z in zip(els, v)) - 2*amounts["O"]) < 1e-8]
        else:
            solutions = []
        if len(solutions) == 1:
            values = [-2 if e == "O" else solutions[0][e] for e in symbols]
            method = "nominal_charge_balance"
        else:
            values = BVAnalyzer().get_valences(s)
            method = "bond_valence"
    need(len(values) == len(s) and abs(sum(values)) < 1e-8, "Non-neutral site assignments")
    for e, v in zip(symbols, values):
        need((e == "O" and v == -2) or (e != "O" and v > 0 and float(v).is_integer()
             and (e not in STATES or int(v) in STATES[e])), f"Unsupported nominal state {e}: {v}")
    return [int(v) for v in values], method

def make_entry(r, s):
    from dopingflow import cce
    from dopingflow.corrections import feature_vector
    c = comp(r["formula"])
    need(s.is_ordered and comp(s.composition) == c, "Structure identity/ordering mismatch")
    _, _, oxide = feature_vector(c, ("oxide",), structure=s, known_oxide_type=r.get("oxide_type") or "oxide")
    need(oxide == "oxide", "Not an ordinary oxide")
    n = float(c.num_atoms)
    cd = c.get_el_amt_dict()
    vals, method = states_for_structure(s)
    counts = Counter(f"{site.specie.symbol}{z}+" for site, z in zip(s, vals)
                     if site.specie.symbol != "O")
    terms = tuple(cce.bond_term(t) for t in sorted(counts))
    decorated = s.copy()
    decorated.add_oxidation_state_by_site(vals)
    bonds, _, _ = cce.bond_features(decorated, c, terms)
    if method == "alpha_Sb2O4_phase_specific":
        for term, b in zip(terms, bonds):
            st = term[5:]
            cn = b / (counts[st] * n / len(s))
            need(abs(cn - (4 if st == "Sb3+" else 6)) < 1e-8,
                 "Alpha-Sb2O4 shell rule disagrees with DopingFlow CCE")
    x = {
        "M1": {f"cation:{e}": float(v)/n for e, v in cd.items() if e != "O"},
        "M2": {f"state:{t}": v/len(s) for t, v in counts.items()},
        "M3": {t: float(v)/n for t, v in zip(terms, bonds)},
    }
    return Entry(key(c), cd, float(r["experimental_formation_eV_per_formula"]),
                 float(r["calculated_formation_eV_per_formula"]),
                 float(r["experimental_uncertainty_eV_per_formula"]),
                 group(r), r.get("source", ""), x, method)

def fit(train, model, ridge=RIDGE, min_support=MIN_SUPPORT):
    """Fold-local oxygen baseline and ridge residual; no test-row fitting."""
    need(len(train) >= 3, "Too few training compounds")
    if model == "raw":
        return 0., {}, {}
    o = np.array([r.oxygen for r in train])
    y = np.array([r.y for r in train])
    co = float(o @ y / (o @ o))
    if model == "M0":
        return co, {}, {}
    support = Counter(t for r in train for t, value in r.features[model].items() if value)
    terms = sorted(t for t, n in support.items() if n >= min_support)
    if not terms:
        return co, {}, dict(support)
    x = np.array([[r.features[model].get(t, 0.) for t in terms] for r in train])
    # RMS scales computed from training only. Penalize scaled coefficients to
    # resolve rank/gauge ambiguity; do not claim independent physical errors.
    scale = np.sqrt(np.mean(x*x, axis=0))
    z = x / scale
    a = z.T @ z / len(train) + ridge*np.eye(len(terms))
    beta = np.linalg.solve(a, z.T @ (y - co*o) / len(train)) / scale
    return co, dict(zip(terms, map(float, beta))), dict(support)

def predict(row, model, fitted):
    co, coefficients, _ = fitted
    features = row.features.get(model, {})
    missing = sorted(t for t, v in features.items() if v and t not in coefficients)
    value = co*row.oxygen + sum(features.get(t, 0.)*v for t, v in coefficients.items())
    return float(value), missing

def related(group_name):
    result = {group_name}
    for block in LINKED:
        if group_name in block:
            result.update(block)
    return result

def source_training(data, held, anchor_keys):
    groups = set().union(*(related(r.group) for r in held))
    anchors = set().union(*(anchor_keys.get(g, set()) for g in groups))
    # If one held formula is a known anchor, remove its dependent series too.
    held_formulas = {r.formula for r in held}
    dependent = {g for g, names in anchor_keys.items() if names & held_formulas}
    groups.update(set().union(*(related(g) for g in dependent)) if dependent else set())
    anchors.update(set().union(*(anchor_keys.get(g, set()) for g in groups)))
    training = [r for r in data if r.group not in groups
                and r.formula not in held_formulas | anchors]
    return training, sorted(groups), sorted(anchors)

def validate(data, dataset, anchor_keys):
    result = []
    folds = []
    for protocol in ("formula_LOO", "source_block"):
        ids = sorted({r.formula if protocol == "formula_LOO" else r.group for r in data})
        for item in ids:
            held = [r for r in data if (r.formula if protocol == "formula_LOO" else r.group) == item]
            if protocol == "formula_LOO":
                train = [r for r in data if r.formula != item]
                groups, anchors = [], []
            else:
                train, groups, anchors = source_training(data, held, anchor_keys)
            folds.append(dict(dataset=dataset, protocol=protocol, fold=item, held=len(held), train=len(train),
                              excluded_groups=groups, excluded_anchor_formulas=anchors,
                              status="evaluated" if len(train) >= 3 else "insufficient_training"))
            if len(train) < 3:
                continue
            for model in MODELS:
                pars = fit(train, model)
                for r in held:
                    val, missing = predict(r, model, pars)
                    result.append(dict(dataset=dataset, protocol=protocol, fold=item, formula=r.formula,
                        source_group=r.group, elements=sorted(set(r.composition)-{"O"}), model=model,
                        predicted_correction_meV_atom=1000*val, error_meV_atom=1000*(val-r.y),
                        missing_terms=missing, supported=not missing, train_count=len(train)))
    return result, folds

def metrics(predictions):
    output = []
    for dataset, protocol in sorted({(r["dataset"],r["protocol"]) for r in predictions}):
        rr = [r for r in predictions if (r["dataset"],r["protocol"]) == (dataset,protocol)]
        supported = {r["formula"] for r in rr} - {r["formula"] for r in rr if not r["supported"]}
        for domain in ("all_with_M0_fallback", "all_models_supported"):
            for element in ("ALL", *sorted(TARGETS)):
                for model in MODELS:
                    sub = [r for r in rr if r["model"] == model
                           and (element == "ALL" or element in r["elements"])
                           and (domain != "all_models_supported" or r["formula"] in supported)]
                    if not sub:
                        continue
                    e = np.array([r["error_meV_atom"] for r in sub])
                    output.append(dict(dataset=dataset, protocol=protocol, domain=domain, element=element,
                        model=model, n=len(e), supported_count=sum(r["supported"] for r in sub),
                        rmse_meV_atom=float(np.sqrt(np.mean(e**2))), mae_meV_atom=float(np.mean(abs(e))),
                        bias_meV_atom=float(np.mean(e))))
    return output

def source_comparison(predictions):
    """Equal-source-block descriptive scores on paired, identical predictions."""
    groups_out, paired_out = [], []
    for dataset in sorted({r["dataset"] for r in predictions}):
        rr = [r for r in predictions if r["dataset"] == dataset and r["protocol"] == "source_block"]
        supported = {r["formula"] for r in rr} - {r["formula"] for r in rr if not r["supported"]}
        for domain in ("all_with_M0_fallback", "all_models_supported"):
            for element in ("ALL", *sorted(TARGETS)):
                subset = [r for r in rr if (element == "ALL" or element in r["elements"])
                          and (domain != "all_models_supported" or r["formula"] in supported)]
                scores = {}
                for fold in sorted({r["fold"] for r in subset}):
                    scores[fold] = {}
                    for model in MODELS:
                        vals = [r for r in subset if r["fold"] == fold and r["model"] == model]
                        if not vals:
                            continue
                        losses = [r["error_meV_atom"]**2 for r in vals]
                        scores[fold][model] = float(np.mean(losses))
                        groups_out.append(dict(dataset=dataset,domain=domain,element=element,fold=fold,
                            model=model,n=len(vals),rmse_meV_atom=float(np.sqrt(np.mean(losses))),
                            supported_count=sum(r["supported"] for r in vals)))
                for model in MODELS:
                    if model == "M0":
                        continue
                    blocks = [v for v in scores.values() if model in v and "M0" in v]
                    if not blocks:
                        continue
                    delta = np.array([v["M0"]-v[model] for v in blocks])
                    paired_out.append(dict(dataset=dataset,domain=domain,element=element,model=model,
                        n_source_blocks=len(blocks),equal_block_rmse_meV_atom=float(np.sqrt(np.mean([v[model] for v in blocks]))),
                        m0_equal_block_rmse_meV_atom=float(np.sqrt(np.mean([v["M0"] for v in blocks]))),
                        mean_m0_minus_model_squared_loss_meV2_atom2=float(np.mean(delta)),
                        descriptive_standard_error_meV2_atom2=float(np.std(delta,ddof=1)/np.sqrt(len(delta))) if len(delta)>1 else None,
                        status="descriptive_only_correlated_sources"))
    return groups_out, paired_out


def reaction_tests(data, dataset, anchor_keys):
    """Derived oxide reaction comparisons, not independent measurements.

    Fit while withholding all solid participants and linked source groups.
    Elemental oxygen may balance the reaction (formation enthalpy zero).
    """
    lookup = {r.formula: r for r in data}
    recipes = [
        ("BaCeO3", ["BaO", "CeO2"]), ("SrCeO3", ["SrO", "CeO2"]),
        ("CeAlO3", ["Ce2O3", "Al2O3"]), ("CeCrO3", ["Ce2O3", "Cr2O3"]),
        ("ZnSb2O6", ["ZnO", "Sb2O4"]), ("MgSb2O6", ["MgO", "Sb2O4"]),
        ("CaSb2O6", ["CaO", "Sb2O4"]), ("BaSb2O6", ["BaO", "Sb2O4"]),
        ("SrSb2O6", ["SrO", "Sb2O4"]), ("BiSbO4", ["Bi2O3", "Sb2O4"]),
        ("Mg2SnO4", ["MgO", "SnO2"]), ("La2Sn2O7", ["La2O3", "SnO2"]),
        ("LaInO3", ["La2O3", "In2O3"]), ("ZnIn2O4", ["ZnO", "In2O3"]),
        ("LiNbO3", ["Li2O", "Nb2O5"]), ("LiTaO3", ["Li2O", "Ta2O5"]),
    ]
    out = []
    for product, reagents in recipes:
        names = [key(product), *(key(f) for f in reagents)]
        if any(f not in lookup for f in names):
            out.append(dict(dataset=dataset, product=product, status="missing_participant",
                            missing=[f for f in names if f not in lookup]))
            continue
        p, *rs = [lookup[f] for f in names]
        els = sorted(set(p.composition)-{"O"})
        a = np.array([[r.composition.get(e, 0.) for r in rs] for e in els])
        b = np.array([p.composition[e] for e in els])
        coeff = np.linalg.lstsq(a, b, rcond=None)[0]
        if (np.linalg.matrix_rank(a) != len(rs) or np.any(coeff <= 0)
                or not np.allclose(a @ coeff, b, atol=1e-8)
                or any(set(r.composition)-{"O", *els} for r in rs)):
            out.append(dict(dataset=dataset, product=product, status="unbalanced_recipe"))
            continue
        delta_o2 = (p.composition["O"] - sum(c*r.composition["O"] for c,r in zip(coeff,rs)))/2
        train, groups, anchors = source_training(data, [p,*rs], anchor_keys)
        if len(train) < 3:
            out.append(dict(dataset=dataset, product=product, status="insufficient_training"))
            continue
        expt = p.experimental - sum(c*r.experimental for c,r in zip(coeff,rs))
        for model in MODELS:
            pars = fit(train, model)
            corrected = {r.formula: (r.calculated + r.n*predict(r, model, pars)[0],
                                     predict(r, model, pars)[1]) for r in [p,*rs]}
            missing = sorted(set().union(*(set(v[1]) for v in corrected.values())))
            pred = corrected[p.formula][0] - sum(c*corrected[r.formula][0] for c,r in zip(coeff,rs))
            out.append(dict(dataset=dataset, product=product, product_reduced_formula=p.formula,
                            reactants=dict(zip((r.formula for r in rs), map(float,coeff))),
                            oxygen_molecules_consumed=float(delta_o2), model=model,
                            experimental_eV_per_product_reduced_formula=float(expt),
                            predicted_eV_per_product_reduced_formula=float(pred),
                            error_meV_per_product_atom=1000*float(pred-expt)/p.n,
                            missing_terms=missing, train_count=len(train),
                            excluded_groups=groups, excluded_anchor_formulas=anchors,
                            status="diagnostic_derived_reaction"))
    return out

def load_rows(path):
    result = {}
    for r in rows(path):
        f = key(r["formula"])
        need(f not in result, f"Duplicate reduced formula {f} in {path}")
        for k in ("experimental_formation_eV_per_formula", "calculated_formation_eV_per_formula",
                  "experimental_uncertainty_eV_per_formula", "e_above_sampled_hull_eV_per_atom"):
            r[k] = float(r[k]) if r.get(k) else None
        need(all(math.isfinite(r[k]) for k in ("experimental_formation_eV_per_formula",
             "calculated_formation_eV_per_formula", "experimental_uncertainty_eV_per_formula"))
             and r["experimental_uncertainty_eV_per_formula"] > 0, f"Bad thermochemistry for {f}")
        result[f] = r
    return result

def add_cerates(root, old, cal, prov, mu, expanded):
    from pymatgen.core import Structure
    from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    oldprov = read(old/"provenance.json")
    for name, digest in oldprov["inputs"].items():
        need(sha(cal/name) == digest, f"Transfer source changed: {name}")
    need(oldprov["backend"] == prov["relaxation_signature"], "Transfer backend differs")
    inventory = rows(cal/"sampled_raw_hull_inventory.csv")
    added = []
    for f,h,u in (("BaCeO3",-1690.,2.5),("SrCeO3",-1687.1,2.7)):
        k = key(f)
        need(k not in expanded, f"Duplicate cerate {k}")
        d = read(old/(f+".json"))
        source, pos = old/(f+"_source.POSCAR"), old/(f+".POSCAR")
        need(d["signature"] == prov["relaxation_signature"]
             and d["checkpoint"] == prov["checkpoint_sha256"]
             and sha(source) == d["source"] and sha(pos) == d["hash"],
             f"Cerate cache differs: {f}")
        s,b = Structure.from_file(source), Structure.from_file(pos)
        need(len(s) == len(b) == d["n"] and 0 <= d["force"] <= d["signature"]["fmax"]+1e-8
             and math.isfinite(d["energy"]), f"Cerate relaxation invalid: {f}")
        c = comp(f)
        for t in (s,b):
            need(t.is_ordered and comp(t.composition) == c
                 and SpacegroupAnalyzer(t,symprec=.05).get_space_group_number() == 62,
                 f"Cerate phase identity changed: {f}")
        e = d["energy"]/len(b)*c.num_atoms-sum(c[el]*mu[el] for el in c.get_el_amt_dict())
        competitors = [PDEntry(comp(v["formula"]),float(v["formation_eV_per_formula"]))
                       for v in inventory if set(comp(v["formula"]).get_el_amt_dict()) <= set(c.get_el_amt_dict())]
        for anchor in ("CeO2",f[:2]+"O"):
            need(any(key(v.composition) == key(anchor) for v in competitors), f"Missing {anchor}")
        entry = PDEntry(c,e)
        gap = float(PhaseDiagram(competitors+[entry]).get_e_above_hull(entry))
        need(gap <= prov["raw_hull_threshold_eV_per_atom"]+1e-10, f"Cerate sampled hull: {f}")
        expanded[k] = dict(formula=k, structure_path=str(pos), oxide_type="oxide", source_group="cerates",
            source="S0021961497903025; 298 K literature; conditional phase-matched cerates",
            experimental_formation_eV_per_formula=h/96.4853321233,
            calculated_formation_eV_per_formula=float(e), experimental_uncertainty_eV_per_formula=u/96.4853321233,
            selected_mpid=d["mpid"], e_above_sampled_hull_eV_per_atom=gap,
            fit_policy="sensitivity")
        added.append(k)
    return added

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", default="M1_Sb_In_batch_audit")
    parser.add_argument("--cerates", default="Ce_Sb_transfer_audit_v3",
                        help="Existing v3 cache; no new relaxation or download")
    parser.add_argument("--config", default="input_M1_curated_v2.toml")
    parser.add_argument("--checkpoint", default=str(Path.home()/".cache/mace/macemh1model"))
    parser.add_argument("--out", default="M2_M3_calibration_audit")
    args = parser.parse_args(argv)
    import sys
    if sys.version_info >= (3,11):
        import tomllib
    else:
        import tomli as tomllib
    from pymatgen.core import Structure
    from dopingflow.refs import _parse_ref_config, _relaxation_signature
    from dopingflow.corrections import validate_reference_energy_provenance
    from dopingflow.correction_model_selection import ModelSelectionConfig, select_correction_model_family
    from importlib.metadata import version
    root = Path.cwd().resolve()
    cal, old, out, cfg = [(root/p).resolve() for p in (args.calibration,args.cerates,args.out,args.config)]
    need(root in out.parents and not out.exists() and "reference_structures" not in out.relative_to(root).parts
         and not any(p == out or p in out.parents or out in p.parents for p in (cal,old,cfg)),
         "Use a new isolated output directory under refit_project")
    raw = tomllib.loads(cfg.read_text())
    prov = read(cal/"run_provenance.json")
    reference = root/"reference_structures/reference_energies.json"
    for field, p in (("config_sha256",cfg),("reference_json_sha256",reference),
                     ("checkpoint_sha256",Path(args.checkpoint).expanduser())):
        need(sha(p) == prov[field], f"Provenance mismatch: {field}")
    need(_relaxation_signature(_parse_ref_config(raw,root),root=root) == prov["relaxation_signature"],
         "Current relaxation signature differs from audited data")
    validate_reference_energy_provenance(read(reference))
    mu = read(cal/"elemental_mu_eV_per_atom.json")
    primary = load_rows(cal/"primary_fit_rows.csv")
    expanded = load_rows(cal/"expanded_sensitivity_fit_rows.csv")
    need(all(f in expanded and all(r[k] == expanded[f][k] for k in
         ("experimental_formation_eV_per_formula","calculated_formation_eV_per_formula",
          "experimental_uncertainty_eV_per_formula","structure_path")) for f,r in primary.items()),
         "Primary and expanded input disagree")
    previous = read(cal/"model_selection_results.json")
    reproduction = {}
    for label, data in (("primary",primary),("expanded_sensitivity",expanded)):
        for scope in ("all_cations","target_only_conditional"):
            name = label+"_"+scope
            els = TARGETS if scope == "target_only_conditional" else TARGETS | set().union(
                *(set(comp(f).get_el_amt_dict())-{"O"} for f in data))
            fitted = select_correction_model_family(list(data.values()),raw,
                selection_config=ModelSelectionConfig(**prov["thresholds"]),target_elements=sorted(els)).to_dict()
            was = previous[name]
            need(str(fitted["selected_family"]).lower() == str(was["selected_family"]).lower()
                 and set(fitted["report"]["admitted_m1_elements"]) == set(was["report"]["admitted_m1_elements"]),
                 f"Archived selection mismatch: {name}")
            for metric in ("m0_loo_rmse_eV_per_atom","m1_loo_rmse_eV_per_atom"):
                a,b = fitted["report"][metric],was["report"][metric]
                need((a is None and b is None) or (a is not None and b is not None and abs(a-b)<1e-8),
                     f"Archived RMSE mismatch: {name}/{metric}")
            reproduction[name] = {k:fitted["report"].get(k) for k in
                ("selected_family","m0_loo_rmse_eV_per_atom","m1_loo_rmse_eV_per_atom","admitted_m1_elements")}
    print("ALL FOUR ARCHIVED M0/M1 FITS AND BACKEND SIGNATURE: REPRODUCED",flush=True)
    added = add_cerates(root,old,cal,prov,mu,expanded)
    # Verify identities and snapshot all exact relaxed structures, including
    # failed feature assignments. Prior batch audit validated their energies;
    # this audit does not regenerate or claim independent MACE validation.
    entries, exclusions, inventory = {}, [], []
    for f,r in expanded.items():
        p = Path(r["structure_path"])
        if not p.is_absolute():
            p = root/p
        s = Structure.from_file(p)
        need(s.is_ordered and comp(s.composition) == comp(f), f"Structural identity mismatch: {f}")
        record = dict(formula=f, structure_path=str(p), structure_sha256=sha(p),
                      source=r.get("source"), source_group=group(r), primary=f in primary,
                      experimental=r["experimental_formation_eV_per_formula"],
                      calculated=r["calculated_formation_eV_per_formula"],
                      uncertainty=r["experimental_uncertainty_eV_per_formula"],
                      selected_mpid=r.get("selected_mpid") or r.get("mpid"),
                      sampled_hull_eV_atom=r.get("e_above_sampled_hull_eV_per_atom"))
        try:
            e = make_entry(r,s)
            # Verify cerate CeO6 explicitly using exact existing CCE definition.
            if f in added:
                need(abs(e.features["M3"]["bond:Ce4+"]/e.features["M2"]["state:Ce4+"]-6)<1e-8,
                     "Cerate Ce coordination differs")
            entries[f] = e
            record.update(assignment=e.assignment, features=e.features, status="common_domain")
        except (ValueError, KeyError) as exc:
            if f in added or f == key("Sb2O4"):
                raise ValueError(f"Mandatory transfer feature failed for {f}: {exc}") from exc
            exclusions.append(dict(formula=f,primary=f in primary,reason=str(exc)))
            record["status"] = "excluded_from_common_domain"
        inventory.append(record)
    anchor_keys = {g:{key(f) for f in fs.split()} for g,fs in ANCHORS.items()}
    prediction_rows, fold_rows, reactions, full_fits = [], [], [], {}
    datasets = {"primary":[entries[f] for f in primary if f in entries],
                "expanded":[entries[f] for f in expanded if f in entries]}
    for label, data in datasets.items():
        need(len(data)>=8, f"Too few rows with all features: {label}")
        print(f"{label}: {len(data)} common-domain rows",flush=True)
        a,b = validate(data,label,anchor_keys)
        prediction_rows.extend(a); fold_rows.extend(b)
        reactions.extend(reaction_tests(data,label,anchor_keys))
        full_fits[label] = {}
        for model in MODELS:
            co, pars, support = fit(data,model)
            full_fits[label][model] = dict(oxygen_eV_per_O=co, residual_coefficients=pars,
                                           formula_support=support, status="diagnostic_only")
    summary = metrics(prediction_rows)
    group_metrics, paired_metrics = source_comparison(prediction_rows)
    out.mkdir()
    csvout(out/"input_inventory.csv",inventory)
    csvout(out/"feature_exclusions.csv",exclusions)
    csvout(out/"heldout_predictions.csv",prediction_rows)
    csvout(out/"folds.csv",fold_rows)
    csvout(out/"rmse_meV_atom.csv",summary)
    csvout(out/"source_group_rmse.csv",group_metrics)
    csvout(out/"paired_source_comparison.csv",paired_metrics)
    csvout(out/"reaction_validation.csv",reactions)
    dump(out/"diagnostic_parameters.json",full_fits)
    shutil.copyfile(__file__,out/"script_used.py")
    dump(out/"SUMMARY.json",dict(status="AUDIT ONLY; no model activation", archived_selection=reproduction,
        primary_input_rows=len(primary), expanded_input_rows=len(expanded), cerates_added=added,
        common_primary=len(datasets["primary"]), common_expanded=len(datasets["expanded"]),
        feature_excluded=len(exclusions), ridge=RIDGE, min_formula_support=MIN_SUPPORT,
        model_semantics="Fold-local unweighted per-atom M0; ridge residuals using cation, formal-state or CCE bond counts",
        caveats=["Nominal state hypotheses, not electronic charges",
                 "All-model support subset excludes incomplete feature coverage by any held-out model",
                 "Shared-anchor removals approximate unknown thermochemical covariance",
                 "No recalculation of archived MACE energies; derived reaction tests are diagnostic",
                 "No validation against doped/vacancy structures; no trained model is publishable from this audit"],
        input_hashes={str(p):sha(p) for p in [cfg,reference,cal/"primary_fit_rows.csv",
             cal/"expanded_sensitivity_fit_rows.csv",cal/"model_selection_results.json",cal/"run_provenance.json",
             cal/"elemental_mu_eV_per_atom.json",cal/"sampled_raw_hull_inventory.csv",old/"provenance.json",
             old/"BaCeO3.json",old/"SrCeO3.json"]},
        script_sha256=sha(__file__), prior_backend=prov["relaxation_signature"],
        package_versions={p:version(p) for p in ("dopingflow","pymatgen","numpy")}))
    for r in summary:
        if r["dataset"] == "expanded" and r["protocol"] == "source_block" and r["domain"] == "all_with_M0_fallback" and r["element"] in ("ALL","Ce","Sb","In","Sn"):
            print(f"{r['element']:3s} {r['model']:3s} RMSE {r['rmse_meV_atom']:8.3f} meV/atom | supported {r['supported_count']}/{r['n']}")
    print(f"Saved {out}; official correction models unchanged.",flush=True)

if __name__ == "__main__":
    main()
