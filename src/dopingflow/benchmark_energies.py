"""Reference-invariant energy metrics for MLIP benchmarking.

Auxiliary geometries have explicit roles and never enter timing, force or raw
energy statistics for the test dataset. All energies are evaluated independently
with each calculator, including DFT.
"""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import math

ENERGY_METRICS = {
    "relative_energy_mae": ("Relative energy", "meV/atom"),
    "aligned_energy_mae": ("Element-wise aligned energy (held-out)", "meV/atom"),
    "formation_energy_mae": ("Formation energy", "meV/atom"),
    "atomization_energy_mae": ("Atomization energy", "meV/atom"),
    "cohesive_energy_mae": ("Cohesive energy", "meV/atom"),
    "vacancy_energy_mae": ("Oxygen vacancy formation energy", "meV/vacancy"),
    "adsorption_energy_mae": ("Adsorption energy", "meV/molecule"),
    "raw_energy_mae": ("Raw energy (diagnostic)", "meV/atom"),
}
OPTIONAL = ("aligned", "formation", "atomization", "cohesive", "vacancy", "adsorption")


def _counts(record):
    return Counter(record["geometry"]["numbers"])


def add_auxiliary(config, root, records, references):
    from dopingflow.mlip_benchmark import _read, geometry, _identity, _labels
    options = config.get("energy_metrics", {})
    enabled = set(options.get("enabled", []))
    if enabled - set(OPTIONAL):
        raise ValueError("Unknown optional energy metrics: " + str(sorted(enabled - set(OPTIONAL))))
    if not enabled:
        return records, references
    mode = config.get("dft", {}).get("mode", "import")
    external = {}
    external_path = config.get("dft", {}).get("reference_file")
    if external_path and mode != "run":
        for _, _, atoms in _read((root / Path(external_path).expanduser()).resolve()):
            label = _labels(atoms)
            if label is not None:
                key = _identity(geometry(atoms))
                if key in external and external[key] != label:
                    raise ValueError("Conflicting auxiliary DFT labels")
                external[key] = label
    # Generate a single neutral reference geometry for every element of the
    # actual test set (not scaling replicas or calibration-only elements).
    if enabled.intersection(("atomization", "cohesive")):
        atomic_mode = options.get("atomic_reference_mode", "manual" if options.get("atomic_references") else "automatic")
        if atomic_mode not in ("automatic", "manual"):
            raise ValueError("Atomic reference mode must be automatic or manual")
        if atomic_mode == "manual" and not options.get("atomic_references"):
            raise ValueError("Manual atomic reference mode requires a reference file or directory")
        if atomic_mode == "automatic":
            from ase import Atoms
            from ase.data import chemical_symbols
            box = float(options.get("atomic_box_A", 20.0))
            if not math.isfinite(box) or box < 10:
                raise ValueError("Atomic reference cubic box must be finite and at least 10 Å")
            elements = sorted({z for r in records if not r["scaling"] and not r.get("energy_role")
                               for z in r["geometry"]["numbers"]})
            for z in elements:
                symbol = chemical_symbols[z]
                atoms = Atoms(numbers=[z], positions=[[box/2]*3],
                              cell=[box]*3, pbc=True, charges=[0.0], magmoms=[0.0])
                g = geometry(atoms)
                sid = f"atomic:auto_{symbol}:0"
                records.append(dict(id=sid, geometry=g, category="atomic", scaling=False,
                                    energy_role="atomic", atomic_hund=True,
                                    atomic_reference_origin="automatic"))
                if mode != "run" and _identity(g) in external:
                    references[sid] = external[_identity(g)]
    roles = {"calibration": ("alignment_structures", {"aligned"}),
             "elemental": ("elemental_references", {"formation"}),
             "atomic": ("atomic_references", {"atomization", "cohesive"}),
             "reaction": ("reaction_references", {"vacancy", "adsorption"})}
    test_keys = {_identity(r["geometry"]) for r in records if not r["scaling"]}
    for role, (field, relevant) in roles.items():
        if not (enabled & relevant) or not options.get(field):
            continue
        if role == "atomic" and atomic_mode == "automatic":
            continue
        path = (root / Path(options[field]).expanduser()).resolve()
        seen = set()
        for name, frame, atoms in _read(path):
            g = geometry(atoms)
            key = _identity(g)
            if role == "calibration" and key in test_keys:
                raise ValueError("Alignment calibration overlaps test geometries; use a separate held-out dataset")
            if role == "calibration" and key in seen:
                raise ValueError("Duplicate alignment calibration geometry")
            seen.add(key)
            if role == "elemental" and len(set(g["numbers"])) != 1:
                raise ValueError(f"Elemental reference {name} is not elemental")
            if role == "atomic" and len(atoms) != 1:
                raise ValueError(f"Atomic reference {name} must contain exactly one atom")
            sid = f"{role}:{name}:{frame}"
            if any(r["id"] == sid for r in records):
                raise ValueError(f"Duplicate auxiliary reference {sid}")
            records.append(dict(id=sid, geometry=g, category=role, scaling=False, energy_role=role))
            if mode != "run":
                label = external.get(key)
                if label is None:
                    label = _labels(atoms)
                if label is not None:
                    references[sid] = label
    return records, references


def load_reactions(config, root, dataset):
    options = config.get("energy_metrics", {})
    enabled = set(options.get("enabled", []))
    if not enabled.intersection(("vacancy", "adsorption")) or not options.get("reaction_manifest"):
        return []
    path = (root / Path(options["reaction_manifest"]).expanduser()).resolve()
    aliases = defaultdict(list)
    by_id = {r["id"]: r for r in dataset if not r["scaling"]}
    for sid in by_id:
        aliases[sid].append(sid)
        # Regular IDs: 000000:file:frame; auxiliary IDs: role:file:frame.
        aliases[sid.split(":", 1)[1]].append(sid)
    groups = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not {"reaction_id", "kind", "structure_id", "coefficient", "normalize_by"} <= set(reader.fieldnames or []):
            raise ValueError("Reaction CSV needs reaction_id,kind,structure_id,coefficient,normalize_by")
        for row in reader:
            name, kind = row["reaction_id"].strip(), row["kind"].strip().lower()
            if kind not in ("vacancy", "adsorption"):
                raise ValueError(f"Invalid reaction kind: {kind}")
            if kind not in enabled:
                continue
            candidates = list(dict.fromkeys(aliases.get(row["structure_id"].strip(), [])))
            if len(candidates) != 1:
                raise ValueError(f"Unknown or ambiguous reaction structure: {row['structure_id']}")
            coeff, norm = float(row["coefficient"]), float(row["normalize_by"])
            if not name or not math.isfinite(coeff) or not coeff or not math.isfinite(norm) or norm <= 0:
                raise ValueError("Reaction coefficients must be finite and nonzero; normalization positive")
            item = groups.setdefault(name, dict(id=name, kind=kind, normalization=norm, terms={}))
            if item["kind"] != kind or item["normalization"] != norm:
                raise ValueError(f"Inconsistent reaction metadata: {name}")
            sid = candidates[0]
            if sid in item["terms"]:
                raise ValueError(f"Duplicate reaction term: {name}, {sid}")
            item["terms"][sid] = coeff
    for item in groups.values():
        balance = defaultdict(float)
        for sid, coeff in item["terms"].items():
            for z, count in _counts(by_id[sid]).items():
                balance[z] += coeff * count
        if len(item["terms"]) < 2 or not any(c < 0 for c in item["terms"].values()) or not any(c > 0 for c in item["terms"].values()) or any(abs(v) > 1e-8 for v in balance.values()):
            raise ValueError(f"Unbalanced or empty reaction: {item['id']}")
    return list(groups.values())


def _valid(values, sid):
    v = values.get(sid, {})
    return v.get("status") == "ok" and isinstance(v.get("energy"), (int, float)) and math.isfinite(v["energy"])


def _references(dataset, role):
    result = {}
    for r in dataset:
        if r.get("energy_role") != role:
            continue
        counts = _counts(r)
        if len(counts) != 1 or (role == "atomic" and sum(counts.values()) != 1):
            raise ValueError(f"Invalid {role} reference: {r['id']}")
        z, n = next(iter(counts.items()))
        if z in result:
            raise ValueError(f"Choose exactly one {role} reference per element: atomic number {z}")
        result[z] = (r["id"], n)
    return result


def energy_analysis(dataset, refs, pred, config, reactions):
    """Return metrics, per-sample values and diagnostics. Missing data are not zeros."""
    import numpy as np
    enabled = set(config.get("energy_metrics", {}).get("enabled", []))
    regular = [r for r in dataset if not r["scaling"] and not r.get("energy_role")]
    metrics, detail, diagnostics = {}, [], {}
    def record(kind, sid, dft, ml, unit):
        detail.append(dict(metric=kind, structure=sid, dft=float(dft), ml=float(ml),
                           error=float(ml-dft), units=unit))
    def summarize(kind, expected):
        errors = [r["error"] for r in detail if r["metric"] == kind]
        metrics.update({kind+"_energy_mae": float(np.mean(np.abs(errors))) if errors else None,
                        kind+"_energy_rmse": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
                        kind+"_count": len(errors), kind+"_expected": expected})
    for role, kinds in (("elemental", ("formation",)), ("atomic", ("atomization", "cohesive"))):
        selected = [k for k in kinds if k in enabled]
        if not selected:
            continue
        inventory = _references(dataset, role)
        missing = sorted({z for r in regular for z in _counts(r)} - set(inventory))
        unavailable = sorted(z for z, (sid, _) in inventory.items() if not (_valid(refs,sid) and _valid(pred,sid)))
        from ase.data import chemical_symbols
        diagnostics[role] = dict(missing_atomic_numbers=missing, unavailable_atomic_numbers=unavailable,
                                 missing_elements=[chemical_symbols[z] for z in missing],
                                 unavailable_elements=[chemical_symbols[z] for z in unavailable],
                                 reference_energies_eV_per_atom={chemical_symbols[z]: {
                                     "structure_id": sid,
                                     "dft": refs[sid]["energy"]/n if _valid(refs,sid) else None,
                                     "ml": pred[sid]["energy"]/n if _valid(pred,sid) else None,
                                     "dft_error": refs.get(sid, {}).get("error"),
                                     "ml_error": pred.get(sid, {}).get("error")}
                                     for z,(sid,n) in inventory.items()})
        for r in regular:
            sid, counts = r["id"], _counts(r)
            if not (_valid(refs,sid) and _valid(pred,sid)) or not set(counts) <= set(inventory):
                continue
            if any(z in unavailable for z in counts):
                continue
            n = sum(counts.values())
            vals = []
            for source in (refs, pred):
                baseline = sum(count * source[inventory[z][0]]["energy"]/inventory[z][1] for z,count in counts.items())
                vals.append(1000*(source[sid]["energy"]-baseline)/n)
            for k in selected:
                if k == "cohesive" and not all(r["geometry"]["pbc"]):
                    continue
                sign = -1 if k == "atomization" else 1
                record(k, sid, sign*vals[0], sign*vals[1], "meV/atom")
        for k in selected:
            summarize(k, sum(k != "cohesive" or all(r["geometry"]["pbc"]) for r in regular))
    if "aligned" in enabled:
        calibration = [r for r in dataset if r.get("energy_role") == "calibration"]
        elements = sorted({z for r in regular for z in _counts(r)})
        def features(r):
            counts = _counts(r)
            return [counts[z]/sum(counts.values()) for z in elements]
        try:
            if not calibration or not elements:
                raise ValueError("Provide separate alignment calibration structures")
            if any(not (_valid(refs,r["id"]) and _valid(pred,r["id"])) for r in calibration):
                raise ValueError("Incomplete alignment calibration energies")
            if any(set(_counts(r)) - set(elements) for r in calibration):
                raise ValueError("Alignment calibration contains elements outside the test scope")
            x = np.asarray([features(r) for r in calibration])
            y = np.asarray([(pred[r["id"]]["energy"]-refs[r["id"]]["energy"])/sum(_counts(r).values()) for r in calibration])
            if len(x) <= len(elements) or np.linalg.matrix_rank(x) < len(elements) or np.linalg.cond(x) > 1e8:
                raise ValueError("Alignment calibration needs independent compositions, full rank and more samples than elements")
            b = np.linalg.lstsq(x, y, rcond=None)[0]
            diagnostics["aligned"] = dict(offsets_eV=dict(zip(map(str,elements),map(float,b))), calibration_count=len(x), condition_number=float(np.linalg.cond(x)))
            for r in regular:
                sid = r["id"]
                if _valid(refs,sid) and _valid(pred,sid):
                    n = sum(_counts(r).values())
                    record("aligned",sid,1000*refs[sid]["energy"]/n,
                           1000*(pred[sid]["energy"]/n - np.dot(features(r),b)), "meV/atom")
        except ValueError as exc:
            diagnostics["aligned"] = {"error": str(exc)}
        summarize("aligned",len(regular))
    for kind in ("vacancy","adsorption"):
        if kind not in enabled:
            continue
        selected = [r for r in reactions if r["kind"] == kind]
        for r in selected:
            if all(_valid(refs,sid) and _valid(pred,sid) for sid in r["terms"]):
                vals = [1000*sum(coeff*source[sid]["energy"] for sid,coeff in r["terms"].items())/r["normalization"] for source in (refs,pred)]
                record(kind,r["id"],*vals,ENERGY_METRICS[kind+"_energy_mae"][1])
        summarize(kind,len(selected))
        diagnostics[kind] = {"requested_reactions": len(selected)}
    return metrics, detail, diagnostics
