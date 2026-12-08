"""System-specific, multi-environment MLIP benchmarking (independent of run-all)."""
from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

try:
    import tomllib
except ImportError:
    import tomli as tomllib

from dopingflow.benchmark_worker import atomic_json, digest
from dopingflow.environments import run_worker

BACKENDS = ("mace", "grace", "uma", "m3gnet", "dpa4", "dpa4c")


def load_config(path):
    with Path(path).open("rb") as handle:
        return tomllib.load(handle)["mlip_benchmark"]


def geometry(atoms):
    return dict(numbers=atoms.numbers.tolist(), positions=atoms.positions.tolist(),
                cell=atoms.cell.array.tolist(), pbc=atoms.pbc.tolist(),
                magmoms=atoms.get_initial_magnetic_moments().tolist(),
                charges=atoms.get_initial_charges().tolist())


def _identity(g):
    # Allow harmless serialization roundoff, while preserving site order and PBC.
    import numpy as np
    return digest({k: np.round(v, 8).tolist() if k in ("positions", "cell", "magmoms", "charges")
                   else v for k, v in g.items()})


def _labels(atoms):
    import numpy as np
    results = getattr(atoms.calc, "results", {})
    if "energy" not in results or "forces" not in results:
        return None
    energy = float(results["energy"])
    forces = np.asarray(results["forces"], dtype=float)
    stress = results.get("stress")
    if stress is not None:
        from ase.stress import full_3x3_to_voigt_6_stress
        stress = np.asarray(stress, dtype=float)
        if stress.shape == (3, 3):
            stress = full_3x3_to_voigt_6_stress(stress)
        if stress.shape != (6,) or not np.isfinite(stress).all():
            raise ValueError("Invalid reference stress")
        stress = stress.tolist()
    if not math.isfinite(energy) or forces.shape != (len(atoms), 3) or not np.isfinite(forces).all():
        raise ValueError("Invalid reference energy or forces")
    return dict(status="ok", energy=energy, forces=forces.tolist(), stress=stress,
                seconds=None, timing_kind="imported")


def _read(path):
    from ase.io import read
    if path.is_dir():
        paths = sorted(p for p in path.iterdir() if p.is_file() and
                       (p.suffix.lower() in (".xyz", ".extxyz", ".vasp", ".poscar", ".cif", ".traj")
                        or p.name in ("POSCAR", "CONTCAR", "OUTCAR", "vasprun.xml")))
    else:
        paths = [path]
    if not paths:
        raise ValueError(f"No supported structure files in {path}")
    for p in paths:
        for i, atoms in enumerate(read(str(p), index=":")):
            if len(atoms) == 0:
                raise ValueError(f"Empty structure: {p}")
            yield p.name, i, atoms


def make_dataset(config, root):
    root = Path(root)
    source = (root / Path(config["structures"]).expanduser()).resolve()
    records, references = [], {}
    dft = config.get("dft", {})
    mode = dft.get("mode", "import")
    if mode not in ("import", "run", "hybrid"):
        raise ValueError("DFT mode must be import, run or hybrid")
    external = {}
    if dft.get("reference_file") and mode != "run":
        for _, _, a in _read((root / Path(dft["reference_file"]).expanduser()).resolve()):
            key = _identity(geometry(a))
            label = _labels(a)
            if label is not None:
                if key in external and external[key] != label:
                    raise ValueError("Conflicting DFT labels for identical geometry")
                external[key] = label
    first = None
    for name, i, a in _read(source):
        if first is None:
            first = a
        g = geometry(a)
        key = _identity(g)
        sid = f"{len(records):06d}:{name}:{i}"
        category = str(a.info.get("category", name))
        records.append(dict(id=sid, geometry=g, category=category, scaling=False))
        if mode != "run":
            # A separate reference dataset takes priority. Inline labels must be DFT.
            label = external.get(key) if dft.get("reference_file") else _labels(a)
            if label is not None:
                references[sid] = label
    if first is None:
        raise ValueError("No benchmark structures found")
    for repeat in config.get("scaling_repeats", []):
        if len(repeat) != 3 or any(type(x) is not int or x < 1 for x in repeat):
            raise ValueError("Each scaling repeat must contain three positive integers")
        a = first.repeat(tuple(repeat))
        records.append(dict(id="scale:" + "x".join(map(str, repeat)), geometry=geometry(a),
                            category="scaling", scaling=True))
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("Duplicate scaling repeats")
    return records, references


def _positive_int(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def jobs(config, root):
    if config.get("execution_mode", "sequential") != "sequential":
        raise ValueError("Only sequential execution is supported in this release")
    common = dict(threads=_positive_int(config.get("cpu_threads", 1), "cpu_threads"),
                  warmup_runs=_positive_int(config.get("warmup_runs", 2), "warmup_runs", 0),
                  timing_repeats=_positive_int(config.get("timing_repeats", 5), "timing_repeats"),
                  stress=bool(config.get("stress", False)), resume=bool(config.get("resume", True)))
    envs = config.get("environments", {})
    result = []
    names = set()
    for model in config.get("models", []):
        name = str(model["name"]).strip()
        backend = model["backend"]
        if not name or name in names or backend not in BACKENDS:
            raise ValueError(f"Invalid or duplicate model name/backend: {name}, {backend}")
        names.add(name)
        env = model.get("environment", backend)
        if env not in envs:
            raise ValueError(f"Missing environment mapping: {env}")
        checkpoint = str(model.get("model", ""))
        from dopingflow.dpa_models import is_dpa_model_name, deployment_spec
        if not is_dpa_model_name(checkpoint) and ("/" in checkpoint or "\\" in checkpoint or Path(checkpoint).suffix in (".pt", ".pt2", ".model", ".pth")):
            checkpoint = str((Path(root) / Path(checkpoint).expanduser()).absolute())
        for device in model.get("devices", config.get("devices", ["cpu"])):
            if device not in ("cpu", "cuda"):
                raise ValueError("Device must be cpu or cuda")
            spec = deployment_spec(checkpoint)
            if spec and (backend != "dpa4c" or device != spec[1]):
                raise ValueError(f"{name}: prepared DPA4C archive targets {spec[1]}, not {device}.")
            j = dict(common, backend=backend, model=checkpoint, task=str(model.get("task", "")),
                     name=name, device=device, gpu_id=_positive_int(model.get("gpu_id", 0), "gpu_id", 0))
            result.append((j, envs[env]))
    if not result:
        raise ValueError("Select at least one ML model")
    if len({(j["name"], j["device"]) for j, _ in result}) != len(result):
        raise ValueError("Duplicate model/device combination")
    from dopingflow.benchmark_catalog import ordered_entries
    return ordered_entries(result, config.get("model_order"), lambda pair: (pair[0]["name"], pair[0]["device"]))


def _job_dir(output, job, env):
    label = re.sub(r"[^a-zA-Z0-9_-]+", "_", job["name"])[:60]
    return output / "workers" / (label + "-" + job["device"] + "-" + digest([{k: v for k, v in job.items() if k != "resume"}, env])[:12])


def launch(job, env, root, output, dataset, probe=False):
    folder = _job_dir(output, job, env)
    folder.mkdir(parents=True, exist_ok=True)
    request = folder / ("probe_request.json" if probe else "request.json")
    atomic_json(request, dict(job=job, dataset=dataset))
    target = folder / "probe" if probe else folder
    if not probe:
        # Never mistake old results for results of a failed current process.
        (folder / "results.json").unlink(missing_ok=True)
    log = folder / ("probe.log" if probe else "worker.log")
    try:
        module = "dopingflow.benchmark_worker" if job["backend"] == "gpaw" else "dopingflow.benchmark_memory_worker"
        memory_file = target / "memory.json"
        memory_file.unlink(missing_ok=True)
        code = run_worker(env, root, module,
                          [str(request), str(target)] + (["--probe"] if probe else []),
                          log, threads=job["threads"], device=job["device"], gpu_id=job["gpu_id"])
        result = json.loads((folder / "results.json").read_text()) if not probe and (folder / "results.json").exists() else {}
        expected = 0 if probe else len(dataset)
        succeeded = sum(v.get("status") == "ok" for v in result.values())
        memory = json.loads(memory_file.read_text()) if memory_file.is_file() else {}
        return result, dict(name=job["name"], device=job["device"], returncode=code, log=str(log),
                            **memory,
                            expected=expected, succeeded=succeeded, incomplete=succeeded < expected,
                            metadata=str(target / "metadata.json"))
    except Exception as exc:
        return {}, dict(name=job["name"], device=job["device"], returncode=-1, log=str(log),
                        error=f"{type(exc).__name__}: {exc}")


def dft_job(config):
    from dopingflow.gpaw_xc import gpaw_xc_argument
    dft = dict(config.get("dft", {}))
    # Preserve the old job identity when XC is absent or already PBE.
    if "xc" in dft:
        dft["xc"] = gpaw_xc_argument(dft["xc"])
    env = dft.get("environment", "dft")
    if env not in config.get("environments", {}):
        raise ValueError(f"Missing DFT environment mapping: {env}")
    if dft.get("backend", "gpaw") != "gpaw":
        raise ValueError("Only GPAW execution is supported; other DFT codes can be imported")
    job = dict(name="DFT", backend="gpaw", dft=dft, threads=_positive_int(
        dft.get("cpu_threads", config.get("cpu_threads", 1)), "dft.cpu_threads"),
        device="cpu", gpu_id=0, stress=bool(config.get("stress", False)),
        resume=bool(config.get("resume", True)))
    return job, config["environments"][env]


def _write_csv(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _rmse(values):
    return math.sqrt(sum(x*x for x in values) / len(values)) if values else None


def _mae(values):
    return sum(abs(x) for x in values) / len(values) if values else None


MEMORY_METRICS = ("peak_ram_mib", "peak_gpu_mib", "peak_torch_reserved_mib")


def _memory_max(records, metric):
    values = [r[metric] for r in records if r.get(metric) is not None]
    return max(values) if values else None


def analyze(dataset, refs, predictions):
    import numpy as np
    groups = defaultdict(list)
    regular = [r for r in dataset if not r["scaling"] and not r.get("energy_role")]
    for r in regular:
        if refs.get(r["id"], {}).get("status") == "ok":
            groups[tuple(sorted(r["geometry"]["numbers"]))].append(r["id"])
    anchors = {sid: min(ids, key=lambda x: refs[x]["energy"]) for ids in groups.values()
               if len(ids) > 1 for sid in ids}
    details, summary, scaling, force_parity = [], [], [], []
    expected = sum(refs.get(r["id"], {}).get("status") == "ok" for r in regular)
    for job, pred in predictions:
        raw, relative, forces, stresses, times, speedups = [], [], [], [], [], []
        matched = 0
        successful = 0
        for r in dataset:
            if r.get("energy_role"):
                continue
            sid, n = r["id"], len(r["geometry"]["numbers"])
            p, ref = pred.get(sid, {}), refs.get(sid, {})
            if p.get("status") != "ok":
                if not r["scaling"]:
                    details.append(dict(name=job["name"], device=job["device"], structure=sid,
                                        category=r["category"], atoms=n, status=p.get("error", "missing"),
                                        **{k: p.get(k) for k in MEMORY_METRICS}))
                continue
            base = dict(name=job["name"], device=job["device"], structure=sid, category=r["category"],
                        atoms=n, seconds=p["seconds"], atoms_per_second=n/p["seconds"] if p["seconds"] else None,
                        **{k: p.get(k) for k in MEMORY_METRICS})
            if r["scaling"]:
                scaling.append(base)
                continue
            successful += 1
            times.append(p["seconds"])
            row = dict(base, status="no DFT reference", ml_energy=p["energy"]/n)
            if ref.get("status") == "ok":
                matched += 1
                e = (p["energy"]-ref["energy"])*1000/n
                raw.append(e)
                f = (np.asarray(p["forces"])-np.asarray(ref["forces"])).ravel().tolist()
                forces.extend(f)
                row.update(status="ok", raw_error=e, force_rmse=_rmse(f),
                           ml_energy=p["energy"]/n, dft_energy=ref["energy"]/n, dft_seconds=ref.get("seconds"))
                for k, (fv, mv) in enumerate(zip(np.asarray(ref["forces"]).ravel(), np.asarray(p["forces"]).ravel())):
                    force_parity.append(dict(name=job["name"], device=job["device"], structure=sid,
                                             component=k, dft=float(fv), ml=float(mv)))
                anchor = anchors.get(sid)
                if anchor and pred.get(anchor, {}).get("status") == "ok":
                    de = (ref["energy"]-refs[anchor]["energy"])*1000/n
                    me = (p["energy"]-pred[anchor]["energy"])*1000/n
                    row.update(dft_relative=de, ml_relative=me, relative_error=me-de)
                    # Do not artificially reduce MAE by counting zero-error anchors.
                    if sid != anchor:
                        relative.append(me-de)
                if ref.get("stress") is not None and p.get("stress") is not None:
                    s = ((np.asarray(p["stress"])-np.asarray(ref["stress"]))*160.21766208).tolist()
                    stresses.extend(s)
                    row["stress_rmse"] = _rmse(s)
                if ref.get("seconds") and p["seconds"]:
                    speedups.append(ref["seconds"]/p["seconds"])
            details.append(row)
        import statistics
        summary.append(dict(name=job["name"], device=job["device"], matched=matched,
                            reference_count=expected, dataset_count=len(regular), ml_success_count=successful,
                            complete=matched == expected == len(regular),
                            raw_energy_mae=_mae(raw), raw_energy_rmse=_rmse(raw),
                            relative_energy_mae=_mae(relative), relative_energy_rmse=_rmse(relative),
                            relative_count=len(relative), force_mae=_mae(forces), force_rmse=_rmse(forces),
                            stress_rmse=_rmse(stresses), stress_components=len(stresses),
                            median_seconds=statistics.median(times) if times else None,
                            median_dft_speedup=statistics.median(speedups) if speedups else None,
                            **{k: _memory_max([*pred.values(), job.get("_worker_memory", {})], k) for k in MEMORY_METRICS}))
    return details, summary, scaling, force_parity


def pareto(rows, metric="relative_energy_mae"):
    eligible = [r for r in rows if r["complete"] and r.get(metric) is not None and r.get("median_seconds") is not None]
    return [r for r in eligible if not any(q["device"] == r["device"] and
            q[metric] <= r[metric] and q["median_seconds"] <= r["median_seconds"] and
            (q[metric] < r[metric] or q["median_seconds"] < r["median_seconds"]) for q in eligible)]


def recommend(rows, energy_limit, force_limit, device, energy_metric="relative_energy_mae"):
    from dopingflow.benchmark_energies import ENERGY_METRICS
    if energy_metric not in ENERGY_METRICS:
        raise ValueError("Invalid energy metric")
    if energy_limit is None and force_limit is None:
        return None  # Do not recommend a model without an accuracy requirement.
    eligible = [r for r in rows if r["device"] == device and r["complete"]
                and r["median_seconds"] is not None
                and (energy_limit is None or (r.get(energy_metric) is not None
                     and r[energy_metric] <= energy_limit
                     and (energy_metric in ("relative_energy_mae", "raw_energy_mae") or
                          (r.get(energy_metric.replace("_energy_mae","_count"),0) > 0 and
                           r.get(energy_metric.replace("_energy_mae","_count")) == r.get(energy_metric.replace("_energy_mae","_expected"))))))
                and (force_limit is None or (r.get("force_rmse") is not None
                     and r["force_rmse"] <= force_limit))]
    return min(eligible, key=lambda r: r["median_seconds"], default=None)


def prepare_benchmark(config_path, *, config_snapshot=None, required_metrics=()):
    """Build and validate the exact execution dataset without starting a worker."""
    import copy
    from dopingflow.benchmark_energies import add_auxiliary, load_reactions, OPTIONAL
    path = Path(config_path).resolve()
    root = path.parent
    config = load_config(path) if config_snapshot is None else copy.deepcopy(config_snapshot)
    enabled = config.get("energy_metrics", {}).get("enabled", [])
    if not isinstance(enabled, list) or set(enabled) - set(OPTIONAL):
        raise ValueError("Invalid benchmark energy metric selection")
    if set(required_metrics) - set(enabled):
        raise ValueError("Required energy metrics are absent from execution configuration: " +
                         ", ".join(sorted(set(required_metrics) - set(enabled))))
    dataset, refs = make_dataset(config, root)
    dataset, refs = add_auxiliary(config, root, dataset, refs)
    reactions = load_reactions(config, root, dataset)
    if set(enabled).intersection(("atomization", "cohesive")):
        options = config["energy_metrics"]
        mode = options.get("atomic_reference_mode", "manual" if options.get("atomic_references") else "automatic")
        targets = {z for r in dataset if not r["scaling"] and not r.get("energy_role")
                   for z in r["geometry"]["numbers"]}
        atoms = [r for r in dataset if r.get("energy_role") == "atomic"]
        if mode == "automatic":
            generated = [r["geometry"]["numbers"][0] for r in atoms]
            if set(generated) != targets or len(generated) != len(targets):
                raise ValueError("Automatic atomization dataset is incomplete; no workers were started")
    output = (root / Path(config.get("output_dir", "00_mlip_benchmark")).expanduser()).resolve()
    from ase.data import chemical_symbols
    plan = dict(configuration_path=str(path), controller_source=str(Path(__file__).resolve()),
                energy_metrics=config.get("energy_metrics", {}), output_directory=str(output),
                structures=[dict(id=r["id"], role=r.get("energy_role") or ("scaling" if r["scaling"] else "target"),
                                 atoms=len(r["geometry"]["numbers"]),
                                 elements=sorted({chemical_symbols[z] for z in r["geometry"]["numbers"]}),
                                 dft_label_available=r["id"] in refs) for r in dataset],
                reactions=reactions, config_sha256=digest(config))
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "benchmark_plan.json", plan)
    return config, dataset, refs, reactions, plan


def run_benchmark(config_path, *, probe=False, config_snapshot=None, required_metrics=()):
    path = Path(config_path).resolve()
    root = path.parent
    config = load_config(path) if config_snapshot is None else config_snapshot
    output = (root / Path(config.get("output_dir", "00_mlip_benchmark")).expanduser()).resolve()
    output.mkdir(parents=True, exist_ok=True)
    selected = jobs(config, root)
    if probe:
        if (config.get("dft", {}).get("mode", "import") != "import" or
                config.get("energy_metrics", {}).get("calculate_missing_atomic_dft", False)):
            selected = [dft_job(config)] + selected
        statuses = [launch(j, e, root, output, [], True)[1] for j, e in selected]
        atomic_json(output / "probe_status.json", statuses)
        return output
    from dopingflow.benchmark_energies import energy_analysis
    config, dataset, refs, reactions, plan = prepare_benchmark(path, config_snapshot=config, required_metrics=required_metrics)
    print("Benchmark plan:", plan["configuration_path"], "metrics:", plan["energy_metrics"],
          "structures:", [r["id"] for r in dataset], flush=True)
    atomic_json(output / "dataset.json", dataset)
    atomic_json(output / "benchmark_config.json", config)
    statuses, predictions = [], []
    missing = [r for r in dataset if not r["scaling"] and r["id"] not in refs]
    if config.get("dft", {}).get("mode", "import") == "import":
        # Never silently mix imported DFT with new calculations; only the
        # expressly enabled isolated-atom references may be evaluated.
        missing = [r for r in missing if r.get("energy_role") == "atomic"] if config.get("energy_metrics", {}).get("calculate_missing_atomic_dft", False) else []
    if missing:
        j, e = dft_job(config)
        values, status = launch(j, e, root, output, missing)
        refs.update(values)
        statuses.append(status)
    atomic_json(output / "dft_reference.json", refs)
    for j, e in selected:
        values, status = launch(j, e, root, output, dataset)
        predictions.append((dict(j, _worker_memory={k: status.get(k) for k in MEMORY_METRICS}), values))
        statuses.append(status)
    details, summary, scaling, forces = analyze(dataset, refs, predictions)
    energy_rows, diagnostics = [], []
    for row, (job, pred) in zip(summary, predictions):
        metrics, samples, notes = energy_analysis(dataset, refs, pred, config, reactions)
        row.update(metrics)
        identity = {"name":job["name"], "device":job["device"]}
        energy_rows.extend({**identity, **sample} for sample in samples)
        diagnostics.append({**identity, "diagnostics":notes})
    atomic_json(output / "energy_diagnostics.json", diagnostics)
    _write_csv(output / "energy_details.csv", energy_rows, ["name","device","metric","structure","dft","ml","error","units"])
    atomic_json(output / "status.json", statuses)
    atomic_json(output / "summary.json", summary)
    atomic_json(output / "pareto.json", pareto(summary))
    _write_csv(output / "summary.csv", summary, list(summary[0]) if summary else [])
    _write_csv(output / "structures.csv", details, ["name","device","structure","category","atoms","status","seconds","atoms_per_second","raw_error","force_rmse","ml_energy","dft_energy","dft_relative","ml_relative","relative_error","stress_rmse","dft_seconds",*MEMORY_METRICS])
    _write_csv(output / "scaling.csv", scaling, ["name","device","structure","category","atoms","seconds","atoms_per_second",*MEMORY_METRICS])
    _write_csv(output / "force_parity.csv", forces, ["name","device","structure","component","dft","ml"])
    from dopingflow.benchmark_plots import export_plots
    export_plots(output)
    return output



def status_sections(output):
    """Distinguish the latest operation from earlier diagnostics, without deleting logs."""
    output = Path(output)
    sections = [(name, output / filename) for name, filename in
                (("Benchmark execution", "status.json"), ("Environment test", "probe_status.json"))
                if (output / filename).is_file()]
    sections.sort(key=lambda item: (item[1].stat().st_mtime_ns, item[0] == "Benchmark execution"),
                  reverse=True)
    return [(label, path, i == 0) for i, (label, path) in enumerate(sections)]
