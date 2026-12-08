"""Isolated ASE calculator worker. JSON is the only interchange format."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def metadata(job):
    packages = {}
    for package in ("ase", "numpy", "torch", "tensorflow", "mace-torch", "tensorpotential",
                    "grace-tensorpotential", "fairchem-core", "m3gnet", "deepmd-kit", "gpaw"):
        try:
            packages[package] = md.version(package)
        except md.PackageNotFoundError:
            pass
    checkpoint = Path(job.get("model", "")).expanduser()
    if job["backend"] in ("dpa4", "dpa4c"):
        from dopingflow.dpa_models import is_dpa_model_name, resolve_dpa_checkpoint
        if is_dpa_model_name(job.get("model", "")):
            checkpoint = resolve_dpa_checkpoint(job["model"])
    checkpoint_sha = None
    if checkpoint.is_file():
        with checkpoint.open("rb") as handle:
            checkpoint_sha = hashlib.file_digest(handle, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _file_hash(handle)
    source = Path(__file__).resolve().parent
    code = {name: hashlib.sha256((source / name).read_bytes()).hexdigest()
            for name in ("benchmark_worker.py", "ml_backends.py", "environments.py", "dpa_models.py")}
    return dict(python=sys.version, executable=sys.executable, prefix=sys.prefix,
                packages=packages, platform=platform.platform(), machine=platform.machine(),
                processor=platform.processor(), hostname=platform.node(),
                affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                visible_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), checkpoint_sha=checkpoint_sha,
                code=code)


def _file_hash(handle):
    h = hashlib.sha256()
    for block in iter(lambda: handle.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()


def build(job):
    from ase import Atoms  # noqa: F401; verify worker dependency
    if job["backend"] == "gpaw":
        from gpaw import GPAW, PW, FermiDirac
        d = job["dft"]
        return lambda: GPAW(mode=PW(float(d.get("cutoff", 500))),
                            xc=d.get("xc", "PBE"),
                            kpts=tuple(d.get("kpts", [2, 2, 2])),
                            occupations=FermiDirac(float(d.get("smearing", 0.05))),
                            **({"spinpol": d["spinpol"]} if "spinpol" in d else {}),
                            **({"hund": True, "symmetry": "off"} if d.get("atomic_hund") else {}),
                            txt=None)
    from dopingflow.ml_backends import normalize_backend_config, prepare_backend_runtime, build_ase_calculator
    backend, model, task = normalize_backend_config(backend=job["backend"],
        model=job.get("model", ""), task=job.get("task", ""), section_name="mlip_benchmark")
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    # Controller already selects the physical GPU. The worker sees device zero.
    prepare_backend_runtime(backend=backend, device=job["device"], gpu_id=0,
                            omp_threads=job["threads"], tf_threads=job["threads"])
    if mask is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = mask
    if job["device"] == "cuda" and backend in ("mace", "uma", "dpa4", "dpa4c"):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.set_num_threads(job["threads"])
    if job["device"] == "cpu" and backend in ("mace", "uma", "dpa4", "dpa4c"):
        import torch
        torch.set_num_threads(job["threads"])
    return build_ase_calculator(backend=backend, model=model, task=task, device=job["device"])


def synchronize():
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.synchronize()
    tf = sys.modules.get("tensorflow")
    if tf is not None:
        wait = getattr(tf.experimental, "async_wait", None)
        if wait is not None:
            wait()


def atoms_from(record):
    from ase import Atoms
    g = record["geometry"]
    return Atoms(numbers=g["numbers"], positions=g["positions"], cell=g["cell"],
                 pbc=g["pbc"], magmoms=g["magmoms"], charges=g["charges"])


def evaluate(calc, atoms, stress):
    import numpy as np
    # reset prevents ASE returning the previous result for identical coordinates.
    calc.reset()
    atoms.calc = calc
    synchronize()
    start = time.perf_counter()
    energy = float(atoms.get_potential_energy(apply_constraint=False))
    forces = np.asarray(atoms.get_forces(apply_constraint=False), dtype=float)
    sigma = None
    if stress and atoms.pbc.all():
        from ase.calculators.calculator import PropertyNotImplementedError
        try:
            sigma = np.asarray(atoms.get_stress(apply_constraint=False), dtype=float).tolist()
        except (PropertyNotImplementedError, NotImplementedError):
            pass
    synchronize()
    elapsed = time.perf_counter() - start
    if not np.isfinite(energy) or forces.shape != (len(atoms), 3) or not np.isfinite(forces).all():
        raise ValueError("Non-finite energy or invalid forces")
    if sigma is not None and not np.isfinite(sigma).all():
        raise ValueError("Non-finite stress")
    return dict(energy=energy, forces=forces.tolist(), stress=sigma, seconds=elapsed)


def run(job, dataset, output, probe=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    calc = build(job)
    # A CUDA label is meaningful only if the runtime exposes a CUDA device.
    if job["device"] == "cuda" and job["backend"] in ("m3gnet", "grace"):
        import tensorflow as tf
        if not tf.config.list_logical_devices("GPU"):
            raise RuntimeError("CUDA requested but no TensorFlow GPU is visible")
    init_seconds = time.perf_counter() - start
    meta = metadata(job)
    signature = digest([{k: v for k, v in job.items() if k != "resume"}, meta])
    atomic_json(output / "metadata.json", dict(job=job, metadata=meta, signature=signature,
                                              initialization_seconds=init_seconds))
    if probe:
        return
    results = {}
    for record in dataset:
        if job["backend"] == "gpaw" and record.get("scaling"):
            continue
        key = digest([signature, record["geometry"], record.get("scaling", False), record.get("energy_role"), bool(record.get("atomic_hund"))] if record.get("energy_role") else [signature, record["geometry"], record.get("scaling", False)])
        path = output / "cache" / (key + ".json")
        try:
            if job.get("resume", True) and path.exists():
                result = json.loads(path.read_text())
                if result.get("status") == "ok":
                    results[record["id"]] = result
                    continue
            atoms = atoms_from(record)
            if job["backend"] == "gpaw":
                if not atoms.pbc.all():
                    raise ValueError("GPAW PW benchmark currently requires a fully periodic cell.")
                # Fresh calculator for every structure; one cold SCF, no restart reuse.
                if record.get("energy_role") == "atomic":
                    # GPAW initializes generated neutral atoms using Hund's rule;
                    # manual references preserve the user's supplied magnetic moments.
                    atom_job = dict(job, dft={**job["dft"], "kpts":[1,1,1], "spinpol":True,
                                              "atomic_hund":bool(record.get("atomic_hund"))})
                    result = evaluate(build(atom_job)(), atoms, False)
                else:
                    result = evaluate(calc(), atoms, job["stress"])
                times = [result["seconds"]]
            else:
                for _ in range(job["warmup_runs"]):
                    evaluate(calc, atoms, job["stress"])
                times = []
                for _ in range(job["timing_repeats"]):
                    result = evaluate(calc, atoms, job["stress"])
                    times.append(result["seconds"])
            result.update(status="ok", seconds=statistics.median(times),
                          timing_samples=times, timing_kind="cold_scf" if job["backend"] == "gpaw" else "steady_state")
            atomic_json(path, result)
        except Exception as exc:
            result = dict(status="error", error=f"{type(exc).__name__}: {exc}")
        results[record["id"]] = result
        # Save after each structure, including failure diagnostics.
        atomic_json(output / "results.json", results)
        print(record["id"], result["status"], result.get("error", ""), flush=True)
    atomic_json(output / "results.json", results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("request")
    parser.add_argument("output")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    request = json.loads(Path(args.request).read_text())
    run(request["job"], request["dataset"], args.output, args.probe)


if __name__ == "__main__":
    main()
