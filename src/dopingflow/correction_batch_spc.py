"""Reference-compatible single points for missing imported energies."""

from pathlib import Path
from typing import Any, Mapping

from dopingflow.corrections import backend_runtime_provenance, content_hash


class ReferenceSinglePoints:
    """Lazy calculator, content-addressed energy cache, no geometry changes."""

    def __init__(self, root: Path, output: Path, signature: Mapping[str, Any],
                 cfg: Mapping[str, Any]):
        self.root = root
        self.output = output
        self.signature = dict(signature)
        self.device = str(cfg.get("spc_device", "cpu"))
        self.gpu_id = int(cfg.get("spc_gpu_id", 0))
        self.omp_threads = int(cfg.get("spc_omp_threads", 1))
        if self.device not in ("cpu", "cuda") or self.gpu_id < 0 or self.omp_threads < 1:
            raise ValueError("Invalid SPC execution settings")
        self.calculator = None

    def _runtime(self):
        backend, model = (str(self.signature[k]) for k in ("backend", "model"))
        runtime = backend_runtime_provenance(backend, model, root=self.root)
        for key in ("backend_package", "backend_package_version", "model_checkpoint_sha256"):
            if runtime.get(key) != self.signature.get(key):
                raise ValueError(f"SPC {key} mismatch with Reference Build: "
                                 f"{runtime.get(key)!r} != {self.signature.get(key)!r}")
        if runtime.get("backend_package_version") in ("not-installed", "unknown", None):
            raise ValueError("Reference-compatible ML backend is not installed")
        return runtime

    def _build(self):
        from dopingflow.ml_backends import build_ase_calculator, prepare_backend_runtime
        backend, model, task = (str(self.signature.get(k) or "") for k in ("backend", "model", "task"))
        candidate = self.root / Path(model).expanduser()
        if candidate.is_file():
            model = str(candidate.resolve())
        prepare_backend_runtime(backend=backend, device=self.device, gpu_id=self.gpu_id,
                                omp_threads=self.omp_threads)
        return build_ase_calculator(backend=backend, model=model, task=task, device=self.device)

    def evaluate(self, structure, structure_sha256: str, frame: str):
        from dopingflow.correction_batch import _json, _write_json, _number
        from pymatgen.io.ase import AseAtomsAdaptor

        runtime = self._runtime()
        identity = {"structure_sha256": structure_sha256, "frame": str(frame or ""),
                    "reference_signature": self.signature, "runtime": runtime,
                    "device": self.device, "gpu_id": self.gpu_id,
                    "omp_threads": self.omp_threads, "spc_schema": 1}
        key = content_hash(identity)
        path = self.output / "spc_cache" / f"{key}.json"
        if path.is_file():
            record = _json(path)
            if record.get("identity") != identity:
                raise ValueError("SPC cache identity mismatch")
            energy = _number(record["energy_total_eV"], "Cached SPC energy")
            if record.get("energy_hash") != content_hash({"identity": identity, "energy_total_eV": energy}):
                raise ValueError("SPC cache energy fingerprint mismatch")
            return energy, {"spc_cache_path": str(path), "spc_reused": True}
        if self.calculator is None:
            self.calculator = self._build()
        atoms = AseAtomsAdaptor.get_atoms(structure)
        atoms.calc = self.calculator
        energy = _number(atoms.get_potential_energy(), "SPC energy")
        _write_json(path, {"identity": identity, "energy_total_eV": energy,
                           "energy_hash": content_hash({"identity": identity, "energy_total_eV": energy})})
        return energy, {"spc_cache_path": str(path), "spc_reused": False}
