"""Launch isolated calculator processes from a single controlling environment."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def environment_command(spec: dict, root: Path) -> list[str]:
    manager = spec.get("manager", "current")
    if manager == "current":
        return [sys.executable]
    if manager == "conda":
        conda = spec.get("conda_executable") or os.environ.get("CONDA_EXE") or shutil.which("conda")
        if not conda:
            raise ValueError("Conda executable not found; configure conda_executable.")
        if spec.get("prefix"):
            prefix = Path(spec["prefix"]).expanduser()
            return [str(conda), "run", "--no-capture-output", "-p", str((root / prefix).resolve()), "python"]
        if not spec.get("name"):
            raise ValueError("Conda environment requires name or prefix.")
        return [str(conda), "run", "--no-capture-output", "-n", str(spec["name"]), "python"]
    if manager == "venv":
        if not spec.get("python"):
            raise ValueError("venv requires the path to its Python executable.")
        path = (root / Path(spec["python"]).expanduser()).absolute()
        if not path.is_file():
            raise FileNotFoundError(path)
        # Do not resolve symlinks: venv Python may link to the system Python.
        return [str(path)]
    raise ValueError(f"Unknown environment manager: {manager}")


def run_worker(spec: dict, root: Path, module: str, arguments: list[str], log: Path,
               *, threads: int = 1, device: str = "cpu", gpu_id: int = 0) -> int:
    cmd = environment_command(spec, root) + ["-m", module] + arguments
    env = os.environ.copy()
    # Workers import the SAME source checkout, not a stale installed version.
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    env.pop("PYTHONHOME", None)
    env["PYTHONNOUSERSITE"] = "1"
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS",
                "NUMEXPR_NUM_THREADS"):
        env[key] = str(threads)
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    elif device == "cuda":
        visible = env.get("CUDA_VISIBLE_DEVICES")
        ids = visible.split(",") if visible is not None and visible else None
        if visible == "" or (ids is not None and gpu_id >= len(ids)):
            raise ValueError("Requested GPU is outside the visible GPU allocation.")
        env["CUDA_VISIBLE_DEVICES"] = ids[gpu_id] if ids is not None else str(gpu_id)
    else:
        raise ValueError("device must be cpu or cuda")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as handle:
        return subprocess.run(cmd, cwd=root, env=env, stdout=handle,
                              stderr=subprocess.STDOUT, check=False).returncode


def discover_conda_environments() -> list[str]:
    """List existing environments without activating or installing anything."""
    conda = os.environ.get("CONDA_EXE") or shutil.which("conda")
    if not conda:
        return []
    result = subprocess.run([conda, "env", "list", "--json"], capture_output=True,
                            text=True, check=True, timeout=30)
    return list(json.loads(result.stdout).get("envs", []))
