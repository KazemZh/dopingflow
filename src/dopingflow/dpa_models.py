"""DPA model catalogs, local checkpoints and explicit device-specific exports."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path, PurePosixPath

log = logging.getLogger(__name__)
REPOS = {
    "dpa4": "deepmodelingcommunity/DPA4-OMat24",
    "dpa4c": "deepmodelingcommunity/DPA4C-OMat",
}
# Exact filenames verified in the two published repositories. Do not mix the
# September paper models with the August OMol25-100M release.
DPA4C_PAPER_REPO = "OutisLi/DPA4C-Paper"
DPA4C_OMOL_REPO = "deepmodelingcommunity/DPA4C-OMol"
DPA4C_SIZES = ("Nano", "Mini", "Neo", "Air", "Plus")
DPA4C_GROUPS = ("OMat24", "MatPES", "NLH-OMat24", "NLH-SiC", "OMol25",
                "Les-OMol25", "Sog-OMol25")
DPA4C_SOURCES = {
    **{f"DPA4C-{size}-{group}": (DPA4C_PAPER_REPO, "Paper")
       for size in DPA4C_SIZES for group in DPA4C_GROUPS},
    **{f"DPA4C-{size}-OMol25-100M-v20260820": (DPA4C_OMOL_REPO, "OMol25")
       for size in DPA4C_SIZES},
}


def dpa4c_home() -> Path:
    return Path(os.environ.get("DOPINGFLOW_DPA4C_HOME",
                               str(Path.home() / "ML_models" / "DPA4C"))).expanduser().absolute()


def deployment_spec(model: str) -> tuple[str, str, str] | None:
    match = re.fullmatch(r"dpa4c:(frozen|compressed):(cpu|cuda):(.+)", str(model))
    if match and match[3] in DPA4C_SOURCES:
        return match[1], match[2], match[3]
    return None


def deployment_alias(model: str, kind: str, device: str) -> str:
    alias = f"dpa4c:{kind}:{device}:{model}"
    if deployment_spec(alias) is None:
        raise ValueError(f"Unknown DPA4C deployment: {alias}")
    return alias


def deployment_path(model: str) -> Path:
    spec = deployment_spec(model)
    if spec is None:
        raise ValueError(f"Invalid DPA4C deployment alias: {model}")
    kind, device, stem = spec
    return dpa4c_home() / kind.capitalize() / ("CPU" if device == "cpu" else "GPU") / f"{stem}-{kind}.pt2"


def _original_path(model: str) -> Path:
    _, folder = DPA4C_SOURCES[model]
    return dpa4c_home() / folder / (model + ".pt")


def _download_dpa4c(model: str, *, config: bool = False) -> Path:
    from huggingface_hub import hf_hub_download
    repo, folder = DPA4C_SOURCES[model]
    path = _original_path(model)
    if not path.is_file() or path.stat().st_size == 0:
        hf_hub_download(repo_id=repo, filename=path.name, local_dir=str(path.parent))
    if config:
        json_path = path.with_suffix(".json")
        if not json_path.is_file() or json_path.stat().st_size == 0:
            hf_hub_download(repo_id=repo, filename=json_path.name, local_dir=str(path.parent))
    return path


def available_dpa_deployments(backend: str) -> tuple[str, ...]:
    """Only advertise exports actually present in the configured local directory."""
    if backend != "dpa4c":
        return ()
    aliases = (deployment_alias(stem, kind, device)
               for stem in sorted(DPA4C_SOURCES)
               for device in ("cpu", "cuda") for kind in ("compressed", "frozen"))
    return tuple(alias for alias in aliases
                 if deployment_path(alias).is_file() and deployment_path(alias).stat().st_size > 0)


_FALLBACK = {
    "dpa4": tuple(f"DPA4-{size}-OMat24-v20260805" for size in
                  ("Nano", "Mini", "Neo", "Air", "Plus")),
    "dpa4c": tuple(sorted(DPA4C_SOURCES)),
}


def _checkpoint_location(model: str) -> tuple[str, str] | None:
    """Map old aliases and qualified repository filenames to an exact .pt file."""
    model = str(model)
    spec = deployment_spec(model)
    if spec:
        return "dpa4c", spec[2] + ".pt"
    match = re.fullmatch(r"(DPA4C?)-[A-Za-z0-9][A-Za-z0-9._-]*", model)
    if match and not model.lower().endswith((".pt", ".pt2")):
        return match[1].lower(), model + ".pt"
    match = re.fullmatch(r"hf:(dpa4c?)/(.+)", model)
    if match:
        filename = match[2]
        parts = filename.split("/")
        if (all(part not in ("", ".", "..") for part in parts)
                and "\\" not in filename and filename.endswith(".pt")):
            return match[1], filename
    return None


def is_dpa_model_name(model: str, backend: str | None = None) -> bool:
    location = _checkpoint_location(model)
    return bool(location and (backend is None or location[0] == backend))


def _model_identifier(backend: str, filename: str) -> str:
    stem = PurePosixPath(filename).stem
    if "/" not in filename and _checkpoint_location(stem) == (backend, filename):
        return stem
    return f"hf:{backend}/{filename}"


def _catalog_path(backend: str) -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "dopingflow" / f"{backend}-catalog.json"


def _remote_choices(backend: str) -> tuple[str, ...]:
    if backend == "dpa4c":
        return tuple(sorted(DPA4C_SOURCES))
    from huggingface_hub import HfApi
    info = HfApi().model_info(REPOS[backend], timeout=10)
    if info.siblings is None:
        raise RuntimeError(f"No file listing returned for {REPOS[backend]}")
    files = [item.rfilename for item in info.siblings]
    names = {_model_identifier(backend, filename) for filename in files
             if filename.endswith(".pt")}
    names = {name for name in names if is_dpa_model_name(name, backend)}
    # A successfully queried, documentation-only DPA4C repository is an
    # expected upstream publication state, not a download failure. Do not
    # suppress errors for missing listings, network failures or unknown files.
    if not names and backend == "dpa4c" and files and all(
        filename in {".gitattributes", "README.md", "LICENSE", "LICENSE.md"}
        for filename in files
    ):
        return ()
    if not names:
        listing = ", ".join(files[:30]) or "(empty repository listing)"
        raise RuntimeError(
            f"No .pt checkpoints published in {REPOS[backend]}. "
            f"Repository files: {listing}. Device-specific .pt2 exports "
            "are not automatically downloaded."
        )
    return tuple(sorted(names))


@lru_cache(maxsize=2)
def get_dpa_model_choices(backend: str) -> tuple[str, ...]:
    """Discover published versions; fall back to last catalog or known releases."""
    if backend == "dpa4c":
        return tuple(sorted(DPA4C_SOURCES))
    path = _catalog_path(backend)
    try:
        names = _remote_choices(backend)
    except Exception as exc:
        log.info("Could not refresh %s catalog: %s", backend, exc)
        try:
            names = tuple(n for n in json.loads(path.read_text())
                          if is_dpa_model_name(n, backend))
        except (OSError, ValueError, TypeError):
            names = ()
        return names or _FALLBACK[backend]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(names))
    except OSError:
        pass
    return names


def default_dpa_model(backend: str, choices: tuple[str, ...]) -> str:
    if backend == "dpa4c" and "DPA4C-Neo-OMat24" in choices:
        return "DPA4C-Neo-OMat24"
    for size in ("Neo", "Mini", "Nano", "Air", "Plus"):
        matching = [n for n in choices if n.startswith(f"{backend.upper()}-{size}-")]
        if matching:
            return max(matching)
    return choices[0] if choices else ""


def prepare_dpa_checkpoint_for_inference(checkpoint: str | Path) -> Path:
    """Give DeePMD a real path with the correct suffix, even for HF symlinks.

    DeePMD's ASE DP constructor calls Path(model).resolve() internally.
    Hugging Face snapshots are usually links to extensionless content blobs.
    Use a persistent hardlink (or an atomic copy on different filesystems) in
    the DopingFlow cache, not another symlink. The original weights and HF
    cache are unchanged. Cache keys include source identity and metadata.
    """
    path = Path(checkpoint).expanduser().absolute()
    if not path.is_file():
        raise FileNotFoundError(f"DeePMD checkpoint not found: {path}")
    suffix = path.suffix.lower()
    if suffix not in {".pt", ".pt2"}:
        raise ValueError(f"DeePMD checkpoint needs a .pt or .pt2 suffix: {path}")
    source = path.resolve(strict=True)
    if source.suffix == suffix:
        return source

    stat = source.stat()
    identity = (str(source), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    key = hashlib.sha256(repr(identity).encode("utf-8")).hexdigest()
    cache = _catalog_path("dpa4").parent / "inference_checkpoints" / key
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / ("model" + suffix)
    if target.is_file() and not target.is_symlink() and target.stat().st_size == stat.st_size:
        return target.resolve()

    # Each worker gets its own temporary directory. Atomic replace ensures
    # readers never see a partially copied model during parallel calculations.
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=cache) as tmp:
        staged = Path(tmp) / target.name
        try:
            os.link(source, staged)
        except OSError:
            shutil.copyfile(source, staged)
        os.replace(staged, target)
    return target.resolve()


def resolve_dpa_checkpoint(model: str) -> Path:
    """Resolve named originals or explicit local deployment aliases; never silently fall back."""
    if deployment_spec(model):
        path = deployment_path(model)
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Prepared DPA4C archive not found: {path}. Run the DPA Model Manager or --prepare first.")
        return path
    if model in DPA4C_SOURCES:
        return _download_dpa4c(model)
    if not is_dpa_model_name(model):
        return Path(model).expanduser()
    from huggingface_hub import hf_hub_download
    backend, filename = _checkpoint_location(model)
    kwargs = {"repo_id": REPOS[backend], "filename": filename}
    try:
        path = hf_hub_download(**kwargs, local_files_only=True)
    except Exception:
        log.info("Downloading official checkpoint %s", model)
        path = hf_hub_download(**kwargs)
    # HF snapshot files are often symlinks to extensionless blobs; DeePMD
    # needs the original .pt suffix for backend detection.
    return Path(path).absolute()


class PrefetchError(RuntimeError):
    def __init__(self, failures: dict[str, str], downloaded: dict[str, Path]):
        self.failures = failures
        self.downloaded = downloaded
        super().__init__("; ".join(f"{key}: {value}" for key, value in failures.items()))


def prefetch_dpa_models(backends=None, *, progress=None, on_skip=None) -> dict[str, Path]:
    """Download available families; optionally report documentation-only catalogs."""
    families = tuple(REPOS if backends is None else backends)
    catalog = {}
    failures = {}
    for backend in families:
        try:
            catalog[backend] = _remote_choices(backend)
            if not catalog[backend] and on_skip is not None:
                on_skip(backend)
        except Exception as exc:
            failures[backend] = str(exc)
    total = sum(len(names) for names in catalog.values())
    result = {}
    completed = 0
    for backend, names in catalog.items():
        path = _catalog_path(backend)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(names))
        except OSError:
            pass
        for model in names:
            if progress is not None:
                progress(model, completed, total)
            try:
                result[model] = (_download_dpa4c(model, config=True)
                                 if model in DPA4C_SOURCES else resolve_dpa_checkpoint(model))
            except Exception as exc:
                failures[model] = str(exc)
            completed += 1
            if progress is not None:
                progress(model, completed, total)
    get_dpa_model_choices.cache_clear()
    if failures:
        raise PrefetchError(failures, result)
    return result


def cached_dpa_checkpoint(model: str) -> Path | None:
    """Check local storage or the Hugging Face cache without a network request."""
    if deployment_spec(model) or model in DPA4C_SOURCES:
        path = deployment_path(model) if deployment_spec(model) else _original_path(model)
        return path if path.is_file() and path.stat().st_size > 0 else None
    if not is_dpa_model_name(model):
        return None
    from huggingface_hub import try_to_load_from_cache
    backend, filename = _checkpoint_location(model)
    result = try_to_load_from_cache(REPOS[backend], filename)
    if isinstance(result, str) and Path(result).is_file():
        return Path(result)
    return None


def prepare_dpa4c_models(*, device: str = "cpu", kind: str = "compressed",
                        models=None, gpu_id: int = 0, threads: int = 4,
                        progress=None, force: bool = False) -> dict[str, Path]:
    """Export in isolated processes, using the active environment's DeePMD.

    Existing nonempty exports are reused unless force=True. Failed conversions
    leave existing archives untouched and retain their logs. Never label an
    uncompressed fallback as compressed.
    """
    if device not in ("cpu", "cuda") or kind not in ("frozen", "compressed"):
        raise ValueError("Choose cpu/cuda and frozen/compressed.")
    if threads < 1 or gpu_id < 0:
        raise ValueError("threads must be positive and gpu_id nonnegative.")
    names = tuple(dict.fromkeys(DPA4C_SOURCES if models is None else models))
    if any(name not in DPA4C_SOURCES for name in names):
        raise ValueError("Preparation requires a named DPA4C original from the catalog.")
    env = os.environ.copy()
    env.update(DEVICE=device, CUDA_VISIBLE_DEVICES="" if device == "cpu" else str(gpu_id),
               DP_CUDA_INFER="0" if device == "cpu" else "2", DP_TF32_INFER="0",
               DP_AMP_INFER="0", OMP_NUM_THREADS=str(threads),
               DP_INTRA_OP_PARALLELISM_THREADS=str(threads), DP_INTER_OP_PARALLELISM_THREADS="1")
    help_result = subprocess.run([sys.executable, "-m", "deepmd", "--pt-expt", "freeze", "--help"],
                                 env=env, capture_output=True, text=True, check=True)
    if kind == "compressed" and "--compress" not in help_result.stdout:
        raise RuntimeError("This DeePMD build lacks freeze --compress. Install a compatible development build (tested export: 3.2.1.dev92+ge5a334047).")
    result, failures = {}, {}
    log_dir = dpa4c_home() / "Logs" / ("CPU" if device == "cpu" else "GPU")
    log_dir.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(names):
        alias = deployment_alias(name, kind, device)
        target = deployment_path(alias)
        if progress:
            progress(alias, i, len(names))
        try:
            if force or not target.is_file() or target.stat().st_size == 0:
                checkpoint = prepare_dpa_checkpoint_for_inference(resolve_dpa_checkpoint(name))
                target.parent.mkdir(parents=True, exist_ok=True)
                logfile = log_dir / f"{name}-{kind}.log"
                with tempfile.TemporaryDirectory(prefix=".export-", dir=target.parent) as tmp:
                    staged = Path(tmp) / target.name
                    cmd = [sys.executable, "-m", "deepmd", "--pt-expt", "freeze",
                           "-c", str(checkpoint), "-o", str(staged.with_suffix("")),
                           "--lower-kind", "graph"]
                    if kind == "compressed":
                        cmd.append("--compress")
                    with logfile.open("w") as stream:
                        subprocess.run(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
                    if not staged.is_file() or staged.stat().st_size == 0:
                        raise RuntimeError("Exporter did not create a nonempty .pt2 archive.")
                    os.replace(staged, target)
            result[alias] = target
        except Exception as exc:
            failures[alias] = f"{exc}; log directory: {log_dir}"
        if progress:
            progress(alias, i + 1, len(names))
    if failures:
        raise PrefetchError(failures, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Download DPA4 and all 40 catalogued DPA4C originals.")
    parser.add_argument("--backend", choices=tuple(REPOS), help="Download every published checkpoint for one family.")
    parser.add_argument("--list", action="store_true", help="List models without downloading weights.")
    parser.add_argument("--prepare", choices=("cpu", "cuda"), help="Freeze/compress DPA4C originals for the target device.")
    parser.add_argument("--format", choices=("frozen", "compressed"), default="compressed")
    parser.add_argument("--model", action="append", help="Prepare only this named DPA4C original (repeatable).")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--force", action="store_true", help="Regenerate existing exports.")
    args = parser.parse_args()
    if args.prepare:
        if args.backend == "dpa4" or args.all or args.list:
            parser.error("--prepare is a DPA4C-only operation; do not combine with --all or --list.")
        try:
            prepared = prepare_dpa4c_models(device=args.prepare, kind=args.format, models=args.model,
                gpu_id=args.gpu_id, threads=args.threads, force=args.force,
                progress=lambda name, done, total: print(f"[{done}/{total}] {name}", flush=True))
        except (PrefetchError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            parser.exit(1, f"Preparation incomplete: {exc}\n")
        for name, path in prepared.items():
            print(f"{name}: {path}")
        print(f"Done: {len(prepared)} prepared archives (inference validation still required).")
        return
    if args.model or args.force:
        parser.error("--model and --force require --prepare.")
    if not (args.all or args.backend or args.list):
        parser.error("Choose --all, --backend or --list.")
    if args.all and args.backend:
        parser.error("Choose --all or --backend, not both.")
    families = [args.backend] if args.backend else list(REPOS)
    if args.list:
        for backend in families:
            names = get_dpa_model_choices(backend)
            if not names:
                print(f"{backend}: no published or cached .pt checkpoints found", flush=True)
            for model in names:
                print(model, flush=True)
        return
    def report(model, completed, total):
        print(f"[{completed}/{total}] {model}", flush=True)
    def report_skip(backend):
        print(f"{backend.upper()}: automatic checkpoints not yet available from the configured repository; skipped (custom checkpoints supported).", flush=True)
    try:
        downloaded = prefetch_dpa_models(families, progress=report, on_skip=report_skip)
    except PrefetchError as exc:
        for model, path in exc.downloaded.items():
            print(f"{model}: {path}", flush=True)
        parser.exit(1, f"Download incomplete ({len(exc.downloaded)} available): {exc}\n")
    for model, path in downloaded.items():
        print(f"{model}: {path}", flush=True)
    if downloaded:
        print(f"Done: {len(downloaded)} available checkpoints downloaded; validate inference before production.", flush=True)
    else:
        print("No automatic checkpoints available for the requested family.", flush=True)


if __name__ == "__main__":
    main()
