"""Official versioned materials checkpoints, with a shared Hugging Face cache.

Catalog discovery does not download weights or import torch. The explicit
prefetch command prepares offline HPC jobs; ordinary runs download on demand.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path, PurePosixPath

log = logging.getLogger(__name__)
REPOS = {
    "dpa4": "deepmodelingcommunity/DPA4-OMat24",
    "dpa4c": "deepmodelingcommunity/DPA4C-OMat",
}
_FALLBACK = {
    "dpa4": tuple(f"DPA4-{size}-OMat24-v20260805" for size in
                  ("Nano", "Mini", "Neo", "Air", "Plus")),
    "dpa4c": (),  # No guessed filenames: discover actual published weights.
}


def _checkpoint_location(model: str) -> tuple[str, str] | None:
    """Map old aliases and qualified repository filenames to an exact .pt file."""
    model = str(model)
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
    """Return a local checkpoint path; download official aliases only."""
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
                result[model] = resolve_dpa_checkpoint(model)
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
    """Check the Hugging Face cache without any network request."""
    if not is_dpa_model_name(model):
        return None
    from huggingface_hub import try_to_load_from_cache
    backend, filename = _checkpoint_location(model)
    result = try_to_load_from_cache(REPOS[backend], filename)
    if isinstance(result, str) and Path(result).is_file():
        return Path(result)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Download every published materials checkpoint for both families.")
    parser.add_argument("--backend", choices=tuple(REPOS), help="Download every published checkpoint for one family.")
    parser.add_argument("--list", action="store_true", help="List models without downloading weights.")
    args = parser.parse_args()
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
        print(f"Done: {len(downloaded)} available checkpoints ready to use.", flush=True)
    else:
        print("No automatic checkpoints available for the requested family.", flush=True)


if __name__ == "__main__":
    main()
