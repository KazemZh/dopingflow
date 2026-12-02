"""Official versioned materials checkpoints, with a shared Hugging Face cache.

Catalog discovery does not download weights or import torch. The explicit
prefetch command prepares offline HPC jobs; ordinary runs download on demand.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
from functools import lru_cache
from pathlib import Path

log = logging.getLogger(__name__)
REPOS = {
    "dpa4": "deepmodelingcommunity/DPA4-OMat24",
    "dpa4c": "deepmodelingcommunity/DPA4C-OMat",
}
_FALLBACK = {
    "dpa4": tuple(f"DPA4-{size}-OMat24-v20260805" for size in
                  ("Nano", "Mini", "Neo", "Air", "Plus")),
    "dpa4c": ("DPA4C-Mini-OMat24-v20260819",),
}


def is_dpa_model_name(model: str, backend: str | None = None) -> bool:
    """Only recognize versioned, official materials-model identifiers."""
    match = re.fullmatch(r"(DPA4C?)-[A-Za-z0-9-]+-OMat(?:24)?-v[0-9]{8}", str(model))
    return bool(match and (backend is None or match[1].lower() == backend))


def _catalog_path(backend: str) -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "dopingflow" / f"{backend}-catalog.json"


def _remote_choices(backend: str) -> tuple[str, ...]:
    from huggingface_hub import HfApi
    info = HfApi().model_info(REPOS[backend], timeout=10)
    names = {Path(item.rfilename).stem for item in info.siblings or []
             if "/" not in item.rfilename and item.rfilename.endswith(".pt")
             and is_dpa_model_name(Path(item.rfilename).stem, backend)}
    if not names:
        raise RuntimeError(f"No supported .pt weights found in {REPOS[backend]}")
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
        return tuple(sorted(set(names) | set(_FALLBACK[backend])))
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
    return choices[0]


def resolve_dpa_checkpoint(model: str) -> Path:
    """Return a local checkpoint path; download official aliases only."""
    if not is_dpa_model_name(model):
        return Path(model).expanduser()
    from huggingface_hub import hf_hub_download
    backend = model.split("-", 1)[0].lower()
    kwargs = {"repo_id": REPOS[backend], "filename": model + ".pt"}
    try:
        path = hf_hub_download(**kwargs, local_files_only=True)
    except Exception:
        log.info("Downloading official checkpoint %s", model)
        path = hf_hub_download(**kwargs)
    return Path(path).resolve()


def prefetch_dpa_models(backends=None, *, progress=None) -> dict[str, Path]:
    """Download all published materials checkpoints for the requested families.

    Require live catalogs for bulk prefetch, so a partial fallback list cannot
    be mistaken for a complete installation. Already cached weights are reused.
    """
    families = tuple(REPOS if backends is None else backends)
    catalog = {backend: _remote_choices(backend) for backend in families}
    total = sum(len(names) for names in catalog.values())
    result = {}
    for backend, names in catalog.items():
        path = _catalog_path(backend)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(names))
        except OSError:
            pass
        for model in names:
            if progress is not None:
                progress(model, len(result), total)
            result[model] = resolve_dpa_checkpoint(model)
            if progress is not None:
                progress(model, len(result), total)
    get_dpa_model_choices.cache_clear()
    return result


def cached_dpa_checkpoint(model: str) -> Path | None:
    """Check the Hugging Face cache without any network request."""
    if not is_dpa_model_name(model):
        return None
    from huggingface_hub import try_to_load_from_cache
    backend = model.split("-", 1)[0].lower()
    result = try_to_load_from_cache(REPOS[backend], model + ".pt")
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
            for model in get_dpa_model_choices(backend):
                print(model, flush=True)
        return
    def report(model, completed, total):
        print(f"[{completed}/{total}] {model}", flush=True)
    for model, path in prefetch_dpa_models(families, progress=report).items():
        print(f"{model}: {path}", flush=True)


if __name__ == "__main__":
    main()
