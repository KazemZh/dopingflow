"""Benchmark model choices without importing ML runtimes in the GUI process."""
from __future__ import annotations

import argparse
from pathlib import Path

from dopingflow.ml_backends import (
    _MACE_FALLBACK_MODELS, _GRACE_MODELS, _UMA_MODELS, _UMA_TASKS,
    get_mace_model_choices,
)
from dopingflow.dpa_models import _FALLBACK, _catalog_path, is_dpa_model_name

FAMILY_LABELS = {"mace": "MACE", "grace": "GRACE", "uma": "UMA",
                 "m3gnet": "M3GNet", "dpa4": "DPA-4", "dpa4c": "DPA-4C"}
DEFAULTS = {"mace": ("mh-1", "omat_pbe"), "grace": ("GRACE-1L-OMAT", ""),
            "uma": ("uma-s-1p2", "omat"), "m3gnet": ("", ""),
            "dpa4": ("DPA4-Neo-OMat24-v20260805", ""), "dpa4c": ("", "")}
CUSTOM = "(Custom checkpoint)"
# Known examples, not an exhaustive compatibility matrix. The worker validates
# the selected checkpoint/head. Custom heads remain possible.
MACE_HEADS = ("", "omat_pbe", "matpes_pbe", "matpes_r2scan")


def fallback_choices(backend):
    import json
    if backend == "mace":
        return tuple(_MACE_FALLBACK_MODELS)
    if backend == "grace":
        return tuple(sorted(_GRACE_MODELS))
    if backend == "uma":
        return tuple(sorted(_UMA_MODELS))
    if backend == "m3gnet":
        return ("",)
    if backend in ("dpa4", "dpa4c"):
        try:
            values = tuple(n for n in json.loads(_catalog_path(backend).read_text())
                           if is_dpa_model_name(n, backend))
        except (OSError, ValueError, TypeError):
            values = ()
        return values or _FALLBACK[backend]
    raise ValueError(f"Unknown backend {backend}")


def discover_choices(backend):
    """Run in the mapped environment, not the GUI; never load model weights."""
    if backend == "mace":
        return get_mace_model_choices()
    if backend in ("dpa4", "dpa4c"):
        from dopingflow.dpa_models import get_dpa_model_choices
        return get_dpa_model_choices(backend)
    return fallback_choices(backend)


def task_choices(backend, model):
    if backend == "uma":
        return ("omat", *sorted(_UMA_TASKS - {"omat"}))
    if backend == "mace":
        return MACE_HEADS if model in ("mh-0", "mh-1") else ("",)
    return ("",)


def default_card(backend):
    model, task = DEFAULTS[backend]
    return dict(name="", backend=backend, model=model, task=task,
                environment=backend, devices=["cpu"], gpu_id=0)


def result_name(backend, model, task):
    family = FAMILY_LABELS[backend]
    if backend == "m3gnet":
        return family
    label = Path(model).name if model and not is_dpa_model_name(model) else model
    name = f"{family} {label}" if label else family
    return f"{name} / {task}" if task else name


def initial_cards(config, defaults):
    models = config.get("models")
    if models is None:
        models = defaults
    cards = []
    for m in models:
        card = default_card(m["backend"])
        card.update(m)
        card["devices"] = list(m.get("devices", config.get("devices", [m.get("device", "cpu")])))
        card.pop("device", None)
        cards.append(card)
    return cards


def validate_cards(cards):
    if not cards:
        raise ValueError("Add at least one ML model before saving or running.")
    names = set()
    for card in cards:
        name = card["name"].strip()
        if not name or name in names:
            raise ValueError(f"Duplicate or empty model label: {name!r}. Use distinct labels for each model.")
        names.add(name)
        if card["backend"] != "m3gnet" and not card["model"].strip():
            raise ValueError(f"Select a checkpoint or enter its path for {name}.")
        if not card["devices"] or not set(card["devices"]) <= {"cpu", "cuda"}:
            raise ValueError(f"Select CPU and/or GPU for {name}.")
    return cards


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=FAMILY_LABELS)
    parser.add_argument("output")
    args = parser.parse_args()
    from dopingflow.benchmark_worker import atomic_json
    atomic_json(args.output, list(discover_choices(args.backend)))


if __name__ == "__main__":
    main()
