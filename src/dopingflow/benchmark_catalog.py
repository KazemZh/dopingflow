"""Benchmark model choices without importing ML runtimes in the GUI process."""
from __future__ import annotations

import argparse
from pathlib import Path

from dopingflow.ml_backends import (
    _MACE_FALLBACK_MODELS, _GRACE_MODELS, _UMA_MODELS, _UMA_TASKS,
    get_mace_model_choices,
)
from dopingflow.dpa_models import (_FALLBACK, _catalog_path, is_dpa_model_name,
    DPA4C_SOURCES, available_dpa_deployments, deployment_spec)

FAMILY_LABELS = {"mace": "MACE", "grace": "GRACE", "uma": "UMA",
                 "m3gnet": "M3GNet", "dpa4": "DPA-4", "dpa4c": "DPA-4C"}
DEFAULTS = {"mace": ("mh-1", "omat_pbe"), "grace": ("GRACE-1L-OMAT", ""),
            "uma": ("uma-s-1p2", "omat"), "m3gnet": ("", ""),
            "dpa4": ("DPA4-Neo-OMat24-v20260805", ""), "dpa4c": ("DPA4C-Neo-OMat24", "")}
CUSTOM = "(Custom checkpoint)"
# Known examples, not an exhaustive compatibility matrix. The worker validates
# the selected checkpoint/head. Custom heads remain possible.
MACE_HEADS = ("omat_pbe", "matpes_r2scan", "omol", "spice_wB97M", "rgd1_b3lyp", "oc20_usemppbe")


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
    if backend == "dpa4c":
        return (*sorted(DPA4C_SOURCES), *available_dpa_deployments(backend))
    if backend == "dpa4":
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
        return (*get_dpa_model_choices(backend), *available_dpa_deployments(backend))
    return fallback_choices(backend)


def checkpoint_label(model):
    spec = deployment_spec(model)
    return f"{spec[2]} | {spec[0]} | {spec[1].upper()}" if spec else model


def choices_for_device(choices, device):
    return tuple(m for m in choices if not deployment_spec(m) or deployment_spec(m)[1] == device)


def task_choices(backend, model):
    if backend == "uma":
        return ("omat", *sorted(_UMA_TASKS - {"omat"}))
    if backend == "mace":
        return MACE_HEADS if model in ("mh-0", "mh-1", "mace-mh-0", "mace-mh-1") else ("",)
    return ("",)


def default_card(backend):
    model, task = DEFAULTS[backend]
    return dict(name="", backend=backend, model=model, task=task,
                environment=backend, devices=["cpu"], gpu_id=0)


def result_name(backend, model, task):
    family = FAMILY_LABELS[backend]
    if backend == "m3gnet":
        return family
    label = Path(model).name if model and not is_dpa_model_name(model) else checkpoint_label(model)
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
        spec = deployment_spec(card["model"])
        if spec and (card["backend"] != "dpa4c" or set(card["devices"]) != {spec[1]}):
            raise ValueError(f"{name}: prepared DPA4C archive targets {spec[1]}.")
    return cards


def queue_order(queue):
    """Persist exact row order even when legacy multi-device entries are grouped."""
    return [{"name": row["name"], "device": row["devices"][0]} for row in queue]


def ordered_entries(entries, order, key):
    """Honor saved order; append new entries and ignore removed stale entries."""
    ranks = {}
    for item in order or []:
        if isinstance(item, dict) and isinstance(item.get("name"), str) and item.get("device") in ("cpu", "cuda"):
            ranks.setdefault((item["name"], item["device"]), len(ranks))
    return sorted(entries, key=lambda row: ranks.get(key(row), len(ranks)))


def initial_queue(config, defaults):
    """Expand legacy multi-device entries and restore the exact saved queue."""
    queue = [dict(card, devices=[device]) for card in initial_cards(config, defaults)
             for device in card["devices"]]
    return ordered_entries(queue, config.get("model_order"), lambda row: (row["name"], row["devices"][0]))


def move_entry(queue, index, offset):
    """Return a reordered copy without changing model identifiers or cache keys."""
    new = list(queue)
    target = index + offset
    if 0 <= index < len(new) and 0 <= target < len(new):
        new[index], new[target] = new[target], new[index]
    return new


def _spec(card):
    return (card["backend"], card["model"], card["task"], card["environment"],
            int(card.get("gpu_id", 0)))


def _identity(card):
    device = card["devices"][0]
    return (*_spec(card)[:4], int(card.get("gpu_id", 0)) if device == "cuda" else 0, device)


def add_selections(queue, backend, checkpoints, heads_by_model, environment, device, gpu_id=0):
    """Append explicit per-checkpoint heads, never a global Cartesian product."""
    if backend not in FAMILY_LABELS or device not in ("cpu", "cuda"):
        raise ValueError("Invalid model family or execution device.")
    if not checkpoints:
        raise ValueError("Select at least one checkpoint.")
    new = [dict(row) for row in queue]
    seen = {_identity(row) for row in new}
    added = skipped = 0
    for model in dict.fromkeys(checkpoints):
        if not model and backend != "m3gnet":
            raise ValueError("Enter a nonempty local checkpoint path.")
        spec = deployment_spec(model)
        if spec and (backend != "dpa4c" or spec[1] != device):
            raise ValueError(f"Prepared DPA4C archive {model} targets {spec[1]}, not {device}.")
        heads = heads_by_model.get(model, ())
        if not heads:
            raise ValueError(f"Select at least one task/head for {model or FAMILY_LABELS[backend]}.")
        for task in dict.fromkeys(heads):
            if backend == "mace" and model in ("mh-1", "mace-mh-1") and not task:
                task = "omat_pbe"
            card = dict(name=result_name(backend, model, task), backend=backend, model=model,
                        task=task, environment=environment, devices=[device],
                        gpu_id=int(gpu_id) if device == "cuda" else 0)
            identity = _identity(card)
            if identity in seen:
                skipped += 1
                continue
            # Reuse an existing label for the same configuration on another
            # device, so older CPU/GPU groups can round-trip unchanged.
            existing = next((r for r in new if _spec(r) == _spec(card)), None)
            if existing is not None:
                card["name"] = existing["name"]
            else:
                base = card["name"]
                names = {r["name"] for r in new}
                suffix = 2
                while card["name"] in names:
                    card["name"] = f"{base} ({suffix})"
                    suffix += 1
            new.append(card)
            seen.add(identity)
            added += 1
    return new, added, skipped


def pack_queue(queue):
    """Restore the existing TOML schema, including legacy CPU/GPU groups."""
    groups = {}
    for row in queue:
        if len(row["devices"]) != 1:
            raise ValueError("Each selected entry must have exactly one execution device.")
        name = row["name"]
        if name not in groups:
            groups[name] = dict(row, devices=list(row["devices"]))
        else:
            old = groups[name]
            if _spec(old) != _spec(row):
                raise ValueError(f"Conflicting benchmark result label: {name}")
            for device in row["devices"]:
                if device not in old["devices"]:
                    old["devices"].append(device)
    return validate_cards(list(groups.values()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=FAMILY_LABELS)
    parser.add_argument("output")
    args = parser.parse_args()
    from dopingflow.benchmark_worker import atomic_json
    atomic_json(args.output, list(discover_choices(args.backend)))


if __name__ == "__main__":
    main()
