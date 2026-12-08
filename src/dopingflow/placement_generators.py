"""Placement streams for the automatic single-molecule search."""

from contextlib import closing, ExitStack
from itertools import product, zip_longest
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from dopingflow.molecular_search import pose

GENERATORS = {
    "native": "DopingFlow",
    "dockonsurf": "DockOnSurf",
    "adsorbml": "AdsorbML (FAIR-Chem placement)",
    "hybrid": "Hybrid (all three)",
}
INSTALL = "python -m dopingflow.placement_worker install"
BUDGETS = {"Quick": 24, "Standard": 128, "Thorough": 512}


def settings(spec):
    engine = spec.get("generator", "native")
    effort = spec.get("effort", "Standard")
    if engine not in GENERATORS or effort not in (
        *BUDGETS,
        "Custom",
        "Adaptive",
        "Exhaustive",
    ):
        raise ValueError(f"Unknown generator or effort: {engine}, {effort}")
    exhaustive = effort == "Exhaustive"
    if exhaustive and engine not in ("native", "dockonsurf"):
        raise ValueError(
            "Exhaustive grids require DopingFlow or DockOnSurf. FAIR-Chem samples continuous random positions."
        )
    limit = (
        None if exhaustive else BUDGETS.get(effort, spec.get("max_candidates", 1024))
    )
    points = spec.get("euler_points", 3)
    gap = spec.get("oc_gap_A", 0.1)
    if limit is not None and (type(limit) != int or limit < 1):
        raise ValueError("max_candidates must be a positive integer")
    if type(points) != int or not 1 <= points <= 8 or not 0 <= gap < 5:
        raise ValueError("Use 1–8 Euler samples per angle and an OC gap in [0,5) Å")
    for key in ("batch_size", "patience"):
        if type(spec.get(key, 1)) != int or spec.get(key, 1) < 1:
            raise ValueError(f"{key} must be a positive integer")
    if (
        not np.isfinite(spec.get("improvement_eV", 0.01))
        or spec.get("improvement_eV", 0.01) < 0
    ):
        raise ValueError("improvement_eV must be finite and nonnegative")
    return dict(
        generator=engine,
        effort=effort,
        exhaustive=exhaustive,
        limit=limit,
        euler_points=points,
        oc_gap_A=gap,
        seed=spec.get("seed", 42),
        heights_A=spec.get("heights_A", [spec["height_A"]]),
    )


def external(engine, slab, outer, pool, reps, normal, tangent, spec):
    config = {k: spec[k] for k in ("frames", "symbols", "anchors")}
    config.update(settings(spec))
    payload = dict(
        cell=slab.lattice.matrix,
        positions=slab.cart_coords,
        slab_symbols=list(map(str, slab.species)),
        normal=normal,
        tangent=tangent,
        outer=outer,
        sides=sorted({s for _, s in outer}),
        pool=pool,
        reps=reps,
        spec=config,
    )
    line = json.dumps(payload, default=lambda v: v.tolist(), allow_nan=False)
    worker = Path(__file__).with_name("placement_worker.py")
    with tempfile.TemporaryFile(mode="w+t") as errors:
        proc = subprocess.Popen(
            [sys.executable, str(worker), engine],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
            text=True,
        )
        try:
            proc.stdin.write(line + "\n")
            proc.stdin.close()
            for line in proc.stdout:
                xyz, info = json.loads(line)
                yield np.asarray(xyz), info
            if proc.wait():
                errors.seek(0)
                raise RuntimeError(
                    f"{GENERATORS[engine]} failed. Install the optional placement libraries with '{INSTALL}'. {errors.read()[-1500:]}"
                )
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait()
            proc.stdout.close()
            proc.stdin.close()


def grid(slab, pool, reps, normal, tangent, spec, rng):
    # Every compatible partner on the same side, using the nearest periodic image.
    for f, group, site, height, tilt in product(
        range(len(spec["frames"])),
        spec["anchors"],
        reps,
        settings(spec)["heights_A"],
        spec.get("tilts_deg", [0, 30, 60, 90]),
    ):
        pairs = len(group) == 2
        for other, angle in product(
            range(len(pool)) if pairs else [None],
            [0] if pairs else spec.get("rotations_deg", range(0, 360, 60)),
        ):
            options = dict(
                spec,
                anchors=[group],
                heights_A=[height],
                tilts_deg=[tilt],
                rotations_deg=[angle],
                random_fraction=0,
            )
            result = pose(
                slab, pool, options, rng, normal, tangent, f, site, partner=other
            )
            if result is not None:
                yield result


def native(slab, pool, reps, normal, tangent, spec, rng):
    config = settings(spec)
    if config["exhaustive"]:
        yield from grid(slab, pool, reps, normal, tangent, spec, rng)
        return
    anchors = list(spec["anchors"])
    rng.shuffle(anchors)
    modes = [
        (f, anchors[(r + j + f) % len(anchors)], site)
        for r in range(len(anchors))
        for j, site in enumerate(reps)
        for f in range(len(spec["frames"]))
    ]
    for trial in range(max(10 * config["limit"], len(modes))):
        frame, group, site = modes[trial % len(modes)]
        result = pose(
            slab, pool, dict(spec, anchors=[group]), rng, normal, tangent, frame, site
        )
        if result is None:
            continue
        xyz, info = result
        if len(group) == 1 and trial % 7 == 6:
            offset = rng.uniform(-0.75, 0.75, 2) @ np.array(
                [tangent, np.cross(normal, tangent)]
            )
            xyz = xyz + offset
            info.update(offset_A=offset.tolist(), types=["off-site"])
        yield xyz, info


def placements(slab, outer, pool, reps, normal, tangent, spec, rng):
    engine = settings(spec)["generator"]
    engines = ["native", "dockonsurf", "adsorbml"] if engine == "hybrid" else [engine]
    with ExitStack() as stack:
        streams = []
        for key in engines:
            stream = (
                native(slab, pool, reps, normal, tangent, spec, rng)
                if key == "native"
                else external(key, slab, outer, pool, reps, normal, tangent, spec)
            )
            streams.append(stack.enter_context(closing(stream)))
        for batch in zip_longest(*streams):
            for item in batch:
                if item is not None:
                    xyz, info = item
                    info.setdefault("generator", "native")
                    yield xyz, info
