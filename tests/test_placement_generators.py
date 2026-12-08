"""Integration checks exercise upstream code when the optional wheels are present."""

import json
from pathlib import Path
from importlib import metadata
import numpy as np
import pandas as pd
import pytest
from ase.build import fcc111
from ase.io import write
from ase.calculators.lj import LennardJones
from dopingflow import surface_pourbaix as pb
from dopingflow.automatic_adsorption import run
from dopingflow.placement_worker import TARGET, PACKAGES


def require(engine):
    for key in (PACKAGES if engine == "hybrid" else [engine]):
        package = PACKAGES[key].split("==")[0]
        if not any(metadata.distributions(name=package, path=[str(TARGET / key)])):
            try:
                metadata.version(package)
            except metadata.PackageNotFoundError:
                pytest.skip(f"Install optional {package}")


@pytest.fixture
def project(tmp_path, monkeypatch):
    write(tmp_path / "Pd.vasp", fcc111("Pd", (3, 3, 3), vacuum=9, periodic=True))
    monkeypatch.setattr(pb, "_prepare_calculator", lambda *a: LennardJones())
    spec = dict(
        automatic=True, molecule="CO", effort="Custom", max_candidates=12, window_eV=100
    )
    raw = dict(
        surface_pourbaix=dict(
            enabled=True,
            slab_files=["Pd.vasp"],
            placement_side="top",
            state_families=["clean"],
            screen=dict(relax=True, fmax=1e8),
            reference_relax=False,
            adsorbates={"CO": spec},
            potential_step_V=2.0,
            pH_step=14.0,
        )
    )
    return raw, spec


@pytest.mark.parametrize("engine", ["dockonsurf", "adsorbml", "hybrid"])
def test_real_placement_and_handoff(project, tmp_path, engine):
    require(engine)
    raw, spec = project
    spec["generator"] = engine
    report = run(raw, tmp_path)[0]
    assert 0 < report["candidates"] <= 12
    folder = Path(report["folder"])
    table = pd.read_csv(folder / "ranking.csv")
    assert set(table.generator) == (
        {"native", "dockonsurf", "adsorbml"} if engine == "hybrid" else {engine}
    )
    for key in set(table.generator) - {"native"}:
        assert table[table.generator == key].package_version.notna().all()
    if engine == "adsorbml":
        assert {json.loads(p)["types"][0] for p in table.pose} == {
            "oc-heuristic",
            "oc-random",
        }
    assert table.sort_values("trial").best_so_far_eV.dropna().is_monotonic_decreasing
    grid = pb.run_surface_pourbaix(raw, tmp_path)
    assert (
        pd.read_csv(grid.parent / "surface_state_summary.csv")
        .state_id.str.startswith("motif_")
        .any()
    )


@pytest.mark.parametrize("engine", ["native", "dockonsurf", "adsorbml"])
def test_bottom_face(project, tmp_path, engine):
    if engine != "native":
        require(engine)
    raw, spec = project
    spec.update(generator=engine, max_candidates=4)
    raw["surface_pourbaix"]["placement_side"] = "bottom"
    cfg = pb.parse_surface_pourbaix_config(raw, tmp_path)
    slab = pb.Structure.from_file(tmp_path / "Pd.vasp")
    states = pb.enumerate_surface_states(slab, dict(cfg, automatic_search=True))[1:]
    assert states
    for s in states:
        assert np.allclose(s["structure"].cart_coords[: len(slab)], slab.cart_coords)
        assert (
            s["structure"].cart_coords[len(slab) :, 2].mean()
            < slab.cart_coords[:, 2].min()
        )


def test_exhaustive_grid_ignores_limit(project, tmp_path):
    raw, spec = project
    spec.update(
        effort="Exhaustive",
        max_candidates=1,
        site_types=["ontop"],
        anchors=[[1]],
        heights_A=[1.8, 2.1],
        tilts_deg=[0, 45],
        rotations_deg=[0, 180],
    )
    # Upright rotations coincide, tilted ones differ.
    assert run(raw, tmp_path, dry_run=True)[0]["candidates"] == 6
    spec["generator"] = "adsorbml"
    with pytest.raises(ValueError, match="Exhaustive"):
        run(raw, tmp_path, dry_run=True)


def test_dock_grid(project, tmp_path):
    require("dockonsurf")
    raw, spec = project
    spec.update(
        generator="dockonsurf",
        effort="Exhaustive",
        site_types=["ontop"],
        anchors=[[1]],
        heights_A=[1.9, 2.1],
        euler_points=1,
    )
    assert run(raw, tmp_path, dry_run=True)[0]["candidates"] == 2


def test_adaptive(project, tmp_path):
    raw, spec = project
    spec.update(
        effort="Adaptive",
        max_candidates=60,
        batch_size=4,
        patience=1,
        improvement_eV=1e6,
    )
    report = run(raw, tmp_path)[0]
    assert report["stop_reason"] == "energy plateau"
    assert 8 <= report["candidates"] < 60


def test_invalid_generator(project, tmp_path):
    raw, spec = project
    spec["generator"] = "unknown"
    with pytest.raises(ValueError, match="Unknown generator"):
        run(raw, tmp_path, dry_run=True)


def test_gui_switch_with_saved_ensemble(project, tmp_path, monkeypatch):
    require("hybrid")
    pytest.importorskip("streamlit")
    import toml
    from streamlit.testing.v1 import AppTest
    from dopingflow.automatic_adsorption import automatic_entry

    gui = Path(__file__).parents[1] / "gui"
    monkeypatch.syspath_prepend(str(gui))
    monkeypatch.chdir(tmp_path)
    raw, _ = project
    spec = automatic_entry(
        tmp_path,
        "CO",
        "xyz",
        "2\nCO\nC 0 0 0\nO 0 0 1.14\n",
        "Keep coordinates",
        effort="Custom",
        max_candidates=9,
    )
    raw["surface_pourbaix"]["adsorbates"]["CO"] = spec
    path = tmp_path / "input.toml"
    path.write_text(toml.dumps(raw))
    app = AppTest.from_file(
        str(gui / "pages/9_Automatic_Adsorption.py"), default_timeout=60
    ).run()
    assert app.radio[0].value == "Saved ensemble"
    app.radio[1].set_value("hybrid").run()
    assert "Exhaustive" not in app.selectbox[0].options
    app.button[1].click().run()
    assert not app.exception and not app.error and app.success
    saved = toml.load(path)["surface_pourbaix"]["adsorbates"]["CO"]
    assert saved["generator"] == "hybrid" and saved["xyz"] == spec["xyz"]


def test_changed_search_requires_rerun_but_reservoir_edits_do_not(project, tmp_path):
    raw, spec = project
    run(raw, tmp_path)
    spec["activity"] = 0.01
    pb.run_surface_pourbaix(raw, tmp_path, dry_run=True)
    spec["max_candidates"] = 55
    with pytest.raises(ValueError, match="outdated"):
        pb.run_surface_pourbaix(raw, tmp_path, dry_run=True)
