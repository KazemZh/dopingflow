import json
import pytest
import pandas as pd
from ase.build import fcc111
from ase.io import write
from ase.calculators.lj import LennardJones
from dopingflow import surface_pourbaix as pb
from dopingflow.automatic_adsorption import automatic_entry, run


def project(root):
    write(root / "Pd.vasp", fcc111("Pd", (3, 3, 3), vacuum=9, periodic=True))
    return dict(
        surface_pourbaix=dict(
            enabled=True,
            slab_files=["Pd.vasp"],
            placement_side="top",
            state_families=["clean"],
            screen=dict(backend="mace", relax=True, fmax=1e7),
            reference_relax=False,
            max_raw_configurations_per_stoichiometry=100,
            max_arrangements_per_stoichiometry=3,
            potential_step_V=2.0,
            pH_step=14.0,
            adsorbates={},
        )
    )


def test_search_to_coverage(tmp_path, monkeypatch):
    pytest.importorskip("rdkit")
    raw = project(tmp_path)
    spec = automatic_entry(
        tmp_path,
        "acid",
        "smiles",
        "O=CO",
        effort="Quick",
        dissociate=True,
        window_eV=100.0,
    )
    assert [0, 2] in spec["anchors"]
    raw["surface_pourbaix"]["adsorbates"]["acid"] = spec
    monkeypatch.setattr(pb, "_prepare_calculator", lambda *a: LennardJones())
    report = run(raw, tmp_path, dry_run=True)[0]
    assert 1 < report["candidates"] <= 24
    from pathlib import Path

    folder = Path(report["folder"])
    run(raw, tmp_path)
    ranking = pd.read_csv(folder / "ranking.csv")
    assert ranking.relative_eV.min() == 0
    assert any("split_H" in p for p in ranking.pose)
    selected = json.loads((folder / "selected.json").read_text())
    assert 1 <= len(selected) <= 5
    spec["counts"] = [1, 2]
    grid = pb.run_surface_pourbaix(raw, tmp_path)
    rows = pd.read_csv(grid.parent / "surface_state_summary.csv")
    assert sum(rows.state_id.str.startswith("motif_")) == len(selected)
    assert "ads:acid-2" in set(rows.family)
    assert rows.state_id.str.contains("_parent").any()
    assert ranking.adsorption_eV.notna().any()


def test_gui_automatic(tmp_path, monkeypatch):
    pytest.importorskip("rdkit")
    pytest.importorskip("streamlit")
    import toml
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    gui = Path(__file__).parents[1] / "gui"
    monkeypatch.syspath_prepend(str(gui))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pb, "_prepare_calculator", lambda *a: LennardJones())
    path = tmp_path / "input.toml"
    path.write_text(toml.dumps(project(tmp_path)))
    app = AppTest.from_file(
        str(gui / "pages/9_Automatic_Adsorption.py"), default_timeout=60
    ).run()
    app.selectbox[0].select("Quick")
    app.button[1].click().run()
    assert not app.exception and not app.error and app.success
    spec = toml.load(path)["surface_pourbaix"]["adsorbates"]["HCOOH"]
    assert list((tmp_path / spec["motif_dir"]).glob("*/selected.json"))


def test_example_and_rejected_search(tmp_path, monkeypatch):
    pytest.importorskip("rdkit")
    from pathlib import Path

    project(tmp_path)
    path = (
        Path(__file__).parents[1]
        / "examples/surface_pourbaix/automatic_adsorption.toml"
    )
    raw = pb.tomllib.loads(path.read_text())
    raw["surface_pourbaix"]["slab_files"] = ["Pd.vasp"]
    raw["surface_pourbaix"]["adsorbates"]["HCOOH"]["effort"] = "Quick"
    monkeypatch.setattr(pb, "_prepare_calculator", lambda *a: None)
    monkeypatch.setattr(
        pb, "screen_state", lambda *a: dict(status="ok", converged=False, energy_eV=-10)
    )
    with pytest.raises(RuntimeError, match="No eligible"):
        run(raw, tmp_path)
    assert not list(tmp_path.rglob("selected.json"))
