from pathlib import Path
import pytest
import numpy as np
from dopingflow.conformer_preparation import prepare, xyz_text
from dopingflow.surface_pourbaix_adsorbates import parse_adsorbates


def test_acid_and_ensemble(tmp_path):
    pytest.importorskip("rdkit")
    frames, e = prepare("smiles", "O=CO", trials=10)
    assert len(frames) >= 2 and e[0] == 0 and 0 < e[1] <= 0.5
    assert len(prepare("smiles", "O=CO", window=0.01, trials=10)[0]) == 1
    text = xyz_text(frames)
    (tmp_path / "acid.xyz").write_text(text)
    spec = parse_adsorbates(
        dict(acid=dict(xyz="acid.xyz", ensemble=True, counts=[1])), tmp_path
    )["acid"]
    assert np.allclose(spec["frames"], [a.positions for a in frames])
    assert np.allclose(spec["ref_positions"], frames[0].positions)
    assert prepare("xyz", text, "Keep coordinates")[1] == [None] * len(frames)
    assert prepare("xyz", text, "UFF", trials=5)[1][0] == 0


def test_inconsistent_frames():
    with pytest.raises(ValueError, match="same atoms"):
        prepare("xyz", "1\nH\nH 0 0 0\n1\nO\nO 0 0 0\n", "Keep coordinates")


def test_gui_save(tmp_path, monkeypatch):
    pytest.importorskip("rdkit")
    pytest.importorskip("streamlit")
    import toml
    from streamlit.testing.v1 import AppTest

    page = Path(__file__).parents[1] / "gui/pages/9_Molecule_Preparation.py"
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "input.toml"
    path.write_text('[surface_pourbaix]\nplacement_side="top"\n')
    app = AppTest.from_file(str(page), default_timeout=30).run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    app.button[-1].click().run()
    assert not app.exception and not app.error and app.success
    section = toml.load(path)["surface_pourbaix"]
    assert section["placement_side"] == "top"
    assert (
        len(parse_adsorbates(section["adsorbates"], tmp_path)["HCOOH"]["frames"]) >= 2
    )


def test_file_formats():
    pytest.importorskip("rdkit")
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    block = Chem.MolToMolBlock(mol)
    for source in ("mol", "sdf"):
        frames, energy = prepare(source, block, "Keep coordinates")
        assert energy == [None]
        assert np.allclose(
            frames[0].positions, mol.GetConformer().GetPositions(), atol=0.0001
        )
