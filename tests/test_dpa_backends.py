"""DPA integration tests without importing or downloading heavy ML packages."""
import sys
from types import ModuleType, SimpleNamespace

import pytest

from dopingflow.ml_backends import (
    build_ase_calculator,
    normalize_backend_config,
    prepare_backend_runtime,
)


@pytest.mark.parametrize("backend", ["dpa4", "dpa4c"])
@pytest.mark.parametrize("suffix", [".pt", ".pt2"])
def test_dpa_config_and_factory(monkeypatch, tmp_path, backend, suffix):
    model = tmp_path / ("checkpoint" + suffix)
    model.touch()
    assert normalize_backend_config(
        backend=backend.upper(), model=str(model), task="head",
        section_name="scan",
    ) == (backend, str(model), "head")
    calls = []
    package = ModuleType("deepmd")
    module = ModuleType("deepmd.calculator")
    module.DP = lambda **kwargs: calls.append(kwargs) or object()
    monkeypatch.setitem(sys.modules, "deepmd", package)
    monkeypatch.setitem(sys.modules, "deepmd.calculator", module)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False)
    ))
    monkeypatch.delenv("DEVICE", raising=False)
    build_ase_calculator(backend=backend, model=str(model), task="head", device="cpu")
    build_ase_calculator(backend=backend, model=str(model), task="", device="cpu")
    assert calls == [{"model": str(model), "head": "head"}, {"model": str(model)}]


@pytest.mark.parametrize("backend", ["dpa4", "dpa4c"])
def test_explicit_checkpoint_required(backend, tmp_path):
    with pytest.raises(ValueError, match="explicit DeePMD"):
        normalize_backend_config(
            backend=backend, model="default", task="", section_name="references"
        )
    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        build_ase_calculator(
            backend=backend, model=str(tmp_path / "missing.pt"), task="", device="cpu"
        )


@pytest.mark.parametrize("backend", ["dpa4", "dpa4c"])
def test_runtime(monkeypatch, backend):
    for key in ("DEVICE", "OMP_NUM_THREADS", "CUDA_VISIBLE_DEVICES",
                "DP_INTRA_OP_PARALLELISM_THREADS", "DP_INTER_OP_PARALLELISM_THREADS"):
        monkeypatch.delenv(key, raising=False)
    prepare_backend_runtime(backend=backend, device="cpu", gpu_id=0,
                            omp_threads=3, tf_threads=2)
    import os
    assert os.environ["DEVICE"] == "cpu"
    assert os.environ["DP_INTRA_OP_PARALLELISM_THREADS"] == "3"
    prepare_backend_runtime(backend=backend, device="cuda", gpu_id=1)
    assert os.environ["DEVICE"] == "cuda"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"


def test_gui_choices_and_examples():
    from pathlib import Path
    from gui.gui_config import BACKEND_CHOICES, CHOICES, dpa_model_value

    try:
        import tomllib
    except ImportError:
        import tomli as tomllib

    root = Path(__file__).resolve().parents[1]
    assert set(BACKEND_CHOICES) == {"mace", "grace", "uma", "m3gnet", "dpa4", "dpa4c"}
    for section in ("references", "scan", "relax", "vacancies"):
        assert CHOICES[f"{section}.backend"] == BACKEND_CHOICES
    assert dpa_model_value("GRACE-1L-OMAT") == ""
    assert dpa_model_value("models/test.pt2") == "models/test.pt2"
    for backend in ("dpa4", "dpa4c"):
        with (root / "examples" / "dpa_backends" / f"{backend}.toml").open("rb") as f:
            config = tomllib.load(f)
        sections = [
            config["references"], config["scan"], config["relax"], config["vacancies"],
            config["site_preference"]["pair_scan"], config["site_preference"]["ordering_mc"],
            config["surface"]["screen"], config["surface"]["refine"],
            config["surface_segregation"], config["surface_pourbaix"]["screen"],
            config["leaching"],
        ]
        for section in sections:
            normalized = normalize_backend_config(
                backend=section["backend"], model=section["model"],
                task=section["task"], section_name="example",
            )
            assert normalized[0] == backend
        assert config["vacancies"]["mc_backend"] == backend


@pytest.mark.parametrize("backend", ["dpa4", "dpa4c"])
def test_real_checkpoint_energy_forces_and_stress(backend):
    """Opt-in CPU smoke test: provide a compatible Si-containing checkpoint."""
    import os
    from pathlib import Path

    path = os.environ.get(f"DOPINGFLOW_{backend.upper()}_TEST_MODEL")
    if not path:
        pytest.skip(f"Set DOPINGFLOW_{backend.upper()}_TEST_MODEL to run real inference")
    pytest.importorskip("deepmd")
    import numpy as np
    from ase.build import bulk
    from ase.optimize import BFGS

    prepare_backend_runtime(backend=backend, device="cpu", gpu_id=0)
    atoms = bulk("Si", "diamond", a=5.43, cubic=True)
    atoms.positions[0, 0] += 0.02
    atoms.calc = build_ase_calculator(
        backend=backend, model=str(Path(path).expanduser().absolute()),
        task=os.environ.get(f"DOPINGFLOW_{backend.upper()}_TEST_HEAD", ""), device="cpu",
    )
    assert np.isfinite(atoms.get_potential_energy())
    assert atoms.get_forces().shape == (len(atoms), 3)
    assert np.isfinite(atoms.get_forces()).all()
    assert atoms.get_stress().shape == (6,)
    assert np.isfinite(atoms.get_stress()).all()
    BFGS(atoms, logfile=None).run(fmax=0.1, steps=2)
    assert np.isfinite(atoms.get_potential_energy())


def test_official_model_alias(monkeypatch, tmp_path):
    from dopingflow.dpa_models import resolve_dpa_checkpoint
    model = "DPA4-Neo-OMat24-v20260805"
    assert normalize_backend_config(backend="dpa4", model=model, task="", section_name="scan") == ("dpa4", model, "")
    with pytest.raises(ValueError, match="different DPA family"):
        normalize_backend_config(backend="dpa4c", model=model, task="", section_name="scan")
    with pytest.raises(ValueError, match="single-task"):
        normalize_backend_config(backend="dpa4", model=model, task="fake", section_name="scan")
    checkpoint = tmp_path / (model + ".pt")
    checkpoint.write_bytes(b"test")
    calls = []
    def download(**kwargs):
        calls.append(kwargs)
        if kwargs.get("local_files_only"):
            raise FileNotFoundError()
        return str(checkpoint)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    assert resolve_dpa_checkpoint(model) == checkpoint
    assert calls == [
        {"repo_id": "deepmodelingcommunity/DPA4-OMat24", "filename": model + ".pt", "local_files_only": True},
        {"repo_id": "deepmodelingcommunity/DPA4-OMat24", "filename": model + ".pt"},
    ]
    assert resolve_dpa_checkpoint(str(checkpoint)) == checkpoint


def test_catalog_discovers_published_variants(monkeypatch, tmp_path):
    from dopingflow import dpa_models
    model = "DPA4C-Neo-OMat24-v20260819"
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=lambda: SimpleNamespace(
        model_info=lambda *args, **kwargs: SimpleNamespace(siblings=[
            SimpleNamespace(rfilename=model + ".pt"),
            SimpleNamespace(rfilename=model + ".json"),
            SimpleNamespace(rfilename="release/model.pt"),
            SimpleNamespace(rfilename="frozen.pt2"),
        ])
    )))
    dpa_models.get_dpa_model_choices.cache_clear()
    try:
        assert dpa_models.get_dpa_model_choices("dpa4c") == (model, "hf:dpa4c/release/model.pt")
        assert dpa_models.default_dpa_model("dpa4c", (model,)) == model
    finally:
        dpa_models.get_dpa_model_choices.cache_clear()


def test_full_install_command(monkeypatch):
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("install_dpa", root / "install_dpa.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = []
    monkeypatch.setattr(module.subprocess, "run", lambda args, **kw: calls.append((args, kw)))
    module.main([])
    assert calls == [
        ([sys.executable, "-m", "pip", "install", "-e", ".[dpa4,gui]"], {"cwd": root, "check": True}),
        ([sys.executable, "-m", "dopingflow.dpa_models", "--all"], {"cwd": root, "check": True}),
    ]
    calls.clear()
    module.main(["--no-gui", "--no-download"])
    assert calls == [([sys.executable, "-m", "pip", "install", "-e", ".[dpa4]"], {"cwd": root, "check": True})]


def test_prefetch_both_families(monkeypatch, tmp_path):
    from dopingflow import dpa_models
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    names = {b: (f"{b.upper()}-Mini-OMat24-v20260819",) for b in dpa_models.REPOS}
    monkeypatch.setattr(dpa_models, "_remote_choices", lambda b: names[b])
    monkeypatch.setattr(dpa_models, "resolve_dpa_checkpoint", lambda m: tmp_path / (m + ".pt"))
    events = []
    result = dpa_models.prefetch_dpa_models(progress=lambda *args: events.append(args))
    assert set(result) == {n[0] for n in names.values()}
    assert events[-1][1:] == (2, 2)
    assert all(dpa_models._catalog_path(b).is_file() for b in names)


def test_catalog_filename_and_snapshot_suffix(monkeypatch, tmp_path):
    from dopingflow import dpa_models
    model = "hf:dpa4c/release/model.pt"
    blob = tmp_path / "extensionless_blob"
    blob.touch()
    snapshot = tmp_path / "model.pt"
    snapshot.symlink_to(blob)
    calls = []
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        hf_hub_download=lambda **kw: calls.append(kw) or str(snapshot)))
    assert dpa_models.is_dpa_model_name(model, "dpa4c")
    assert not dpa_models.is_dpa_model_name("hf:dpa4c/../model.pt")
    assert dpa_models.resolve_dpa_checkpoint(model) == snapshot
    assert calls[0]["filename"] == "release/model.pt"
    assert normalize_backend_config(backend="dpa4c", model=model, task="", section_name="scan") == ("dpa4c", model, "")


def test_prefetch_continues_if_one_catalog_unavailable(monkeypatch, tmp_path):
    from dopingflow import dpa_models
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    model = "DPA4-Neo-OMat24-v20260805"
    def catalog(backend):
        if backend == "dpa4c":
            raise RuntimeError("no published weights")
        return (model,)
    monkeypatch.setattr(dpa_models, "_remote_choices", catalog)
    monkeypatch.setattr(dpa_models, "resolve_dpa_checkpoint", lambda name: tmp_path / (name + ".pt"))
    with pytest.raises(dpa_models.PrefetchError) as err:
        dpa_models.prefetch_dpa_models()
    assert model in err.value.downloaded
    assert "dpa4c" in err.value.failures


def test_documentation_only_dpa4c_is_not_an_error(monkeypatch, tmp_path, capsys):
    from dopingflow import dpa_models
    model = "DPA4-Neo-OMat24-v20260805"
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    def info(repo, **kwargs):
        files = [".gitattributes", "README.md"]
        if repo == dpa_models.REPOS["dpa4"]:
            files.append(model + ".pt")
        return SimpleNamespace(siblings=[SimpleNamespace(rfilename=f) for f in files])
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        HfApi=lambda: SimpleNamespace(model_info=info)))
    monkeypatch.setattr(dpa_models, "resolve_dpa_checkpoint", lambda name: tmp_path / (name + ".pt"))
    dpa_models.get_dpa_model_choices.cache_clear()
    try:
        assert dpa_models._remote_choices("dpa4c") == ()
        assert dpa_models.get_dpa_model_choices("dpa4c") == ()
        skipped = []
        result = dpa_models.prefetch_dpa_models(on_skip=skipped.append)
        assert skipped == ["dpa4c"]
        assert set(result) == {model}
        monkeypatch.setattr(sys, "argv", ["dpa_models", "--all"])
        dpa_models.main()
        output = capsys.readouterr()
        assert "DPA4C: automatic checkpoints not yet available" in output.out
        assert "Done: 1 available checkpoints ready to use." in output.out
        assert not output.err
        monkeypatch.setattr(sys, "argv", ["dpa_models", "--backend", "dpa4c"])
        dpa_models.main()
        assert "No automatic checkpoints available" in capsys.readouterr().out
    finally:
        dpa_models.get_dpa_model_choices.cache_clear()


@pytest.mark.parametrize("files", [None, [], ["unexpected.pt2"]])
def test_unexpected_catalog_state_still_raises(monkeypatch, files):
    from dopingflow import dpa_models
    siblings = None if files is None else [SimpleNamespace(rfilename=f) for f in files]
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        HfApi=lambda: SimpleNamespace(model_info=lambda *a, **k: SimpleNamespace(siblings=siblings))))
    with pytest.raises(RuntimeError):
        dpa_models._remote_choices("dpa4c")


@pytest.mark.parametrize("suffix", [".pt", ".pt2"])
@pytest.mark.parametrize("force_copy", [False, True])
def test_deepmd_internal_resolve_keeps_suffix(monkeypatch, tmp_path, suffix, force_copy):
    from pathlib import Path
    from dopingflow import dpa_models
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    blob = tmp_path / "extensionless_blob"
    blob.write_bytes(b"checkpoint contents")
    snapshot = tmp_path / ("snapshot" + suffix)
    snapshot.symlink_to(blob)

    if force_copy:
        def cross_device(*args, **kwargs):
            raise OSError("cross-device link")
        monkeypatch.setattr(dpa_models.os, "link", cross_device)

    calls = []
    package = ModuleType("deepmd")
    module = ModuleType("deepmd.calculator")
    def dp(**kwargs):
        # Reproduce the actual DeepMD ASE constructor's Path.resolve().
        path = Path(kwargs["model"]).resolve()
        assert path.suffix == suffix
        assert not path.is_symlink()
        assert path.read_bytes() == blob.read_bytes()
        calls.append(path)
        return object()
    module.DP = dp
    monkeypatch.setitem(sys.modules, "deepmd", package)
    monkeypatch.setitem(sys.modules, "deepmd.calculator", module)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False)
    ))
    monkeypatch.delenv("DEVICE", raising=False)
    for _ in range(2):
        build_ase_calculator(backend="dpa4", model=str(snapshot), task="", device="cpu")
    assert calls[0] == calls[1]
    assert snapshot.is_symlink()
    assert blob.read_bytes() == b"checkpoint contents"


def test_official_hf_alias_passes_real_suffix_to_deepmd(monkeypatch, tmp_path):
    from pathlib import Path
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    model = "DPA4-Nano-OMat24-v20260805"
    blob = tmp_path / "hash_without_extension"
    blob.write_bytes(b"weights")
    snapshot = tmp_path / (model + ".pt")
    snapshot.symlink_to(blob)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        hf_hub_download=lambda **kw: str(snapshot)))
    package = ModuleType("deepmd")
    module = ModuleType("deepmd.calculator")
    calls = []
    def dp(**kwargs):
        path = Path(kwargs["model"]).resolve()
        assert path.suffix == ".pt"
        assert path.read_bytes() == b"weights"
        calls.append(path)
        return object()
    module.DP = dp
    monkeypatch.setitem(sys.modules, "deepmd", package)
    monkeypatch.setitem(sys.modules, "deepmd.calculator", module)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False)
    ))
    monkeypatch.delenv("DEVICE", raising=False)
    build_ase_calculator(backend="dpa4", model=model, task="", device="cpu")
    assert len(calls) == 1
