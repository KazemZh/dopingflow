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
    model = "DPA4-Neo-OMat24-v20260805"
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
        assert dpa_models.get_dpa_model_choices("dpa4") == (model, "hf:dpa4/release/model.pt")
        assert dpa_models.default_dpa_model("dpa4", (model,)) == model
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
        ([sys.executable, "-m", "pip", "install", "-e", ".[dpa4c,gui]", "--pre", "--extra-index-url", "https://deepmodeling.github.io/deepmd-kit/simple"], {"cwd": root, "check": True}),
        ([sys.executable, "-m", "dopingflow.dpa_models", "--all"], {"cwd": root, "check": True}),
    ]
    calls.clear()
    module.main(["--no-gui", "--no-download"])
    assert calls == [([sys.executable, "-m", "pip", "install", "-e", ".[dpa4c]", "--pre", "--extra-index-url", "https://deepmodeling.github.io/deepmd-kit/simple"], {"cwd": root, "check": True})]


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


def test_complete_dpa4c_catalog_is_available_offline(monkeypatch, tmp_path):
    from dopingflow import dpa_models as d
    monkeypatch.setenv("DOPINGFLOW_DPA4C_HOME", str(tmp_path))
    def no_network(*args, **kwargs):
        raise AssertionError("DPA4C catalog should not query the old documentation repository")
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=no_network))
    d.get_dpa_model_choices.cache_clear()
    try:
        names = d.get_dpa_model_choices("dpa4c")
        assert len(names) == 40
        assert len(set(names)) == 40
        assert d.default_dpa_model("dpa4c", names) == "DPA4C-Neo-OMat24"
        assert sum(d.DPA4C_SOURCES[n][0] == d.DPA4C_PAPER_REPO for n in names) == 35
        assert sum(d.DPA4C_SOURCES[n][0] == d.DPA4C_OMOL_REPO for n in names) == 5
        for group in d.DPA4C_GROUPS:
            assert all(f"DPA4C-{size}-{group}" in names for size in d.DPA4C_SIZES)
    finally:
        d.get_dpa_model_choices.cache_clear()


def test_dpa4c_downloads_and_reuses_local_weights(monkeypatch, tmp_path):
    from pathlib import Path
    from dopingflow import dpa_models as d
    monkeypatch.setenv("DOPINGFLOW_DPA4C_HOME", str(tmp_path))
    calls = []
    def download(**kw):
        calls.append(kw)
        path = Path(kw["local_dir"]) / kw["filename"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test")
        return str(path)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    paper = "DPA4C-Neo-OMat24"
    omol = "DPA4C-Neo-OMol25-100M-v20260820"
    assert d.resolve_dpa_checkpoint(paper) == tmp_path / "Paper" / (paper + ".pt")
    assert d.resolve_dpa_checkpoint(paper) == d.cached_dpa_checkpoint(paper)
    assert len(calls) == 1
    assert calls[0]["repo_id"] == d.DPA4C_PAPER_REPO
    assert d.resolve_dpa_checkpoint(omol) == tmp_path / "OMol25" / (omol + ".pt")
    assert calls[-1]["repo_id"] == d.DPA4C_OMOL_REPO
    d._download_dpa4c(paper, config=True)
    assert calls[-1]["filename"] == paper + ".json"
    assert len(calls) == 3


def test_prepared_alias_uses_existing_export_without_download(monkeypatch, tmp_path):
    from dopingflow import dpa_models as d
    from gui.gui_config import dpa_model_value
    monkeypatch.setenv("DOPINGFLOW_DPA4C_HOME", str(tmp_path))
    model = "DPA4C-Neo-OMat24"
    alias = d.deployment_alias(model, "compressed", "cpu")
    assert alias == "dpa4c:compressed:cpu:DPA4C-Neo-OMat24"
    assert dpa_model_value(alias) == alias
    assert d.is_dpa_model_name(alias, "dpa4c")
    assert not d.is_dpa_model_name(alias, "dpa4")
    assert not d.is_dpa_model_name("dpa4c:compressed:cpu:../bad")
    assert normalize_backend_config(backend="dpa4c", model=alias, task="", section_name="scan") == ("dpa4c", alias, "")
    with pytest.raises(FileNotFoundError, match="Prepared DPA4C archive not found"):
        d.resolve_dpa_checkpoint(alias)
    target = tmp_path / "Compressed" / "CPU" / (model + "-compressed.pt2")
    target.parent.mkdir(parents=True)
    target.write_bytes(b"archive")
    assert d.resolve_dpa_checkpoint(alias) == target
    assert d.cached_dpa_checkpoint(alias) == target
    assert d.available_dpa_deployments("dpa4c") == (alias,)
    assert d.available_dpa_deployments("dpa4") == ()
    with pytest.raises(ValueError, match="archive targets cpu"):
        build_ase_calculator(backend="dpa4c", model=alias, task="", device="cuda")


def test_prepare_exports_atomic_resume_and_failure(monkeypatch, tmp_path):
    from pathlib import Path
    import subprocess
    from dopingflow import dpa_models as d
    monkeypatch.setenv("DOPINGFLOW_DPA4C_HOME", str(tmp_path))
    names = ["DPA4C-Neo-OMat24", "DPA4C-Mini-OMat24"]
    for name in names:
        path = d._original_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"original")
    # Local originals should be usable without Hugging Face network access.
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        hf_hub_download=lambda **kw: pytest.fail("unexpected download")))
    calls = []
    def run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        if "--help" in cmd:
            return SimpleNamespace(stdout="--compress")
        assert cmd[:5] == [sys.executable, "-m", "deepmd", "--pt-expt", "freeze"]
        assert "--compress" in cmd
        assert kwargs["env"]["DEVICE"] == "cpu"
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert kwargs["env"]["DP_TF32_INFER"] == "0"
        assert kwargs["env"]["OMP_NUM_THREADS"] == "3"
        output = Path(cmd[cmd.index("-o") + 1] + ".pt2")
        output.write_bytes(b"export")
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(d.subprocess, "run", run)
    result = d.prepare_dpa4c_models(models=names, threads=3)
    assert len(result) == 2
    assert all(path.read_bytes() == b"export" for path in result.values())
    assert len(calls) == 3
    d.prepare_dpa4c_models(models=names, threads=3)
    assert len(calls) == 4  # help only; no repeat export
    def fail_one(cmd, **kwargs):
        if "--help" in cmd:
            return SimpleNamespace(stdout="--compress")
        output = Path(cmd[cmd.index("-o") + 1] + ".pt2")
        output.write_bytes(b"partial")
        if "Neo" in output.name:
            raise subprocess.CalledProcessError(1, cmd)
        output.write_bytes(b"new")
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(d.subprocess, "run", fail_one)
    with pytest.raises(d.PrefetchError) as err:
        d.prepare_dpa4c_models(models=names, force=True)
    neo = d.deployment_alias(names[0], "compressed", "cpu")
    mini = d.deployment_alias(names[1], "compressed", "cpu")
    assert neo in err.value.failures
    assert d.resolve_dpa_checkpoint(neo).read_bytes() == b"export"
    assert err.value.downloaded[mini].read_bytes() == b"new"
    assert all(d._original_path(name).read_bytes() == b"original" for name in names)


def test_prepare_requires_newer_deepmd_for_compression(monkeypatch, tmp_path):
    from dopingflow import dpa_models as d
    monkeypatch.setenv("DOPINGFLOW_DPA4C_HOME", str(tmp_path))
    monkeypatch.setattr(d.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="old freeze help"))
    with pytest.raises(RuntimeError, match="lacks freeze --compress"):
        d.prepare_dpa4c_models(models=["DPA4C-Neo-OMat24"])


@pytest.mark.parametrize("files", [None, [], ["unexpected.pt2"]])
def test_unexpected_catalog_state_still_raises(monkeypatch, files):
    from dopingflow import dpa_models
    siblings = None if files is None else [SimpleNamespace(rfilename=f) for f in files]
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        HfApi=lambda: SimpleNamespace(model_info=lambda *a, **k: SimpleNamespace(siblings=siblings))))
    with pytest.raises(RuntimeError):
        dpa_models._remote_choices("dpa4")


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
