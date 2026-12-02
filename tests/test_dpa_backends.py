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
