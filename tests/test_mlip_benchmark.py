import sys
import pytest
from dopingflow.environments import environment_command
from dopingflow.mlip_benchmark import analyze, pareto, recommend, geometry, make_dataset
from dopingflow.benchmark_worker import evaluate


def test_environment(tmp_path):
    assert environment_command({"manager":"current"},tmp_path)==[sys.executable]
    p=tmp_path/"python"
    p.touch()
    assert environment_command({"manager":"venv","python":str(p)},tmp_path)==[str(p)]
    assert environment_command({"manager":"conda","name":"mace","conda_executable":"conda"},tmp_path)[-3:]==["-n","mace","python"]


def test_uncached_ase_evaluation():
    from ase import Atoms
    from ase.calculators.emt import EMT
    a=Atoms("Cu2",positions=[[0,0,0],[2.5,0,0]])
    calc=EMT()
    x=evaluate(calc,a,False)
    y=evaluate(calc,a,False)
    assert x["energy"]==pytest.approx(y["energy"])
    assert len(x["forces"])==2 and y["seconds"]>0


def test_dataset_and_relative_metrics(tmp_path):
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write
    atoms=[]
    for i,energy in enumerate([-5.,-4.]):
        a=Atoms("Cu2",positions=[[0,0,0],[2.5+i*.1,0,0]])
        a.calc=SinglePointCalculator(a,energy=energy,forces=[[0.,0.,0.],[0.,0.,0.]])
        atoms.append(a)
    write(tmp_path/"data.extxyz",atoms)
    ds,refs=make_dataset({"structures":"data.extxyz","dft":{"mode":"import"}},tmp_path)
    pred={r["id"]:dict(refs[r["id"]],energy=refs[r["id"]]["energy"]+10,seconds=.1) for r in ds}
    _,rows,_,_=analyze(ds,refs,[(dict(name="A",device="cpu"),pred)])
    assert rows[0]["raw_energy_mae"]==pytest.approx(5000)
    assert rows[0]["relative_energy_mae"]==pytest.approx(0)
    assert rows[0]["relative_count"]==1
    assert rows[0]["complete"]
    assert recommend(rows,1,.1,"cpu")["name"]=="A"
    assert len(pareto(rows))==1
    del pred[ds[1]["id"]]
    _,rows,_,_=analyze(ds,refs,[(dict(name="A",device="cpu"),pred)])
    assert not rows[0]["complete"]
    assert recommend(rows,1,.1,"cpu") is None



def test_worker_command_and_log(tmp_path):
    from dopingflow.environments import run_worker
    log=tmp_path/"platform.log"
    assert run_worker({"manager":"current"},tmp_path,"platform",[],log)==0
    assert log.read_text().strip()


def test_plots(tmp_path):
    from dopingflow.mlip_benchmark import _write_csv
    from dopingflow.benchmark_plots import export_plots
    row=dict(name="A",device="cpu",matched=2,reference_count=2,complete=True,
             raw_energy_mae=1.,relative_energy_mae=.1,force_rmse=.02,stress_rmse=None,median_seconds=.1)
    _write_csv(tmp_path/"summary.csv",[row],list(row))
    row=dict(name="A",device="cpu",structure="a",category="pristine",force_rmse=.02,dft_relative=0.,ml_relative=0.)
    _write_csv(tmp_path/"structures.csv",[row],list(row))
    _write_csv(tmp_path/"force_parity.csv",[dict(name="A",device="cpu",structure="a",dft=0.,ml=.01)],
               ["name","device","structure","dft","ml"])
    _write_csv(tmp_path/"scaling.csv",[],["name","device","atoms","seconds"])
    export_plots(tmp_path)
    assert (tmp_path/"plots"/"pareto_relative_energy_mae.html").is_file()
    assert (tmp_path/"plots"/"category_heatmap.html").is_file()



def test_force_only_recommendation():
    row=dict(name="A",device="cpu",complete=True,relative_energy_mae=None,
             raw_energy_mae=120.,force_rmse=.02,median_seconds=.1)
    assert recommend([row],None,.1,"cpu") == row
    assert recommend([row],25.,.1,"cpu") is None
    assert recommend([row],None,None,"cpu") is None
    assert recommend([row],125.,.1,"cpu","raw_energy_mae") == row


def test_worker_result_resume(tmp_path, monkeypatch):
    from ase import Atoms
    from ase.calculators.emt import EMT
    from dopingflow import benchmark_worker as w
    import json
    a=Atoms("Cu2",positions=[[0,0,0],[2.5,0,0]])
    dataset=[dict(id="a",geometry=geometry(a),scaling=False)]
    monkeypatch.setattr(w,"build",lambda job: EMT())
    job=dict(name="A",backend="mace",device="cpu",threads=1,stress=False,
             warmup_runs=1,timing_repeats=2,resume=True)
    w.run(job,dataset,tmp_path)
    first=json.loads((tmp_path/"results.json").read_text())
    assert first["a"]["status"]=="ok"
    assert len(first["a"]["timing_samples"])==2
    monkeypatch.setattr(w,"evaluate",lambda *a: pytest.fail("Must reuse cached evaluation"))
    w.run(job,dataset,tmp_path)
    assert json.loads((tmp_path/"results.json").read_text())==first



def test_timing_without_dft_and_coverage_plot(tmp_path):
    from ase import Atoms
    from dopingflow.mlip_benchmark import _write_csv
    from dopingflow.benchmark_plots import figures
    r = dict(id="a", geometry=geometry(Atoms("Cu")), scaling=False, category="bulk")
    pred = {"a":dict(status="ok", energy=-1., forces=[[0.,0.,0.]], seconds=.12, stress=None)}
    details, rows, scaling, force = analyze([r], {}, [(dict(name="A",device="cpu"),pred)])
    assert rows[0]["ml_success_count"] == 1
    assert rows[0]["median_seconds"] == .12
    assert rows[0]["matched"] == 0
    assert rows[0]["force_rmse"] is None
    assert not rows[0]["complete"]
    assert recommend(rows,None,.1,"cpu") is None
    _write_csv(tmp_path/"summary.csv",rows,list(rows[0]))
    _write_csv(tmp_path/"structures.csv",details,["name","device","structure","category","atoms","status","seconds","ml_energy","force_rmse","relative_error","dft_energy","dft_seconds","dft_relative","ml_relative"])
    _write_csv(tmp_path/"scaling.csv",scaling,["name","device","atoms","seconds"])
    _write_csv(tmp_path/"force_parity.csv",force,["name","device","structure","dft","ml"])
    plots=figures(tmp_path)
    assert "coverage" in plots
    assert "median_seconds" in plots
    assert "force_rmse" not in plots



def test_status_sections_orders_latest_without_deleting_history(tmp_path):
    import os
    from dopingflow.mlip_benchmark import status_sections
    probe = tmp_path / "probe_status.json"
    run = tmp_path / "status.json"
    probe.write_text("[]")
    run.write_text("[]")
    os.utime(probe, ns=(1000000000, 1000000000))
    os.utime(run, ns=(2000000000, 2000000000))
    assert status_sections(tmp_path) == [
        ("Benchmark execution", run, True), ("Environment test", probe, False)]
    os.utime(probe, ns=(3000000000, 3000000000))
    assert status_sections(tmp_path) == [
        ("Environment test", probe, True), ("Benchmark execution", run, False)]
    assert probe.exists() and run.exists()



def test_catalog_cards_and_multiple_variants(tmp_path):
    from dopingflow.benchmark_catalog import (initial_cards, default_card, fallback_choices,
                                               result_name, task_choices, validate_cards)
    from dopingflow.mlip_benchmark import jobs
    assert {"small", "medium", "large", "mh-1"} <= set(fallback_choices("mace"))
    assert "matpes_r2scan" in task_choices("mace", "mh-1")
    assert "omat" in task_choices("uma", "uma-s-1p2")
    cards = []
    for model in ("small", "large", "mh-1"):
        m = dict(default_card("mace"), model=model, task="omat_pbe" if model=="mh-1" else "",
                 devices=["cpu","cuda"])
        m["name"] = result_name(m["backend"],m["model"],m["task"])
        cards.append(m)
    validate_cards(cards)
    config = dict(models=cards,environments={"mace":{"manager":"current"}})
    assert len(jobs(config,tmp_path)) == 6
    assert initial_cards(config,[]) == cards
    assert initial_cards({"models":[]},cards) == []
    with pytest.raises(ValueError,match="Duplicate"):
        validate_cards(cards+[cards[0]])
    with pytest.raises(ValueError,match="at least one"):
        validate_cards([])


def test_dpa_catalog_id_is_not_a_local_path(tmp_path):
    from dopingflow.mlip_benchmark import jobs
    model = "hf:dpa4c/subdir/model.pt"
    config = dict(models=[dict(name="DPA",backend="dpa4c",model=model)],
                  environments={"dpa4c":{"manager":"current"}})
    assert jobs(config,tmp_path)[0][0]["model"] == model



def test_queue_expands_only_checkpoint_specific_heads_and_keeps_devices_separate():
    from dopingflow.benchmark_catalog import add_selections, pack_queue, initial_queue
    q, added, skipped = add_selections([], "mace", ["small","large","mh-1"],
        {"small":[""],"large":[""],"mh-1":["omat_pbe","matpes_r2scan"]}, "mace","cpu")
    assert added == 4 and skipped == 0
    assert {(r["model"],r["task"]) for r in q} == {
        ("small",""),("large",""),("mh-1","omat_pbe"),("mh-1","matpes_r2scan")}
    q, added, skipped = add_selections(q,"mace",["small"],{"small":[""]},"mace","cpu")
    assert (added,skipped)==(0,1)
    q, added, skipped = add_selections(q,"mace",["small"],{"small":[""]},"mace","cuda")
    assert added==1 and all(len(r["devices"])==1 for r in q)
    packed=pack_queue(q)
    assert next(r for r in packed if r["model"]=="small")["devices"]==["cpu","cuda"]
    assert len(initial_queue({"models":packed},[]))==5


def test_gui_single_model_picker_add_remove_and_save(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    pytest.importorskip("toml")
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    import toml
    page = Path(__file__).resolve().parents[1] / "gui/pages/0_MLIP_Benchmarking.py"
    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(str(page), default_timeout=20).run()
    assert not app.exception
    next(w for w in app.button if w.label == "Clear all models").click().run()
    assert not app.exception
    checkpoint = [w for w in app.multiselect if w.label == "Checkpoint / sub-model"]
    assert len(checkpoint)==1
    checkpoint[0].set_value(["small","large","mh-1"]).run()
    next(w for w in app.multiselect if w.label=="Task / head — mh-1").set_value(["omat_pbe","matpes_r2scan"]).run()
    next(w for w in app.button if "Add model" in w.label).click().run()
    assert not app.exception
    assert len([w for w in app.button if w.label=="Remove"])==4
    next(w for w in app.selectbox if w.label=="Model family").select("uma").run()
    assert not app.exception
    assert next(w for w in app.multiselect if w.label=="Checkpoint / sub-model").value == ["uma-s-1p2"]
    next(w for w in app.button if "Add model" in w.label).click().run()
    assert len([w for w in app.button if w.label=="Remove"])==5
    [w for w in app.button if w.label=="Remove"][-1].click().run()
    assert not app.exception
    next(w for w in app.button if w.label=="Save configuration").click().run()
    assert not app.exception
    saved=toml.load(tmp_path/"benchmark.toml")["mlip_benchmark"]["models"]
    assert len(saved)==4 and all(m["backend"]=="mace" for m in saved)
    assert all(m["devices"]==["cpu"] for m in saved)
    assert {(m["model"],m["task"]) for m in saved}=={
        ("small",""),("large",""),("mh-1","omat_pbe"),("mh-1","matpes_r2scan")}
    assert any(w.label=="Run benchmark" for w in app.button)


def test_dpa4c_benchmark_catalog_and_device_matching(tmp_path, monkeypatch):
    from dopingflow import dpa_models as d
    from dopingflow.benchmark_catalog import (fallback_choices, discover_choices,
        choices_for_device, checkpoint_label, add_selections, pack_queue)
    from dopingflow.mlip_benchmark import jobs
    monkeypatch.setenv("DOPINGFLOW_DPA4C_HOME", str(tmp_path))
    original = "DPA4C-Neo-OMat24"
    cpu = d.deployment_alias(original, "compressed", "cpu")
    gpu = d.deployment_alias(original, "compressed", "cuda")
    for alias in (cpu, gpu):
        target = d.deployment_path(alias)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"test archive")
    choices = fallback_choices("dpa4c")
    assert len(choices) == 42
    assert set(discover_choices("dpa4c")) == set(choices)
    assert original in choices_for_device(choices, "cpu")
    assert cpu in choices_for_device(choices, "cpu")
    assert gpu not in choices_for_device(choices, "cpu")
    assert gpu in choices_for_device(choices, "cuda")
    assert checkpoint_label(cpu) == "DPA4C-Neo-OMat24 | compressed | CPU"
    queue, added, skipped = add_selections([], "dpa4c", [original, cpu],
        {original: [""], cpu: [""]}, "dpa4c", "cpu")
    assert (added, skipped) == (2, 0)
    config = dict(models=pack_queue(queue), environments={"dpa4c": {"manager": "current"}})
    assert {job["model"] for job, env in jobs(config, tmp_path)} == {original, cpu}
    with pytest.raises(ValueError, match="targets cpu"):
        add_selections([], "dpa4c", [cpu], {cpu: [""]}, "dpa4c", "cuda")
    config["models"][1]["devices"] = ["cuda"]
    with pytest.raises(ValueError, match="targets cpu"):
        jobs(config, tmp_path)


def test_dpa4c_benchmark_metadata_fingerprints_resolved_archive(tmp_path, monkeypatch):
    from dopingflow import dpa_models as d
    from dopingflow.benchmark_worker import metadata
    import hashlib
    monkeypatch.setenv("DOPINGFLOW_DPA4C_HOME", str(tmp_path))
    alias = d.deployment_alias("DPA4C-Neo-OMat24", "compressed", "cpu")
    path = d.deployment_path(alias)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"first")
    job = dict(backend="dpa4c", model=alias, device="cpu")
    first = metadata(job)
    assert first["checkpoint_sha"] == hashlib.sha256(b"first").hexdigest()
    assert "dpa_models.py" in first["code"]
    path.write_bytes(b"second")
    assert metadata(job)["checkpoint_sha"] != first["checkpoint_sha"]


def test_gui_dpa4c_benchmark_prepared_picker(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    pytest.importorskip("toml")
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    from dopingflow import dpa_models as d
    import toml
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DOPINGFLOW_DPA4C_HOME", str(tmp_path / "models"))
    original = "DPA4C-Neo-OMat24"
    alias = d.deployment_alias(original, "compressed", "cpu")
    target = d.deployment_path(alias)
    target.parent.mkdir(parents=True)
    target.write_bytes(b"test archive")
    page = Path(__file__).resolve().parents[1] / "gui/pages/0_MLIP_Benchmarking.py"
    app = AppTest.from_file(str(page), default_timeout=20).run()
    assert not app.exception
    next(w for w in app.button if w.label == "Clear all models").click().run()
    next(w for w in app.selectbox if w.label == "Model family").select("dpa4c").run()
    assert not app.exception
    picker = next(w for w in app.multiselect if w.label == "Checkpoint / sub-model")
    picker.set_value([original, alias]).run()
    assert not app.exception
    next(w for w in app.button if "Add model" in w.label).click().run()
    assert not app.exception
    next(w for w in app.button if w.label == "Save configuration").click().run()
    assert not app.exception
    config = toml.load(tmp_path / "benchmark.toml")["mlip_benchmark"]
    assert {m["model"] for m in config["models"]} == {original, alias}
    assert all(m["devices"] == ["cpu"] for m in config["models"])
    assert config["environments"]["dpa4c"]["name"] == "dopingflow-dpa-dev"


def test_reorder_queue_preserves_interleaved_device_order(tmp_path):
    from dopingflow.benchmark_catalog import (initial_queue, add_selections,
        pack_queue, queue_order, move_entry)
    from dopingflow.mlip_benchmark import jobs
    queue, _, _ = add_selections([], "mace", ["small"], {"small": [""]}, "mace", "cpu")
    queue, _, _ = add_selections(queue, "mace", ["small"], {"small": [""]}, "mace", "cuda")
    queue, _, _ = add_selections(queue, "mace", ["large"], {"large": [""]}, "mace", "cpu")
    queue = move_entry(queue, 2, -1)
    assert [r["model"] for r in queue] == ["small", "large", "small"]
    assert move_entry(queue, 0, -1) == queue
    assert move_entry(queue, 2, 1) == queue
    config = dict(models=pack_queue(queue), model_order=queue_order(queue),
                  environments={"mace": {"manager": "current"}})
    assert initial_queue(config, []) == queue
    assert [(j["model"], j["device"]) for j, _ in jobs(config, tmp_path)] == [
        ("small", "cpu"), ("large", "cpu"), ("small", "cuda")]


def test_gui_move_model_preserves_order_on_save(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    pytest.importorskip("toml")
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    import toml
    page = Path(__file__).resolve().parents[1] / "gui/pages/0_MLIP_Benchmarking.py"
    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(str(page), default_timeout=20).run()
    assert not app.exception
    ups = [w for w in app.button if w.label == "↑"]
    downs = [w for w in app.button if w.label == "↓"]
    assert len(ups) == len(downs) == 5
    assert ups[0].disabled and downs[-1].disabled
    ups[1].click().run()
    assert not app.exception
    next(w for w in app.button if w.label == "Save configuration").click().run()
    assert not app.exception
    cfg = toml.load(tmp_path / "benchmark.toml")["mlip_benchmark"]
    assert [r["name"] for r in cfg["model_order"]][:2] == ["GRACE 1L", "MACE MH-1"]
    assert [r["name"] for r in cfg["models"]][:2] == ["GRACE 1L", "MACE MH-1"]


def test_memory_worker_retains_measurements_on_resume(tmp_path, monkeypatch):
    import json
    from ase import Atoms
    from ase.calculators.emt import EMT
    from dopingflow import benchmark_memory_worker as w
    monkeypatch.setattr(w, "build", lambda job: EMT())
    monkeypatch.setattr(w, "peak_ram_mib", lambda: 123.0)
    job = dict(name="A", backend="mace", device="cpu", threads=1, stress=False,
               warmup_runs=1, timing_repeats=2, resume=True)
    record = dict(id="a", geometry=geometry(Atoms("Cu2", positions=[[0,0,0],[2.5,0,0]])), scaling=False)
    w.run(job, [record], tmp_path)
    first = json.loads((tmp_path / "results.json").read_text())
    assert first["a"]["peak_ram_mib"] == 123.0
    assert first["a"]["peak_gpu_mib"] is None
    assert first["a"]["peak_torch_reserved_mib"] is None
    assert json.loads((tmp_path / "memory.json").read_text())["peak_ram_mib"] == 123.0
    monkeypatch.setattr(w, "evaluate", lambda *a: pytest.fail("Must reuse cached evaluation"))
    w.run(job, [record], tmp_path)
    assert json.loads((tmp_path / "results.json").read_text()) == first


def test_gpu_memory_samples_only_current_pid(monkeypatch):
    from types import SimpleNamespace
    from dopingflow import benchmark_memory_worker as w
    monkeypatch.setattr(w.subprocess, "run", lambda *a, **k: SimpleNamespace(
        stdout="123, 1024\n456, 8192\n123, 512\n123, N/A\n"))
    assert w.process_gpu_mib(123) == 1536.0
    assert w.process_gpu_mib(789) is None
    monkeypatch.setattr(w, "process_gpu_mib", lambda pid: 256.0)
    monitor = w.MemoryMonitor("cuda")
    monitor._sample()
    monkeypatch.setattr(w, "process_gpu_mib", lambda pid: 128.0)
    monitor._sample()
    assert monitor.gpu_peak == 256.0


def test_memory_summary_includes_scaling_and_missing_values():
    from ase import Atoms
    dataset = [dict(id="a", geometry=geometry(Atoms("Cu")), scaling=False, category="bulk"),
               dict(id="b", geometry=geometry(Atoms("Cu2")), scaling=True, category="scaling")]
    pred = dict(a=dict(status="ok", energy=-1., forces=[[0.,0.,0.]], seconds=.1,
                       peak_ram_mib=100., peak_gpu_mib=None),
                b=dict(status="ok", energy=-2., forces=[[0.,0.,0.]]*2, seconds=.2,
                       peak_ram_mib=200., peak_gpu_mib=None))
    details, rows, scaling, _ = analyze(dataset, {}, [(dict(name="A", device="cpu",
        _worker_memory={"peak_ram_mib": 250.}), pred)])
    assert rows[0]["peak_ram_mib"] == 250.
    assert rows[0]["peak_gpu_mib"] is None
    assert details[0]["peak_ram_mib"] == 100.
    assert scaling[0]["peak_ram_mib"] == 200.


def test_dft_launch_keeps_original_worker(tmp_path, monkeypatch):
    from dopingflow import mlip_benchmark as b
    calls = []
    def worker(env, root, module, args, log, **kwargs):
        calls.append(module)
        return 0
    monkeypatch.setattr(b, "run_worker", worker)
    base = dict(name="A", device="cpu", gpu_id=0, threads=1)
    b.launch(dict(base, backend="gpaw"), {"manager": "current"}, tmp_path, tmp_path, [])
    b.launch(dict(base, backend="mace"), {"manager": "current"}, tmp_path, tmp_path, [])
    assert calls == ["dopingflow.benchmark_worker", "dopingflow.benchmark_memory_worker"]


@pytest.mark.parametrize("value,expected", [
    ("PBE", "PBE"), (" pbe ", "PBE"), ("SCAN", "MGGA_X_SCAN+MGGA_C_SCAN"),
    ("r2scan", "MGGA_X_R2SCAN+MGGA_C_R2SCAN"),
    ("r²SCAN", "MGGA_X_R2SCAN+MGGA_C_R2SCAN"),
    ("MGGA_X_R2SCAN+MGGA_C_R2SCAN", "MGGA_X_R2SCAN+MGGA_C_R2SCAN"),
    ("PBEsol", "PBEsol"), ("GGA_X_B88+GGA_C_LYP", "GGA_X_B88+GGA_C_LYP"),
])
def test_gpaw_xc_names(value, expected):
    from dopingflow.gpaw_xc import normalize_xc
    assert normalize_xc(value) == expected


def test_gpaw_xc_hybrid_and_custom_mapping():
    from dopingflow.gpaw_xc import gpaw_xc_argument, normalize_xc
    assert gpaw_xc_argument("PBE0") == {"name": "PBE0", "backend": "pw"}
    assert gpaw_xc_argument("B3LYP") == {"name": "B3LYP", "backend": "pw"}
    assert gpaw_xc_argument("HSE06") == "HSE06"
    assert gpaw_xc_argument({"name": "PBE", "stencil": 2}) == {"name": "PBE", "stencil": 2}
    with pytest.raises(ValueError):
        normalize_xc("")
    with pytest.raises(ValueError):
        normalize_xc({"stencil": 2})


def test_dft_xc_cache_identity(tmp_path):
    from dopingflow.mlip_benchmark import dft_job, _job_dir
    from dopingflow.dft_cache import electronic_settings
    env = {"manager": "current"}
    config = {"dft": {"mode": "run", "xc": "PBE"}, "environments": {"dft": env}}
    pbe, _ = dft_job(config)
    assert pbe["dft"] == config["dft"]  # old PBE cache identity unchanged
    config["dft"]["xc"] = "r2SCAN"
    r2, _ = dft_job(config)
    assert r2["dft"]["xc"] == "MGGA_X_R2SCAN+MGGA_C_R2SCAN"
    assert _job_dir(tmp_path, pbe, env) != _job_dir(tmp_path, r2, env)
    config["dft"]["xc"] = r2["dft"]["xc"]
    assert dft_job(config)[0] == r2
    assert electronic_settings({"xc": "r2SCAN"}) == electronic_settings({"xc": r2["dft"]["xc"]})
    assert electronic_settings({"xc": "PBE"}) != electronic_settings({"xc": "r2SCAN"})
    assert electronic_settings({})["xc"] == "PBE"


def test_gui_gpaw_xc_selection_saved(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    pytest.importorskip("toml")
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    import toml
    page = Path(__file__).resolve().parents[1] / "gui/pages/0_MLIP_Benchmarking.py"
    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(str(page), default_timeout=20).run()
    assert not app.exception
    xc = next(w for w in app.selectbox if w.label == "GPAW XC functional")
    assert xc.value == "PBE"
    xc.select("MGGA_X_R2SCAN+MGGA_C_R2SCAN").run()
    assert not app.exception
    next(w for w in app.button if w.label == "Save configuration").click().run()
    assert not app.exception
    cfg = toml.load(tmp_path / "benchmark.toml")["mlip_benchmark"]
    assert cfg["dft"]["xc"] == "MGGA_X_R2SCAN+MGGA_C_R2SCAN"
    reloaded = AppTest.from_file(str(page), default_timeout=20).run()
    assert not reloaded.exception
    assert next(w for w in reloaded.selectbox if w.label == "GPAW XC functional").value == cfg["dft"]["xc"]



def test_reference_invariant_energy_metrics():
    from dopingflow.benchmark_energies import energy_analysis
    def r(sid, numbers, role=None):
        return dict(id=sid, geometry={"numbers": numbers, "pbc":[True]*3}, scaling=False, energy_role=role)
    dataset = [r("host",[8,8,58]), r("defect",[8,58]), r("ceria",[58],"elemental"),
               r("oxygen",[8,8],"reaction"), r("element_o",[8,8],"elemental"),
               r("atom_ce",[58],"atomic"), r("atom_o",[8],"atomic"),
               r("cal1",[58,58],"calibration"), r("cal2",[8,8],"calibration"),
               r("cal3",[8,58],"calibration")]
    refs = {x["id"]:dict(status="ok",energy=-5.*len(x["geometry"]["numbers"])) for x in dataset}
    pred = {x["id"]:dict(status="ok",energy=refs[x["id"]]["energy"]+
                         sum(100 if z==58 else 200 for z in x["geometry"]["numbers"])) for x in dataset}
    reactions = [dict(id="vac",kind="vacancy",normalization=1,terms={"defect":1,"host":-1,"oxygen":.5})]
    cfg = {"energy_metrics":{"enabled":["aligned","formation","atomization","cohesive","vacancy"]}}
    summary, detail, notes = energy_analysis(dataset,refs,pred,cfg,reactions)
    for k in ("aligned","formation","atomization","cohesive","vacancy"):
        assert summary[k+"_energy_mae"] == pytest.approx(0,abs=1e-8)
        assert summary[k+"_count"] == summary[k+"_expected"]
    assert notes["aligned"]["offsets_eV"] == pytest.approx({"8":200,"58":100})
    pred.pop("atom_o")
    summary, _, notes = energy_analysis(dataset,refs,pred,cfg,reactions)
    assert summary["atomization_energy_mae"] is None
    assert summary["formation_energy_mae"] == pytest.approx(0)
    assert notes["atomic"]["unavailable_atomic_numbers"] == [8]


def test_reaction_manifest_balance(tmp_path):
    from dopingflow.benchmark_energies import load_reactions
    dataset = [dict(id="000000:pristine.vasp:0",geometry={"numbers":[58,8,8]},scaling=False),
               dict(id="000001:defect.vasp:0",geometry={"numbers":[58,8]},scaling=False),
               dict(id="reaction:O2.xyz:0",geometry={"numbers":[8,8]},scaling=False)]
    path = tmp_path/"reactions.csv"
    header = "reaction_id,kind,structure_id,coefficient,normalize_by\n"
    terms = "v,vacancy,pristine.vasp:0,-1,1\nv,vacancy,defect.vasp:0,1,1\n"
    cfg = {"energy_metrics":{"enabled":["vacancy"],"reaction_manifest":path.name}}
    path.write_text(header+terms+"v,vacancy,O2.xyz:0,0.5,1\n")
    assert len(load_reactions(cfg,tmp_path,dataset))==1
    path.write_text(header+terms+"v,vacancy,O2.xyz:0,1,1\n")
    with pytest.raises(ValueError,match="Unbalanced"):
        load_reactions(cfg,tmp_path,dataset)


def test_alignment_overlap_rejected(tmp_path):
    from ase import Atoms
    from ase.io import write
    from dopingflow.mlip_benchmark import make_dataset
    from dopingflow.benchmark_energies import add_auxiliary
    a = Atoms("CeO",positions=[[0,0,0],[1,1,1]],cell=[5,5,5],pbc=True)
    write(tmp_path/"data.xyz",a)
    cfg = {"structures":"data.xyz","dft":{"mode":"run"},
           "energy_metrics":{"enabled":["aligned"],"alignment_structures":"data.xyz"}}
    records, refs = make_dataset(cfg,tmp_path)
    with pytest.raises(ValueError,match="overlaps"):
        add_auxiliary(cfg,tmp_path,records,refs)


def test_optional_energy_metric_recommendation_requires_coverage():
    row = dict(name="A",device="cpu",complete=True,median_seconds=.1,
               formation_energy_mae=1.,formation_count=1,formation_expected=2)
    assert recommend([row],25,None,"cpu","formation_energy_mae") is None
    row["formation_count"]=2
    assert recommend([row],25,None,"cpu","formation_energy_mae") == row



def test_gui_optional_energy_metrics_saved(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    pytest.importorskip("toml")
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    import toml
    monkeypatch.chdir(tmp_path)
    page = Path(__file__).resolve().parents[1] / "gui/pages/0_MLIP_Benchmarking.py"
    app = AppTest.from_file(str(page), default_timeout=30).run()
    assert not app.exception
    from dopingflow.benchmark_energies import ENERGY_METRICS, OPTIONAL
    for k in OPTIONAL:
        next(w for w in app.checkbox if w.label == ENERGY_METRICS[k+"_energy_mae"][0]).set_value(True).run()
    next(w for w in app.radio if w.label == "Isolated atom references").set_value("manual")
    for label, value in [
        ("Separate alignment calibration structures (file or directory)","calibration"),
        ("Elemental reference structures (file or directory)","elements"),
        ("Isolated atom reference structures (manual mode only)","atoms"),
        ("Balanced reaction CSV","reactions.csv")]:
        next(w for w in app.text_input if w.label == label).set_value(value)
    next(w for w in app.button if w.label == "Save configuration").click().run()
    assert not app.exception
    settings = toml.load(tmp_path/"benchmark.toml")["mlip_benchmark"]["energy_metrics"]
    assert settings["atomic_references"] == "atoms"
    assert settings["elemental_references"] == "elements"
    assert settings["reaction_manifest"] == "reactions.csv"
    assert "atomization" in settings["enabled"]



def test_auto_isolated_atoms_from_mixed_test_structures(tmp_path):
    from ase import Atoms
    from ase.io import write
    from dopingflow.mlip_benchmark import make_dataset
    from dopingflow.benchmark_energies import add_auxiliary
    structures = [Atoms("CeO2", positions=[[0,0,0],[1,1,1],[2,2,2]],cell=[5,5,5],pbc=True),
                  Atoms("SnO", positions=[[0,0,0],[1,1,1]],cell=[5,5,5],pbc=True)]
    write(tmp_path/"data.extxyz",structures)
    cfg = {"structures":"data.extxyz","dft":{"mode":"run"},
           "energy_metrics":{"enabled":["atomization","cohesive"],"atomic_box_A":20}}
    records, refs = make_dataset(cfg,tmp_path)
    records, refs = add_auxiliary(cfg,tmp_path,records,refs)
    atoms = [r for r in records if r.get("energy_role")=="atomic"]
    assert {r["id"] for r in atoms} == {"atomic:auto_O:0","atomic:auto_Sn:0","atomic:auto_Ce:0"}
    assert len(atoms)==3
    for r in atoms:
        assert r["atomic_hund"] is True
        assert r["geometry"]["positions"] == [[10.,10.,10.]]
        assert r["geometry"]["cell"] == [[20.,0.,0.],[0.,20.,0.],[0.,0.,20.]]
        assert r["geometry"]["charges"] == [0.]
        assert all(r["geometry"]["pbc"])
    assert refs == {}


def test_gui_atomic_generation_default(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    pytest.importorskip("toml")
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    import toml
    monkeypatch.chdir(tmp_path)
    page = Path(__file__).resolve().parents[1] / "gui/pages/0_MLIP_Benchmarking.py"
    app = AppTest.from_file(str(page), default_timeout=30).run()
    assert next(w for w in app.checkbox if w.label=="Atomization energy").value is True
    assert next(w for w in app.radio if w.label=="Isolated atom references").value=="automatic"
    assert next(w for w in app.text_input if w.label=="Isolated atom reference structures (manual mode only)").value==""
    next(w for w in app.button if w.label=="Save configuration").click().run()
    assert not app.exception
    config=toml.load(tmp_path/"benchmark.toml")["mlip_benchmark"]["energy_metrics"]
    assert config["atomic_reference_mode"]=="automatic"
    assert config["atomic_box_A"]==20
    assert not config["calculate_missing_atomic_dft"]



def test_energy_selection_survives_save_rerun_and_actual_run(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    pytest.importorskip("toml")
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    from ase import Atoms
    from ase.io import write
    from dopingflow import mlip_benchmark as benchmark
    import toml
    import json
    monkeypatch.chdir(tmp_path)
    write(tmp_path/"POSCAR_initial", Atoms("Pd24CO",positions=[[i*.2,0,0] for i in range(26)],
                                         cell=[8,8,8],pbc=True), format="vasp")
    (tmp_path/"benchmark.toml").write_text(toml.dumps({"mlip_benchmark":{
        "structures":"POSCAR_initial", "dft":{"mode":"run"}, "output_dir":"surface",
        "models":[{"name":"MACE","backend":"mace","model":"small","environment":"mace","devices":["cpu"]}],
        "environments":{"mace":{"manager":"current"}, "dft":{"manager":"current"}}}}))
    calls=[]
    def fake_launch(job, env, root, output, dataset, probe=False):
        calls.append((job["name"], [r["id"] for r in dataset]))
        predictions={}
        for r in dataset:
            nums=r["geometry"]["numbers"]
            n=len(nums)
            # Exact elemental offsets should cancel in atomization energy.
            offset=sum(nums)*10 if job["backend"]!="gpaw" else 0
            predictions[r["id"]]=dict(status="ok",energy=-5.*n+offset,
                                      forces=[[0.,0.,0.]]*n,seconds=.1)
        return predictions, dict(name=job["name"],device=job["device"],returncode=0,
                                 log="",expected=len(dataset),succeeded=len(dataset),incomplete=False)
    monkeypatch.setattr(benchmark,"launch",fake_launch)
    page=Path(__file__).resolve().parents[1]/"gui/pages/0_MLIP_Benchmarking.py"
    app=AppTest.from_file(str(page),default_timeout=60).run()
    def atomization_checkbox():
        return next(w for w in app.checkbox if w.label=="Atomization energy")
    assert atomization_checkbox().value is True
    assert len([w for w in app.button if w.label.startswith("Run ")])==1
    # Exercise an immediate commit and several reruns before launching.
    atomization_checkbox().set_value(False).run()
    atomization_checkbox().set_value(True).run()
    app.run()
    next(w for w in app.button if w.label=="Preview dataset").click().run()
    assert not app.exception
    assert not calls
    output=tmp_path/"surface"
    plan=json.loads((output/"benchmark_plan.json").read_text())
    ids={"000000:POSCAR_initial:0","atomic:auto_C:0","atomic:auto_O:0","atomic:auto_Pd:0"}
    assert {r["id"] for r in plan["structures"]}==ids
    assert plan["energy_metrics"]["enabled"]==["atomization"]
    next(w for w in app.button if w.label=="Save configuration").click().run()
    assert not app.exception
    app.run()
    assert atomization_checkbox().value is True
    next(w for w in app.button if w.label=="Run benchmark").click().run()
    assert not app.exception
    assert len(calls)==2
    assert all(set(sids)==ids for _,sids in calls)
    config=json.loads((output/"benchmark_config.json").read_text())
    assert config["energy_metrics"]["enabled"]==["atomization"]
    assert config["energy_metrics"]["atomic_reference_mode"]=="automatic"
    assert set(json.loads((output/"dft_reference.json").read_text()))==ids
    row=json.loads((output/"summary.json").read_text())[0]
    assert row["atomization_energy_mae"]==pytest.approx(0,abs=1e-8)
    assert row["atomization_count"]==row["atomization_expected"]==1
    assert (output/"plots"/"atomization_energy_mae.html").is_file()
    assert (output/"plots"/"atomization_energy_parity.html").is_file()
    atomization_checkbox().set_value(False).run()
    next(w for w in app.button if w.label=="Save configuration").click().run()
    app.run()
    assert not app.exception
    assert atomization_checkbox().value is False
    assert benchmark.load_config(tmp_path/"benchmark.toml")["energy_metrics"]["enabled"]==[]
    # Reopen the saved config, enable atomization and a second metric, then
    # run with the single standard button (no separate atomization action).
    app=AppTest.from_file(str(page),default_timeout=60).run()
    assert atomization_checkbox().value is False
    atomization_checkbox().set_value(True).run()
    next(w for w in app.checkbox if w.label=="Cohesive energy").set_value(True).run()
    app.run()
    next(w for w in app.button if w.label=="Run benchmark").click().run()
    assert not app.exception
    assert len(calls)==4
    assert all(set(sids)==ids for _,sids in calls)
    summary=json.loads((output/"summary.json").read_text())[0]
    assert summary["atomization_count"]==1
    assert summary["cohesive_count"]==1
    assert json.loads((output/"benchmark_config.json").read_text())["energy_metrics"]["enabled"]==["atomization","cohesive"]



def test_preparation_refuses_missing_required_metric_before_calculations(tmp_path):
    import toml
    from dopingflow.mlip_benchmark import prepare_benchmark
    path=tmp_path/"benchmark.toml"
    path.write_text(toml.dumps({"mlip_benchmark":{"structures":"nonexistent",
                                                  "energy_metrics":{"enabled":[]}}}))
    with pytest.raises(ValueError,match="Required energy metrics.*atomization"):
        prepare_benchmark(path,required_metrics=["atomization"])



def test_cli_atomization_override_from_empty_config(tmp_path):
    import json
    import toml
    from ase import Atoms
    from ase.io import write
    from typer.testing import CliRunner
    from dopingflow.cli import app
    write(tmp_path/"POSCAR_initial",Atoms("PdCO",positions=[[0,0,0],[1,1,1],[2,2,2]],
                                         cell=[8,8,8],pbc=True),format="vasp")
    path=tmp_path/"benchmark.toml"
    path.write_text(toml.dumps({"mlip_benchmark":{"structures":"POSCAR_initial",
        "output_dir":"surface","dft":{"mode":"run"},"energy_metrics":{"enabled":[]}}}))
    result=CliRunner().invoke(app,["mlip-benchmark","-c",str(path),"--prepare-only","--atomization"])
    assert result.exit_code==0, result.output
    plan=json.loads((tmp_path/"surface"/"benchmark_plan.json").read_text())
    assert plan["energy_metrics"]["enabled"]==["atomization"]
    assert {r["id"] for r in plan["structures"]}=={
        "000000:POSCAR_initial:0","atomic:auto_C:0","atomic:auto_O:0","atomic:auto_Pd:0"}
    assert toml.load(path)["mlip_benchmark"]["energy_metrics"]["enabled"]==[]



def test_benchmark_plot_grouping_coverage_first_and_no_duplicates():
    from dopingflow.benchmark_plots import grouped_figures
    keys = ["coverage", "force_rmse", "stress_rmse", "median_seconds", "peak_ram_mib",
            "atomization_energy_mae", "relative_energy_mae", "raw_energy_mae",
            "formation_energy_mae", "aligned_energy_mae", "cohesive_energy_mae",
            "vacancy_energy_mae", "adsorption_energy_mae", "energy_parity",
            "atomization_energy_parity", "raw_energy_parity", "force_parity",
            "energy_heatmap", "category_heatmap", "force_distribution",
            "pareto_force_rmse", "pareto_relative_energy_mae", "scaling",
            "scaling_peak_ram_mib", "unknown_future_plot"]
    figures = dict.fromkeys(keys, object())
    groups = list(grouped_figures(figures))
    assert [name for name, _ in groups] == [
        "Calculation coverage", "Energy accuracy", "Force accuracy", "Stress accuracy",
        "Computational performance", "Memory consumption", "Other results"]
    assert [k for k, _ in groups[0][1]] == ["coverage"]
    energy = [k for k, _ in groups[1][1]]
    assert "atomization_energy_mae" in energy and "atomization_energy_parity" in energy
    assert "adsorption_energy_mae" in energy and "energy_heatmap" in energy
    assert energy.index("atomization_energy_mae")+1 == energy.index("atomization_energy_parity")
    flattened = [k for _, items in groups for k, _ in items]
    assert len(flattened) == len(set(flattened))
    assert set(flattened) == set(keys)-{"raw_energy_mae", "raw_energy_parity"}
    visible = list(grouped_figures(figures, show_raw=True))
    assert set(k for _, items in visible for k, _ in items) == set(keys)
    assert "raw_energy_mae" in [k for k, _ in visible[1][1]]
    assert next(iter(grouped_figures({"atomization_energy_mae": object()})))[0] == "Energy accuracy"
    assert not list(grouped_figures({}))
