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
