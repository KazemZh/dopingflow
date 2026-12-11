import json
import math
import pytest

from dopingflow.corrected_vacancy_isotherm import (
    select_series, minima_for_method, evaluate_isotherm, oxygen_standard_delta,
    read_experiment, generate_corrected_isotherm,
)
from dopingflow.vacancy_analysis import K_B_EV_PER_K


def row(sid, n, energy, cations=4, fit="a"):
    return {"structure_id": sid, "status": "ok", "composition": json.dumps({"Ce": cations, "O": n}),
            "energy_raw_eV": energy, "m0_status": "ok", "m0_energy_eV": energy-.2*n,
            "m0_fit_id": fit}


def test_pressure_sign_and_stable_boltzmann():
    t = 1500
    minima = {8: (-100., "parent"), 7: (-93., "defect")}
    mu = -7 - oxygen_standard_delta(t, False)
    values = evaluate_isotherm(minima, t, [-100., 0., 100.], mu, 8, 4)
    assert values[0]["x"] == pytest.approx(1.75)
    assert values[1]["x"] == pytest.approx(1.875)
    assert values[1]["vacancies"] == pytest.approx(.5)
    assert values[2]["x"] == pytest.approx(2)
    assert values[2]["vacancy_fraction"] == pytest.approx(0., abs=1e-12)


def test_minima_per_count_and_fit_consistency():
    rows = [row("parent", 8, -100), row("d1", 7, -93), row("d2", 7, -94)]
    cations, series, parent, n = select_series(rows)
    assert (cations, parent, n) == ((("Ce", 4),), "parent", 8)
    assert minima_for_method(series, "m0")[7][1] == "d2"
    rows[-1]["m0_fit_id"] = "different"
    with pytest.raises(ValueError, match="Different correction fits"):
        minima_for_method(series, "m0")
    rows[-1]["m0_status"] = "error"
    with pytest.raises(ValueError, match="Incomplete correction coverage"):
        minima_for_method(series, "m0")


def test_fixed_inventory_and_298k_reference():
    rows = [row("p", 8, -100), row("d", 7, -93), row("small", 3, -45, cations=2)]
    with pytest.raises(ValueError, match="Select a pristine parent"):
        select_series(rows)
    assert len(select_series(rows, "p")[1]) == 2
    assert oxygen_standard_delta(1500, False)-oxygen_standard_delta(1500, True) == pytest.approx(8.683/(2*96.4853321233))


def test_experimental_temperature_filter(tmp_path):
    p = tmp_path / "experiment.csv"
    p.write_text("temperature_K,log10_pO2_over_p0,x\n1500,-10,1.9\n1200,-10,1.99\n")
    assert read_experiment(p,1500) == [{"log10_pO2_over_p0": -10., "x":1.9}]
    with pytest.raises(ValueError, match="No experimental"):
        read_experiment(p,1300)


def test_generate_saved_results_and_unavailable_method(tmp_path):
    p = tmp_path / "corrected_energies.json"
    rows = [row("p",8,-100), row("d",7,-93)]
    p.write_text(json.dumps({"rows":rows,"models":{"m0":{},"cce":{}},
                             "elemental_energies_eV_per_atom":{"O":-5.}}))
    result = generate_corrected_isotherm(p,tmp_path,{"include_o2":False,"pressure_points":3})
    assert result["status"] == "ok", result.get("error")
    assert result["methods"]["cce"]["status"] == "unavailable"
    assert result["methods"]["m0"]["status"] == "ok"
    assert len(result["rows"]) == 3
    assert (tmp_path/"corrected_x_vs_pO2.csv").is_file()
    assert (tmp_path/"corrected_x_vs_pO2.json").is_file()
    assert "x_cce" not in result["rows"][0]
    assert result["source_sha256"]



def test_separate_o2_calibration_not_applied_to_solid_correction(tmp_path, monkeypatch):
    from dopingflow import corrected_vacancy_isotherm as iso, oxygen_calibration as oc
    from dopingflow.corrections import content_hash
    reference = tmp_path / "reference_structures/reference_energies.json"
    reference.parent.mkdir()
    reference.write_text(json.dumps({}))
    monkeypatch.setattr(iso, "validate_reference_energy_provenance", lambda r: None)
    calls = []
    def fit(request, **identity):
        calls.append(request)
        return {"mu_O_reference_eV": -4.8, "method": "test"}
    monkeypatch.setattr(oc, "fit_oxygen_reference", fit)
    p = tmp_path / "corrected_energies.json"
    p.write_text(json.dumps({"rows": [row("p",8,-100), row("d",7,-93)],
                             "models": {"m0":{}}, "reference_hash": content_hash({}),
                             "backend_signature": {"backend":"mace", "model":"small"},
                             "elemental_energies_eV_per_atom": {"O":-5.}}))
    result = generate_corrected_isotherm(p,tmp_path,{"pressure_points":3})
    assert result["status"] == "ok", result.get("error")
    assert len(calls) == 1 and calls[0].target_elements == ("Ce",)
    assert result["methods"]["o2"]["mu_O_reference_eV"] == pytest.approx(-4.8)
    assert result["methods"]["m0"]["mu_O_reference_eV"] == pytest.approx(-5)
    assert result["methods"]["raw"]["mu_O_reference_eV"] == pytest.approx(-5)
    # M0 adds -0.2 per O, equivalent to raising the oxygen reference by 0.2.
    for point in result["rows"]:
        assert point["x_m0"] == pytest.approx(point["x_o2"])


def test_inferred_parent_respects_saved_assignment():
    p, d = row("p",8,-100), row("d",7,-93)
    d["parent_id"] = "p"
    assert select_series([p,d])[2] == "p"
    d["parent_id"] = "missing"
    with pytest.raises(ValueError, match="no valid energy"):
        select_series([p,d])


def test_ceria_student_named_series_and_ideal_model():
    from dopingflow.corrected_vacancy_isotherm import named_series, matching_parent_ids
    rows=[row("CeO2_bulk_10_10_10",2000,-53992.61719,cations=1000),
          row("CeO1.5_bulk_10_10_10",1500,-48915.00781,cations=1000),
          row("CeO2_nano_Ce80O160",160,-4243.495605,cations=80),
          row("CeO1.5_nano_Ce80O160",120,-3873.147949,cations=80)]
    for r in rows: r["parent_id"]="CeO2_nano_Ce80O160"
    # Same cation count but different morphology must not be merged.
    rows += [row("CeO2_(100)_a",2000,-53900,cations=1000),
             row("CeO1.5_(100)_a",1500,-48800,cations=1000)]
    groups=named_series(rows)
    assert len(groups)==3
    with pytest.raises(ValueError,match="Multiple geometry"):
        select_series(rows)
    key="Ce: bulk_10_10_10 | Ce=1000"
    c,series,p,n=select_series(rows,series_id=key)
    assert len(series)==2 and p=="CeO2_bulk_10_10_10"
    assert matching_parent_ids(rows)["CeO1.5_bulk_10_10_10"]==p
    minima=minima_for_method(series,"raw")
    # Actual M0 corrected energies from the student's JSON.
    minima={1500:(-48807.85316355971,"reduced"),2000:(-53849.74432807961,"rich")}
    values=evaluate_isotherm(minima,1500.15,[-14.45,-11.18,-9.14],-5.885362228184253,
                             2000,1000,True,"end_member","oxygen_cation",1000,1)
    assert [v["x"] for v in values]==pytest.approx([1.75,1.9,1.95],abs=.002)
    with pytest.raises(ValueError,match="redox capacity"):
        evaluate_isotherm(minima,1500,[0],-5,2000,1000,True,"end_member","oxygen_cation",500,1)


def test_end_member_size_invariance_and_sampled_entropy():
    a={6:(-80.,"d"),8:(-100.,"p")}
    b={60:(-800.,"d"),80:(-1000.,"p")}
    args=(1500,[-10,-5,0],-5)
    x=evaluate_isotherm(a,*args,8,4,True,"end_member","oxygen_cation",4,1)
    y=evaluate_isotherm(b,*args,80,40,True,"end_member","oxygen_cation",40,1)
    assert [v["x"] for v in x]==pytest.approx([v["x"] for v in y])
    with pytest.raises(ValueError,match="exactly two"):
        evaluate_isotherm({**a,7:(-89.,"mid")},*args,8,4,True,"end_member","oxygen")
    from dopingflow.isotherm_solid_models import sampled_log_multiplicity
    assert sampled_log_multiplicity(1,8,"oxygen_cation",4,1)==pytest.approx(math.log(8*6))


def test_temperature_near_match_and_separate_series(tmp_path):
    from dopingflow.corrected_vacancy_isotherm import generate_all_corrected_isotherms
    p=tmp_path/"corrected_energies.json"
    exp=tmp_path/"experiment.csv"
    exp.write_text("temperature_K,log10_pO2_over_p0,x\n1500.15,-10,1.8\n1200,-9,1.9\n")
    rows=[row("CeO2_bulk_a",8,-100),row("CeO1.5_bulk_a",6,-80),
          row("CeO2_nano_a",8,-99),row("CeO1.5_nano_a",6,-81)]
    p.write_text(json.dumps({"rows":rows,"models":{"m0":{}},
                             "elemental_energies_eV_per_atom":{"O":-5.}}))
    settings={"include_o2":False,"pressure_points":5,"experiment_csv":exp.name,
              "population_mode":"end_member","entropy_model":"oxygen_cation","redox_cation":"Ce"}
    index=generate_all_corrected_isotherms(p,tmp_path,settings)
    assert len(index)==2
    for item in index:
        result=json.loads((tmp_path/"isotherm_series"/item["directory"]/"corrected_x_vs_pO2.json").read_text())
        assert result["status"]=="ok",result.get("error")
        assert result["experiment_temperature_K"]==1500.15
        assert result["methods"]["raw"]["experiment_pressure_points"]==1
        assert len(result["series_ids"])==2


def test_continuous_diagnostics_and_real_bulk_reference(tmp_path):
    p=tmp_path/"corrected_energies.json"
    exp=tmp_path/"experimental.csv"
    exp.write_text("temperature_K,log10_pO2_over_p0,x\n1500.15,-14.37,1.75\n1500.15,-10.33,1.9\n1500.15,0,2\n")
    rows=[row("CeO2_bulk_10_10_10",2000,-53992.61719,cations=1000),
          row("CeO1.5_bulk_10_10_10",1500,-48915.00781,cations=1000)]
    rows[0]["m0_energy_eV"]=-53849.74432807961
    rows[1]["m0_energy_eV"]=-48807.85316355971
    p.write_text(json.dumps({"rows":rows,"models":{"m0":{}},
                             "elemental_energies_eV_per_atom":{"O":-5.885362228184253}}))
    result=generate_corrected_isotherm(p,tmp_path,{"include_o2":False,"pressure_points":3,
        "temperature_K":1500.15,"population_mode":"end_member","entropy_model":"oxygen_cation",
        "redox_cation":"Ce","experiment_csv":exp.name})
    assert result["status"]=="ok",result.get("error")
    m0=result["methods"]["m0"]
    assert m0["oxygen_removal_eV_per_O_at_reference"]==pytest.approx(4.1984201,abs=1e-6)
    assert m0["experiment_pressure_points"]==2
    assert len(m0["assumed_continuous_free_energy"])==101
    assert m0["assumed_continuous_free_energy"][0]["mu_O_solid_eV"] is None
    assert m0["assumed_continuous_free_energy"][-1]["mu_O_solid_eV"] is None
    assert len(m0["free_energy_diagnostics"])==2


def test_eq23_reference_entropy_and_pressure_shift():
    from dopingflow.isotherm_solid_models import (
        end_member_entropy_over_kb, end_member_derivative, reference_entropy_slope,
        end_member_vacancies,
    )
    kbt=K_B_EV_PER_K*1500
    n_parent,n_min,n_redox=200,150,100
    v=25.
    reference="end_member_normalized"
    slope=10.
    shift=reference_entropy_slope(n_parent,n_min,"oxygen_cation",n_redox,1,reference)
    expected=-4*(.75*math.log(.75)+.25*math.log(.25))
    assert shift==pytest.approx(expected)
    for endpoint in (0.,50.):
        assert end_member_entropy_over_kb(endpoint,n_parent,n_min,"oxygen_cation",n_redox,1,reference)==pytest.approx(0.)
    x=2-v/n_redox
    def phi(y):
        return y*math.log(y) if y>0 else 0.
    g_eq23=(2-x)*slope-2*(4-2*x)*kbt*(phi(.75)+phi(.25))+kbt*(phi(2*x-3)+phi(4-2*x))+2*kbt*(phi(x/2)+phi(1-x/2))
    def g(v):
        return slope*v-kbt*end_member_entropy_over_kb(v,n_parent,n_min,"oxygen_cation",n_redox,1,reference)
    assert g(v)/n_redox==pytest.approx(g_eq23)
    derivative=end_member_derivative(v,n_parent,slope,kbt,"oxygen_cation",n_redox,1,
                                     n_min=n_min,entropy_reference=reference)
    assert derivative==pytest.approx((g(v+1e-4)-g(v-1e-4))/2e-4,rel=1e-8)
    assert end_member_vacancies(-derivative,n_parent,n_min,slope,kbt,"oxygen_cation",n_redox,1,reference)==pytest.approx(v)
    shift_log=-2*shift/math.log(10)
    minima={200:(-1000.,"p"),150:(-500.,"d")}
    pressures=[-16,-12,-8]
    old=evaluate_isotherm(minima,1500,pressures,-5,200,100,True,"end_member","oxygen_cation",100,1)
    new=evaluate_isotherm(minima,1500,[p+shift_log for p in pressures],-5,200,100,True,"end_member","oxygen_cation",100,1,reference)
    assert [r["x"] for r in new]==pytest.approx([r["x"] for r in old],abs=1e-12)
    with pytest.raises(ValueError,match="only for the continuous"):
        evaluate_isotherm(minima,1500,pressures,-5,200,100,True,"boltzmann","oxygen_cation",100,1,reference)


def test_normalized_report_pressure_and_endpoints(tmp_path):
    p=tmp_path/"corrected_energies.json"
    exp=tmp_path/"experiment.csv"
    exp.write_text("temperature_K,log10_pO2_over_p0,x\n1500,-10,1.9\n")
    rows=[row("p",8,-100),row("d",6,-80)]
    p.write_text(json.dumps({"rows":rows,"models":{"m0":{}},
                             "elemental_energies_eV_per_atom":{"O":-5.}}))
    settings={"include_o2":False,"pressure_points":5,"experiment_csv":exp.name,
              "population_mode":"end_member","entropy_model":"oxygen_cation","redox_cation":"Ce",
              "entropy_reference":"end_member_normalized"}
    result=generate_corrected_isotherm(p,tmp_path,settings)
    assert result["status"]=="ok",result.get("error")
    assert result["entropy_reference"]=="end_member_normalized"
    assert result["entropy_reference_pressure_shift_log10"]==pytest.approx(-1.9538,abs=.001)
    for d in result["methods"].values():
        assert d["status"]=="ok",d.get("error")
        grid=d["assumed_continuous_free_energy"]
        for endpoint in (grid[0],grid[-1]):
            assert endpoint["minus_T_S_eV_per_cation"]==pytest.approx(0.)
        assert d["experiment_pressure_points"]==1
