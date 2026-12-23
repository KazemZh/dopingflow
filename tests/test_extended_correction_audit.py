"""Numerical audit regression tests; structural tests use pymatgen when installed."""
import unittest
import numpy as np

from dopingflow.extended_correction_audit import (
    Entry, fit, predict, source_training, validate, metrics, make_entry,
)


def entry(name, group, residual, n_o=2, ion="Ce", state=4):
    return Entry(name, {ion:1., "O":float(n_o)}, residual*(n_o+1), 0., .1, group, group,
                 {"M1":{f"cation:{ion}":1/(n_o+1)},
                  "M2":{f"state:{ion}{state}+":1/(n_o+1)},
                  "M3":{f"bond:{ion}{state}+":6/(n_o+1)}})


class TestNumericalAudit(unittest.TestCase):
    def setUp(self):
        self.data = [entry("CeO2","cerates",.2),
                     entry("Ce2O3","book",.1,n_o=1.5,state=3),
                     entry("BaCeO3","cerates",.3),
                     entry("SrCeO3","cerates",.4),
                     entry("Sb2O3","book",-.1,ion="Sb",state=3),
                     entry("Sb2O4","book2",-.2,ion="Sb",state=3),
                     entry("Sb2O5","book3",-.1,ion="Sb",state=5)]

    def test_oxygen_baseline(self):
        co, terms, _ = fit(self.data,"M0")
        o=np.array([r.oxygen for r in self.data])
        y=np.array([r.y for r in self.data])
        self.assertAlmostEqual(co, float(o@y/(o@o)))
        self.assertEqual(terms, {})
        self.assertEqual(predict(self.data[0],"raw",fit(self.data,"raw")), (0., []))

    def test_missing_state_explicit(self):
        model=fit(self.data[:4],"M2")
        value, missing=predict(self.data[-1],"M2",model)
        self.assertEqual(missing,["state:Sb5+"])
        self.assertAlmostEqual(value,model[0]*self.data[-1].oxygen)

    def test_source_anchor_removed(self):
        held=[self.data[2]]
        train, groups, anchors=source_training(self.data,held,{"cerates":{"CeO2"}})
        self.assertNotIn("CeO2",[r.formula for r in train])
        self.assertTrue(all(r.group!="cerates" for r in train))
        self.assertIn("cerates",groups)
        self.assertIn("CeO2",anchors)

    def test_support_identical_domains(self):
        pred,folds=validate(self.data,"test",{"cerates":{"CeO2"}})
        report=metrics(pred)
        for protocol in ("formula_LOO","source_block"):
            for domain in ("all_with_M0_fallback","all_models_supported"):
                counts=[r["n"] for r in report if r["element"]=="ALL"
                        and r["protocol"]==protocol and r["domain"]==domain]
                self.assertEqual(len(set(counts)),1 if counts else 0)
        self.assertTrue(any(r["status"]=="evaluated" for r in folds))
        self.assertTrue(any(not r["supported"] for r in pred))

    def test_test_target_not_fit(self):
        train=self.data[1:]
        p=fit(train,"M3")
        old=predict(self.data[0],"M3",p)
        self.data[0].experimental+=1000
        self.assertEqual(predict(self.data[0],"M3",fit(train,"M3")),old)


class TestStructure(unittest.TestCase):
    def test_rocksalt_mgo(self):
        try:
            from pymatgen.core import Lattice, Structure
        except ImportError:
            self.skipTest("pymatgen not installed")
        s=Structure.from_spacegroup("Fm-3m",Lattice.cubic(4.2),["Mg","O"],[[0,0,0],[.5,.5,.5]])
        r={"formula":"MgO","oxide_type":"oxide","experimental_formation_eV_per_formula":-6.,
           "calculated_formation_eV_per_formula":-5.,"experimental_uncertainty_eV_per_formula":.1,
           "source":"test"}
        e=make_entry(r,s)
        self.assertEqual(e.features["M1"]["cation:Mg"],.5)
        self.assertEqual(e.features["M2"]["state:Mg2+"],.5)
        self.assertAlmostEqual(e.features["M3"]["bond:Mg2+"],3.)
        self.assertAlmostEqual(e.y,-.5)

if __name__=="__main__":
    unittest.main()
