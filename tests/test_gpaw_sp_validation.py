import tempfile
import unittest
from pathlib import Path

from dopingflow.gpaw_sp_validation import dump, sha, valid_result


class StaticValidationTests(unittest.TestCase):
    def test_hash_validated_result(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); (p/'POSCAR').write_text('example')
            dump(p/'gpaw_job.json',{'geometry_sha256':sha(p/'POSCAR')})
            dump(p/'gpaw_result.json',{'geometry_sha256':sha(p/'POSCAR'),
                  'input_sha256':sha(p/'gpaw_job.json'),'converged':True,'energy_eV':-2.,'fmax_eV_A':.1})
            self.assertEqual(valid_result(p)['energy_eV'],-2.)
            (p/'POSCAR').write_text('changed')
            with self.assertRaises(ValueError):
                valid_result(p)

    def test_reject_unconverged_result(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); (p/'POSCAR').write_text('example')
            dump(p/'gpaw_job.json',{'geometry_sha256':sha(p/'POSCAR')})
            dump(p/'gpaw_result.json',{'geometry_sha256':sha(p/'POSCAR'),
                  'input_sha256':sha(p/'gpaw_job.json'),'converged':False,'energy_eV':-2.,'fmax_eV_A':.1})
            with self.assertRaises(ValueError):
                valid_result(p)
