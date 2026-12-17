"""Exact checks on a synthetic blocked 2^3 response surface."""
import unittest

from Diagnostics.diag_l8_cuda_factorial import CELLS, SEEDS, factorial


class FactorialTest(unittest.TestCase):
    def test_scaling(self):
        y = {(s,a): 50 + 3*s + 2*i + 4*v - o + 8*i*v - 2*i*o + 4*v*o - 12*i*v*o
             for s in SEEDS for a,(i,v,o) in CELLS.items()}
        result = factorial(y)
        expected = {"in":2, "v":7, "o":-3, "in*v":1, "in*o":-4, "v*o":-1, "in*v*o":-3}
        for k,val in expected.items():
            self.assertEqual(result["effects"][k]["delta_by_seed"], [val]*3)
        simple = result["conditional"]
        self.assertEqual(simple["in | v=1,o=1"]["delta"], -4)
        self.assertEqual(simple["in*v | o=0"]["delta"], 8)
        self.assertEqual(simple["in*v | o=1"]["delta"], -4)
        self.assertEqual(simple["in*v*o | all"]["delta"], -12)
        self.assertEqual(result["ss"]["residual"], 0)

    def test_no_treatment_effects(self):
        result = factorial({(s,a):s for s in SEEDS for a in CELLS})
        for r in result["effects"].values():
            self.assertIsNone(r["cell_ss_pct"])
            self.assertEqual(r["sign_flip_p"], 1.0)
