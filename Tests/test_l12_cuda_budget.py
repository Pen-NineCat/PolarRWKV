"""Check the predeclared gates and reproduce the archived three-group panel."""
import copy
import json
import unittest
from zipfile import ZipFile

from Diagnostics import diag_l12_cuda_budget as d


class BudgetTest(unittest.TestCase):
    def test_gates(self):
        delta = dict(e1=-.10,books=-.10,e1_nll=.005,books_nll=.005)
        self.assertTrue(d.thresholds(delta,18)["passed"])
        self.assertFalse(d.thresholds(delta,18)["passed20"])
        self.assertTrue(d.thresholds(delta,20)["passed20"])
        self.assertFalse(d.thresholds(delta,17.999)["passed"])
        for k in delta:
            worse = -.101 if k in ("e1","books") else .0051
            self.assertFalse(d.thresholds(dict(delta,**{k:worse}),21)["passed"])

    @unittest.skipUnless(d.SCALE.exists() and d.CUBE.exists(),"Local archives unavailable")
    def test_unchanged_controls(self):
        prior,infos,results = d.controls()
        with ZipFile(d.CUBE) as z, ZipFile(d.ref.ARCHIVE) as m:
            p = json.loads(z.read("protocol.json"))
            small = json.loads(z.read("analysis/paired.json"))
            matched = json.loads(m.read("analysis/paired.json"))
        p["restore"] = {d.K:[],d.H:["v","o"]}
        p["controls"] = {}
        for s in d.SEEDS:
            for a,b in [(d.K,"matched"),(d.H,"OV_T4")]:
                infos[s,a] = copy.deepcopy(infos[s,b])
                results[s,a] = copy.deepcopy(results[s,b])
        data = d.summarize(p,results,infos,prior,small,matched)
        self.assertEqual(len(data["paired"]),10)
        self.assertEqual(len(data["books"]),90)
        self.assertFalse(data["criteria"][d.H]["overall"]["near"])
        self.assertTrue(data["criteria"][d.K]["overall"]["quality"])
        self.assertEqual(data["scheme_difference"]["books"]["delta"],0)
        self.assertIn("K4_budget_OV_T4",d.render(data))


if __name__=="__main__":
    unittest.main()
