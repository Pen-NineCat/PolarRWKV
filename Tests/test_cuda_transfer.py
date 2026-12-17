"""Exercise the two analysis paths on synchronized archived fixtures without a GPU."""
import json
import unittest
from zipfile import ZipFile

from Diagnostics import diag_cuda_transfer as diag
from Experiments import train_cuda_transfer as run


class TransferTest(unittest.TestCase):
    def test_no_implicit_inheritance(self):
        cfg = dict(mode="spot",site_rate_targets=dict(E=.528,v=.5,o=.412,**{"in":.4}))
        for a,t in run.CUBE.items():
            d = run.budget_config(cfg,t)
            self.assertEqual(d["e_mode"],d["deep_mode"])
            self.assertEqual(d["e_mode"],"spot")
            for site in ("in","v","o"):
                self.assertEqual(d[site+"_mode"],"signed" if site in t else "spot")
                self.assertEqual(site not in d["site_rate_targets"],site in t)
        self.assertEqual(len(cfg["site_rate_targets"]),4)

    @unittest.skipUnless(run.ARCHIVE.exists(),"Local matched fixtures unavailable")
    def test_replay_matched(self):
        results,infos = {},{}
        with ZipFile(run.ARCHIVE) as z:
            reference = json.loads(z.read("analysis/paired.json"))
            p = json.loads(z.read("protocol.json"))
            self.assertEqual(z.read("source/Diagnostics/diag_l8_cuda_factorial.py"),
                             diag.Path(diag.cube.__file__).read_bytes())
        for path in (run.ARCHIVE,run.prior.SOURCE,run.prior.ov.SOURCE):
            with ZipFile(path) as z:
                for s in range(3):
                    for a in (*diag.cube.CELLS,"T4"):
                        file = f"analysis/seed{s}_{a}.json"
                        if file in z.namelist():
                            results[s,a] = json.loads(z.read(file))
                        file = f"seed{s}/{a}/run.json"
                        if file in z.namelist():
                            info = json.loads(z.read(file))
                            info["params"] = 4628645
                            for h in info["history"]:
                                h.update(peak_bytes=1,rate_penalty=0)
                            infos[s,a] = info
        for s in range(3):
            results[s,"K4_budget"] = results[s,"matched"]
            infos[s,"K4_budget"] = infos[s,"matched"]
        p.update(stage="k4",restore=run.CUBE)
        data = diag.summarize(p,results,infos,reference)
        self.assertEqual(len(data["runs"]),24)
        self.assertEqual(len(data["books"]),144)
        self.assertTrue(all(abs(r["change"]["delta"])<1e-10 for r in data["cross"]))
        self.assertIn("跨策略",diag.render(data,p))
        for s in range(3):
            results[s,"T4"] = results[s,"matched"].copy()
            infos[s,"T4"] = infos[s,"matched"]
        p.update(stage="scale",restore=run.SCREEN)
        data = diag.summarize(p,results,infos,reference)
        self.assertEqual(len(data["runs"]),9)
        self.assertEqual(len(data["books"]),54)
        self.assertAlmostEqual(data["scale_change"]["e1"]["change"]["delta"],0.)
        self.assertAlmostEqual(data["means"]["T4"]["saving"],0.)
        self.assertIn("L12",diag.render(data,p))


if __name__=="__main__":
    unittest.main()
