"""CPU checks and a complete two-stage archive rehearsal using the prior panel."""
from copy import deepcopy
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from Diagnostics import diag_l12_horizon as h


class HorizonTests(unittest.TestCase):
    def test_schedule(self):
        for step in range(1,5001):
            old = step/300 if step<=300 else .1+.9*.5*(1+math.cos(math.pi*((step-300)/4700)))
            self.assertEqual(old,h.run.multiplier(step,5000))
        for n in h.STEPS:
            self.assertEqual(h.run.multiplier(n,n),.1)
            self.assertEqual(h.run.multiplier(300,n),1.)
            self.assertGreater(h.run.multiplier(n//2,n),.1)

    def test_exposure(self):
        pairs = np.array([[0,100],[0,0],[0,100],[1,1],[0,800]],dtype=np.int32)
        x = h.run.exposure([("a",range(1200)),("b",range(260))],pairs,["rng"])
        self.assertEqual(x["unique"],356+256+256)
        self.assertAlmostEqual(x["repeated"],1-868/1280)

    @unittest.skipUnless(h.LARGE.exists(),"Needs the local 5k controls")
    def test_full_rehearsal(self):
        # Use real archived scores with tiny dummy checkpoints, never production outputs.
        old,digest = h.archived(5000)
        self.assertAlmostEqual(old["means"][h.H]["e1"],62.2925,places=4)
        panels = {5000:old}
        with TemporaryDirectory() as tmp, ZipFile(h.LARGE) as z, \
             patch.object(h.base,"ARCHIVES",Path(tmp)),patch.object(h,"REPORTS",Path(tmp)):
            p = json.loads(z.read("protocol.json"))
            for n in h.STEPS[1:]:
                out = Path(tmp)/str(n)
                ana = out/"analysis"
                ana.mkdir(parents=True)
                p["args"]["max_steps"] = n
                h.save(out/"protocol.json",p)
                protocol = h.sha(out/"protocol.json")
                records,results,scores = {},{},{}
                for s,a in p["queue"]:
                    rel = f"seed{s}/{a}"
                    dest = out/rel
                    dest.mkdir(parents=True)
                    dummy = dest/"best.pt"
                    dummy.write_bytes(rel.encode())
                    info = json.loads(z.read(rel+"/run.json"))
                    info.update(checkpoint=h.sha(dummy),protocol=protocol)
                    for step in range(5500,n+1,500):
                        info["history"].append(dict(info["history"][-1],step=step))
                    score = json.loads(z.read(f"analysis/seed{s}_{a}.json"))
                    score["identity"].update(checkpoint=info["checkpoint"],protocol=protocol)
                    probe = json.loads(z.read(f"analysis/probe_expanded_{s}_{a}.json"))
                    probe["identity"].update(checkpoint=info["checkpoint"])
                    h.save(dest/"run.json",info)
                    h.save(ana/f"seed{s}_{a}.json",score)
                    h.save(ana/f"probe_{s}_{a}.json",probe)
                    records[s,a],results[s,a],scores[s,a] = info,score,probe["scores"]
                panels[n] = h.panel(n,p,records,results,scores)
                d = h.summarize(panels)
                d.update(protocol=protocol,references={})
                self.assertTrue(all(v["mean"] for v in d["gates"]))
                self.assertEqual(d["contrasts"][f"gain_{n}_5000"][h.H]["e1"]["delta"],0)
                h.archive(n,p,d,out)
                panels[n],_ = h.archived(n)
                self.assertEqual(h.read(ana/"paired.json")["protocol"],protocol)
                self.assertTrue((Path(tmp)/h.filename(n)).exists())
            changed = deepcopy(panels)
            for r in changed[10000]["runs"]:
                if r["arm"]==h.H:
                    r["e1"] += r["seed"]+1
            q = h.summarize(changed)["contrasts"]
            self.assertAlmostEqual(q["second_minus_first"][h.H]["e1"]["delta"],-4)
            self.assertAlmostEqual(q["interaction_10000_5000"][h.H+"-T4"]["e1"]["delta"],2)


if __name__=="__main__":
    unittest.main()
