"""Corpus checks and zero-effect replay against the old L12 panel."""
from copy import deepcopy
import json
import unittest
from zipfile import ZipFile

import torch

from Diagnostics import diag_l12_diverse as d


class DiversityTests(unittest.TestCase):
    def test_overlap(self):
        words = [str(i) for i in range(140)]
        ref = " ".join(words).encode()
        index = d.corpus.index_eval([("book",ref)])
        self.assertGreater(d.corpus.overlap(b"prefix - "+b"!  ".join(ref.split()[7:123]),index),0)
        self.assertEqual(d.corpus.overlap(b" ".join(ref.split()[::-1]),index),0)
        self.assertEqual(d.corpus.raw(d.corpus.encode(ref)),ref)

    def test_windows(self):
        docs = [(str(i),torch.arange(n)) for i,n in enumerate((1700000,230000,84000))]
        x,y = d.trainer.build_non_overlapping_blocks(docs,256)
        w = d.fixed(docs)
        idx = torch.linspace(0,len(x)-1,4096,dtype=torch.long)
        self.assertTrue(torch.equal(w[:,:-1],x[idx]) and torch.equal(w[:,1:],y[idx]))

    @unittest.skipUnless(d.SUP.exists(),"Local controls unavailable")
    def test_duplicate_corpus(self):
        with ZipFile(d.SUP) as z,ZipFile(d.control.CUBE) as b:
            old = json.loads(z.read("analysis/paired.json"))
            p = json.loads(z.read("protocol.json"))
            small = json.loads(b.read("analysis/paired.json"))
        p.update(corpus=dict(train_works=52,total_bytes=44913777),traces={})
        results,infos,scores = {},{},{}
        with ZipFile(d.SCALE) as large,ZipFile(d.SUP) as sup:
            for s in d.SEEDS:
                for a in d.ARMS:
                    z = large if a=="T4" else sup
                    results[s,a] = json.loads(z.read(f"analysis/seed{s}_{a}.json"))
                    infos[s,a] = json.loads(z.read(f"seed{s}/{a}/run.json"))
                    for label in ("original","expanded"):
                        scores[label,s,a] = {k:dict(nll=1.25,acc=.61) for k in d.SETS}
        rows,books = d.collect(p,results,infos)
        out = d.summarize(p,rows,books,deepcopy(old),small,scores)
        self.assertTrue(all(abs(v["delta"])<1e-10 for r in out["corpus_change"].values() for v in r.values()))
        self.assertEqual(len(out["books"]),54)
        self.assertIn("drawn_gap",d.render(p,dict(out,end_step=4000)))


if __name__=="__main__":
    unittest.main()
