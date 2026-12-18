"""Check archive identity, coverage and paired differences without using the summary routines."""
import hashlib
import json
from statistics import mean
from zipfile import ZipFile

import numpy as np
import torch

from Diagnostics.verify_cuda_transfer import check
from Experiments.train_l12_diverse import ARMS, K, H, SCALE, SUP, NAME, SEEDS, base, trainer


def check_coverage(docs,trace,s):
    # Mark the target positions of each draw, independently of the sorted-interval union.
    masks = [np.zeros(n-1,dtype=bool) for n in docs]
    gen = torch.Generator().manual_seed(s*10007+202603)
    weights = torch.tensor([n-257 for n in docs],dtype=torch.float32)
    h = hashlib.sha256()
    for step in range(5000):
        ids = torch.multinomial(weights,32,True,generator=gen).tolist()
        indices = []
        for i in ids:
            offset = int(torch.randint(0,docs[i]-256,(1,),generator=gen))
            indices.append((i,offset))
            masks[i][offset:offset+256] = True
        h.update(np.asarray(indices,dtype=np.int32).tobytes())
    assert h.hexdigest()==trace["sha256"]
    assert sum(int(m.sum()) for m in masks)==trace["unique"]


def verify():
    assert __debug__, "Run without optimization"
    path = base.ARCHIVES/(NAME+".zip")
    d = check(path)
    with ZipFile(path) as z,ZipFile(SUP) as b,ZipFile(SCALE) as t:
        p = json.loads(z.read("protocol.json"))
        prev = json.loads(b.read("analysis/paired.json"))
        original = [len(x) for _,x in trainer.load_gutenberg_streams(load_test=False)["train"]]
        added = p["corpus"]["added"]
        assert len(added)==41 and len(p["corpus"]["excluded"])==12
        assert not any(p["corpus"]["overlap_48_words_stride16"].values())
        for item in added:
            assert hashlib.sha256(z.read(f"corpus/pg{item['id']}.txt")).hexdigest()==item["raw_sha256"]
        new = original+[q["size"]+2 for q in added]
        assert sum(n-2 for n in new)==44913777
        rows = {(r["seed"],r["arm"]):r for r in d["runs"]}
        prior = {(r["seed"],r["arm"]):r for r in prev["runs"]}
        for s in SEEDS:
            for name,docs in (("original",original),("expanded",new)):
                check_coverage(docs,p["traces"][name][str(s)],s)
            for a in ARMS:
                info = json.loads(z.read(f"seed{s}/{a}/run.json"))
                anchor = json.loads((t if a=="T4" else b).read(f"seed{s}/{a}/run.json"))
                assert all(info[k]==anchor[k] for k in ("initial","raw","layout","calibration_batch","params"))
                assert [r["rng"] for r in info["history"]]==p["traces"]["expanded"][str(s)]["rng"]
                newrow,oldrow = rows[s,a],prior[s,a]
                diffs = d["corpus_change"][a]
                for metric in ("e1","books","val_nll","e1_nll","books_nll"):
                    assert abs(newrow[metric]-oldrow[metric]-diffs[metric]["delta_by_seed"][s])<1e-10
                probes = [json.loads(z.read(f"analysis/probe_{v}_{s}_{a}.json")) for v in ("original","expanded")]
                assert probes[0]["identity"]["windows"]==probes[1]["identity"]["windows"]
                assert probes[0]["identity"]["checkpoint"]==anchor["checkpoint"]
                assert probes[1]["identity"]["checkpoint"]==info["checkpoint"]
                for metric,k0,k1 in (("gap","fixed_original","fixed_original"),
                                     ("drawn_gap","drawn_original","drawn_expanded")):
                    change = (newrow["val_nll"]-probes[1]["scores"][k1]["nll"]-
                              oldrow["val_nll"]+probes[0]["scores"][k0]["nll"])
                    assert abs(change-diffs[metric]["delta_by_seed"][s])<1e-10
                if a in (K,H):
                    t4 = rows[s,"T4"]
                    assert all(newrow[k]>=t4[k]-.10 and newrow[k+"_nll"]<=t4[k+"_nll"]+.005 for k in ("e1","books"))
                    assert newrow["cost"]<=.80*t4["cost"]
        for a in ARMS:
            for k in ("e1","books","val_nll","e1_nll","books_nll","gap","drawn_gap"):
                q = d["corpus_change"][a][k]
                assert abs(mean(q["delta_by_seed"])-q["delta"])<1e-10
        print("Verified coverage, paired initial states, both gaps and per-seed gates")


if __name__=="__main__":
    verify()
