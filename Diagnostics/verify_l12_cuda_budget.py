"""Independently recheck all five arms from their two local zip archives."""
import hashlib
import json
import math
from statistics import mean
from zipfile import ZipFile

from Diagnostics.verify_cuda_transfer import ARCHIVES, check

SOURCE = ARCHIVES/"rwkv7-v4-screen-l12-d512-s012-v1.zip"
SUPPLEMENT = ARCHIVES/"rwkv7-l12-cuda-k4-s012-v1.zip"


def same(x,y):
    if not math.isclose(x,y,abs_tol=1e-10,rel_tol=0):
        raise ValueError((x,y))


def verify():
    assert __debug__, "Do not disable assertions"
    baseline = check(SOURCE)
    with ZipFile(SUPPLEMENT) as z, ZipFile(SOURCE) as b:
        h = hashlib.sha256()
        with SUPPLEMENT.open("rb") as f:
            for chunk in iter(lambda:f.read(1024*1024),b""):
                h.update(chunk)
        assert h.hexdigest()==SUPPLEMENT.with_suffix(".zip.sha256").read_text().split()[0]
        manifest = z.read("SHA256SUMS.txt").decode().splitlines()
        assert len(manifest)+1==len(z.namelist())==len(set(z.namelist()))
        for line in manifest:
            digest,path = line.split("  ",1)
            assert hashlib.sha256(z.read(path)).hexdigest()==digest
        p = json.loads(z.read("protocol.json"))
        data = json.loads(z.read("analysis/paired.json"))
        assert p["controls"][SOURCE.name]==SOURCE.with_suffix(".zip.sha256").read_text().split()[0]
        assert data["protocol"]==hashlib.sha256(z.read("protocol.json")).hexdigest()
        assert len(data["runs"])==15 and len(data["books"])==90
        rows = {(r["seed"],r["arm"]):r for r in data["runs"]}
        assert len(rows)==15 and len(data["paired"])==10
        assert all(rows[r["seed"],r["arm"]]==r for r in baseline["runs"])
        for (s,a),r in rows.items():
            source = z if a in p["restore"] else b
            run = json.loads(source.read(f"seed{s}/{a}/run.json"))
            doc = json.loads(source.read(f"analysis/seed{s}_{a}.json"))
            assert run["protocol"]==doc["identity"]["protocol"]==hashlib.sha256(source.read("protocol.json")).hexdigest()
            assert run["checkpoint"]==doc["identity"]["checkpoint"]==hashlib.sha256(source.read(f"seed{s}/{a}/best.pt")).hexdigest()
            assert r["step"]==min(run["history"],key=lambda step:step["nll"])["step"]
            assert r["params"]==32701109 and run["seed"]==s and run["arm"]==a
            anchor = json.loads(b.read(f"seed{s}/T4/run.json"))
            assert run["raw"]==anchor["raw"] and run["calibration_batch"]==anchor["calibration_batch"]
            assert [v["rng"] for v in run["history"]]==[v["rng"] for v in anchor["history"]]
            if source is z:
                modes = {v[0]:v[1:] for v in run["layout"].values()}
                assert len(run["layout"])==86 and modes["f2"]==["pot",5,.359,False]
                assert modes["in"]==["spot",4,.4,False]
                for k in ("v","o"):
                    target = .5 if k=="v" else .412
                    assert modes[k]==(["spot",4,target,False] if a=="K4_budget" else ["signed",4,.2,False])
            scores = doc["books"].values()
            assert len(scores)==6
            same(r["e1"],doc["test"]["acc"])
            same(r["e1_nll"],doc["test"]["nll"])
            same(r["books"],mean(100*q["all_hits"]/q["all_n"] for q in scores))
            same(r["books_nll"],mean(q["nll_sum"]/q["all_n"] for q in scores))
            sites = doc["val"]["sites"].values()
            assert doc["val"]["n_blocks"]==4552
            same(r["cost"],sum(v["weight"]*(v["active"]+v["double"])/v["total"] for v in sites)
                 /sum(v["weight"] for v in sites))
            same(r["saving"],100*(1-r["cost"]/rows[s,"T4"]["cost"]))
        t4 = mean(rows[s,"T4"]["cost"] for s in range(3))
        same(t4,data["t4"])
        for a,m in data["means"].items():
            for k,v in m.items():
                same(v,mean(rows[s,a][k] for s in range(3)) if k!="saving" else 100*(1-m["cost"]/t4))
        for label,metrics in data["paired"].items():
            a,bname = label.split("-")
            for k,q in metrics.items():
                diffs = [(rows[s,bname]["cost"]-rows[s,a]["cost"])*100/t4 if k=="saving"
                         else rows[s,a][k]-rows[s,bname][k] for s in range(3)]
                same(q["delta"],mean(diffs))
                for x,y in zip(diffs,q["delta_by_seed"]):
                    same(x,y)
        for a,c in data["criteria"].items():
            for i,gate in enumerate(c["by_seed"]+[c["overall"]]):
                x,t = (rows[i,a],rows[i,"T4"]) if i<3 else (data["means"][a],data["means"]["T4"])
                quality = all(x[k]>=t[k]-.10 and x[k+"_nll"]<=t[k+"_nll"]+.005 for k in ("e1","books"))
                assert gate["quality"]==quality and gate["passed"]==(quality and x["cost"]<=.82*t["cost"])
                assert gate["passed20"]==(quality and x["cost"]<=.8*t["cost"])
        print(SUPPLEMENT.name,h.hexdigest(),SUPPLEMENT.stat().st_size,len(manifest),"verified 15 runs and 10 pairs")


if __name__=="__main__":
    verify()
