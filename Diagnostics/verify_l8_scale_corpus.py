"""Audit all 36 records and independently solve the saturated three-factor design."""
import hashlib
import json
from zipfile import ZipFile
from contextlib import ExitStack

import numpy as np

from Experiments.train_l8_scale_corpus import (
    ARMS,SEEDS,NAME,SMALL_NAMES,LARGE,VERSIONS,base,big,control,sha,
)


def check():
    assert __debug__
    path = base.ARCHIVES/(NAME+".zip")
    assert sha(path)==path.with_suffix(".zip.sha256").read_text().split()[0]
    with ExitStack() as stack:
        z = stack.enter_context(ZipFile(path))
        manifest = z.read("SHA256SUMS.txt").decode().splitlines()
        assert len(manifest)+1==len(set(z.namelist()))==len(z.namelist())
        for line in manifest:
            digest,key = line.split("  ",1)
            assert hashlib.sha256(z.read(key)).hexdigest()==digest
        data = json.loads(z.read("analysis/paired.json"))
        sources = {}
        for name,digest in data["inputs"].items():
            src = base.ARCHIVES/name
            assert sha(src)==digest
            sources[name] = stack.enter_context(ZipFile(src))
        proto = json.loads(z.read("expanded/protocol.json"))
        rows = {(q["layers"],q["corpus"],q["seed"],q["arm"]):q for q in data["rows"]}
        assert len(rows)==36 and len(data["curves"])==360 and len(data["books"])==216
        for (l,v,s,a),row in rows.items():
            name = a
            prefix = ""
            if l==12:
                src = sources[(LARGE if v=="expanded" else big.SCALE if a=="T4" else big.SUP).name]
            elif v=="original" and a!="T4":
                src = sources[control.CUBE.name]
                name = SMALL_NAMES[a]
            else:
                src,prefix = z,v+"/"
            folder = f"{prefix}seed{s}/{name}/"
            info = json.loads(src.read(folder+"run.json"))
            score = json.loads(src.read(f"{prefix}analysis/seed{s}_{name}.json"))
            assert hashlib.sha256(src.read(folder+"best.pt")).hexdigest()==row["checkpoint"]==info["checkpoint"]==score["identity"]["checkpoint"]
            assert hashlib.sha256(src.read(prefix+"protocol.json")).hexdigest()==info["protocol"]==score["identity"]["protocol"]
            assert info["seed"]==s and info["arm"]==name and info["params"]*4==row["storage"]
            assert [h["rng"] for h in info["history"]]==proto["traces"][v][str(s)]["rng"]
            assert row["step"]==min(info["history"],key=lambda h:h["nll"])["step"]
            assert score["test"]["acc"]==row["e1"] and score["test"]["nll"]==row["e1_nll"]
            books = score["books"].values()
            assert len(books)==6
            assert abs(np.mean([q["all_hits"]/q["all_n"] for q in books])*100-row["books"])<1e-10
            assert abs(np.mean([q["nll_sum"]/q["all_n"] for q in books])-row["books_nll"])<1e-10
            sites = score["val"]["sites"].values()
            cost = sum(q["weight"]*(q["active"]+q["double"])/q["total"] for q in sites)
            assert abs(cost-row["absolute"])<1e-7 and abs(cost/sum(q["weight"] for q in sites)-row["cost"])<1e-12
            assert abs(row["saving_seed"]-100*(1-cost/rows[l,v,s,"T4"]["absolute"]))<1e-10
            probe = json.loads(z.read(f"analysis/probe_{l}_{v}_{s}_{a}.json"))
            assert probe["identity"]["checkpoint"]==row["checkpoint"]
            for key in ("fixed_original","fixed_expanded","drawn_original","drawn_expanded"):
                assert probe["scores"][key]["nll"]==row[key]
        # Parameterize each arm through a full-rank categorical basis using T4 as reference.
        # Then solve for intercept, size, data, and size-by-data within each basis direction.
        metrics = list(data["within"]["T4"])
        for s in SEEDS:
            matrix,values = [],[]
            for (l,v,seed,a),r in rows.items():
                if seed!=s:
                    continue
                x,y = (1 if l==12 else -1),(1 if v=="expanded" else -1)
                matrix.append(np.kron([1,int(a==ARMS[1]),int(a==ARMS[2])],[1,x,y,x*y]))
                values.append([r[k] for k in metrics])
            coefs = np.linalg.solve(matrix,values).reshape(3,4,len(metrics))
            arms = {a:coefs[0]+(coefs[i] if i else 0) for i,a in enumerate(ARMS)}
            for kind in ("within","between"):
                for name,stats in data[kind].items():
                    if kind=="within":
                        solution = arms[name]
                    else:
                        a,b = name.split("-")
                        solution = arms[a]-arms[b]
                    for j,term,factor in ((0,"mean",1),(1,"size",2),(2,"data",2),(3,"did",4),(3,"orthogonal",2)):
                        expected = [stats[k][term]["delta_by_seed"][s] for k in metrics]
                        np.testing.assert_allclose(solution[j]*factor,expected,atol=1e-7,rtol=1e-12)
        print("Verified",len(rows),"runs",len(metrics),"metrics",len(manifest),"files",path.stat().st_size,sha(path))


if __name__=="__main__":
    check()
