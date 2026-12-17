"""Reconstruct paired contrasts from the saved rows, independently of training."""
import hashlib
import itertools
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = ROOT/"Results/archives"
FACTORS = ("in","v","o")
TERMS = [t for n in (1,2,3) for t in itertools.combinations(FACTORS,n)]


def check(archive):
    h = hashlib.sha256()
    with archive.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    digest = h.hexdigest()
    assert archive.with_suffix(".zip.sha256").read_text().split()[0]==digest
    with ZipFile(archive) as z:
        manifest = z.read("SHA256SUMS.txt").decode().splitlines()
        assert len(manifest)+1==len(set(z.namelist()))==len(z.namelist())
        for line in manifest:
            expected,key = line.split("  ",1)
            assert hashlib.sha256(z.read(key)).hexdigest()==expected
        data = json.loads(z.read("analysis/paired.json"))
        p = json.loads(z.read("protocol.json"))
        assert hashlib.sha256(z.read("protocol.json")).hexdigest()==data["protocol"]
        rows = {(r["seed"],r["arm"]):r for r in data["runs"]}
        assert len(rows)==len(data["runs"])==len(p["restore"])*3
        assert len(data["books"])==len(rows)*6
        for (s,a),r in rows.items():
            run = json.loads(z.read(f"seed{s}/{a}/run.json"))
            score = json.loads(z.read(f"analysis/seed{s}_{a}.json"))
            assert run["checkpoint"]==score["identity"]["checkpoint"]==hashlib.sha256(z.read(f"seed{s}/{a}/best.pt")).hexdigest()
            assert run["protocol"]==score["identity"]["protocol"]==data["protocol"]
            assert min(run["history"],key=lambda h:h["nll"])["step"]==r["step"]
            assert r["e1"]==score["test"]["acc"]
            assert len(score["books"])==6
            assert abs(r["books"]-100*mean(q["all_hits"]/q["all_n"] for q in score["books"].values()))<1e-10
            sites = score["val"]["sites"].values()
            cost = sum(q["weight"]*(q["active"]+q["double"])/q["total"] for q in sites)/sum(q["weight"] for q in sites)
            assert abs(cost-r["cost"])<1e-12
        arms = list(p["restore"])
        def y(s,a,k):
            r = rows[s,a]
            return r[k] if k!="saving" else 100*(1-r["cost"]/data["t4"])
        for a in arms:
            for k in ("saving","e1","books","e1_nll","books_nll"):
                assert abs(data["means"][a][k]-mean(y(s,a,k) for s in range(3)))<1e-10
        for pair,stats in data["paired"].items():
            a,b = pair.split("-")
            for k,d in stats.items():
                assert np.allclose(d["delta_by_seed"],[y(s,a,k)-y(s,b,k) for s in range(3)],atol=1e-10,rtol=0)
        if data["stage"]=="k4":
            x = np.array([[1]+[np.prod([1 if site in p["restore"][a] else -1 for site in term])
                              for term in TERMS] for a in arms])
            for k,design in data["design"].items():
                coefs = np.linalg.solve(x,np.array([[y(s,a,k) for s in range(3)] for a in arms]))
                for j,t in enumerate(TERMS,1):
                    assert np.allclose(2*coefs[j],design["effects"]["*".join(t)]["delta_by_seed"],atol=1e-10,rtol=0)
        print(archive.name,digest,archive.stat().st_size,len(manifest),len(rows),len(data["books"]))
        return data


def sensitivity(data):
    lines = ["# K4_budget 析因的种子敏感性","",
             "看到 IV_T4 种子 0 的低分后增加这项诊断。主结果仍使用全部三个种子。每列移除该种子的整个八格区组，"
             "保留另外两个种子的配对关系。数值是 Top-1 效应，单位为百分点。","",
             "| 面板 | 因素 | 三种子 | 去掉 0 | 去掉 1 | 去掉 2 |","|---|---|---:|---:|---:|---:|"]
    for metric in ("e1","books"):
        for name,q in data["design"][metric]["effects"].items():
            vals = q["delta_by_seed"]
            subset = [mean(vals[:i]+vals[i+1:]) for i in range(3)]
            lines.append(f"| {metric} | {name.replace('*','×')} | {mean(vals):+.5f} | "+
                         " | ".join(f"{v:+.5f}" for v in subset)+" |")
    lines += ["","## IV_T4 相对 K4_budget","",
              "| 种子 | 验证 NLL | E1 | 六书 | 六书词内 | 六书其他 |",
              "|---:|---:|---:|---:|---:|---:|"]
    q = data["paired"]["IV_T4-K4_budget"]
    for s in range(3):
        lines.append(f"| {s} | "+" | ".join(f"{q[k]['delta_by_seed'][s]:+.5f}" for k in
                     ("val_nll","e1","books","books_inside","books_other"))+" |")
    lines += ["","该检查用于识别单个区组影响，不能用来挑选种子。"
              "已按归档逐文件验证 SHA-256，重算逐书均值与移位加，并用独立的线性方程组求解复核所有析因指标。"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    import sys
    for name in sys.argv[1:]:
        d = check(ARCHIVES/name)
        if d["stage"]=="k4":
            doc = ROOT/"Docs/Results/L8_CUDA_K4_budget_种子敏感性.md"
            text = sensitivity(d)
            if doc.exists():
                assert doc.read_text(encoding="utf8")==text
            else:
                doc.write_text(text,encoding="utf8",newline="\n")
