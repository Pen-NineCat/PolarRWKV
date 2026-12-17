"""Paired 2^3 temporal-site contrasts. Seed is the independent block."""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import mean
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

from Experiments import train_l8_cuda_factorial as run
from Experiments.train_l8_cuda_factorial import (
    ARMS, NAME, OUT, PRED, PROTOCOL, REPO_ROOT, SEEDS, SOURCE, base, need, old,
    ov, read, save, score, sha, supplement,
)

ANA = OUT / "analysis"
REPORT = "L8_CUDA_时序三因素二水平析因结果.md"
FACTORS = ("in", "v", "o")
CELLS = {
    "matched": (0,0,0), "IN_T4": (1,0,0), "V_T4": (0,1,0), "O_T4": (0,0,1),
    "IV_T4": (1,1,0), "IO_T4": (1,0,1), "OV_T4": (0,1,1), "WKV_T4": (1,1,1),
}
TERMS = [t for n in (1,2,3) for t in itertools.combinations(range(3),n)]


def stats(values):
    summary = score.paired({s:dict(T4=0., K4_budget=values[s]) for s in SEEDS})
    return {k:summary[k] for k in ("delta_by_seed","delta","paired_sd","t95","sign_flip_p")}


def label(term):
    return "*".join(FACTORS[j] for j in term)


def sign(a,term):
    return math.prod(2*CELLS[a][j]-1 for j in term)


def factorial(y):
    """Return normalized effects, conditional raw contrasts, and blocked sums of squares."""
    def contrast(term, fixed):
        return {s:math.fsum(sign(a,term)*y[s,a] for a,x in CELLS.items()
                            if all(x[j]==level for j,level in fixed.items())) for s in SEEDS}

    grand = mean(y.values())
    block_means = {s:mean(y[s,a] for a in CELLS) for s in SEEDS}
    cell_means = {a:mean(y[s,a] for s in SEEDS) for a in CELLS}
    cell_ss = len(SEEDS)*sum((v-grand)**2 for v in cell_means.values())
    block_ss = len(CELLS)*sum((v-grand)**2 for v in block_means.values())
    total_ss = sum((v-grand)**2 for v in y.values())
    residual = sum((v-cell_means[a]-block_means[s]+grand)**2 for (s,a),v in y.items())
    effects, conditional = {}, {}
    for term in TERMS:
        name = label(term)
        d = stats({s:v/4 for s,v in contrast(term,{}).items()})
        d["ss"] = 6*d["delta"]**2
        d["cell_ss_pct"] = 100*d["ss"]/cell_ss if cell_ss>1e-24 else None
        effects[name] = d
        rest = [j for j in range(3) if j not in term]
        slices = []
        for levels in itertools.product((0,1),repeat=len(rest)):
            fixed = dict(zip(rest,levels))
            key = ",".join(f"{FACTORS[j]}={v}" for j,v in fixed.items()) or "all"
            q = stats(contrast(term,fixed))
            conditional[name+" | "+key] = q
            slices.append(q["delta"])
        need(abs(mean(slices)-2**(len(term)-1)*d["delta"])<1e-10, "Incorrect contrast scaling")
    for (s,a),v in y.items():
        reconstructed = block_means[s]+sum(sign(a,t)*effects[label(t)]["delta_by_seed"][s]/2 for t in TERMS)
        need(abs(v-reconstructed)<1e-10,"Failed cell reconstruction")
    need(abs(cell_ss-sum(d["ss"] for d in effects.values()))<1e-9 and
         abs(total_ss-cell_ss-block_ss-residual)<1e-9,"Invalid blocked SS")
    return dict(grand=grand, effects=effects, conditional=conditional,
                ss=dict(total=total_ss, seed=block_ss, cells=cell_ss, residual=residual))


def summarize(p,results,steps):
    with ZipFile(SOURCE) as z, ZipFile(ov.SOURCE) as first:
        prior = json.loads(z.read("analysis/paired.json"))
        runs,books = prior["runs"],prior["books"]
        for a in ARMS:
            with patch.object(supplement,"ARM",a):
                for s in SEEDS:
                    supplement.append_ov(p,results,runs,books,s,steps[s,a])
        table = {(r["seed"],r["arm"]):r for r in runs}
        need(len(table)==len(runs)==24 and len(books)==len({(r["seed"],r["arm"],r["book"]) for r in books})==144,
             "Missing or duplicated observations")
        for (s,a),r in table.items():
            source = z if a=="OV_T4" else first
            doc = results[s,a] if a in ARMS else json.loads(source.read(f"analysis/seed{s}_{a}.json"))
            info = old.verified(s,a) if a in ARMS else json.loads(source.read(f"seed{s}/{a}/run.json"))
            need(set(info["restore"])=={k for k,v in zip(FACTORS,CELLS[a]) if v} and
                 info["checkpoint"]==doc["identity"]["checkpoint"] and r["step"]==info["best_step"] and
                 info["initial"]==p["paired_initial"][str(s)]["initial"] and
                 [h["rng"] for h in info["history"]]==p["paired_initial"][str(s)]["rng"],"Unpaired cell")
            ss = doc["val"]["sites"]
            cost = sum(d["weight"]*(d["active"]+d["double"])/d["total"] for d in ss.values())
            need(abs(cost/sum(d["weight"] for d in ss.values())-r["cost"])<1e-12,"Cost mismatch")
    fields = sorted(set(runs[0])-{"seed","arm","step","t4","historical"})
    means = {a:{k:mean(table[s,a][k] for s in SEEDS) for k in fields} for a in CELLS}
    t4,historical = (mean(table[s,"matched"][k] for s in SEEDS) for k in ("t4","historical"))
    for a,d in means.items():
        d["saving"] = 100*(1-d["cost"]/t4)
        d["vs_history"] = 100*(1-d["cost"]/historical)
        if a not in ARMS:
            need(all(prior["means"][a][k]==v for k,v in d.items()),"Control changed")
    design = {k:factorial({i:r[k] for i,r in table.items()}) for k in fields if k!="saving"}
    design["saving"] = factorial({i:100*(1-r["cost"]/t4) for i,r in table.items()})
    panel = {}
    for b in p["books"]:
        rows = [r for r in books if r["book"]==b["id"]]
        need(len(rows)==24 and {r["all_n"] for r in rows}=={b["targets"]} and
             len({r["inside_n"] for r in rows})==1, "Unpaired targets")
        vals = {(r["seed"],r["arm"]):100*r["all_hits"]/r["all_n"] for r in rows}
        panel[b["title"]] = dict(means={a:mean(vals[s,a] for s in SEEDS) for a in CELLS},**factorial(vals))
    for t in TERMS:
        avg = mean(b["effects"][label(t)]["delta"] for b in panel.values())
        need(abs(avg-design["books"]["effects"][label(t)]["delta"])<1e-10, "Macro mismatch")
    paired = {a+"-"+b:{k:stats({s:table[s,a][k]-table[s,b][k] for s in SEEDS}) for k in fields}
              for a,b in itertools.combinations(CELLS,2)}
    return dict(protocol=sha(PROTOCOL),scorer=sha(Path(__file__)),cells=CELLS,means=means,
                runs=runs,books=books,by_book=panel,design=design,paired=paired,t4=t4,historical=historical)

def render(data):
    m, design = data["means"],data["design"]
    lines = ["# L8 独立 CUDA 时序三因素二水平析因结果", "",
             "本轮新增 IO_T4、IV_T4 各三个种子，复用此前六组。每个种子八组共用同一校准初态和训练采样序列。"
             "每 500 步按固定 1,024 个验证窗最低 NLL 选点。位置改为 T4 时同步改变代理梯度。"
             "位串按 in、v、o 排列，1 为 T4，0 为四档幂码。", "",
             "## 八格均值", "",
             "Top-1 为百分数，六书按书等权。节省按全部 4,552 个内部验证窗的突触加权成本均值之比计算。"
             f"同后端 T4 参照成本为 {data['t4']:.6f}，历史值为 {data['historical']:.6f}。", "",
             "| 组合 | 方案 | 验证 | E1 256 | E1 NLL | 六书 | 六书 NLL | 每突触移位加 | 节省 % |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a,d in m.items():
        bits = "".join(map(str,CELLS[a]))
        lines.append(f"| {bits} | {a} | {d['val']:.4f} | {d['e1']:.4f} | {d['e1_nll']:.6f} | "
                     f"{d['books']:.4f} | {d['books_nll']:.6f} | {d['cost']:.6f} | {d['saving']:.3f} |")
    lines += ["","## 七项析因效应","",
              "每个种子独立计算。将两水平编码为 −1 和 +1，每项效应为所含因素符号乘积为正的四格均值减其余四格均值。"
              "主效应是恢复一个位置的平均变化。二阶效应乘 2 为平均差中差，三阶效应乘 4 为两条件差中差之差。"
              "下表 Top-1 和节省均以百分点表示，NLL 和成本越低越好。","",
              "| 因素 | E1 | 六书 | E1 NLL | 六书 NLL | 每突触移位加 | 节省 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for t in TERMS:
        row = " | ".join(f"{design[k]['effects'][label(t)]['delta']:+.6f}" for k in
                         ("e1","books","e1_nll","books_nll","cost","saving"))
        lines.append(f"| {label(t).replace('*','×')} | {row} |")
    lines += ["","## 训练前预测复核",""]
    for a,other in (("IO_T4","O_T4"),("IV_T4","V_T4")):
        d = m[a]
        steps = "、".join(str(r["step"]) for r in data["runs"] if r["arm"]==a)
        lines.append(f"- {a} 的种子 0、1、2 选点依次为 {steps}。节省 {d['saving']:.3f}%。")
        for k,title in (("e1","E1"),("books","六书")):
            dif = "、".join(f"{d[k]-m[b][k]:+.4f}" for b in ("matched",other,"OV_T4"))
            lines.append(f"  - {title} 相对 matched、{other}、OV_T4 的 Top-1 差依次为 {dif} 个百分点。"
                         f"NLL 相对 matched 和 OV_T4 分别变化 {d[k+'_nll']-m['matched'][k+'_nll']:+.6f}、"
                         f"{d[k+'_nll']-m['OV_T4'][k+'_nll']:+.6f}。")
    lines += ["","## 条件效应与交互","",
              "前三组为固定其他两处时恢复单个位置的实际变化。两因素行表示固定第三处后的差中差，"
              "即第二处为 T4 时第一处的收益减第二处为幂码时第一处的收益。三因素行为两条件差中差之差。", "",
              "| 切换 | 固定水平 | E1 | 六书 | E1 NLL | 六书 NLL | 节省 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for key in design["e1"]["conditional"]:
        row = " | ".join(f"{design[k]['conditional'][key]['delta']:+.5f}" for k in
                         ("e1","books","e1_nll","books_nll","saving"))
        lines.append(f"| {key.replace('*','×')} | {row} |")
    lines += ["","## 配对不确定性","",
              "占比为该项在八个方案均值间平方和中的比例，不含种子间或残差变异。"
              "每个种子八格都经反变换重建。三对最小双侧精确 p 为 0.25。95% t 区间依赖配对差近似正态。","",
              "| 结果 | 因素 | 种子 0 / 1 / 2 | 均差 | 95% t 区间 | 精确 p | 占比 % |",
              "|---|---|---|---:|---|---:|---:|"]
    for k in ("e1","books","cost"):
        for name,d in design[k]["effects"].items():
            seeds = " / ".join(f"{v:+.5f}" for v in d["delta_by_seed"])
            ci = " / ".join(f"{v:+.5f}" for v in d["t95"]) if d["t95"] else "无变异"
            pct = "无变异" if d["cell_ss_pct"] is None else f"{d['cell_ss_pct']:.2f}"
            lines.append(f"| {k} | {name.replace('*','×')} | {seeds} | {d['delta']:+.5f} | {ci} | "
                         f"{d['sign_flip_p']:.2f} | {pct} |")
    lines += ["","## 逐书 Top-1","", "| 书目 | "+" | ".join(CELLS)+" |", "|---|"+"---:|"*8]
    for title,b in data["by_book"].items():
        lines.append("| "+title+" | "+" | ".join(f"{b['means'][a]:.4f}" for a in CELLS)+" |")
    lines += ["","## 辅助指标","",
              "| 方案 | E1 64 | E1 4K | E1 词内 | E1 其他 | 六书词内 | 六书其他 | 六书按字节 | 相对历史 T4 节省 % |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a,d in m.items():
        lines.append("| "+a+" | "+" | ".join(f"{d[k]:.4f}" for k in
                     ("e1_64","e1_4k","e1_inside","e1_other","books_inside","books_other","micro","vs_history"))+" |")
    lines += ["","## 解释范围","",
              "六组结果在预测时已知，两套评估语料也曾用于诊断。样本单位为训练种子，结果用于探索。"
              "移位加估算不代表实际延迟或能耗。完整逐种子统计、28 对组间比较和逐书效应保存在 paired.json。","",
              f"本次补充归档为 `Results/archives/{NAME}.zip`，六组来源权重和独立 CUDA 实现沿用 "
              f"`{ov.SOURCE.name}` 与 `{SOURCE.name}`。保留来源实验，运行 "
              "`python -m Experiments.train_l8_cuda_factorial` 可复核。v3 暂不冻结，v2 保持不变。"]
    return "\n".join(lines)+"\n"


def archive(data):
    save(ANA/"paired.json",data)
    rows = []
    for metric,design in data["design"].items():
        for kind in ("effects","conditional"):
            for term,q in design[kind].items():
                lo,hi = q["t95"] or (None,None)
                rows.append(dict(metric=metric,kind=kind,term=term,mean=q["delta"],
                                 **{f"seed{s}":q["delta_by_seed"][s] for s in SEEDS},
                                 sd=q["paired_sd"],lo=lo,hi=hi,p=q["sign_flip_p"],cell_ss_pct=q.get("cell_ss_pct")))
    report = ANA/REPORT
    report.write_text(render(data),encoding="utf8",newline="\n")
    paths = [PROTOCOL,ANA/"paired.json",report]
    for name,group in (("runs",data["runs"]),("books",data["books"]),("effects",rows)):
        dest = ANA/(name+".csv")
        with dest.open("w",encoding="utf8",newline="") as f:
            w = csv.DictWriter(f,fieldnames=list(group[0]))
            w.writeheader()
            w.writerows(group)
        paths.append(dest)
    for s in SEEDS:
        paths.append(ANA/f"seed{s}_T4.json")
        for a in ARMS:
            paths.extend([old.folder(s,a)/"best.pt",old.folder(s,a)/"run.json",ANA/f"seed{s}_{a}.json"])
    files = {f.relative_to(OUT).as_posix():f for f in paths}
    for f in [PRED,Path(__file__),REPO_ROOT/"Tests/test_l8_cuda_factorial.py",
              *(Path(mod.__file__) for mod in (old,score,ov,supplement,run))]:
        files["source/"+f.relative_to(REPO_ROOT).as_posix()] = f
    manifest = "".join(f"{sha(f)}  {k}\n" for k,f in sorted(files.items())).encode()
    dest = base.ARCHIVES/(NAME+".zip")
    tmp = dest.with_suffix(".zip.partial")
    if not dest.exists():
        with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=3) as z:
            for k,v in files.items():
                z.write(v,k)
            z.writestr("SHA256SUMS.txt",manifest)
    with ZipFile(dest if dest.exists() else tmp) as z:
        need(len(z.namelist())==len(files)+1 and z.read("SHA256SUMS.txt")==manifest,"Manifest mismatch")
        for k,v in files.items():
            need(hashlib.sha256(z.read(k)).hexdigest()==sha(v),k)
    if not dest.exists():
        tmp.rename(dest)
    digest = sha(dest)
    dest.with_suffix(".zip.sha256").write_text(f"{digest}  {dest.name}\n",encoding="ascii")
    doc = REPO_ROOT/"Docs/Results"/REPORT
    if doc.exists():
        need(doc.read_bytes()==report.read_bytes(),"Existing document differs")
    else:
        doc.write_bytes(report.read_bytes())
    print("Verified",dest.name,digest,dest.stat().st_size,flush=True)


def analyze(p,v3):
    need(read(PROTOCOL)==p and sha(SOURCE)==run.DIGEST and sha(ov.SOURCE)==ov.DIGEST and
         sha(PRED)==p["prediction"] and sha(Path(run.__file__))==p["launcher"] and
         sha(Path(score.__file__))==p["scorer"] and sha(Path(supplement.__file__))==p["aggregation"] and
         {k:sha(f) for k,f in old.sources().items()}==p["sources"], "Changed implementation")
    ANA.mkdir(exist_ok=True)
    steps = {(s,a):old.verified(s,a)["best_step"] for s in SEEDS for a in ARMS}
    with patch.multiple(score, ARMS=ARMS, PROTOCOL=PROTOCOL, ANA=ANA):
        results = score.evaluate(p,v3)
    archive(summarize(p,results,steps))
