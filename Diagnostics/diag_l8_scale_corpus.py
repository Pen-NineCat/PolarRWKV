"""Complete paired size × corpus × categorical scheme design. No new model selection."""
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from Diagnostics import diag_l12_diverse as previous
from Diagnostics.diag_l8_gap import KINDS
from Experiments import train_l8_scale_corpus as run
from Experiments.train_l8_scale_corpus import (
    ARMS,H,K,LARGE,NAME,OUT,PRED,REPO_ROOT,SEEDS,SMALL_NAMES,T,VERSIONS,
    base,big,config,control,diag,need,old,read,ref,save,sha,
)

ANA = OUT/"analysis"
REPORT = "L8_L12_规模语料与量化方案配对结果.md"
DEPTHS = (8,12)
CELLS = list(itertools.product(DEPTHS,VERSIONS))
PAIRS = [(K,T),(H,T),(H,K)]
SITES = ("E","in","r","k","v","o","f1","f2","D")
CORE = ("e1","books","e1_nll","books_nll")
EXTRAS = ("val","val_nll","gap","drawn_gap","active","cost","absolute","saving",
          "e1_64","e1_4k","e1_inside","e1_other","books_inside","books_other","micro")
FIELDS = (*CORE,*EXTRAS,*previous.SETS,*KINDS,*("active_"+k for k in SITES),*("ops_"+k for k in SITES))


def factors(values):
    """Cell order is 8-old, 8-new, 12-old, 12-new. Use seed-level contrasts."""
    coefficients = {
        "size_old":(-1,0,1,0),"size_new":(0,-1,0,1),
        "data_8":(-1,1,0,0),"data_12":(0,0,-1,1),
        "size":(-.5,-.5,.5,.5),"data":(-.5,.5,-.5,.5),
        "did":(1,-1,-1,1),"orthogonal":(.5,-.5,-.5,.5),
        "mean":(.25,.25,.25,.25)}
    return {key:diag.cube.stats({s:sum(c*values[l,v,s] for c,(l,v) in zip(w,CELLS)) for s in SEEDS})
            for key,w in coefficients.items()}


def design(table,metrics):
    within,between,contrasts = {},{},{}
    for a in ARMS:
        within[a] = {k:factors({(l,v,s):table[l,v,s,a][k] for l,v in CELLS for s in SEEDS}) for k in metrics}
    for a,b in PAIRS:
        key = a+"-"+b
        between[key] = {}
        contrasts[key] = {}
        for k in metrics:
            vals = {(l,v,s):table[l,v,s,a][k]-table[l,v,s,b][k] for l,v in CELLS for s in SEEDS}
            between[key][k] = factors(vals)
            contrasts[key][k] = {str(l)+"_"+v:diag.cube.stats({s:vals[l,v,s] for s in SEEDS}) for l,v in CELLS}
    return dict(within=within,between=between,contrasts=contrasts)


def sources(p,records):
    """Join immutable archived controls and the newly trained models by seed and corpus."""
    data,infos,origins,probes = {},{},{},{}
    for v in VERSIONS:
        new = {(s,a):r for (version,s,a),r in records.items() if version==v}
        for (s,a),r in new.items():
            key = (8,v,s,a)
            infos[key] = r
            data[key] = read(OUT/v/"analysis"/f"seed{s}_{a}.json")
            origins[key] = (None,OUT/v/f"seed{s}"/a/"best.pt")
    with ZipFile(LARGE) as z:
        for s,a in itertools.product(SEEDS,ARMS):
            for v in VERSIONS:
                probes[12,v,s,a] = json.loads(z.read(f"analysis/probe_{v}_{s}_{a}.json"))
    for l,v,path,aliases in [
        (8,"original",control.CUBE,SMALL_NAMES),
        (12,"original",big.SCALE,{T:T}),
        (12,"original",big.SUP,{K:K,H:H}),
        (12,"expanded",LARGE,{a:a for a in ARMS})]:
        with ZipFile(path) as z:
            for s,(a,name) in itertools.product(SEEDS,aliases.items()):
                key = (l,v,s,a)
                need(key not in infos,"Duplicate control")
                infos[key] = json.loads(z.read(f"seed{s}/{name}/run.json"))
                data[key] = json.loads(z.read(f"analysis/seed{s}_{name}.json"))
                origins[key] = (path,f"seed{s}/{name}/best.pt")
    need(len(infos)==36,"Incomplete matrix")
    for (l,v,s,a),r in infos.items():
        q = data[l,v,s,a]["identity"]
        need(r["seed"]==s and r["checkpoint"]==q["checkpoint"] and r["protocol"]==q["protocol"]
             and [h["rng"] for h in r["history"]]==p["traces"][v][str(s)]["rng"]
             and min(r["history"],key=lambda h:h["nll"])["step"]==r["best_step"],"Run identity")
        need(all(r[k]==infos[l,"original",s,a][k] for k in run.ANCHOR)
             and r["raw"]==infos[l,v,s,T]["raw"],"Pair mismatch")
    return data,infos,origins,probes


@torch.no_grad()
def diagnostics(p,data,infos,origins,probes,orig,expanded,schedules,v3):
    test = big.trainer.load_gutenberg_streams()["heldout_test"]
    common = dict(fixed_original=previous.fixed(orig),fixed_expanded=previous.fixed(expanded))
    end = min(4000,min(r["best_step"] for r in infos.values()))
    need(end==4000,"Check prefix for cached L12 probes")
    windows = {}
    for s in SEEDS:
        windows[s] = dict(common,drawn_original=previous.drawn(orig,schedules["original",s],end),
                          drawn_expanded=previous.drawn(expanded,schedules["expanded",s],end))
    fingerprints = {s:{k:old.digest(dict(x=w[:,:-1],y=w[:,1:])) for k,w in win.items()}
                    for s,win in windows.items()}
    out = {}
    for key,r in sorted(infos.items()):
        l,v,s,a = key
        fname = ANA/f"probe_{l}_{v}_{s}_{a}.json"
        identity = dict(checkpoint=r["checkpoint"],windows=fingerprints[s],scorer=sha(Path(__file__)))
        if not fname.exists():
            print("Probe",l,v,s,a,flush=True)
            archive,f = origins[key]
            if archive is None:
                raw = f.read_bytes()
            else:
                with ZipFile(archive) as z:
                    raw = z.read(f)
            need(hashlib.sha256(raw).hexdigest()==r["checkpoint"],"Checkpoint changed")
            state = torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)
            cfg = dict(p,shape=ref.LARGE if l==12 else p["shape"])
            model,layout = previous.build(cfg,v3,s,a,state["best_model"])
            need(layout==r["layout"] and state["initial"]==r["initial"] and state["best_step"]==r["best_step"],
                 "Wrong model")
            del raw,state
            model.eval()
            if l==12:
                cached = probes[key]
                need(cached["identity"]["windows"]==fingerprints[s] and
                     cached["identity"]["checkpoint"]==r["checkpoint"],"Changed cached windows")
                scores = cached["scores"]
            else:
                scores = {k:big.trainer.evaluate_blocks(model,w[:,:-1].contiguous(),w[:,1:].contiguous(),
                                                        old.DEVICE,batch_size=32) for k,w in windows[s].items()}
            replay = diag.score.wkv.replay(model,256,test,None,False,old.DEVICE)
            hit = replay["rank"]==1
            group = diag.score.wkv.kind(replay["y"],replay["book"])
            kinds = {name:dict(n=int((group==i).sum()),hits=int(hit[group==i].sum()),
                               nll=float(replay["nll"][group==i].mean(dtype="float64")))
                     for i,name in enumerate(KINDS)}
            need(len(hit)==950528 and sum(x["n"] for x in kinds.values())==len(hit),"Byte grouping mismatch")
            primary = data[key]["test"]
            save(fname,dict(identity=identity,scores=scores,kinds=kinds,
                replay_hits=int(hit.sum())-round(primary["acc"]*len(hit)/100),
                replay_nll=float(replay["nll"].mean(dtype="float64"))-primary["nll"]))
            del model,replay
        out[key] = read(fname)
        need(out[key]["identity"]==identity and all(q["n_tokens"]==1048576 for q in out[key]["scores"].values()),
             "Stale probe")
    return out


def summarize(p,data,infos,extra):
    rows,books,curves = [],[],[]
    for l,v in CELLS:
        records = {(s,a):infos[l,v,s,a] for s,a in itertools.product(SEEDS,ARMS)}
        results = {(s,a):data[l,v,s,a] for s,a in records}
        runs,panel = previous.collect(p,results,records)
        books.extend(dict(layers=l,corpus=v,**q) for q in panel)
        denom = mean(r["cost"] for r in runs if r["arm"]==T)
        for r in runs:
            s,a = r["seed"],r["arm"]
            key = (l,v,s,a)
            pr = extra[key]
            record = records[s,a]
            sites = results[s,a]["val"]["sites"]
            total = sum(x["weight"] for x in sites.values())
            r.update(layers=l,corpus=v,params=record["params"],storage=4*record["params"],slots=total,
                     absolute=r["cost"]*total,saving_seed=r["saving"],replay_hits=pr["replay_hits"],
                     replay_nll=pr["replay_nll"],checkpoint=record["checkpoint"])
            # Per-seed contrasts use a fixed denominator with T4 centered at zero.
            r["saving"] = 100*(r["t4"]-r["cost"])/denom
            for k,x in sites.items():
                r["ops_"+k] = x["weight"]*(x["active"]+x["double"])/x["total"]
            need(abs(sum(r["ops_"+k] for k in SITES)-r["absolute"])<1e-7,"Absolute cost")
            for k,q in pr["scores"].items():
                r[k] = q["nll"]
                r[k+"_acc"] = 100*q["acc"]
            r["gap"] = r["val_nll"]-r["fixed_original"]
            r["drawn_gap"] = r["val_nll"]-r["drawn_"+v]
            for k,q in pr["kinds"].items():
                r[k] = 100*q["hits"]/q["n"]
            rows.append(r)
            for h in record["history"]:
                curves.append(dict(layers=l,corpus=v,seed=s,arm=a,step=h["step"],val_nll=h["nll"],
                                   val_acc=100*h["acc"],batch_nll=h["train_nll"],norm=h["grad_norm"]))
    table = {(r["layers"],r["corpus"],r["seed"],r["arm"]):r for r in rows}
    need(len(rows)==len(table)==36 and len(books)==216 and len(curves)==360,"Short panel")
    means = {str(l)+"_"+v:{a:{k:mean(table[l,v,s,a][k] for s in SEEDS)
        for k in (*FIELDS,"params","storage","slots")} for a in ARMS} for l,v in CELLS}
    by_book = {}
    for b in p["books"]:
        group = [r for r in books if r["book"]==b["id"]]
        x = {(r["layers"],r["corpus"],r["seed"],r["arm"]):
             dict(acc=100*r["all_hits"]/r["all_n"],nll=r["nll_sum"]/r["all_n"]) for r in group}
        need(len(x)==36 and all(q["all_n"]==b["targets"] for q in group),"Book pairing")
        by_book[b["title"]] = design(x,("acc","nll"))
    stats = design(table,FIELDS)
    for a in ARMS:
        est = mean(b["within"][a]["acc"]["did"]["delta"] for b in by_book.values())
        need(abs(est-stats["within"][a]["books"]["did"]["delta"])<1e-10,"Book macro")
    return dict(rows=rows,books=books,curves=curves,means=means,by_book=by_book,**stats)

def label(l,v):
    return f"L{l} "+("原" if v=="original" else "扩充")


def render(d):
    m,diff = d["means"],d["within"]
    lines = ["# L8 与 L12 的规模、语料和量化方案配对实验","",
        "36 个模型，12 次新增 L8 训练，24 个检查点来自历史独立 CUDA 归档。每格 3 种子，FP32，"
        "关闭 TF32。原库 11 部，扩充库 52 部。每次训练 5000 步、4096 万字节目标。"
        "同种子同语料的采样轨迹一致，同规模同方案跨语料校准后状态一致。每 500 步用固定 1024 个验证窗最低 NLL 选点。"
        "下文混合组指 K4_budget_OV_T4。所有节省均使用各自规模和语料的独立 CUDA T4。","",
        "## 三种子均值","",
        "E1 主结果为 256 字节，六书按书等权。准确率用百分数。每字节成本单位为百万次估算移位加。","",
        "| 规模与语料 | 方案 | E1 | 六书 | E1 NLL | 六书 NLL | 验证 | 每字节成本 | 节省 % |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for l,v in CELLS:
        for a,q in m[f"{l}_{v}"].items():
            lines.append(f"| {label(l,v)} | {a} | {q['e1']:.4f} | {q['books']:.4f} | {q['e1_nll']:.6f} | "
                         f"{q['books_nll']:.6f} | {q['val']:.4f} | {q['absolute']/1e6:.5f} | {q['saving']:.3f} |")
    lines += ["","## 规模与语料的交互","",
        "规模效应取 L12 减 L8，语料效应取扩充减原始，主效应对另一因素等权平均。"
        "差中差为 L12 语料效应减 L8 语料效应，亦等于扩充后的规模效应减原规模效应。"
        "正交交互为该数的一半。Top-1 提升看正值，NLL 改善看负值。","",
        "| 方案 | 指标 | 规模主效应 | 语料主效应 | 原扩模 | 新扩模 | L8 换语料 | L12 换语料 | 差中差 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a,stats in diff.items():
        for k in (*CORE,"gap","drawn_gap","e1_other"):
            lines.append(f"| {a} | {k} | "+" | ".join(f"{stats[k][t]['delta']:+.5f}" for t in
                         ("size","data","size_old","size_new","data_8","data_12","did"))+" |")
    lines += ["","## 差中差的配对不确定性","",
        "| 方案 | 指标 | 0 / 1 / 2 | 均值 | 配对 t 95% 区间 | 双侧精确 p |","|---|---|---|---:|---|---:|"]
    for a,stats in diff.items():
        for k in CORE:
            q = stats[k]["did"]
            ci = " 至 ".join(f"{x:+.5f}" for x in q["t95"]) if q["t95"] else "无变异"
            lines.append(f"| {a} | {k} | {diag.series(q)} | {q['delta']:+.5f} | {ci} | {q['sign_flip_p']:.2f} |")
    lines += ["","## 逐书 Top-1 差中差","",
              "| 书目 | "+" | ".join(ARMS)+" |","|---|---:|---:|---:|"]
    for name,b in d["by_book"].items():
        lines.append("| "+name+" | "+" | ".join(f"{b['within'][a]['acc']['did']['delta']:+.4f}" for a in ARMS)+" |")
    lines += ["","## 量化方案与另外两个因素的交互","",
        "表中每个单元为两种方案之差。末列为这项方案差在两种规模、两种语料之间的差中差。","",
        "| 对照 | 指标 | L8 原 | L8 扩充 | L12 原 | L12 扩充 | 三因素对比 |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for pair,stats in d["contrasts"].items():
        for k in (*CORE,"saving"):
            vals = [stats[k][f"{l}_{v}"]["delta"] for l,v in CELLS]+[d["between"][pair][k]["did"]["delta"]]
            lines.append(f"| {pair} | {k} | "+" | ".join(f"{x:+.5f}" for x in vals)+" |")
    lines += ["","## 泛化与训练覆盖","",
        "固定原窗及固定扩充窗在各库不重叠的 256 字节窗中等距抽取。已见窗取各自前 4000 步实际抽取的训练样本。"
        "每套 4096 窗。gap 与 drawn_gap 分别用原固定窗和各自已见窗的 NLL 从全验证 NLL 中扣除。","",
        "| 规模与语料 | 方案 | 固定原窗 | 固定扩充窗 | 已见窗 | 验证 | gap | drawn_gap |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for l,v in CELLS:
        for a,q in m[f"{l}_{v}"].items():
            lines.append(f"| {label(l,v)} | {a} | "+" | ".join(f"{q[k]:.5f}" for k in
                         ("fixed_original","fixed_expanded","drawn_"+v,"val_nll","gap","drawn_gap"))+" |")
    lines += ["","## 上下文与字节位置","",
        "按 E1 字节分类，英文连续字母的首个字母记为词首。其他为另列类型之外的字节。","",
        "| 规模与语料 | 方案 | 64 | 4096 | 词内 | 词首 | 空格 | 换行 | 高位字节 | 数字 | 其他 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for l,v in CELLS:
        for a,q in m[f"{l}_{v}"].items():
            lines.append(f"| {label(l,v)} | {a} | "+" | ".join(f"{q[k]:.4f}" for k in ("e1_64","e1_4k",*KINDS))+" |")
    hits = [abs(r["replay_hits"]) for r in d["rows"]]
    worst = max(abs(r["replay_nll"]) for r in d["rows"])
    lines += ["",f"主表保留选点后的首次评估，分类结果来自重放。36 个模型中 {sum(x!=0 for x in hits)} 个的命中总数有变化，"
              f"最大相差 {max(hits)} / 950,528，最大绝对 NLL 差为 {worst:.8f}。","",
              "## 发放与绝对算术成本","",
              "统计全部 4552 个验证窗的载荷。非零一次，绝对值 3 或 9 再加一次。每字节估算量为各位置的平均移位加次数乘以"
              "对应突触权重后求和。只覆盖本项目分级载荷计数范围，不能直接解释为整机能耗、吞吐或全部运算量。"
              "每组节省为 1 减三种子平均成本除以同规模同语料 T4 平均成本。逐种子自身比值另见 runs.csv 的 saving_seed。",""]
    for l in DEPTHS:
        q = m[f"{l}_original"][T]
        lines.append(f"- L{l} 有 {q['params']:,} 个参数，FP32 参数净存储 {q['storage']/2**20:.3f} MiB，"
                     f"计入 {q['slots']:,} 个突触位置。")
    lines += ["","各位置非零率用百分数，完整逐位置算术分解见 runs.csv。","",
              "| 规模与语料 | 方案 | 加权激活 | "+" | ".join(SITES)+" |","|---|---|"+"---:|"*10]
    for l,v in CELLS:
        for a,q in m[f"{l}_{v}"].items():
            lines.append(f"| {label(l,v)} | {a} | {100*q['active']:.3f} | "+
                         " | ".join(f"{100*q['active_'+k]:.3f}" for k in SITES)+" |")
    lines += ["","## 扩模代价","",
              "每提高 1 pp 的增量成本按两规模均值之差相除，仅在准确率提高时计算。单位为百万次移位加/字节。","",
              "| 语料 | 方案 | 成本倍率 | 每提高 1 pp E1 | 每提高 1 pp 六书 |","|---|---|---:|---:|---:|"]
    for v,a in itertools.product(VERSIONS,ARMS):
        s,b = m["8_"+v][a],m["12_"+v][a]
        extra = (b["absolute"]-s["absolute"])/1e6
        costs = [f"{extra/(b[k]-s[k]):.3f}" if b[k]>s[k] else "无提升" for k in ("e1","books")]
        lines.append(f"| {v} | {a} | {b['absolute']/s['absolute']:.3f} | "+" | ".join(costs)+" |")
    lines += ["","## 验证曲线","",
              "每 500 步在固定 1024 窗子集测量的 NLL，三种子等权。","",
              "| 规模与语料 | 方案 | "+" | ".join(str(t) for t in range(500,5001,500))+" |","|---|---|"+"---:|"*10]
    for l,v in CELLS:
        for a in ARMS:
            values = [mean(r["val_nll"] for r in d["curves"] if (r["layers"],r["corpus"],r["arm"],r["step"])==(l,v,a,t))
                      for t in range(500,5001,500)]
            lines.append(f"| {label(l,v)} | {a} | "+" | ".join(f"{x:.4f}" for x in values)+" |")
    lines += ["","三种子为独立重复，双侧精确检验最小 p 为 0.25。六书已经参与此前诊断。网络同时改变深度、宽度、头数和 FFN 比例，"
              "扩充同时改变内容、作者、排版与重复率。结果限于固定字节训练量，v3 继续保持实验状态。","",
              f"归档 `Results/archives/{NAME}.zip` 包含新增检查点、累计配对数据和复用档案的指纹。"]
    return "\n".join(lines)+"\n"

def archive(p,d):
    save(ANA/"paired.json",d)
    report = ANA/REPORT
    report.write_text(render(d),encoding="utf8",newline="\n")
    groups = dict(runs=d["rows"],books=d["books"],curves=d["curves"])
    groups["effects"] = [dict(kind=kind,comparison=a,metric=k,term=term,**diag.flatten(q))
                         for kind in ("within","between","contrasts") for a,metrics in d[kind].items()
                         for k,terms in metrics.items() for term,q in terms.items()]
    for name,rows in groups.items():
        with (ANA/(name+".csv")).open("w",encoding="utf8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    paths = [ANA/"paired.json",report,*(ANA/(n+".csv") for n in groups),*(OUT/v/"protocol.json" for v in VERSIONS)]
    for v,s,a in p["queue"]:
        folder = OUT/v/f"seed{s}"/a
        paths.extend([folder/"best.pt",folder/"run.json",OUT/v/"analysis"/f"seed{s}_{a}.json"])
    for r in d["rows"]:
        paths.append(ANA/f"probe_{r['layers']}_{r['corpus']}_{r['seed']}_{r['arm']}.json")
    files = {f.relative_to(OUT).as_posix():f for f in paths}
    files.update({"source/"+k:v for k,v in old.sources().items()})
    for f in [PRED,Path(__file__),big.corpus.LIST,REPO_ROOT/"Tests/test_l8_scale_corpus.py",
              REPO_ROOT/"Experiments/budget.py",REPO_ROOT/"Benchmarks/ByteLM.py",
              *(Path(mod.__file__) for mod in (run,big,control,ref,previous,big.corpus,previous.fetch,
                                                diag,diag.cube,diag.score,diag.panel,ref.prior,ref.prior.ov))]:
        files["source/"+f.relative_to(REPO_ROOT).as_posix()] = f
    manifest = "".join(f"{sha(f)}  {k}\n" for k,f in sorted(files.items())).encode()
    dest = base.ARCHIVES/(NAME+".zip")
    tmp = dest.with_suffix(".zip.partial")
    if not dest.exists():
        with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=2) as z:
            for k,f in files.items():
                z.write(f,k)
            z.writestr("SHA256SUMS.txt",manifest)
    with ZipFile(dest if dest.exists() else tmp) as z:
        need(z.read("SHA256SUMS.txt")==manifest and len(z.namelist())==len(files)+1,"Manifest")
        for k,f in files.items():
            need(hashlib.sha256(z.read(k)).hexdigest()==sha(f),k)
    if not dest.exists():
        tmp.rename(dest)
    digest = sha(dest)
    dest.with_suffix(".zip.sha256").write_text(f"{digest}  {dest.name}\n",encoding="ascii")
    doc = REPO_ROOT/"Docs/Results"/REPORT
    if doc.exists():
        need(doc.read_bytes()==report.read_bytes(),"Changed report")
    else:
        doc.write_bytes(report.read_bytes())
    print("Verified archive",dest.name,digest,dest.stat().st_size,len(files),flush=True)


def analyze(p,v3,records,orig,expanded,schedules):
    need(sha(PRED)==p["predictions"] and sha(Path(run.__file__))==p["source"] and
         {k:sha(f) for k,f in old.sources().items()}==p["sources"] and
         all(sha(base.ARCHIVES/k)==v for k,v in p["inputs"].items()),"Changed sources")
    ANA.mkdir(exist_ok=True)
    for v in VERSIONS:
        cfg = config(p,v)
        need(cfg==read(OUT/v/"protocol.json"),"Changed protocol")
        folder = OUT/v
        (folder/"analysis").mkdir(exist_ok=True)
        new = {(s,a):info for (version,s,a),info in records.items() if version==v}
        with patch.object(diag,"build",previous.build):
            diag.evaluate(cfg,v3,folder,new)
    data,infos,origins,probes = sources(p,records)
    extra = diagnostics(p,data,infos,origins,probes,orig,expanded,schedules,v3)
    d = summarize(p,data,infos,extra)
    d.update(inputs=p["inputs"],scorer=sha(Path(__file__)),protocols={v:sha(OUT/v/"protocol.json") for v in VERSIONS})
    archive(p,d)
