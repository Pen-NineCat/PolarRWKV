"""Native output audit, K4 versus matched contrasts and large-model paired screening."""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import mean
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from Diagnostics import diag_l8_cuda_factorial as cube
from Diagnostics import diag_l8_cuda_ov as panel
from Diagnostics import diag_l8_cuda_sites as score
from Experiments import train_cuda_transfer as run
from Experiments.train_cuda_transfer import (
    ARCHIVE, DIGEST, REPO_ROOT, SEEDS, SITES, base, build, need, old, read, save, sha, trainer, verified,
)

REPORT = {"k4":"L8_CUDA_K4_budget_跨策略析因.md", "scale":"V4候选_L12_CUDA_三种子扩模.md"}
METRICS = ("e1","books","e1_inside","books_inside","e1_other","books_other","e1_nll","books_nll",
           "cost","saving","active","val","e1_64","e1_4k","micro")
DEVICE = old.DEVICE


@torch.no_grad()
def audit(model,blocks):
    weights = trainer.synapse_weights(model)
    counts = {k:torch.zeros(2,dtype=torch.long,device=DEVICE) for k in weights}
    sizes = dict.fromkeys(weights,0)
    def hook(site):
        def collect(q,inputs,output):
            code = output[0]
            counts[site][0].add_(torch.count_nonzero(code))
            counts[site][1].add_(torch.count_nonzero(code.abs()==(9 if q.mode=="binary_sq" else 3)))
            sizes[site] += code.numel()
        return collect
    handles = [q.register_forward_hook(hook(SITES[n.split(".")[-1]]))
               for n,q in model.named_modules() if n.split(".")[-1] in SITES]
    try:
        need(len(handles)==7*model.n_layers+2,"Hook mismatch")
        val = trainer.evaluate_blocks(model,*blocks,DEVICE,batch_size=32)
    finally:
        for h in handles:
            h.remove()
    need(val["n_tokens"]==score.COUNTS["val_ctx"],"Partial validation")
    sites = {}
    meter = trainer.GradedAudit()
    for k,n in sizes.items():
        expected = val["n_tokens"]*(model.ff_width if k=="f2" else model.width)
        need(n==expected*(1 if k in ("E","D") else model.n_layers),"Short audit "+k)
        active,double = counts[k].tolist()
        need(0<=double<=active<=n,"Invalid counts")
        sites[k] = dict(active_frac=active/n,active=active,double=double,total=n,weight=weights[k])
        meter.add(k,dict(double_cnt=double))
    return dict(val,sites=sites,**meter.finish(model,sites,sizes))


@torch.no_grad()
def evaluate(p,v3,out,infos):
    ana = out/"analysis"
    streams = trainer.load_gutenberg_streams()
    blocks = trainer.build_non_overlapping_blocks(streams["internal_val"],256)
    split = base.prepare_corpus(base.E1_DIR,load_test=True).heldout_test
    test = streams["heldout_test"]
    books,meta = score.wkv.books()
    need(meta==p["books"],"Different books")
    results = {}
    if p["stage"]=="k4":
        pairs = base.baseline()[1]
        for s in SEEDS:
            model = score.model_for(p,v3,s,"T4",pairs)
            doc = dict(val=audit(model,blocks),historical_cost=pairs["rows"][str(s)]["T4"]["shift_add_per_syn"],
                       checkpoint=pairs["hashes"][str(s)]["T4"]["checkpoint"])
            save(ana/f"seed{s}_T4.json",doc)
            results[s,"T4"] = doc
            del model
    for (s,a),info in infos.items():
        path = ana/f"seed{s}_{a}.json"
        identity = dict(protocol=info["protocol"],seed=s,arm=a,checkpoint=info["checkpoint"],scorer=sha(Path(__file__)))
        if not path.exists():
            print("Scoring",p["stage"],s,a,flush=True)
            state = torch.load(out/f"seed{s}"/a/"best.pt",map_location="cpu",weights_only=True)
            need(all(info[k]==v for k,v in state.items() if k not in ("best_model","nll"))
                 and state["nll"]==min(h["nll"] for h in info["history"]),"Invalid checkpoint")
            model,layout = build(p,v3,s,a,state["best_model"])
            need(layout==info["layout"],"Changed layout")
            del state
            model.eval()
            result = dict(identity=identity,val=audit(model,blocks))
            result["test64"] = trainer.evaluate_rwkv(model,split,DEVICE,collect_details=False)
            result["test4k"] = trainer.evaluate_streaming_long(model,test,DEVICE,batch_size=32)
            r = score.wkv.replay(model,256,test,None,False,DEVICE)
            hit = r["rank"]==1
            inside = score.wkv.kind(r["y"],r["book"])==0
            result["test"] = dict(n=len(hit),acc=100*float(hit.mean()),nll=float(r["nll"].mean(dtype="float64")),
                                  inside=100*float(hit[inside].mean()),other=100*float(hit[~inside].mean()))
            print("E1",s,a,result["test"]["acc"],flush=True)
            result["books"] = {k:score.wkv.book_metrics(model,(k,t),DEVICE) for k,t in books}
            save(path,result)
            del model
        doc = read(path)
        need(doc["identity"]==identity,"Stale scores")
        results[s,a] = doc
    return results


def diff(x,y):
    return cube.stats({s:x["delta_by_seed"][s]-y["delta_by_seed"][s] for s in SEEDS})


def factorial(values):
    return cube.factorial({(s,"matched" if a=="K4_budget" else a):v for (s,a),v in values.items()})


def crossing(design,reference):
    rows = {}
    for k,d in design.items():
        for kind in ("effects","conditional"):
            for name,x in d[kind].items():
                y = reference[k][kind][name]
                rows[k,kind,name] = dict(metric=k,kind=kind,term=name,k4=x,matched=y,
                    change=diff(x,y),same_direction=x["delta"]*y["delta"]>0,
                    same_all=all(v*y["delta"]>0 for v in x["delta_by_seed"]+y["delta_by_seed"]))
    return list(rows.values())


def summarize(p,results,infos,reference):
    runs,books = [],[]
    k4 = p["stage"]=="k4"
    arms = list(p["restore"])
    for s in SEEDS:
        t = results[s,"T4"]
        if not k4:
            t["historical_cost"] = t["val"]["graded"]["shift_add_per_syn"]
        for a in arms:
            info = infos[s,a]
            with patch.object(panel,"ARM",a):
                panel.append_ov(p,results,runs,books,s,info["best_step"])
            row = runs[-1]
            doc = results[s,a]
            sites = doc["val"]["sites"]
            actual = sum(q["weight"]*(q["active"]+q["double"])/q["total"] for q in sites.values())
            need(abs(actual/sum(q["weight"] for q in sites.values())-row["cost"])<1e-12,"Cost mismatch")
            row.update(best_val=min(h["nll"] for h in info["history"]),val_nll=doc["val"]["nll"],peak_mib=max(h["peak_bytes"] for h in info["history"])/2**20,
                       elapsed=info["elapsed"],params=info["params"],last_train=info["history"][-1]["train_nll"],
                       last_norm=info["history"][-1]["grad_norm"],last_penalty=info["history"][-1]["rate_penalty"])
            for site,q in sites.items():
                row["active_"+site] = q["active_frac"]
                row["cost_"+site] = q["shift_add_per_slot"]*q["weight"]/sum(v["weight"] for v in sites.values())
    if not k4:
        for row in runs:
            del row["historical"]
    table = {(r["seed"],r["arm"]):r for r in runs}
    need(len(runs)==len(table)==3*len(arms) and
         len(books)==len({(b["seed"],b["arm"],b["book"]) for b in books})==6*len(runs),"Coverage")
    denominator = mean(table[s,arms[0]]["t4"] for s in SEEDS)
    if k4:
        need(abs(denominator-reference["t4"])<1e-12,"T4 reference changed")
    fields = sorted(set(runs[0])-{"seed","arm","step","historical"})
    means = {a:{k:mean(table[s,a][k] for s in SEEDS) for k in fields} for a in arms}
    for a in arms:
        means[a]["saving"] = 100*(1-means[a]["cost"]/denominator)
    def values(k):
        return {i:100*(1-r["cost"]/denominator) if k=="saving" else r[k] for i,r in table.items()}
    metrics = METRICS+("val_nll",)+tuple(k for k in fields if k.startswith(("cost_","active_")))
    paired = {}
    for b,a in itertools.combinations(arms,2):
        paired[a+"-"+b] = {}
        for k in metrics:
            z = values(k)
            paired[a+"-"+b][k] = cube.stats({s:z[s,a]-z[s,b] for s in SEEDS})
    by_book = {}
    for b in p["books"]:
        group = [r for r in books if r["book"]==b["id"]]
        need(len({r["inside_n"] for r in group})==1,"Different targets")
        vals = {(r["seed"],r["arm"]):100*r["all_hits"]/r["all_n"] for r in group}
        d = dict(means={a:mean(vals[s,a] for s in SEEDS) for a in arms},
                 paired={a+"-"+b:cube.stats({s:vals[s,a]-vals[s,b] for s in SEEDS})
                         for b,a in itertools.combinations(arms,2)})
        if k4:
            d.update(factorial(vals))
            d["cross"] = crossing({"books":d},{"books":reference["by_book"][b["title"]]})
        by_book[b["title"]] = d
    data = dict(stage=p["stage"],means=means,t4=denominator,runs=runs,books=books,paired=paired,by_book=by_book)
    if k4:
        design = {k:factorial(values(k)) for k in metrics}
        for term,q in design["books"]["effects"].items():
            need(abs(mean(b["effects"][term]["delta"] for b in by_book.values())-q["delta"])<1e-10,"Macro")
        data.update(design=design,cross=crossing({k:design[k] for k in METRICS},reference["design"]))
        data["replication"] = {name:{field:all(r[field] for r in data["cross"] if r["term"]==name
                and r["metric"] in ("e1","books") and r["kind"]=="effects")
                for field in ("same_direction","same_all")} for name in design["e1"]["effects"]}
    else:
        small = {(r["seed"],r["arm"]):r for r in reference["runs"]}
        scale_change = {}
        for k in METRICS:
            def metric(r):
                return 100*(1-r["cost"]/reference["t4"]) if k=="saving" else r[k]
            prior = cube.stats({s:metric(small[s,"OV_T4"])-metric(small[s,"matched"]) for s in SEEDS})
            now = paired["OV_T4-matched"][k]
            scale_change[k] = dict(small=prior,large=now,change=diff(now,prior))
        data["scale_change"] = scale_change
        data["criteria"] = {a:dict(
            top1=all(paired[a+"-T4"][k]["delta"]>=-.10 for k in ("e1","books")),
            nll=all(paired[a+"-T4"][k]["delta"]<=.005 for k in ("e1_nll","books_nll")),
            saving=means[a]["saving"]>=8) for a in arms if a!="T4"}
    return data

def series(d):
    return " / ".join(f"{v:+.4f}" for v in d["delta_by_seed"])


def render(data,p):
    k4 = data["stage"]=="k4"
    m = data["means"]
    lines = ["# "+("L8 原始 K4_budget 与 matched 跨策略析因" if k4 else "v4 第一阶段候选 · L12 字节模型"),"",
             f"每组 3 个种子，每个模型 {int(data['runs'][0]['params']):,} 个参数，训练 40,960,000 个字节目标。"
             "独立 v3 CUDA FP32，微批 16，累积 2 次。每 500 步按固定 1024 个验证窗最低 NLL 选点。"
             "训练批次与 L8 matched 配对，使用同一组六部书。","",
             "八格同种子共用校准前初态与校准样本，各格按原 K4_budget 规则分别校准。恢复位置同时恢复 T4 载荷、梯度、校准与逐档目标。"
             "两套体系还相差 f2 码本和校准，不能单独归因于正则。" if k4 else
             "12 层，宽 512，8 头，FFN 1536。同种子共用 T4 校准后初态。matched 与 OV_T4 均用四档方案。"
             "本轮固定训练量，仅检验字节模型短程扩模，未切换 BPE。","",
             "## 同尺度结果","",
             "| 方案 | 验证 Top-1 | 验证 NLL | E1 256 | E1 NLL | 六书 | 六书 NLL | 激活 % | 移位加/突触 | 节省 % |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a,d in m.items():
        lines.append(f"| {a} | {d['val']:.4f} | {d['val_nll']:.6f} | {d['e1']:.4f} | {d['e1_nll']:.6f} | "
                     f"{d['books']:.4f} | {d['books_nll']:.6f} | {100*d['active']:.3f} | {d['cost']:.6f} | {d['saving']:.3f} |")
    lines += ["",f"准确率用百分数，六书按书等权。以{'历史 T4 权重经 CUDA 重测' if k4 else '本次新训 T4'}"
              f"的三种子均值 {data['t4']:.6f} 为共同分母，计算 4552 个验证窗的理论移位加节省。"
              "按各位置突触数加权，非零计一次，绝对值 3 或 9 再加一次。不能据此推断实际能耗或速度。",""]
    ref = "K4_budget" if k4 else "matched"
    saved = m[ref]["saving"]
    retention = f"{100*m['OV_T4']['saving']/saved:.2f}%" if saved>0 else "无可比正节省"
    lines += [f"OV_T4 保留 {ref} 节省的 {retention}。",""]
    if k4:
        lines += ["## 跨策略方向复核","",
                  "各因素从幂码切至 T4。用 ±1 编码，效应为乘积符号正组均值减负组均值。"
                  "二阶乘 2 得平均差中差，三阶乘 4 得两条件下差中差之差。Δ 为 K4_budget 效应减 matched 效应。"
                  "同向要求两套策略在各自面板的平均符号一致，种子一致还要求两套策略每个种子都同向。单位为百分点。","",
                  "| 效应 | E1 原 matched | E1 本轮 | Δ | 六书原 matched | 六书本轮 | Δ | 节省效应 | 两面板同向 | 种子一致 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---|---|"]
        for name,rep in data["replication"].items():
            row = [name.replace("*","×")]
            for k in ("e1","books"):
                r, = (q for q in data["cross"] if q["metric"]==k and q["term"]==name)
                row.extend(f"{r[x]['delta']:+.5f}" for x in ("matched","k4","change"))
            row.append(f"{data['design']['saving']['effects'][name]['delta']:+.4f}")
            row.extend("是" if rep[k] else "否" for k in ("same_direction","same_all"))
            lines.append("| "+" | ".join(row)+" |")
        lines += ["","## 逐种子效应与书目一致性","",
                  "| 效应 | E1 0 / 1 / 2 | 六书 0 / 1 / 2 | 与 matched 同向书数 | 六书词内 | 六书其他 |",
                  "|---|---|---|---:|---:|---:|"]
        for name in data["replication"]:
            q = {k:v["effects"][name] for k,v in data["design"].items()}
            n = sum(r["same_direction"] for b in data["by_book"].values() for r in b["cross"] if r["term"]==name)
            lines.append(f"| {name.replace('*','×')} | {series(q['e1'])} | {series(q['books'])} | {n}/6 | "
                         f"{q['books_inside']['delta']:+.5f} | {q['books_other']['delta']:+.5f} |")
        lines += ["","## 条件效应","",
                  "0 表示幂码，1 表示 T4。下表给出原始差、差中差和三阶差。","",
                  "| 条件 | E1 | 六书 | E1 NLL | 六书 NLL | 节省 |","|---|---:|---:|---:|---:|---:|"]
        for name in data["design"]["e1"]["conditional"]:
            row = [name.replace(" | ","，").replace("*","×")]
            row.extend(f"{data['design'][k]['conditional'][name]['delta']:+.5f}" for k in
                       ("e1","books","e1_nll","books_nll","saving"))
            lines.append("| "+" | ".join(row)+" |")
    else:
        lines += ["## 训练前筛选标准复核","",
                  "按相对同规模 T4 的均值差，两面板 Top-1 均至少 −0.10 pp、NLL 均至多 +0.005，理论节省至少 8%。"
                  "这些门槛用于工程筛选，不能证明统计等效。",""]
        for a,c in data["criteria"].items():
            lines.append(f"- {a} "+ "，".join(f"{k} {'通过' if v else '未通过'}" for k,v in c.items()))
        lines += ["","## OV_T4 相对 matched 的变化","",
                  "| 指标 | L8 | L12 | 扩模后变化 | 变化 0 / 1 / 2 |","|---|---:|---:|---:|---|"]
        for k,r in data["scale_change"].items():
            lines.append(f"| {k} | {r['small']['delta']:+.6f} | {r['large']['delta']:+.6f} | "
                         f"{r['change']['delta']:+.6f} | {series(r['change'])} |")
    lines += ["","## 关键配对差","",
              "| 方案差 | 指标 | 均值 | 0 / 1 / 2 | 95% 配对 t 区间 | 精确 p |",
              "|---|---|---:|---|---|---:|"]
    for label,pairs in data["paired"].items():
        if k4 and label not in ("OV_T4-K4_budget","WKV_T4-OV_T4","OV_T4-O_T4","OV_T4-V_T4"):
            continue
        for k in ("e1","books","e1_nll","books_nll","e1_inside","books_inside","saving"):
            d = pairs[k]
            ci = " 至 ".join(f"{x:+.5f}" for x in d["t95"]) if d["t95"] else "无变异"
            lines.append(f"| {label} | {k} | {d['delta']:+.5f} | {series(d)} | {ci} | {d['sign_flip_p']:.2f} |")
    lines += ["","## 上下文和位置","",
              "| 方案 | E1 64 | E1 4096 | E1 词内 | E1 其他 | 六书词内 | 六书其他 | 六书按字节 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a,d in m.items():
        lines.append("| "+a+" | "+" | ".join(f"{d[k]:.4f}" for k in
                     ("e1_64","e1_4k","e1_inside","e1_other","books_inside","books_other","micro"))+" |")
    lines += ["","## 分书 Top-1","","| 书目 | "+" | ".join(m)+" |","|---|"+"---:|"*len(m)]
    for title,b in data["by_book"].items():
        lines.append("| "+title+" | "+" | ".join(f"{b['means'][a]:.4f}" for a in m)+" |")
    lines += ["","## 检查点与训练诊断","",
              "训练 NLL、正则和梯度范数取最后一个批次，最低验证 NLL 来自选点子集。显存为训练过程张量分配峰值。","",
              "| 种子 | 方案 | 选点 | 训练 NLL | 子集 NLL | 正则 | 裁剪前范数 | 峰值 MiB |",
              "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in data["runs"]:
        lines.append(f"| {r['seed']} | {r['arm']} | {r['step']} | {r['last_train']:.5f} | {r['best_val']:.5f} | "
                     f"{r['last_penalty']:.5f} | {r['last_norm']:.4f} | {r['peak_mib']:.0f} |")
    lines += ["","训练种子是配对单位。三对种子的双侧精确符号翻转最小 p 为 0.25。"
              "六书已用于前期诊断，不能充当独立重复。所有推断均为探索性。"
              "逐位置成本、激活率、选点记录、配对结果和独立 CUDA 实现随实验保存。v3 暂不冻结。","",
              f"本地归档为 `Results/archives/{p['name']}.zip`。"]
    return "\n".join(lines)+"\n"

def flatten(d):
    lo,hi = d["t95"] or (None,None)
    return dict(delta=d["delta"],sd=d["paired_sd"],low=lo,high=hi,p=d["sign_flip_p"],
                **{f"s{s}":v for s,v in enumerate(d["delta_by_seed"])})


def archive(p,data,out):
    ana = out/"analysis"
    save(ana/"paired.json",data)
    groups = {"runs":data["runs"],"books":data["books"],
              "pairs":[dict(pair=a,metric=k,**flatten(q)) for a,d in data["paired"].items() for k,q in d.items()]}
    if "cross" in data:
        groups["effects"] = [dict(metric=r["metric"],kind=r["kind"],term=r["term"],
                                  matched=r["matched"]["delta"],same_direction=r["same_direction"],
                                  same_all=r["same_all"],**flatten(r["k4"]),
                                  **{"change_"+k:v for k,v in flatten(r["change"]).items()}) for r in data["cross"]]
    else:
        groups["scale_change"] = [dict(metric=k,small=d["small"]["delta"],large=d["large"]["delta"],
                                       **flatten(d["change"])) for k,d in data["scale_change"].items()]
    for name,rows in groups.items():
        with (ana/(name+".csv")).open("w",encoding="utf8",newline="") as f:
            w = csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    report = ana/REPORT[p["stage"]]
    report.write_text(render(data,p),encoding="utf8",newline="\n")
    paths = [out/"protocol.json",report,ana/"paired.json",*(ana/(g+".csv") for g in groups)]
    for s in SEEDS:
        if p["stage"]=="k4":
            paths.append(ana/f"seed{s}_T4.json")
        for a in p["restore"]:
            dest = out/f"seed{s}"/a
            paths.extend([ana/f"seed{s}_{a}.json",dest/"best.pt",dest/"run.json"])
    files = {f.relative_to(out).as_posix():f for f in paths}
    files.update({"source/"+k:v for k,v in old.sources().items()})
    for f in [Path(__file__),run.PRED,REPO_ROOT/"Experiments/budget.py",REPO_ROOT/"Tests/test_cuda_transfer.py",
              *(Path(mod.__file__) for mod in (run,run.prior,run.prior.ov,cube,score,panel))]:
        files["source/"+f.relative_to(REPO_ROOT).as_posix()] = f
    manifest = "".join(f"{sha(f)}  {k}\n" for k,f in sorted(files.items())).encode()
    dest = base.ARCHIVES/(p["name"]+".zip")
    tmp = dest.with_suffix(".zip.partial")
    if not dest.exists():
        with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=2) as z:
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
    doc = REPO_ROOT/"Docs/Results"/report.name
    if doc.exists():
        need(doc.read_bytes()==report.read_bytes(),"Existing report differs")
    else:
        doc.write_bytes(report.read_bytes())
    print("Verified",dest.name,digest,dest.stat().st_size,len(files),flush=True)


def analyze(p,v3,out):
    need(read(out/"protocol.json")==p and sha(ARCHIVE)==DIGEST and sha(run.PRED)==p["prediction"]
         and sha(Path(run.__file__))==p["launcher"] and {k:sha(v) for k,v in old.sources().items()}==p["sources"],
         "Changed sources")
    with ZipFile(ARCHIVE) as z:
        reference = json.loads(z.read("analysis/paired.json"))
        need(z.read("source/Diagnostics/diag_l8_cuda_factorial.py")==Path(cube.__file__).read_bytes(),
             "Factorial implementation changed")
    (out/"analysis").mkdir(exist_ok=True)
    infos = {(s,a):verified(p,out,s,a) for s,a in p["queue"]}
    for s in SEEDS:
        group = [infos[s,a] for a in p["restore"]]
        for field in ("raw","calibration_batch","params")+(("initial",) if p["stage"]=="scale" else ()):
            need(len({i[field] for i in group})==1,"Pairing "+field)
    torch.cuda.empty_cache()
    results = evaluate(p,v3,out,infos)
    data = summarize(p,results,infos,reference)
    data.update(protocol=sha(out/"protocol.json"),scorer=sha(Path(__file__)))
    archive(p,data,out)
