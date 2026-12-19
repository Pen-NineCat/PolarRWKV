"""Evaluate and archive each L12 horizon before launching the next one."""
import csv
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from Diagnostics import diag_l12_diverse as previous
from Diagnostics import verify_cuda_transfer as verify
from Experiments import train_l12_horizon as run
from Experiments import train_l8_scale_corpus as scale
from Experiments.train_l12_diverse import (
    ARMS, H, K, SEEDS, REPO_ROOT, base, diag, need, old, read, ref, save, sha, trainer,
)
from Experiments.train_l12_horizon import LARGE, DIGEST, ROOT, PRED, STEPS

T = "T4"
PAIRS = ((K,T),(H,T),(H,K))
PROBES = ("fixed_expanded","drawn_expanded")
QUAL = previous.QUAL
REPORTS = REPO_ROOT/"Docs/Results"


def archive_path(n):
    return LARGE if n==5000 else base.ARCHIVES/(run.name(n)+".zip")


def filename(n):
    return f"L12_训练预算_{n*8192//10000}万_三种子配对结果.md"


@torch.no_grad()
def probes(p,v3,records,docs,schedules,out):
    fixed = previous.fixed(docs)
    scores = {}
    with ZipFile(LARGE) as z:
        for s in SEEDS:
            windows = dict(fixed_expanded=fixed,drawn_expanded=previous.drawn(docs,schedules["expanded",s],4000))
            fingerprints = {k:old.digest(dict(x=w[:,:-1],y=w[:,1:])) for k,w in windows.items()}
            for a in ARMS:
                info = records[s,a]
                ref_probe = json.loads(z.read(f"analysis/probe_expanded_{s}_{a}.json"))["identity"]
                need(all(ref_probe["windows"][k]==v for k,v in fingerprints.items()),"Different probe windows")
                ident = dict(checkpoint=info["checkpoint"],windows=fingerprints,scorer=sha(Path(__file__)))
                path = out/"analysis"/f"probe_{s}_{a}.json"
                if not path.exists():
                    state = torch.load(out/f"seed{s}"/a/"best.pt",map_location="cpu",weights_only=True)
                    model,layout = previous.build(p,v3,s,a,state["best_model"])
                    need(layout==info["layout"],"Probe layout")
                    model.eval()
                    values = {k:trainer.evaluate_blocks(model,w[:,:-1].contiguous(),w[:,1:].contiguous(),
                                                         old.DEVICE,batch_size=32) for k,w in windows.items()}
                    save(path,dict(identity=ident,scores=values))
                    del model,state
                doc = read(path)
                need(doc["identity"]==ident and all(doc["scores"][k]["n_tokens"]==1048576 for k in PROBES),
                     "Stale probe")
                scores[s,a] = doc["scores"]
    return scores


def panel(n,p,records,results,scores):
    rows,books = previous.collect(p,results,records)
    curves = []
    for r in rows:
        key = r["seed"],r["arm"]
        history = records[key]["history"]
        for h in history:
            curves.append(dict(steps=n,seed=key[0],arm=key[1],**{**h,"lr":p["args"]["lr"]*run.multiplier(h["step"],n)}))
        r["last_nll"] = history[-1]["nll"]
        r["selection_gap"] = r["last_nll"]-min(h["nll"] for h in history)
        r["absolute"] = sum(q["weight"]*(q["active"]+q["double"])/q["total"]
                            for q in results[key]["val"]["sites"].values())
        for k in PROBES:
            r[k] = scores[key][k]["nll"]
        r["prefix_gap"] = r["val_nll"]-r["drawn_expanded"]
        r["fixed_gap"] = r["val_nll"]-r["fixed_expanded"]
        need(history[-1]["step"]==n and r["selection_gap"]>=0,"Missing endpoint")
    denom = mean(r["cost"] for r in rows if r["arm"]==T)
    table = {(r["seed"],r["arm"]):r for r in rows}
    fields = [k for k in rows[0] if k not in ("seed","arm","t4")]
    means = {a:{k:mean(table[s,a][k] for s in SEEDS) for k in fields} for a in ARMS}
    for a,m in means.items():
        m["saving"] = 100*(1-m["cost"]/denom)
    return dict(runs=rows,books=books,curves=curves,means=means,t4=denom,
                exposure={s:{k:p["reference_batches"][str(s)][k] for k in ("unique","repeated","sha256")} for s in SEEDS})


def archived(n):
    path = archive_path(n)
    digest = sha(path)
    need(digest==(DIGEST if n==5000 else path.with_suffix(".zip.sha256").read_text().split()[0]),"Prior digest")
    with ZipFile(path) as z:
        def get(rel):
            return json.loads(z.read(rel))
        p = get("protocol.json")
        records,results,scores = {},{},{}
        for s,a in p["queue"]:
            records[s,a] = get(f"seed{s}/{a}/run.json")
            results[s,a] = get(f"analysis/seed{s}_{a}.json")
            tag = "expanded_" if n==5000 else ""
            doc = get(f"analysis/probe_{tag}{s}_{a}.json")
            need(doc["identity"]["checkpoint"]==records[s,a]["checkpoint"]==
                 results[s,a]["identity"]["checkpoint"],"Changed prior scores")
            scores[s,a] = doc["scores"]
        return panel(n,p,records,results,scores),digest


def summarize(panels):
    budgets = sorted(panels)
    current = budgets[-1]
    tab = {(n,r["seed"],r["arm"]):r for n in budgets for r in panels[n]["runs"]}
    means = {n:panels[n]["means"] for n in budgets}
    need(len(tab)==9*len(budgets) and budgets==list(STEPS[:len(budgets)]),"Incomplete pairing")
    def value(n,s,a,k):
        r = tab[n,s,a]
        return 100*(1-r["cost"]/panels[n]["t4"]) if k=="saving" else r[k]
    def effect(terms):
        return {k:diag.cube.stats({s:sum(w*value(n,s,a,k) for n,a,w in terms) for s in SEEDS})
                for k in means[current][T]}
    contrasts = {}
    gates = []
    for n in budgets:
        contrasts[f"arms_{n}"] = {a+"-"+b:effect([(n,a,1),(n,b,-1)]) for a,b in PAIRS}
        for a in (K,H):
            def passed(x,y):
                return previous.quality({k:x[k]-y[k] for k in QUAL},x["saving"])
            gates.append(dict(steps=n,arm=a,mean=passed(means[n][a],means[n][T]),
                              seeds=[passed(tab[n,s,a],tab[n,s,T]) for s in SEEDS]))
    for i,n in enumerate(budgets):
        for b in budgets[:i]:
            contrasts[f"gain_{n}_{b}"] = {a:effect([(n,a,1),(b,a,-1)]) for a in ARMS}
            contrasts[f"interaction_{n}_{b}"] = {a+"-"+c:effect([(n,a,1),(b,a,-1),(n,c,-1),(b,c,1)])
                                                for a,c in PAIRS}
            # Separate the change up to the old endpoint from subsequent optimization.
            mid = {(r["seed"],r["arm"]):r["nll"] for r in panels[n]["curves"] if r["step"]==b}
            same,extra = {},{}
            for a in ARMS:
                same[a] = diag.cube.stats({s:mid[s,a]-tab[b,s,a]["last_nll"] for s in SEEDS})
                extra[a] = diag.cube.stats({s:tab[n,s,a]["last_nll"]-mid[s,a] for s in SEEDS})
                need(abs(same[a]["delta"]+extra[a]["delta"]-
                         contrasts[f"gain_{n}_{b}"][a]["last_nll"]["delta"])<1e-10,"Endpoint split")
            contrasts[f"validation_{n}_{b}"] = {
                a:dict(same_step=same[a],additional_steps=extra[a]) for a in ARMS}
    if current==20000:
        contrasts["second_minus_first"] = {a:effect([(20000,a,1),(10000,a,-2),(5000,a,1)]) for a in ARMS}
    return dict(stage="horizon",runs=panels[current]["runs"],books=panels[current]["books"],
                t4=panels[current]["t4"],means=means[current],paired=contrasts[f"arms_{current}"],
                all_means=means,contrasts=contrasts,gates=gates,
                **{"all_"+key:[dict(r,steps=n) for n in budgets for r in panels[n][key]]
                   for key in ("books","runs","curves")},
                coverage=[dict(steps=n,seed=s,**item) for n in budgets for s,item in panels[n]["exposure"].items()])


def render(n,d):
    lines = [f"# L12 训练预算至 {n*8192//10000} 万字节的配对结果","",
        "[训练前预测](L12_训练预算_训练前预测.md)。每档独立从同一初始化训练，预热 300 步，余弦降至峰值的 10%。"
        "相同种子的批次前缀一致。每 500 步按内部验证子集最低 NLL 选点。六书按书等权。","",
        "| 步数 | 方案 | E1 % | 六书 % | E1 NLL | 六书 NLL | 每字节移位加（万） | 同档节省 % | 最佳步 0/1/2 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---|"]
    for b,arms in d["all_means"].items():
        for a,m in arms.items():
            steps = "/".join(str(r["step"]) for r in d["all_runs"] if r["steps"]==b and r["arm"]==a)
            lines.append(f"| {b} | {a} | "+" | ".join(f"{m[k]:.5f}" for k in QUAL)+
                         f" | {m['absolute']/10000:.2f} | {m['saving']:.3f} | {steps} |")
    lines += ["","## 翻倍收益和预测核对","",
              "Top-1 增量单位为百分点，括号内按种子 0、1、2 排列。NLL 增量为负表示改善。",""]
    for b in sorted(d["all_means"])[1:]:
        for a,q in d["contrasts"][f"gain_{b}_{b//2}"].items():
            def delta(k):
                return f"{q[k]['delta']:+.4f}（"+"、".join(f"{v:+.4f}" for v in q[k]["delta_by_seed"])+ "）"
            if b==10000:
                ok = min(q[k]["delta"] for k in QUAL[:2])>=.3 and max(q[k]["delta"] for k in QUAL[2:])<0
                label = "达到首次翻倍预测" if ok else "未完全达到首次翻倍预测"
            else:
                slower = d["contrasts"]["second_minus_first"][a]
                ok = all(q[k]["delta"]>0 and slower[k]["delta"]<0 for k in QUAL[:2])
                label = "两面板继续提高且增量下降" if ok else "两面板未同时符合增量递减预测"
                if max(q[k]["delta"] for k in QUAL[:2])<.10:
                    label += "，按预设标准属低边际收益"
            lines.append(f"- {b//2} → {b} 步 {a} 的 E1 {delta('e1')}、六书 {delta('books')}，"
                         f"NLL 分别变化 {q['e1_nll']['delta']:+.5f}、{q['books_nll']['delta']:+.5f}。{label}。")
    lines += ["","## 方案选择","",
        "对同档 T4，两个面板 Top-1 均至多下降 0.10 pp、NLL 均至多增加 0.005，且移位加节省至少 20% 才通过。"
        "均值节省由两组平均成本计算，逐种子用配对 T4。",""]
    for item in d["gates"]:
        b,a = item["steps"],item["arm"]
        q = d["contrasts"][f"arms_{b}"][a+"-"+T]
        passed = "通过" if item["mean"] else "未通过"
        flags = "、".join("通过" if v else "未通过" for v in item["seeds"])
        lines.append(f"- {b} 步 {a} 平均{passed}，种子依次{flags}。相对 T4 的 E1 和六书分别变化 "
                     f"{q['e1']['delta']:+.4f}、{q['books']['delta']:+.4f} pp。")
        if a==H:
            v = d["contrasts"][f"arms_{b}"][H+"-"+K]
            lines.append(f"- 该档混合组相对原始 K4 的 E1 和六书分别变化 {v['e1']['delta']:+.4f}、"
                         f"{v['books']['delta']:+.4f} pp，每字节多用 {v['absolute']['delta']/10000:+.2f} 万次移位加。")
    lines += ["","## 重复采样与泛化","",
              "差距按全验证 NLL 减训练窗 NLL 计算。固定窗在扩充训练库等距抽样，前缀窗从前 4000 步等距抽样。"
              "末步回升量和同一步比较均使用选点验证子集。","",
              "同一步差值为长程中点减短程末步，后半程变化为长程末步减长程中点，两项相加得到末步总变化。","",
              "| 步数 | 方案 | 唯一目标（万） | 重复率 % | 全验证 NLL | 固定窗差距 | 前缀窗差距 | 末步回升量 | 同一步差值 | 后半程变化 |",
              "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for b,arms in d["all_means"].items():
        unique = mean(r["unique"] for r in d["coverage"] if r["steps"]==b)
        for a,m in arms.items():
            mid = extra = "—"
            if b>5000:
                split = d["contrasts"][f"validation_{b}_{b//2}"][a]
                mid = f"{split['same_step']['delta']:+.5f}"
                extra = f"{split['additional_steps']['delta']:+.5f}"
            lines.append(f"| {b} | {a} | {unique/10000:.2f} | {100*(1-unique/(b*8192)):.2f} | "+
                         " | ".join(f"{m[k]:.5f}" for k in ("val_nll","fixed_gap","prefix_gap","selection_gap"))+
                         f" | {mid} | {extra} |")
    lines += [""]
    for b in sorted(d["all_means"])[1:]:
        for a,q in d["contrasts"][f"gain_{b}_{b//2}"].items():
            gap = q["prefix_gap"]["delta"]
            val = q["val_nll"]["delta"]
            desc = ("差距扩大，验证仍改善" if val<0 else "差距扩大，验证未改善") if gap>0 else "差距未扩大"
            lines.append(f"- {b//2} → {b} 步 {a} 的前缀窗差距变化 {gap:+.5f}，全验证 NLL 变化 {val:+.5f}。{desc}。")
    if any(r["step"]<4000 for r in d["all_runs"]):
        lines += ["","有模型在 4000 步前选点，其前缀窗包含该检查点尚未见过的样本。"]
    lines += ["","## 六书逐书 Top-1 变化","",
              "| 步数变化 | 书名 | T4 | K4_budget | K4_budget_OV_T4 |","|---|---|---:|---:|---:|"]
    titles = {r["book"]:r["title"] for r in d["all_books"]}
    hits = {(r["steps"],r["book"],r["arm"],r["seed"]):100*r["all_hits"]/r["all_n"] for r in d["all_books"]}
    for b in sorted(d["all_means"])[1:]:
        for book,title in titles.items():
            gains = [mean(hits[b,book,a,s]-hits[b//2,book,a,s] for s in SEEDS) for a in ARMS]
            lines.append(f"| {b//2} → {b} | {title} | "+" | ".join(f"{x:+.4f}" for x in gains)+" |")
    lines += ["","六书已用于早期诊断。三对种子双侧精确符号翻转的最小 p 为 0.25。"
              "预算同时改变学习率曲线和候选检查点数。移位加计数仅覆盖被审计的突触，实际能耗未测量。v3 暂不冻结。","",
              f"归档 `Results/archives/{run.name(n)}.zip`。配对区间、符号翻转 p 值、方案与预算交互、词内和其他位置的结果见 `analysis/contrasts.csv`。"]
    return "\n".join(lines)+"\n"


def export(n,d,ana):
    save(ana/"paired.json",d)
    report = ana/filename(n)
    report.write_text(render(n,d),encoding="utf8",newline="\n")
    tables = {k:d[k] for k in ("all_runs","all_books","all_curves","coverage")}
    tables["contrasts"] = [dict(kind=kind,arm=a,metric=k,**diag.flatten(x))
                           for kind,groups in d["contrasts"].items() for a,metrics in groups.items()
                           for k,x in metrics.items()]
    for key,rows in tables.items():
        with (ana/(key+".csv")).open("w",encoding="utf8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return [report,ana/"paired.json",*(ana/(k+".csv") for k in tables)]


def archive(n,p,d,out):
    ana = out/"analysis"
    paths = export(n,d,ana)+[out/"protocol.json"]
    for s,a in p["queue"]:
        dest = out/f"seed{s}"/a
        paths.extend([dest/"run.json",dest/"best.pt",ana/f"seed{s}_{a}.json",ana/f"probe_{s}_{a}.json"])
    files = {f.relative_to(out).as_posix():f for f in paths}
    # Corpus bytes and the frozen dependencies are in the referenced 5k archive.
    files.update({"source/"+key:f for key,f in old.sources().items()})
    for f in (PRED,Path(__file__),REPO_ROOT/"Tests/test_l12_horizon.py",
              *(Path(m.__file__) for m in (run,scale,run.big,previous,ref,diag,verify,diag.cube,diag.panel,diag.score))):
        files["source/"+f.relative_to(REPO_ROOT).as_posix()] = f
    manifest = "".join(f"{sha(f)}  {k}\n" for k,f in sorted(files.items())).encode()
    target = archive_path(n)
    tmp = target.with_suffix(".zip.partial")
    if not target.exists():
        with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=2) as z:
            for k,f in files.items():
                z.write(f,k)
            z.writestr("SHA256SUMS.txt",manifest)
        with ZipFile(tmp) as z:
            need(z.testzip() is None,"CRC failure")
        tmp.rename(target)
    with ZipFile(target) as z:
        need(z.read("SHA256SUMS.txt")==manifest,"Archive drift")
    target.with_suffix(".zip.sha256").write_text(f"{sha(target)}  {target.name}\n",encoding="ascii")
    check(n)
    dest = REPORTS/filename(n)
    content = (ana/filename(n)).read_bytes()
    if dest.exists():
        need(dest.read_bytes()==content,"Different existing report")
    else:
        dest.write_bytes(content)
    print("Verified",target.name,flush=True)


def check(n):
    d = verify.check(archive_path(n))
    for path,digest in d["references"].items():
        need(sha(base.ARCHIVES/path)==digest,"Reference digest mismatch")
    tab = {(r["steps"],r["seed"],r["arm"]):r for r in d["all_runs"]}
    need(len(tab)==len(d["all_runs"])==9*len(d["all_means"]) and len(d["all_books"])==len(tab)*6,
         "Incomplete data")
    for b in STEPS[1:]:
        if b>n:
            continue
        for a in ARMS:
            for k in (*QUAL,"absolute","prefix_gap","selection_gap"):
                q = d["contrasts"][f"gain_{b}_{b//2}"][a][k]
                for s in SEEDS:
                    gain = tab[b,s,a][k]-tab[b//2,s,a][k]
                    need(abs(gain-q["delta_by_seed"][s])<1e-10,"Invalid gain")
                    if b==20000:
                        first = tab[10000,s,a][k]-tab[5000,s,a][k]
                        observed = d["contrasts"]["second_minus_first"][a][k]["delta_by_seed"][s]
                        need(abs(gain-first-observed)<1e-8,"Invalid curvature")


def analyze(n,p,v3,records,docs,schedules):
    out = ROOT/str(n)
    need(read(out/"protocol.json")==p and sha(PRED)==p["prediction"] and
         sha(Path(run.__file__))==p["horizon_source"] and {k:sha(f) for k,f in old.sources().items()}==p["sources"],
         "Training inputs changed")
    (out/"analysis").mkdir(exist_ok=True)
    panels,refs = {},{}
    for b in STEPS:
        if b>=n:
            break
        panels[b],refs[archive_path(b).name] = archived(b)
    with patch.object(diag,"build",previous.build):
        results = diag.evaluate(p,v3,out,records)
    scores = probes(p,v3,records,docs,schedules,out)
    panels[n] = panel(n,p,records,results,scores)
    data = summarize(panels)
    data.update(protocol=sha(out/"protocol.json"),scorer=sha(Path(__file__)),references=refs)
    archive(n,p,data,out)


if __name__=="__main__":
    for budget in STEPS[1:]:
        check(budget)
