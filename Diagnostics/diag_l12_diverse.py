"""Paired quality, exposure, generalization and native arithmetic audits."""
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

from Experiments import train_l12_diverse as run
from Experiments.train_l12_diverse import (
    ARMS, H, K, OUT, PRED, REPO_ROOT, SEEDS, SCALE, SUP, base, control, corpus, diag,
    need, old, read, ref, save, sha, trainer, view,
)
from Experiments import fetch_diverse_books as fetch

ANA = OUT/"analysis"
REPORT = "L12_扩充语料_三种子配对结果.md"
QUAL = ("e1","books","e1_nll","books_nll")
SETS = ("fixed_original","fixed_expanded","drawn_original","drawn_expanded")


def fixed(docs):
    # Same 4,096 evenly spaced windows as the original capacity diagnostic.
    n = [(len(t)-1)//256 for _,t in docs]
    which = torch.linspace(0,sum(n)-1,4096,dtype=torch.long)
    rows = []
    start = 0
    for (_,t),size in zip(docs,n):
        select = which[(which>=start)&(which<start+size)]-start
        rows.append(t.unfold(0,257,256)[select])
        start += size
    return torch.cat(rows)


def drawn(docs,schedule,end_step):
    # Only draw from the training prefix shared by all selected checkpoints.
    indices = np.linspace(0,end_step*32-1,4096,dtype=np.int64)
    return torch.stack([docs[i][1][j:j+257] for i,j in schedule[indices]])


def build(p,v3,s,a,state):
    return ref.build(view(p,a),v3,s,a,state)


@torch.no_grad()
def probes(p,v3,records,original,expanded,schedules,end_step):
    tables = {}
    common = dict(fixed_original=fixed(original),fixed_expanded=fixed(expanded))
    with ZipFile(SCALE) as z1,ZipFile(SUP) as z2:
        for s in SEEDS:
            windows = dict(common,drawn_original=drawn(original,schedules["original",s],end_step),
                           drawn_expanded=drawn(expanded,schedules["expanded",s],end_step))
            fingerprints = {k:old.digest(dict(x=w[:,:-1],y=w[:,1:])) for k,w in windows.items()}
            need(all(t.shape==(4096,257) for t in windows.values()),"Missing probe windows")
            for a in ARMS:
                for label in ("original","expanded"):
                    record = records[s,a] if label=="expanded" else p["baseline"][str(s)][a]
                    need(record["best_step"]>=end_step,"Probe after selection")
                    identity = dict(protocol=sha(OUT/"protocol.json"),checkpoint=record["checkpoint"],
                                    windows=fingerprints,scorer=sha(Path(__file__)),arm=a,seed=s,corpus=label)
                    path = ANA/f"probe_{label}_{s}_{a}.json"
                    if not path.exists():
                        print("Cross-evaluation",label,s,a,flush=True)
                        if label=="expanded":
                            raw = (OUT/f"seed{s}"/a/"best.pt").read_bytes()
                        else:
                            raw = (z1 if a=="T4" else z2).read(f"seed{s}/{a}/best.pt")
                        need(hashlib.sha256(raw).hexdigest()==record["checkpoint"],"Wrong model")
                        state = torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)
                        need(state["best_step"]==record["best_step"] and state["initial"]==record["initial"],
                             "Selection or calibration")
                        model,layout = build(p,v3,s,a,state["best_model"])
                        need(layout==record["layout"],"Layout drift")
                        del state,raw
                        scores = {k:trainer.evaluate_blocks(model,w[:,:-1].contiguous(),w[:,1:].contiguous(),
                                                          old.DEVICE,batch_size=32) for k,w in windows.items()}
                        del model
                        save(path,dict(identity=identity,scores=scores))
                    doc = read(path)
                    need(doc["identity"]==identity and all(x["n_tokens"]==1048576 for x in doc["scores"].values()),
                         "Stale fixed probe")
                    tables[label,s,a] = doc["scores"]
    return tables


def collect(p,results,records):
    runs,books = [],[]
    for s in SEEDS:
        results[s,"T4"]["historical_cost"] = results[s,"T4"]["val"]["graded"]["shift_add_per_syn"]
        for a in ARMS:
            with patch.object(diag.panel,"ARM",a):
                diag.panel.append_ov(p,results,runs,books,s,records[s,a]["best_step"])
            row = runs[-1]
            val = results[s,a]["val"]
            row["val_nll"] = val["nll"]
            cost = 0.
            total = sum(t["weight"] for t in val["sites"].values())
            for k,q in val["sites"].items():
                row["active_"+k] = q["active_frac"]
                row["cost_"+k] = q["weight"]*(q["active"]+q["double"])/q["total"]/total
                cost += row["cost_"+k]
            need(abs(cost-row["cost"])<1e-12,"Cost audit")
    for row in runs:
        del row["historical"]
    need(len(runs)==9 and len({(r["seed"],r["arm"],r["book"]) for r in books})==len(books)==54,
         "Incomplete scoring")
    return runs,books


def quality(delta,saving):
    return min(delta[k] for k in ("e1","books"))>=-.1 and max(delta[k] for k in ("e1_nll","books_nll"))<=.005 and saving>=20


def summarize(p,runs,books,previous,small,probes):
    original = [dict(r) for r in previous["runs"] if r["arm"] in ARMS]
    original_books = [r for r in previous["books"] if r["arm"] in ARMS]
    tables,means,panels = {},{},{}
    fields = (*diag.METRICS,"val_nll","gap","drawn_gap","test_gap",*SETS,
              *(k+"_acc" for k in SETS),*(k for k in runs[0] if k.startswith(("cost_","active_"))))
    for version,rows,bookrows in (("original",original,original_books),("expanded",runs,books)):
        table = {(r["seed"],r["arm"]):r for r in rows}
        need(len(table)==9,"Missing model")
        tables[version] = table
        for (s,a),r in table.items():
            for k in SETS:
                q = probes[version,s,a][k]
                r[k] = q["nll"]
                r[k+"_acc"] = 100*q["acc"]
            r["gap"] = r["val_nll"]-r["fixed_original"]
            r["drawn_gap"] = r["val_nll"]-r["drawn_"+version]
            r["test_gap"] = r["e1_nll"]-r["fixed_original"]
            need(abs(r["saving"]-100*(1-r["cost"]/table[s,"T4"]["cost"]))<1e-9,"Saving")
        denom = mean(table[s,"T4"]["cost"] for s in SEEDS)
        means[version] = {a:{k:mean(table[s,a][k] for s in SEEDS) for k in fields} for a in ARMS}
        for d in means[version].values():
            d["saving"] = 100*(1-d["cost"]/denom)
        panels[version] = {(b["seed"],b["arm"],b["book"]):b for b in bookrows}
        need(len(panels[version])==54,"Short book panel")
    for a in ARMS:
        for k in (*QUAL,"cost","saving"):
            need(abs(means["original"][a][k]-previous["means"][a][k])<1e-9,"Baseline changed")
    def val(version,s,a,k):
        t = tables[version]
        if k=="saving":
            return 100*(1-t[s,a]["cost"]/means[version]["T4"]["cost"])
        return t[s,a][k]
    def compare(v1,a,v0,b):
        return {k:diag.cube.stats({s:val(v1,s,a,k)-val(v0,s,b,k) for s in SEEDS}) for k in fields}
    corpus_change = {a:compare("expanded",a,"original",a) for a in ARMS}
    within = {v:{a+"-"+b:compare(v,a,v,b) for b,a in itertools.combinations(ARMS,2)} for v in tables}
    interaction = {pair:{k:diag.diff(q,within["original"][pair][k]) for k,q in values.items()}
                   for pair,values in within["expanded"].items()}
    per_book = {}
    for item in p["books"]:
        b = item["id"]
        def score(v,s,a):
            r = panels[v][s,a,b]
            need(r["all_n"]==item["targets"],"Different book")
            return 100*r["all_hits"]/r["all_n"]
        per_book[item["title"]] = {a:diag.cube.stats({s:score("expanded",s,a)-score("original",s,a) for s in SEEDS})
                                   for a in ARMS}
    for a in ARMS:
        need(abs(mean(d[a]["delta"] for d in per_book.values())-corpus_change[a]["books"]["delta"])<1e-9,"Macro delta")
    gate = {}
    for a in (K,H):
        q = within["expanded"][a+"-T4"]
        gate[a] = dict(overall=quality({k:q[k]["delta"] for k in QUAL},means["expanded"][a]["saving"]),
                       per_seed=[quality({k:q[k]["delta_by_seed"][s] for k in QUAL},tables["expanded"][s,a]["saving"])
                                 for s in SEEDS])
    l8 = {(r["seed"],r["arm"]):r for r in small["runs"]}
    scale = {a:{v:{k:diag.cube.stats({s:val(v,s,a,k)-l8[s,K if a==K else "OV_T4"][k] for s in SEEDS})
                   for k in QUAL} for v in tables} for a in (K,H)}
    return dict(stage="diverse",runs=runs,books=books,means=means["expanded"],t4=means["expanded"]["T4"]["cost"],
                paired=within["expanded"],original_runs=original,original_books=original_books,
                original_means=means["original"],original_paired=within["original"],corpus_change=corpus_change,
                interaction=interaction,scale=scale,criteria=gate,books_change=per_book)
def render(p,d):
    c = p["corpus"]
    lines = ["# L12 固定训练量下的语料扩充实验","",
        f"原训练集 11 部作品、5,754,563 正文字节。新训练集 {c['train_works']} 部作品、{c['total_bytes']:,} 正文字节。"
        "原书全部保留，新增版本核对作者、书号和正文指纹。评估侧每 16 个词取一个 48 词窗口，"
        "训练侧逐词匹配，忽略英文大小写和标点，未发现相同窗口。此检查不能保证更短片段或改写内容完全不重合。","",
        "各方案沿用同种子原校准批次和校准前后参数哈希，梯度更新才引入扩充语料。"
        "L12、512 宽、8 头、FFN 1536、FP32、独立 v3 CUDA。5000 步，每步 32×256 字节。"
        "每 500 步在相同 1024 窗验证子集按最低 NLL 选点。每个种子内三组训练批次相同，跨语料的文本不同。","",
        "## 训练覆盖","",
        "按原采样器重建实际起点，核对每 500 步的随机数状态。统计书内不同目标位置，含可能抽到的 EOS，不对相同文字做语义去重。","",
        "| 语料 | 种子 | 不同位置 | 重复占训练预算 % |","|---|---|---:|---:|"]
    for v,traces in p["traces"].items():
        for s,t in traces.items():
            lines.append(f"| {v} | {s} | {t['unique']:,} | {100*t['repeated']:.2f} |")
    lines += ["","## 三种子均值","",
        "准确率用百分数，E1 主结果为 256 字节，六书按书等权。移位加为 4552 个验证窗的实发载荷计数，"
        "非零记一次，绝对值 3 或 9 额外一次，按突触权重汇总。每套语料用各自 T4 三种子平均成本作分母。","",
        "| 语料 | 方案 | 验证 | E1 | 六书 | E1 NLL | 六书 NLL | 激活 % | 每突触移位加 | 节省 % |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label,m in (("原",d["original_means"]),("扩充",d["means"])):
        for a,r in m.items():
            lines.append(f"| {label} | {a} | {r['val']:.4f} | {r['e1']:.4f} | {r['books']:.4f} | "
                         f"{r['e1_nll']:.6f} | {r['books_nll']:.6f} | {100*r['active']:.3f} | {r['cost']:.6f} | {r['saving']:.3f} |")
    lines += ["","## 同方案扩充减原语料","",
        "准确率与节省差用百分点。NLL 和 gap 越低越好。gap 为完整验证 NLL 减原 4096 个训练窗 NLL。"
        "drawn_gap 分别使用各自更新时实际见过的训练窗。","",
        "| 方案 | 指标 | 均值差 | 种子 0 / 1 / 2 | 配对 t 95% 区间 | 精确 p |","|---|---|---:|---|---|---:|"]
    for a,metrics in d["corpus_change"].items():
        for k in (*QUAL,"val_nll","gap","drawn_gap","saving"):
            q = metrics[k]
            ci = " 至 ".join(f"{x:+.5f}" for x in q["t95"]) if q["t95"] else "无变异"
            lines.append(f"| {a} | {k} | {q['delta']:+.6f} | {diag.series(q)} | {ci} | {q['sign_flip_p']:.2f} |")
    lines += ["","## 训练窗交叉复测","",
        f"前两列训练窗在各自书库的不重叠块中等距选取。后两列从同种子两套语料前 {d['end_step']} 步的实际更新批次中等距抽取。"
        "每套 4096 窗，同一对照内使用完全相同的输入。数值均为 NLL。","",
        "| 模型语料 | 方案 | 固定原窗 | 固定扩充窗 | 原已抽窗 | 扩充已抽窗 | 验证 | gap | drawn_gap |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label,m in (("原",d["original_means"]),("扩充",d["means"])):
        for a,r in m.items():
            lines.append(f"| {label} | {a} | "+" | ".join(f"{r[k]:.5f}" for k in (*SETS,"val_nll","gap","drawn_gap"))+" |")
    lines += ["","## 预测复核",""]
    for a,q in d["corpus_change"].items():
        success = min(q[k]["delta"] for k in ("e1","books"))>=.2 and max(q[k]["delta"] for k in ("e1_nll","books_nll"))<0
        lines.append(f"- {a} 的两面板提升与 NLL 判据{'通过' if success else '未通过'}，"
                     f"固定原窗 gap 缩小至少 0.03 的判据{'通过' if q['gap']['delta']<=-.03 else '未通过'}。")
    for a,q in d["criteria"].items():
        lines.append(f"- {a} 相对扩充 T4 的质量和至少 20% 节省判据{'通过' if q['overall'] else '未通过'}，"
                     f"逐种子通过 {sum(q['per_seed'])}/3。")
    lines += ["","## 新语料同种子对照","",
        "各面板相对扩充 T4 的 Top-1 变化至少 −0.10 pp 且 NLL 变化至多 +0.005，同时要求至少 20% 理论节省。"
        "这里每行使用该种子对应的 T4 成本。","",
        "| 方案 | 种子 | 步数 | Δ E1 | Δ 六书 | Δ E1 NLL | Δ 六书 NLL | 节省 % |","|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in d["runs"]:
        s,a = r["seed"],r["arm"]
        if a=="T4":
            continue
        q = d["paired"][a+"-T4"]
        lines.append(f"| {a} | {s} | {r['step']} | "+" | ".join(f"{q[k]['delta_by_seed'][s]:+.5f}" for k in QUAL)+
                     f" | {r['saving']:.3f} |")
    lines += ["","## 在两种语料下的 L12 对照","",
              "| 对照 | 语料 | Δ E1 | Δ 六书 | Δ E1 NLL | Δ 六书 NLL | Δ 节省 |","|---|---|---:|---:|---:|---:|---:|"]
    for pair in d["paired"]:
        for label,key in (("原","original_paired"),("扩充","paired"),("增益变化","interaction")):
            q = d[key][pair]
            lines.append(f"| {pair} | {label} | "+" | ".join(f"{q[k]['delta']:+.6f}" for k in (*QUAL,"saving"))+" |")
    lines += ["","## 相对原语料 L8 的变化","",
        "仅两种 K4 有同后端 L8 对照。扩充 L12 与原 L8 同时改变数据及结构，缺少扩充 L8，无法估计数据与规模交互。","",
        "| 方案 | L12 语料 | Δ E1 | Δ 六书 | Δ E1 NLL | Δ 六书 NLL |","|---|---|---:|---:|---:|---:|"]
    for a,diff in d["scale"].items():
        for label,q in diff.items():
            lines.append(f"| {a} | {label} | "+" | ".join(f"{q[k]['delta']:+.5f}" for k in QUAL)+" |")
    lines += ["","## 六书 Top-1 变化","", "| 书目 | "+" | ".join(ARMS)+" |","|---|---:|---:|---:|"]
    for title,q in d["books_change"].items():
        lines.append("| "+title+" | "+" | ".join(f"{q[a]['delta']:+.4f}" for a in ARMS)+" |")
    lines += ["","## 上下文和位置的变化","",
              "| 方案 | E1 64 | E1 4096 | E1 词内 | E1 其他 | 六书词内 | 六书其他 |","|---|---:|---:|---:|---:|---:|---:|"]
    for a,q in d["corpus_change"].items():
        lines.append("| "+a+" | "+" | ".join(f"{q[k]['delta']:+.4f}" for k in
                     ("e1_64","e1_4k","e1_inside","e1_other","books_inside","books_other"))+" |")
    lines += ["","## 解释范围","",
        "三对种子双侧精确符号翻转最小 p 为 0.25。六书已在前期使用。扩充同时改变作者覆盖、作品内容、排版和重复率。"
        "差距收窄可能来自训练集拟合减弱，需要同时看未见书指标。理论移位加不能直接推断能耗。v3 暂不冻结。","",
        f"本地归档 `Results/archives/{run.NAME}.zip` 关联原语料基线归档与新增书目清单。"]
    return "\n".join(lines)+"\n"
def archive(p,data):
    save(ANA/"paired.json",data)
    report = ANA/REPORT
    report.write_text(render(p,data),encoding="utf8",newline="\n")
    groups = {k:data[k] for k in ("runs","books","original_runs","original_books")}
    groups["contrasts"] = [dict(kind=key,pair=label,metric=metric,**diag.flatten(q))
        for key in ("corpus_change","paired","original_paired","interaction")
        for label,values in data[key].items() for metric,q in values.items()]
    groups["exposure"] = [dict(corpus=v,seed=s,work=k,**q) for v,traces in p["traces"].items()
                          for s,t in traces.items() for k,q in t["works"].items()]
    for name,rows in groups.items():
        with (ANA/(name+".csv")).open("w",encoding="utf8",newline="") as f:
            w = csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    paths = [report,OUT/"protocol.json",ANA/"paired.json",*(ANA/(n+".csv") for n in groups)]
    for s,a in p["queue"]:
        folder = OUT/f"seed{s}"/a
        paths.extend([folder/"run.json",folder/"best.pt",ANA/f"seed{s}_{a}.json",
                      ANA/f"probe_original_{s}_{a}.json",ANA/f"probe_expanded_{s}_{a}.json"])
    files = {f.relative_to(OUT).as_posix():f for f in paths}
    for b in p["corpus"]["added"]:
        f = corpus.RAW/f"pg{b['id']}.txt"
        need(sha(f)==b["raw_sha256"],"Corpus file changed")
        files["corpus/"+f.name] = f
    files.update({"source/"+k:v for k,v in old.sources().items()})
    for f in [PRED,corpus.LIST,Path(__file__),REPO_ROOT/"Tests/test_l12_diverse.py",
              REPO_ROOT/"Benchmarks/ByteLM.py",REPO_ROOT/"Experiments/budget.py",
              REPO_ROOT/"Diagnostics/verify_cuda_transfer.py",
              *(Path(m.__file__) for m in (run,control,corpus,fetch,ref,diag,diag.panel,diag.cube,diag.score,
                                            ref.prior,ref.prior.ov))]:
        files["source/"+f.relative_to(REPO_ROOT).as_posix()] = f
    manifest = "".join(f"{sha(f)}  {k}\n" for k,f in sorted(files.items())).encode()
    dest = base.ARCHIVES/(run.NAME+".zip")
    tmp = dest.with_suffix(".zip.partial")
    if not dest.exists():
        with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=2) as z:
            for k,v in files.items():
                z.write(v,k)
            z.writestr("SHA256SUMS.txt",manifest)
        with ZipFile(tmp) as z:
            need(z.read("SHA256SUMS.txt")==manifest and z.testzip() is None,"Bad archive")
        tmp.rename(dest)
    else:
        with ZipFile(dest) as z:
            need(z.read("SHA256SUMS.txt")==manifest,"Changed archived inputs")
    dest.with_suffix(".zip.sha256").write_text(f"{sha(dest)}  {dest.name}\n",encoding="ascii")
    from Diagnostics.verify_cuda_transfer import check
    check(dest)
    doc = REPO_ROOT/"Docs/Results"/REPORT
    if doc.exists():
        need(doc.read_bytes()==report.read_bytes(),"Changed report")
    else:
        doc.write_bytes(report.read_bytes())
    print("Verified",dest.name,flush=True)


def analyze(p,v3,records,original,expanded,schedules):
    need(read(OUT/"protocol.json")==p and sha(PRED)==p["prediction"] and sha(corpus.LIST)==p["corpus"]["list_sha"]
         and sha(Path(run.__file__))==p["diverse_source"] and sha(Path(corpus.__file__))==p["corpus_source"]
         and {k:sha(v) for k,v in old.sources().items()}==p["sources"]
         and all(sha(base.ARCHIVES/k)==v for k,v in p["inputs"].items()),"Changed sources")
    ANA.mkdir(exist_ok=True)
    with ZipFile(SUP) as z, ZipFile(control.CUBE) as b:
        prior = json.loads(z.read("analysis/paired.json"))
        small = json.loads(b.read("analysis/paired.json"))
    with patch.object(diag,"build",build):
        results = diag.evaluate(p,v3,OUT,records)
    rows,books = collect(p,results,records)
    end_step = min(4000,min(r["best_step"] for r in records.values()),
                   min(v["best_step"] for group in p["baseline"].values() for v in group.values()))
    scores = probes(p,v3,records,original,expanded,schedules,end_step)
    data = summarize(p,rows,books,prior,small,scores)
    data.update(protocol=sha(OUT/"protocol.json"),scorer=sha(Path(__file__)),end_step=end_step)
    archive(p,data)
