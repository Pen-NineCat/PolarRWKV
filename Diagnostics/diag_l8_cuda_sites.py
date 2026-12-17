"""Score the selected CUDA checkpoints without switching to diagnostic Python forwards."""
import csv
import hashlib
import itertools
from pathlib import Path
from statistics import mean
from zipfile import ZipFile, ZIP_DEFLATED

import torch

from Diagnostics.diag_long_pairs import paired
from Experiments.train_l8_cuda_sites import (
    ARMS, DEVICE, NAME, OUT, PROTOCOL, REPO_ROOT, SEEDS, base, folder, need,
    previous, probe, read, save, sha, sources, trainer, verified,
)
from Experiments.train_long_pairs import COUNTS

REPORT = "L8_CUDA_五组时序消融_三种子结果.md"
ANA = OUT / "analysis"
wkv = previous.wkv


@torch.no_grad()
def cost(model, blocks):
    """Count actual native outputs, pooled over all layers and batches including the tail."""
    sites = {**base.SITES, "r_quant":"r", "k_quant":"k"}
    weights = trainer.synapse_weights(model)
    counts = {k:torch.zeros(2, dtype=torch.long, device=DEVICE) for k in weights}
    sizes = dict.fromkeys(weights,0)
    hooks = []
    def hook(site):
        def collect(q, inputs, output):
            code = output[0]
            counts[site][0].add_(torch.count_nonzero(code))
            counts[site][1].add_(torch.count_nonzero(code.abs()==(9 if q.mode=="binary_sq" else 3)))
            sizes[site] += code.numel()
        return collect
    for name,q in model.named_modules():
        key = name.split(".")[-1]
        if key in sites:
            hooks.append(q.register_forward_hook(hook(sites[key])))
    try:
        need(len(hooks)==58, "Unexpected site count")
        score = trainer.evaluate_blocks(model,*blocks,DEVICE,batch_size=32)
    finally:
        for h in hooks:
            h.remove()
    need(score["n_tokens"]==COUNTS["val_ctx"], "Incomplete cost")
    audit = trainer.GradedAudit()
    data = {}
    for k, n in sizes.items():
        width = model.ff_width if k=="f2" else model.width
        need(n==score["n_tokens"]*width*(1 if k in ("E","D") else model.n_layers), f"Coverage {k}")
        active, double = counts[k].tolist()
        data[k] = dict(active_frac=active/n, active=active, double=double, total=n, weight=weights[k])
        audit.add(k,dict(double_cnt=double))
    score.update(audit.finish(model,data,sizes))
    score["sites"] = data
    need(0 < score["graded"]["shift_add_per_syn"] < 2, "Invalid cost")
    return score


def check_runs(p):
    for seed in SEEDS:
        group = [verified(seed,a) for a in ARMS]
        need(len({r["initial"] for r in group})==1, "Different initial states")
        need(len({tuple(x["rng"] for x in r["history"]) for r in group})==1, "Batch RNG mismatch")
        for r in group:
            need(r["calibration"]==p["reference_initial"][str(seed)] and
                 r["restore"]==p["restore"][r["arm"]], "Invalid metadata")


def model_for(p,v3,s,a,pairs):
    if a=="T4":
        with ZipFile(wkv.ARCHIVE) as z:
            old = wkv.checkpoint(z,dict(original=p["original"],reference_hashes=pairs["hashes"]),pairs,s,a)
        config = {k:v for k,v in p["original"]["configs"][a].items() if k!="name"}
        model = v3.PolarRWKV7LM(**config, seed=s, **base.SHAPE)
        model.load_state_dict(old.state_dict(),strict=True)
        return model.to(DEVICE).eval()
    info = verified(s,a)
    state = torch.load(folder(s,a)/"best.pt",map_location="cpu",weights_only=True)
    need(all(info[k]==v for k,v in state.items() if k not in ("nll","best_model")), "Weight metadata")
    need(state["nll"] == min(h["nll"] for h in info["history"]), "Selection mismatch")
    return probe.build(v3,p["config"],ARMS[a],s,state["best_model"]).eval()


@torch.no_grad()
def evaluate(p,v3):
    pairs = base.baseline()[1]
    streams = trainer.load_gutenberg_streams()
    blocks = trainer.build_non_overlapping_blocks(streams["internal_val"],256)
    e1 = base.prepare_corpus(base.E1_DIR, load_test=True).heldout_test
    test = streams["heldout_test"]
    books,meta = wkv.books()
    need(meta==p["books"], "Book corpus changed")
    output = {}
    for s in SEEDS:
        for a in ("T4",*ARMS):
            ckpt = pairs["hashes"][str(s)][a]["checkpoint"] if a=="T4" else verified(s,a)["checkpoint"]
            identity = dict(protocol=sha(PROTOCOL), checkpoint=ckpt, scorer=sha(Path(__file__)),seed=s,arm=a)
            path = ANA/f"seed{s}_{a}.json"
            if not path.exists():
                print("Audit",s,a,flush=True)
                model = model_for(p,v3,s,a,pairs)
                result = dict(identity=identity, val=cost(model,blocks))
                if a=="T4":
                    result["historical_cost"] = pairs["rows"][str(s)][a]["shift_add_per_syn"]
                else:
                    result["test64"] = trainer.evaluate_rwkv(model,e1,DEVICE,collect_details=False)
                    result["test4k"] = trainer.evaluate_streaming_long(model,test,DEVICE,batch_size=32)
                    r = wkv.replay(model,256,test,None,False,DEVICE)
                    hit = r["rank"]==1
                    inside = wkv.kind(r["y"],r["book"])==0
                    result["test"] = dict(n=len(hit),acc=100*float(hit.mean()),
                        nll=float(r["nll"].mean(dtype="float64")),inside=100*float(hit[inside].mean()),
                        other=100*float(hit[~inside].mean()))
                    print(f"E1 seed{s} {a} {result['test']['acc']:.5f}%",flush=True)
                    result["books"] = {key:wkv.book_metrics(model,(key,text),DEVICE) for key,text in books}
                save(path,result)
                del model
            doc = read(path)
            need(doc["identity"]==identity, "Stale score")
            output[s,a] = doc
    return output


def summarize(p,output):
    runs,books = [],[]
    for s in SEEDS:
        t4 = output[s,"T4"]
        for a in ARMS:
            doc = output[s,a]
            e = doc["test"]
            need(e["n"]==COUNTS["test_ctx"] and doc["test64"]["n_targets"]==COUNTS["test_e1_64"]
                 and doc["test4k"]["n_tokens"]==COUNTS["test_stream_4096"], "Short E1")
            panel = []
            for book in p["books"]:
                key = book["id"]
                b = doc["books"][key]
                need(b["all_n"]==book["targets"]==b["inside_n"]+b["other_n"] and
                     b["all_hits"]==b["inside_hits"]+b["other_hits"], "Invalid book")
                panel.append(b)
                books.append(dict(seed=s,arm=a,book=key,title=book["title"],**b))
            def macro(g):
                return 100*mean(b[g+"_hits"]/b[g+"_n"] for b in panel)
            row = dict(seed=s,arm=a,step=verified(s,a)["best_step"],
                       val=doc["val"]["acc"]*100,e1=e["acc"],e1_nll=e["nll"],
                       e1_64=100*doc["test64"]["acc"],e1_4k=100*doc["test4k"]["acc"],
                       e1_inside=e["inside"],e1_other=e["other"],books=macro("all"),
                       books_nll=mean(b["nll_sum"]/b["all_n"] for b in panel),
                       books_inside=macro("inside"),books_other=macro("other"),
                       micro=100*sum(b["all_hits"] for b in panel)/sum(b["all_n"] for b in panel),
                       t4=t4["val"]["graded"]["shift_add_per_syn"],historical=t4["historical_cost"],
                       cost=doc["val"]["graded"]["shift_add_per_syn"],active=doc["val"]["graded"]["active_frac"])
            row["saving"] = 100*(1-row["cost"]/row["t4"])
            runs.append(row)
    need(len(books)==90 and len(runs)==15, "Incomplete panel")
    lookup = {(r["seed"],r["arm"]):r for r in runs}
    fields = set(runs[0])-{"seed","arm","step"}
    means = {a:{k:mean(lookup[s,a][k] for s in SEEDS) for k in sorted(fields)} for a in ARMS}
    for a,d in means.items():
        for k,c in (("saving","t4"),("vs_history","historical"),("vs_matched","matched")):
            d[k] = 100*(1-d["cost"]/(means["matched"]["cost"] if c=="matched" else d[c]))
    comparisons = {}
    for ref,a in itertools.combinations(ARMS,2):
        stats = {}
        for k in sorted(fields):
            t = paired({s:dict(T4=lookup[s,ref][k],K4_budget=lookup[s,a][k]) for s in SEEDS})
            stats[k] = {f:t[f] for f in ("delta","delta_by_seed","paired_sd","sign_flip_p","t95")}
        comparisons[a+"-"+ref] = stats
    per_book = {}
    for b in p["books"]:
        group = [r for r in books if r["book"]==b["id"]]
        need(len({r["inside_n"] for r in group})==1, "Inconsistent word mask")
        per_book[b["title"]] = {a:100*mean(r["all_hits"]/r["all_n"] for r in group if r["arm"]==a) for a in ARMS}
    return dict(runs=runs,books=books,means=means,paired=comparisons,per_book=per_book,
                protocol=sha(PROTOCOL),scorer=sha(Path(__file__)))

def render(data):
    m = data["means"]
    lines = ["# L8 独立 v3 CUDA 时序消融三种子配对", "",
             "本次记录实验实现，不冻结架构。五组使用相同后端，每个种子的完整初始化权重与各验证点采样状态均核对一致。"
             "仅切换指定位置的码本和匹配梯度。以内部验证 NLL 最低点选模。", "",
             "## 五组均值", "",
             "准确率以百分比计，六书按书等权，NLL 越低越好。移位加节省为相对原三种子 T4 权重在本后端重评的均值之比。", "",
             "| 方案 | 验证 | E1 256 | E1 NLL | 六书 | 六书 NLL | 每突触移位加 | 节省 % |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a,d in m.items():
        lines.append(f"| {a} | {d['val']:.4f} | {d['e1']:.4f} | {d['e1_nll']:.6f} | {d['books']:.4f} | "
                     f"{d['books_nll']:.6f} | {d['cost']:.6f} | {d['saving']:.3f} |")
    lines += ["", "## 同种子差值", "",
              "每行用该方案减 matched。Top-1 差为百分点。t 区间假设种子配对差近似正态。"
              "三对的双侧精确符号翻转检验最小 p 为 0.25。所用书目已参与此前诊断，结果用于探索。", "",
              "| 方案 | 指标 | 种子 0 / 1 / 2 | 均差 | 95% t 区间 | 精确 p |",
              "|---|---|---|---:|---|---:|"]
    for a in list(m)[1:]:
        for k in ("e1","books","e1_nll","books_nll","cost"):
            d = data["paired"][a+"-matched"][k]
            dif = " / ".join(f"{x:+.5f}" for x in d["delta_by_seed"])
            interval = " / ".join(f"{x:+.5f}" for x in d["t95"]) if d["t95"] else "无变异"
            lines.append(f"| {a} | {k} | {dif} | {d['delta']:+.6f} | {interval} | {d['sign_flip_p']:.2f} |")
    lines += ["","## 对照训练前预测",""]
    for k,title in (("e1","E1"),("books","六书")):
        diff = m["WKV_T4"][k]-m["matched"][k]
        nll = m["WKV_T4"][k+"_nll"]-m["matched"][k+"_nll"]
        sites = ["O_T4","V_T4","IN_T4"]
        order = " > ".join(sorted(sites,key=lambda a:-m[a][k]))
        gain = m["O_T4"][k]-m["matched"][k]
        ratio = f"占完整增益的 {100*gain/diff:.1f}%" if diff>0 else "完整增益非正，不解读比例"
        lines.append(f"- {title} 完整恢复的 Top-1 变化 {diff:+.4f} 个百分点，NLL 变化 {nll:+.6f}。"
                     f"单位置 Top-1 排序为 {order}。O_T4 变化 {gain:+.4f} 个百分点，{ratio}。")
    lines += ["- 移位加节省从高到低为 " + " > ".join(sorted(m,key=lambda a:-m[a]["saving"]))+"。",
              "", "## 辅助指标", "",
              "| 方案 | E1 64 | E1 4K | E1 词内 | E1 其他 | 六书词内 | 六书其他 | 六书按字节 | 相对历史 T4 节省 % | 相对 matched 节省 % |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a,d in m.items():
        lines.append("| "+a+" | "+" | ".join(f"{d[k]:.4f}" for k in
                     ("e1_64","e1_4k","e1_inside","e1_other","books_inside","books_other",
                      "micro","vs_history","vs_matched"))+" |")
    t = m["matched"]
    lines += ["",f"T4 每突触移位加在 CUDA 上为 {t['t4']:.6f}，历史值为 {t['historical']:.6f}。"
              "计数使用 4,552 个验证窗的原生前向码值，按历史突触权重加权。非零计一次，绝对值为 3 或平方码 9 再计一次。"
              "该统计不表示实测延迟或能耗。", "", "## 逐书 Top-1 三种子均值", "",
              "| 书目 | "+" | ".join(ARMS)+" |","|---|"+"---:|"*5]
    for book,vals in data["per_book"].items():
        lines.append("| "+book+" | "+" | ".join(f"{vals[a]:.4f}" for a in ARMS)+" |")
    lines += ["",f"归档 `Results/archives/{NAME}.zip` 包含 15 个选定模型、训练曲线、协议、预测、实验副本、"
              "原生算子、逐书记录和十组两两配对统计。T4 参照权重和语料沿用来源实验。"
              "保存来源实验目录后，可运行 `python -m Experiments.train_l8_cuda_sites` 复核。"]
    return "\n".join(lines)+"\n"


def archive(data):
    save(ANA/"paired.json",data)
    for group in ("runs","books"):
        with (ANA/(group+".csv")).open("w",encoding="utf8",newline="") as f:
            w = csv.DictWriter(f,fieldnames=list(data[group][0]))
            w.writeheader()
            w.writerows(data[group])
    report = ANA/REPORT
    report.write_text(render(data),encoding="utf8",newline="\n")
    paths = [PROTOCOL,report,ANA/"paired.json",ANA/"runs.csv",ANA/"books.csv"]
    for s in SEEDS:
        paths.append(ANA/f"seed{s}_T4.json")
        for a in ARMS:
            paths.extend([folder(s,a)/"best.pt",folder(s,a)/"run.json",ANA/f"seed{s}_{a}.json"])
    files = {f.relative_to(OUT).as_posix():f for f in paths}
    files.update({"source/"+k:v for k,v in sources().items()})
    files["source/Diagnostics/"+Path(__file__).name] = Path(__file__)
    if (OUT/"precision.json").exists():
        files["supplement/precision.json"] = OUT/"precision.json"
        for name in ("Diagnostics/diag_l8_cuda_precision.py","Docs/Results/L8_CUDA_FP32数值差异定位.md"):
            files["supplement/"+name] = REPO_ROOT/name
    manifest = "".join(f"{sha(v)}  {k}\n" for k,v in sorted(files.items())).encode()
    dest = base.ARCHIVES/(NAME+".zip")
    temp = dest.with_suffix(".zip.partial")
    if not dest.exists():
        with ZipFile(temp,"w",compression=ZIP_DEFLATED,compresslevel=3) as z:
            for k,v in files.items():
                z.write(v,k)
            z.writestr("SHA256SUMS.txt",manifest)
    with ZipFile(dest if dest.exists() else temp) as z:
        need(len(z.namelist())==len(files)+1 and z.read("SHA256SUMS.txt")==manifest,"Manifest mismatch")
        for k,v in files.items():
            need(hashlib.sha256(z.read(k)).hexdigest()==sha(v), k)
    if not dest.exists():
        temp.rename(dest)
    digest = sha(dest)
    dest.with_suffix(".zip.sha256").write_text(f"{digest}  {dest.name}\n",encoding="ascii")
    doc = REPO_ROOT/"Docs/Results"/REPORT
    if doc.exists():
        need(doc.read_bytes()==report.read_bytes(),"Existing report differs")
    else:
        doc.write_bytes(report.read_bytes())
    print("Verified",dest.name,digest,dest.stat().st_size,flush=True)


def analyze(p,v3):
    need(p==read(PROTOCOL) and p["sources"]=={k:sha(v) for k,v in sources().items()},"Changed sources")
    ANA.mkdir(exist_ok=True)
    check_runs(p)
    output = evaluate(p,v3)
    archive(summarize(p,output))
