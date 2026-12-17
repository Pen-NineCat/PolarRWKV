"""Evaluate three OV models and estimate paired interactions using archived CUDA controls."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

from Experiments import train_l8_cuda_ov as run
from Experiments.train_l8_cuda_ov import (
    ARM, NAME, OUT, PRED, PROTOCOL, REPO_ROOT, SEEDS, SITES, SOURCE,
    base, check, need, old, read, save, score, sha,
)

ANA = OUT / "analysis"
REPORT = "L8_CUDA_OV_T4_三种子配对结果.md"
M, O, V, I, W = "matched", "O_T4", "V_T4", "IN_T4", "WKV_T4"
GROUPS = (M, O, V, I, ARM, W)
CONTRASTS = {
    "OV-M": {ARM:1, M:-1},
    "OV-O": {ARM:1, O:-1},
    "OV-V": {ARM:1, V:-1},
    "OV-I": {ARM:1, I:-1},
    "OV-O-V+M": {ARM:1, O:-1, V:-1, M:1},
    "W-OV": {W:1, ARM:-1},
    "I-M": {I:1, M:-1},
    "(W-OV)-(I-M)": {W:1, ARM:-1, I:-1, M:1},
}


def append_ov(p, results, runs, books, s, selected):
    doc = results[s, ARM]
    t = results[s, "T4"]
    e = doc["test"]
    need((e["n"], doc["test64"]["n_targets"], doc["test4k"]["n_tokens"]) ==
         tuple(score.COUNTS[k] for k in ("test_ctx","test_e1_64","test_stream_4096")), "E1 coverage")
    panel = []
    for item in p["books"]:
        key = item["id"]
        b = doc["books"][key]
        need(b["all_n"] == item["targets"] == b["inside_n"] + b["other_n"], "Book coverage")
        for suffix in ("hits", "top5"):
            need(b["all_"+suffix] == b["inside_"+suffix] + b["other_"+suffix], "Book counts")
        books.append(dict(seed=s, arm=ARM, book=key, title=item["title"], **b))
        panel.append(b)

    def macro(k):
        return 100*mean(b[k+"_hits"]/b[k+"_n"] for b in panel)

    graded = doc["val"]["graded"]
    cost = graded["shift_add_per_syn"]
    reference = t["val"]["graded"]["shift_add_per_syn"]
    need(all(r["t4"]==reference and r["historical"]==t["historical_cost"] for r in runs if r["seed"]==s),
         "T4 replay and original cost differ")
    runs.append(dict(seed=s, arm=ARM, step=selected, val=100*doc["val"]["acc"],
                     e1=e["acc"], e1_nll=e["nll"], e1_64=100*doc["test64"]["acc"],
                     e1_4k=100*doc["test4k"]["acc"], e1_inside=e["inside"], e1_other=e["other"],
                     books=macro("all"), books_nll=mean(b["nll_sum"]/b["all_n"] for b in panel),
                     books_inside=macro("inside"), books_other=macro("other"),
                     micro=100*sum(b["all_hits"] for b in panel)/sum(b["all_n"] for b in panel),
                     t4=reference, historical=t["historical_cost"], cost=cost,
                     active=graded["active_frac"], saving=100*(1-cost/reference)))


def summarize(p, results, steps):
    with ZipFile(SOURCE) as z:
        old_data = json.loads(z.read("analysis/paired.json"))
        runs, books = old_data["runs"], old_data["books"]
        for s in SEEDS:
            append_ov(p, results, runs, books, s, steps[s])
        sites = {(s,a):(results[s,a] if a==ARM else json.loads(z.read(f"analysis/seed{s}_{a}.json")))
                 ["val"]["sites"] for s in SEEDS for a in GROUPS}
    table = {(r["seed"],r["arm"]):r for r in runs}
    need(len(table)==len(runs)==18 and len(books)==len({(r["seed"],r["arm"],r["book"]) for r in books})==108,
         "Invalid result count")
    for key,ss in sites.items():
        weighted = sum(r["weight"]*(r["active"]+r["double"])/r["total"] for r in ss.values())
        need(abs(weighted/sum(r["weight"] for r in ss.values())-table[key]["cost"])<1e-12, "Cost mismatch")
    fields = sorted(set(runs[0])-{"arm","seed","step"})
    means = {a:{k:mean(table[s,a][k] for s in SEEDS) for k in fields} for a in GROUPS}
    for a,d in means.items():
        d["saving"] = 100*(1-d["cost"]/d["t4"])
        d["vs_history"] = 100*(1-d["cost"]/d["historical"])
        d["vs_matched"] = 100*(1-d["cost"]/means[M]["cost"])
        if a!=ARM:
            need(d==old_data["means"][a], "Control means changed")

    def contrast(values, coeff):
        delta = {s:math.fsum(w*values[s,a] for a,w in coeff.items()) for s in SEEDS}
        stats = score.paired({s:dict(T4=0., K4_budget=delta[s]) for s in SEEDS})
        return {k:stats[k] for k in ("delta_by_seed","delta","t95","paired_sd","sign_flip_p")}

    stats = {c:{k:contrast({i:r[k] for i,r in table.items()}, coeff) for k in fields}
             for c,coeff in CONTRASTS.items()}
    by_book = {}
    for b in p["books"]:
        subset = [r for r in books if r["book"]==b["id"]]
        need(len(subset)==18 and len({r["inside_n"] for r in subset})==1, "Inconsistent masks")
        acc = {(r["seed"],r["arm"]):100*r["all_hits"]/r["all_n"] for r in subset}
        by_book[b["title"]] = dict(means={a:mean(acc[s,a] for s in SEEDS) for a in GROUPS},
                                   contrasts={k:contrast(acc,c) for k,c in CONTRASTS.items()})
    for name in CONTRASTS:
        need(abs(mean(b["contrasts"][name]["delta"] for b in by_book.values())-
                 stats[name]["books"]["delta"])<1e-10,"Book aggregation")
    return dict(protocol=sha(PROTOCOL), analysis=sha(Path(__file__)), source=run.DIGEST,
                runs=runs, books=books, means=means, coefficients=CONTRASTS, contrasts=stats, by_book=by_book,
                additive={k:means[O][k]+means[V][k]-means[M][k] for k in fields})

def render(data):
    m, stats = data["means"], data["contrasts"]
    lines = ["# L8 CUDA OV_T4 三种子配对结果", "",
             "新增 OV_T4 的三个种子，八层 o、v 恢复为 T4，in 保持四档幂码。其余五组复用上次 CUDA 归档。"
             "校准参数、完整初态、每 500 步的采样状态与同种子基线一致。每组 5,000 步，按固定验证子集最低 NLL 选点。"
             "OV_T4 种子 0、1、2 的选点依次为 " +
             "、".join(str(r["step"]) for r in data["runs"] if r["arm"]==ARM) + "。", "",
             "## 同后端均值", "",
             "Top-1 为百分数，六书按书等权。节省按 4,552 个完整内部验证窗口的加权每突触移位加均值计算。"
             "参照为原 T4 三种子检查点在本后端的重评。", "",
             "| 方案 | 验证 | E1 256 | E1 NLL | 六书 | 六书 NLL | 每突触移位加 | 节省 % |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a,d in m.items():
        lines.append(f"| {a} | {d['val']:.4f} | {d['e1']:.4f} | {d['e1_nll']:.6f} | {d['books']:.4f} | "
                     f"{d['books_nll']:.6f} | {d['cost']:.6f} | {d['saving']:.3f} |")
    lines += ["","## 与训练前预测对照","",
              "M、O、V、I、OV、W 依次代表上表六组。若两项单独提升完全相加，则 OV 预期等于 O + V − M。"
              "交互量为观察值减该预期。W − OV 只改变 in，I − M 给出另外两处仍用幂码时恢复 in 的效果。",""]
    for k,title in (("e1","原测试集"),("books","六书等权")):
        d = {name:r[k]["delta"] for name,r in stats.items()}
        lines += [f"### {title}", "",
                  f"OV 相对 M 变化 {d['OV-M']:+.4f} 个百分点。完全相加预期 {data['additive'][k]:.4f}%，"
                  f"实际 {m[ARM][k]:.4f}%，交互量 {d['OV-O-V+M']:+.4f} 个百分点。"
                  f"OV 较 O 和 V 分别变化 {d['OV-O']:+.4f} 和 {d['OV-V']:+.4f} 个百分点。", "",
                  f"在 OV 上恢复 in 后，Top-1 变化 {d['W-OV']:+.4f} 个百分点，"
                  f"NLL 变化 {stats['W-OV'][k+'_nll']['delta']:+.6f}。在 M 上恢复 in 后，"
                  f"Top-1 变化 {d['I-M']:+.4f} 个百分点。两种条件下 in 的效应相差 "
                  f"{d['(W-OV)-(I-M)']:+.4f} 个百分点。", ""]
    lines += ["## 逐种子配对","",
              "Top-1 差为百分点，NLL 和开销保留原始方向，越低越好。"
              "在 NLL 上，正交互表示联合降低量小于两个单独降低量之和。","",
              "| 对比 | 指标 | 种子 0 / 1 / 2 | 均差 | 95% t 区间 | 双侧精确 p |",
              "|---|---|---|---:|---|---:|"]
    for name,cs in stats.items():
        for k in ("e1","books","e1_nll","books_nll","cost"):
            d = cs[k]
            seeds = " / ".join(f"{v:+.5f}" for v in d["delta_by_seed"])
            ci = " / ".join(f"{v:+.5f}" for v in d["t95"]) if d["t95"] else "无变异"
            lines.append(f"| {name} | {k} | {seeds} | {d['delta']:+.6f} | {ci} | {d['sign_flip_p']:.2f} |")
    lines += ["","## 逐书 Top-1","",
              "| 书目 | OV % | OV − M | OV − O | OV − V | 交互 | W − OV |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for title,b in data["by_book"].items():
        cells = " | ".join(f"{b['contrasts'][k]['delta']:+.4f}" for k in
                           ("OV-M","OV-O","OV-V","OV-O-V+M","W-OV"))
        lines.append(f"| {title} | {b['means'][ARM]:.4f} | {cells} |")
    lines += ["","## 辅助指标","",
              "| 方案 | E1 64 | E1 4K | E1 词内 | E1 其他 | 六书词内 | 六书其他 | 六书按字节 | 相对历史 T4 节省 % |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a,d in m.items():
        cells = " | ".join(f"{d[k]:.4f}" for k in ("e1_64","e1_4k","e1_inside","e1_other",
                            "books_inside","books_other","micro","vs_history"))
        lines.append(f"| {a} | {cells} |")
    lines += ["","## 解释范围","",
              "只有三个独立训练种子，双侧精确符号翻转检验最小 p 为 0.25。t 区间假设配对差近似正态。"
              "两套评估语料此前均用于诊断。未测 IO 和 IV，无法拆分 in 与 o、v 各自的交互。"
              "恢复 T4 同时改变前向码本及对应代理梯度。移位加估算不代表实测能耗或延迟。","",
              f"补充归档 `Results/archives/{NAME}.zip`。五组参照权重、CUDA 副本和相关源码沿用 "
              f"`{SOURCE.name}`。保留来源实验后，运行 `python -m Experiments.train_l8_cuda_ov` 可复核。"
              "本轮不冻结 v3，不修改 v2。"]
    return "\n".join(lines)+"\n"


def archive(data):
    save(ANA/"paired.json",data)
    for group in ("runs","books"):
        with (ANA/(group+".csv")).open("w",encoding="utf8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(data[group][0]))
            writer.writeheader()
            writer.writerows(data[group])
    report = ANA/REPORT
    report.write_text(render(data), encoding="utf8", newline="\n")
    paths = [PROTOCOL, report, ANA/"paired.json", ANA/"runs.csv", ANA/"books.csv"]
    for s in SEEDS:
        paths.extend([old.folder(s,ARM)/"best.pt",old.folder(s,ARM)/"run.json",
                      ANA/f"seed{s}_{ARM}.json", ANA/f"seed{s}_T4.json"])
    files = {f.relative_to(OUT).as_posix():f for f in paths}
    for f in (PRED,Path(run.__file__),Path(__file__),Path(old.__file__),Path(score.__file__)):
        files["source/"+f.relative_to(REPO_ROOT).as_posix()] = f
    manifest = "".join(f"{sha(v)}  {k}\n" for k,v in sorted(files.items())).encode()
    dest = base.ARCHIVES/(NAME+".zip")
    tmp = dest.with_suffix(".zip.partial")
    if not dest.exists():
        with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=3) as z:
            for k,v in files.items():
                z.write(v,k)
            z.writestr("SHA256SUMS.txt",manifest)
    with ZipFile(dest if dest.exists() else tmp) as z:
        need(len(z.namelist())==len(files)+1 and z.read("SHA256SUMS.txt")==manifest,"Mismatch in archive")
        for k,v in files.items():
            need(hashlib.sha256(z.read(k)).hexdigest()==sha(v),k)
    if not dest.exists():
        tmp.rename(dest)
    digest = sha(dest)
    dest.with_suffix(".zip.sha256").write_text(f"{digest}  {dest.name}\n",encoding="ascii")
    doc = REPO_ROOT/"Docs/Results"/REPORT
    if doc.exists():
        need(doc.read_bytes()==report.read_bytes(),"Document already exists with different results")
    else:
        doc.write_bytes(report.read_bytes())
    print("Verified",dest.name,digest,dest.stat().st_size,flush=True)


def analyze(p,v3):
    need(read(PROTOCOL)==p and sha(SOURCE)==run.DIGEST and sha(PRED)==p["prediction"] and
         sha(Path(run.__file__))==p["launcher"] and sha(Path(score.__file__))==p["scorer"] and
         {k:sha(v) for k,v in old.sources().items()}==p["sources"], "Implementation drift")
    ANA.mkdir(exist_ok=True)
    steps = {s:check(p,s)["best_step"] for s in SEEDS}
    with patch.multiple(score, ARMS={ARM:SITES}, PROTOCOL=PROTOCOL, ANA=ANA):
        results = score.evaluate(p,v3)
    archive(summarize(p,results,steps))
