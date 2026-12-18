"""Evaluate six L12 budget checkpoints and compare with nine archived L12 controls."""
import csv
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED

from Experiments import train_l12_cuda_budget as launch
from Experiments.train_l12_cuda_budget import (
    CUBE, SCALE, K, H, NAME, NEW, OUT, PRED, REPO_ROOT, SEEDS, base, diag, need, old,
    read, ref, save, sha,
)

ANA = OUT/"analysis"
REPORT = "L12_CUDA_K4_budget_五组配对结果.md"
ALL = [*ref.SCREEN,*NEW]
QUALITY = ("e1","books","e1_nll","books_nll")


def thresholds(delta,saving):
    top1 = min(delta["e1"],delta["books"])>=-0.10
    nll = max(delta["e1_nll"],delta["books_nll"])<=0.005
    quality = top1 and nll
    return dict(top1=top1,nll=nll,quality=quality,saving=saving,near=saving>=18,strict=saving>=20,
                passed=quality and saving>=18,passed20=quality and saving>=20)


def controls():
    with ZipFile(SCALE) as z:
        prior = json.loads(z.read("analysis/paired.json"))
        results,infos = {},{}
        for s in SEEDS:
            for a in ref.SCREEN:
                info = json.loads(z.read(f"seed{s}/{a}/run.json"))
                score = json.loads(z.read(f"analysis/seed{s}_{a}.json"))
                need(info["checkpoint"]==score["identity"]["checkpoint"]
                     and info["protocol"]==score["identity"]["protocol"]==prior["protocol"]
                     and info["seed"]==s and info["arm"]==a,"Changed baseline")
                infos[s,a],results[s,a] = info,score
    return prior,infos,results


def evaluate_new(p,v3,infos):
    # Use the L12 scoring path without the old L8 T4 replay. Always build with
    # the original K4 protocol. The archived evaluator verifies each layer's layout.
    def budget_build(_view,backend,seed,arm,state):
        need(arm in NEW and p["stage"]=="k4","Non-budget arm")
        return ref.build(p,backend,seed,arm,state)
    with patch.object(diag,"build",budget_build):
        return diag.evaluate(dict(p,stage="scale"),v3,OUT,infos)


def summarize(p,results,infos,prior,small,matched):
    view = dict(p,stage="scale",restore={**ref.SCREEN,**p["restore"]})
    data = diag.summarize(view,results,infos,matched)
    data["stage"] = "L12_budget"
    data["matched_scale_change"] = data.pop("scale_change")
    data.pop("criteria")
    rows = {(r["seed"],r["arm"]):r for r in data["runs"]}
    need(len(rows)==15 and len(data["books"])==90,"Missing observations")
    need(data["t4"]==prior["t4"] and all(rows[r["seed"],r["arm"]]==r for r in prior["runs"]),
         "Failed to reproduce controls")
    need(all(data["means"][a]==prior["means"][a] for a in ref.SCREEN),"Reference drift")
    for s in SEEDS:
        for a in ALL:
            launch.paired(infos[s,a],infos[s,"T4"])
            need(infos[s,a]["checkpoint"]==results[s,a]["identity"]["checkpoint"],"Checkpoint mismatch")
    for title,d in prior["by_book"].items():
        need(all(data["by_book"][title]["means"][a]==d["means"][a] for a in ref.SCREEN),"Book drift")
    criteria = {}
    for a in NEW:
        pair = data["paired"][a+"-T4"]
        by_seed = []
        for s in SEEDS:
            by_seed.append(thresholds({k:pair[k]["delta_by_seed"][s] for k in QUALITY},rows[s,a]["saving"]))
        criteria[a] = dict(by_seed=by_seed,
            overall=thresholds({k:pair[k]["delta"] for k in QUALITY},data["means"][a]["saving"]))
    data["criteria"] = criteria
    saved = data["means"][K]["saving"]
    data["retained"] = 100*data["means"][H]["saving"]/saved if saved>0 else None
    gain = data["paired"][H+"-"+K]
    data["budget_scale_change"] = {}
    data["scheme_difference"] = {}
    for k in diag.METRICS:
        before = small["paired"]["OV_T4-K4_budget"][k]
        alt = prior["paired"]["OV_T4-matched"][k]
        data["budget_scale_change"][k] = dict(small=before,large=gain[k],change=diag.diff(gain[k],before))
        data["scheme_difference"][k] = diag.diff(gain[k],alt)
    data["cost_decomposition"] = {}
    for a,b in [(K,"T4"),(H,"T4"),(H,K)]:
        label = a+"-"+b
        d = data["paired"][label]
        contributions = {k[5:]:-100*q["delta"]/data["t4"] for k,q in d.items() if k.startswith("cost_")}
        need(abs(sum(contributions.values())-d["saving"]["delta"])<1e-10,"Cost breakdown mismatch")
        data["cost_decomposition"][label] = contributions
    data["source"] = p["controls"]
    return data


def tag(flag):
    return "通过" if flag else "未通过"


def render(data):
    m = data["means"]
    lines = ["# L12 原始 K4_budget 补充实验与五组配对结果","",
             "新增 K4_budget 与 K4_budget_OV_T4 各三次训练。后者仅恢复 v、o 的 T4 规则。"
             "旧 OV_T4 属于 matched 体系。所有组共用独立 v3 CUDA FP32 算子、同种子校准前初态、校准样本和训练批次。"
             "K4 两组沿用 L8 的首档事件、分位置目标和五档 f2，按各自配置校准。","",
             "12 层，宽度 512，8 头，FFN 1536，32,701,109 参数。每次 5000 步、每步 32×256，微批 16。"
             "每 500 步按固定 1024 窗验证子集最低 NLL 选点。六书按书等权。","",
             "## 三种子均值","",
             "| 方案 | 验证 Top-1 | E1 256 | 六书 | E1 NLL | 六书 NLL | 激活 % | 每突触移位加 | 节省 % |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a,d in m.items():
        lines.append(f"| {a} | {d['val']:.4f} | {d['e1']:.4f} | {d['books']:.4f} | {d['e1_nll']:.6f} | "
                     f"{d['books_nll']:.6f} | {100*d['active']:.3f} | {d['cost']:.6f} | {d['saving']:.3f} |")
    lines += ["","## 训练前判据复核","",
              "相对 T4，要求两个面板 Top-1 各不低于 −0.10 pp，NLL 各不高于 +0.005。"
              "约 20% 的下限预设为 18%，另单列严格 20%。末两列均要求质量同时通过。"
              "均值行用三种子平均成本之比，单种子行用该种子的 T4 成本。","",
              "| 方案 | 种子 | Δ E1 | Δ 六书 | Δ E1 NLL | Δ 六书 NLL | 节省 % | 质量 | 质量且 ≥18% | 质量且 ≥20% |",
              "|---|---|---:|---:|---:|---:|---:|---|---|---|"]
    for a,c in data["criteria"].items():
        d = data["paired"][a+"-T4"]
        for i,q in enumerate(c["by_seed"]+[c["overall"]]):
            vals = [d[k]["delta_by_seed"][i] if i<3 else d[k]["delta"] for k in QUALITY]
            row = [a,str(i) if i<3 else "均值",*(f"{v:+.6f}" for v in vals),f"{q['saving']:.3f}",
                   tag(q["quality"]),tag(q["passed"]),tag(q["passed20"])]
            lines.append("| "+" | ".join(row)+" |")
    retention = data["retained"]
    lines += [""]
    if retention is not None:
        lines.append(f"恢复 v、o 后保留原始 K4_budget 节省的 {retention:.2f}%，"
                     f"预测的 85% 保留门槛{tag(retention>=85)}。")
    lines += ["","## K4_budget 下联合恢复 v、o 的收益","",
              "每列均先按种子相减。最后一列是两种体系在 L12 下的恢复收益差，正值表示 K4 体系的变化量更大。"
              "准确率和节省以百分点为单位，NLL 和成本越低越好。","",
              "| 指标 | L8 K4 | L12 K4 | 扩模变化 | L12 matched | K4 减 matched |",
              "|---|---:|---:|---:|---:|---:|"]
    for k,r in data["budget_scale_change"].items():
        vals = [r[x]["delta"] for x in ("small","large","change")]
        vals += [data["paired"]["OV_T4-matched"][k]["delta"],data["scheme_difference"][k]["delta"]]
        lines.append("| "+k+" | "+" | ".join(f"{x:+.6f}" for x in vals)+" |")
    lines += ["","## 理论成本分解","",
              "在全部 4552 个验证窗统计实际非零载荷，绝对值 3 或 9 再加一次。"
              "以各位置突触数加权，分母为同规模 T4 平均成本。下表为各位置贡献的节省百分点，正数表示节省增加。",""]
    sites = ["E","in","r","k","v","o","f1","f2","D"]
    lines += ["| 对比 | "+" | ".join(sites)+" | 合计 |","|---|"+"---:|"*10]
    for label,d in data["cost_decomposition"].items():
        lines.append("| "+label+" | "+" | ".join(f"{d[k]:+.4f}" for k in sites)+f" | {sum(d.values()):+.4f} |")
    lines += ["","## 辅助评估","",
              "| 方案 | E1 64 | E1 4096 | E1 词内 | E1 其他 | 六书词内 | 六书其他 | 六书按字节 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a,d in m.items():
        lines.append("| "+a+" | "+" | ".join(f"{d[k]:.4f}" for k in
                     ("e1_64","e1_4k","e1_inside","e1_other","books_inside","books_other","micro"))+" |")
    lines += ["","## 六书 Top-1","", "| 书目 | "+" | ".join(m)+" |", "|---|"+"---:|"*len(m)]
    for title,b in data["by_book"].items():
        lines.append("| "+title+" | "+" | ".join(f"{b['means'][a]:.4f}" for a in m)+" |")
    lines += ["","## 新组配对差","",
              "配对节省差统一用 T4 三种子均值作分母，以便分解。逐种子自身节省率见判据表。","",
              "| 方案差 | 指标 | 均值 | 0 / 1 / 2 | 配对 t 95% 区间 | 精确 p |","|---|---|---:|---|---|---:|"]
    for label,d in data["paired"].items():
        if label.split("-")[0] not in NEW:
            continue
        for k in (*QUALITY,"saving"):
            q = d[k]
            ci = " 至 ".join(f"{v:+.5f}" for v in q["t95"]) if q["t95"] else "无变异"
            lines.append(f"| {label} | {k} | {q['delta']:+.6f} | {diag.series(q)} | {ci} | {q['sign_flip_p']:.2f} |")
    lines += ["","## 解释范围","",
              "训练种子为配对单位。三对种子双侧精确符号翻转最小 p 为 0.25，均值门槛仅供工程筛选。"
              "六书已用于此前诊断。本轮只能估计联合恢复 v、o 的收益，不能分离交互项或正则单因素影响。"
              "移位加统计不能直接换算为耗电量或吞吐。v3 暂不冻结。","",
              f"补充归档 `Results/archives/{NAME}.zip` 含六个新增检查点、五组累计数据和校验清单。"
              f"三组原权重见 `{SCALE.name}`。"]
    return "\n".join(lines)+"\n"

def archive(p,data):
    save(ANA/"paired.json",data)
    pairs = [dict(pair=a,metric=k,**diag.flatten(q)) for a,d in data["paired"].items() for k,q in d.items()]
    criteria = [dict(arm=a,seed=s,**q) for a,d in data["criteria"].items()
                for s,q in zip([*SEEDS,"mean"],d["by_seed"]+[d["overall"]])]
    groups = dict(runs=data["runs"],books=data["books"],pairs=pairs,criteria=criteria)
    for name,rows in groups.items():
        with (ANA/(name+".csv")).open("w",encoding="utf8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    report = ANA/REPORT
    report.write_text(render(data),encoding="utf8",newline="\n")
    paths = [report,OUT/"protocol.json",ANA/"paired.json",*(ANA/(n+".csv") for n in groups)]
    for s in SEEDS:
        for a in NEW:
            d = OUT/f"seed{s}"/a
            paths.extend((d/"run.json",d/"best.pt",ANA/f"seed{s}_{a}.json"))
    files = {f.relative_to(OUT).as_posix():f for f in paths}
    files.update({"source/"+k:v for k,v in old.sources().items()})
    for path in [PRED,Path(__file__),REPO_ROOT/"Tests/test_l12_cuda_budget.py",REPO_ROOT/"Experiments/budget.py",
                 *(Path(module.__file__) for module in (launch,ref,diag,diag.panel,diag.cube,diag.score,ref.prior,ref.prior.ov))]:
        files["source/"+path.relative_to(REPO_ROOT).as_posix()] = path
    manifest = "".join(f"{sha(f)}  {k}\n" for k,f in sorted(files.items())).encode()
    dest = base.ARCHIVES/(NAME+".zip")
    tmp = dest.with_suffix(".zip.partial")
    if not dest.exists():
        with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=2) as z:
            for k,v in files.items():
                z.write(v,k)
            z.writestr("SHA256SUMS.txt",manifest)
    with ZipFile(dest if dest.exists() else tmp) as z:
        need(z.read("SHA256SUMS.txt")==manifest and len(z.namelist())==len(files)+1,"Manifest mismatch")
        for k,v in files.items():
            need(hashlib.sha256(z.read(k)).hexdigest()==sha(v),k)
    if not dest.exists():
        tmp.rename(dest)
    digest = sha(dest)
    dest.with_suffix(".zip.sha256").write_text(f"{digest}  {dest.name}\n",encoding="ascii")
    doc = REPO_ROOT/"Docs/Results"/REPORT
    if doc.exists():
        need(doc.read_bytes()==report.read_bytes(),"Report changed")
    else:
        doc.write_bytes(report.read_bytes())
    print("Verified archive",dest.name,digest,dest.stat().st_size,len(files),flush=True)


def analyze(p,v3,infos):
    need(p==read(OUT/"protocol.json")==launch.plan(),"Modified protocol")
    ANA.mkdir(exist_ok=True)
    prior,records,results = controls()
    records.update(infos)
    results.update(evaluate_new(p,v3,infos))
    with ZipFile(CUBE) as z, ZipFile(ref.ARCHIVE) as m:
        small = json.loads(z.read("analysis/paired.json"))
        matched = json.loads(m.read("analysis/paired.json"))
    data = summarize(p,results,records,prior,small,matched)
    data.update(protocol=sha(OUT/"protocol.json"),scorer=sha(Path(__file__)))
    archive(p,data)
