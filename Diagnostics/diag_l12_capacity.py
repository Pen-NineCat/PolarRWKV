"""Post-hoc scale diagnosis using fixed training windows and byte categories."""
import hashlib
import io
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile, ZIP_DEFLATED

import torch

from Experiments.train_l12_cuda_budget import (
    CUBE, CUBE_SHA, H, K, NAME, SCALE, SCALE_SHA, SEEDS, REPO_ROOT, base, diag, need, old,
    probe, ref, save, sha,
)

OUT = old.LOCAL/"rwkv7-l12-fixed-capacity-v1"
SUP = base.ARCHIVES/(NAME+".zip")
REPORT = "L8到L12_固定训练窗与字节类型诊断.md"
LABELS = ("inside","first","space","lf","utf8","digit","other")


def load_model(z,p,v3,s,a):
    run = json.loads(z.read(f"seed{s}/{a}/run.json"))
    raw = z.read(f"seed{s}/{a}/best.pt")
    need(hashlib.sha256(raw).hexdigest()==run["checkpoint"],"Checkpoint changed")
    state = torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)
    need(run["best_step"]==state["best_step"] and run["protocol"]==state["protocol"],"Different selection")
    if "stage" in p:
        model,layout = ref.build(p,v3,s,a,state["best_model"])
        need(layout==run["layout"],"Wrong quantizers")
    else:
        model = probe.build(v3,p["config"],tuple(p["restore"][a]),s,state["best_model"])
    return run,model.eval()


@torch.no_grad()
def measure(z,p,v3,s,a,train,test):
    run,model = load_model(z,p,v3,s,a)
    score = json.loads(z.read(f"analysis/seed{s}_{a}.json"))
    fixed = ref.trainer.evaluate_blocks(model,*train,old.DEVICE,batch_size=32)
    r = diag.score.wkv.replay(model,256,test,None,False,old.DEVICE)
    hit = r["rank"]==1
    kinds = diag.score.wkv.kind(r["y"],r["book"])
    acc = 100*float(hit.mean())
    nll = float(r["nll"].mean(dtype="float64"))
    hit_change = round((acc-score["test"]["acc"])*len(hit)/100)
    nll_change = nll-score["test"]["nll"]
    print("Replay change",hit_change,nll_change,flush=True)
    d = dict(step=run["best_step"],checkpoint=run["checkpoint"],train=fixed["nll"],
             train_acc=100*fixed["acc"],val=score["val"]["nll"],test=score["test"]["nll"],
             acc=acc,replay_hits=hit_change,replay_nll=nll_change,gap=score["val"]["nll"]-fixed["nll"],
             ctx64=100*score["test64"]["acc"],ctx4k=100*score["test4k"]["acc"])
    for k,label in enumerate(LABELS):
        mask = kinds==k
        d[label] = 100*float(hit[mask].mean())
        d[label+"_n"] = int(mask.sum())
        d[label+"_nll"] = float(r["nll"][mask].mean(dtype="float64"))
    need(sum(d[label+"_n"] for label in LABELS)==len(hit),"Incomplete buckets")
    return d


def report(rows):
    lines = ["# L8 到 L12 的收益集中在哪里","",
             "事后诊断，独立 v3 CUDA FP32，使用每次训练原先按验证 NLL 选出的检查点。"
             "同一方案按种子配对。每个模型新增评估同一组 4096 个训练窗，按书拼接不重叠 256 字节窗后等距抽取。"
             "另复算原测试集 950,528 个字节并核对原归档。验证取全部 4552 个窗。","",
             "训练语料 11 部作品共 5,754,563 个正文原始字节，训练抽取 40,960,000 个目标，"
             "相当于正文总量的 7.12 倍。随机偏移有重叠。参数由 4,628,645 增至 32,701,109，训练目标量不变。","",
             "## 固定训练集与泛化","",
             "| 方案 | 深度 | 训练 NLL | 验证 NLL | 验证减训练 | 测试 NLL | 训练 Top-1 | E1 Top-1 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    means = {}
    for a in ("matched","OV_T4",K,H):
        for size in (8,12):
            group = [r for r in rows if r["arm"]==a and r["layers"]==size]
            need({r["seed"] for r in group}==set(SEEDS) and len(group)==3,"Missing seed")
            d = {k:mean(r[k] for r in group) for k in group[0] if k not in ("arm","checkpoint")}
            means[a,size] = d
            lines.append(f"| {a} | L{size} | "+" | ".join(f"{d[k]:.5f}" for k in
                         ("train","val","gap","test","train_acc","acc"))+" |")
    lines += ["","## 扩模后 Top-1 变化","",
              "下表为 L12 减 L8，单位为百分点。词首指前一字节非英文字母、当前为英文字母。"
              "词内指前后均为英文字母。词内贡献指这类位置的提升乘其目标占比。","",
              "| 方案 | E1 64 | E1 256 | E1 4096 | 词首 | 词内 | 空格 | 换行 | 词内贡献 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ("matched","OV_T4",K,H):
        d = {k:v-means[a,8][k] for k,v in means[a,12].items()}
        contribution = d["inside"]*means[a,8]["inside_n"]/950528
        lines.append(f"| {a} | "+" | ".join(f"{d[k]:+.4f}" for k in
                     ("ctx64","acc","ctx4k","first","inside","space","lf"))+f" | {contribution:+.4f} |")
    lines += ["","词首和词内仅为字节类别，不能直接解释为语义或推理能力。固定训练窗用于估计拟合程度，"
              "训练和验证涉及不同作者，差距也含分布差异。两种规模同时改变层数、宽度、头数与 FFN 比例。"
              "没有额外语料及独立的训练量对照，无法确定哪个因素限制扩模。"]
    return "\n".join(lines)+"\n"


def main():
    base.configure()
    v3 = probe.backend()
    streams = ref.trainer.load_gutenberg_streams()
    need(sum(len(x)-2 for _,x in streams["train"])==5754563,"Changed corpus")
    x,y = ref.trainer.build_non_overlapping_blocks(streams["train"],256)
    idx = torch.linspace(0,len(x)-1,4096,dtype=torch.long)
    train = x[idx],y[idx]
    OUT.mkdir(parents=True,exist_ok=True)
    rows,sources = [],{}
    for path,digest,size,arms in [
        (ref.prior.ov.SOURCE,ref.prior.ov.DIGEST,8,{"matched":"matched"}),
        (ref.prior.SOURCE,ref.prior.DIGEST,8,{"OV_T4":"OV_T4"}),
        (CUBE,CUBE_SHA,8,{K:K,H:"OV_T4"}),
        (SCALE,SCALE_SHA,12,{"matched":"matched","OV_T4":"OV_T4"}),
        (SUP,SUP.with_suffix(".zip.sha256").read_text().split()[0],12,{K:K,H:H})]:
        need(sha(path)==digest,"Archive mismatch")
        sources[path.name] = digest
        with ZipFile(path) as z:
            p = json.loads(z.read("protocol.json"))
            for label,a in arms.items():
                for s in SEEDS:
                    print("Fixed windows",size,label,s,flush=True)
                    d = measure(z,p,v3,s,a,train,streams["heldout_test"])
                    rows.append(dict(layers=size,arm=label,seed=s,**d))
    data = OUT/"capacity.json"
    save(data,dict(sources=sources,windows=old.digest(dict(x=train[0],y=train[1])),rows=rows))
    doc = OUT/REPORT
    doc.write_text(report(rows),encoding="utf8",newline="\n")
    dest = base.ARCHIVES/(OUT.name+".zip")
    files = [data,doc,Path(__file__)]
    if not dest.exists():
        with ZipFile(dest,"w",compression=ZIP_DEFLATED) as z:
            for f in files:
                z.write(f,f.name)
    with ZipFile(dest) as z:
        need(all(z.read(f.name)==f.read_bytes() for f in files),"Diagnostic archive mismatch")
    target = REPO_ROOT/"Docs/Results"/REPORT
    if target.exists():
        need(target.read_bytes()==doc.read_bytes(),"Existing report differs")
    else:
        target.write_bytes(doc.read_bytes())
    dest.with_suffix(".zip.sha256").write_text(f"{sha(dest)}  {dest.name}\n",encoding="ascii")
    print("Verified capacity",sha(dest),flush=True)


if __name__=="__main__":
    main()
