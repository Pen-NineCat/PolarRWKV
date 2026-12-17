"""Original K4_budget cube and byte-level v4 screening, on private FP32 CUDA kernels."""
import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import time
from zipfile import ZipFile

import torch
import torch.nn.functional as F

from Experiments import train_l8_cuda_factorial as prior
from Experiments.train_l8_cuda_factorial import (
    REPO_ROOT, SEEDS, base, need, old, probe, read, save, sha, trainer,
)
from Experiments.budget import build_lm

PRED = REPO_ROOT / "Docs/Results/L8_K4与V4候选_训练前预测.md"
ARCHIVE = base.ARCHIVES / (prior.NAME + ".zip")
DIGEST = "4c27e64c43f8b2ff463c5c07f364033c0cd68ad90c72a6ee50dacb46896741f1"
NAMES = {"k4":"rwkv7-l8-cuda-k4-cube-s012-v1", "scale":"rwkv7-v4-screen-l12-d512-s012-v1"}
LARGE = dict(n_layers=12, width=512, heads=8, ff_width=1536)
SITES = {**base.SITES, "r_quant":"r", "k_quant":"k"}
CUBE = {"K4_budget":(), "IN_T4":("in",), "V_T4":("v",), "O_T4":("o",),
        "IV_T4":("in","v"), "IO_T4":("in","o"), "OV_T4":("v","o"), "WKV_T4":("in","v","o")}
SCREEN = {"T4":tuple(base.SITES.values()), "matched":(), "OV_T4":("v","o")}


def budget_config(cfg, restored):
    modes = {k+"_mode":("signed" if k in restored else "spot") for k in ("in","v","o")}
    return dict(cfg, **modes, e_mode="spot", deep_mode="spot",
                site_rate_targets={k:v for k,v in cfg["site_rate_targets"].items() if k not in restored})


def plan(stage, micro):
    ref = prior.plan()
    need(sha(ARCHIVE)==DIGEST, "Matched cube changed")
    with ZipFile(ARCHIVE) as z:
        need(ref==json.loads(z.read("protocol.json")), "Reference mismatch")
    k4 = stage=="k4"
    arms = CUBE if k4 else SCREEN
    configs = ref["original"]["configs"]
    order = list(arms)
    queue = [[s,a] for s in SEEDS for a in order[s:]+order[:s]]
    shape = base.SHAPE if k4 else LARGE
    need(micro in (4,8,16) and (not k4 or micro==16), "Invalid microbatch")
    return dict(stage=stage, name=NAMES[stage], reference=DIGEST, original=ref["original"],
                args=dict(ref["original"]["args"], **shape, grad_accum=32//micro, eval_test=False),
                shape=shape, micro=micro, queue=queue, sources=ref["sources"], gpu=ref["gpu"],
                cuda=ref["cuda"], books=ref["books"], reference_batches=ref["paired_initial"],
                restore={k:list(v) for k,v in arms.items()}, prediction=sha(PRED), launcher=sha(Path(__file__)),
                configs={a:budget_config(configs["K4_budget"],t) if k4 else configs["T4"] for a,t in arms.items()})


def inputs():
    streams = trainer.load_gutenberg_streams(load_test=False)
    docs = streams["train"]
    weights = torch.tensor([max(1,len(s)-257) for _,s in docs],dtype=torch.float32)
    x,y = trainer.build_non_overlapping_blocks(streams["internal_val"],256)
    idx = torch.linspace(0,len(x)-1,1024,dtype=torch.long)
    return docs,weights,(x[idx],y[idx])


def initial(p,s,a,docs,weights):
    m = build_lm(p["configs"][a], seed=s, **p["shape"])
    raw = old.digest(m.state_dict())
    x,y = trainer.sample_random_batch(docs,weights,256,256,torch.Generator().manual_seed(s*1009+777))
    vm = torch.ones_like(x,dtype=torch.bool)
    split = trainer.ByteLMSplit(name="cal",inputs=x,targets=y,valid_mask=vm,target_mask=vm,
                                work_names=("cal",),work_window_counts=(256,))
    m.cuda().calibrate(split,max_windows=256,batch_size=p["micro"])
    state = {k:t.cpu() for k,t in m.state_dict().items()}
    return state,dict(raw=raw, initial=old.digest(state), calibration_batch=old.digest(dict(x=x,y=y)))


def build(p,v3,s,a,state):
    cfg = p["configs"][a]
    model = v3.PolarRWKV7LM(**{k:v for k,v in cfg.items() if k!="name"},seed=s,**p["shape"])
    restore = p["restore"][a]
    k4 = p["stage"]=="k4"
    layout = {}
    for name,q in list(model.named_modules()):
        site = SITES.get(name.split(".")[-1])
        if site is None:
            continue
        mode = "binary" if site in ("r","k") else (
            ("pot" if site=="f2" else "spot") if k4 and site not in restore
            else ("binary_sq" if site=="f2" else "signed"))
        need(q.mode==mode and q.steps==(5 if mode=="pot" else 4), "Bad mode "+name)
        if not k4 and site not in restore and site not in ("r","k"):
            q = probe.MatchedCUDA(q,False,None)
            model.set_submodule(name,q)
        target = cfg.get("site_rate_targets",{}).get(site,0.20)
        need(abs(q.rate_target-target)<1e-8, f"Target {name} {q.rate_target} vs {target}")
        layout[name] = [site,mode,q.steps,q.rate_target,isinstance(q,probe.MatchedCUDA)]
    need(len(layout)==7*model.n_layers+2,"Incomplete quantizers")
    model.load_state_dict(state,strict=True)
    need(old.digest(model.state_dict())==old.digest(state),"State transfer")
    return model.cuda(),layout


def train(p,v3,s,a,data,out,smoke=False):
    docs,weights,val = data
    args,mb = p["args"],p["micro"]
    dest = out/f"seed{s}"/a
    state,meta = initial(p,s,a,docs,weights)
    model,layout = build(p,v3,s,a,state)
    params = sum(t.numel() for t in model.parameters())
    identity = dict(**meta,seed=s,arm=a,protocol=None if smoke else sha(out/"protocol.json"),
                    params=params,layout=layout,restore=p["restore"][a])
    del state
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    opt = trainer.make_rwkv_optimizer(model,lr=args["lr"],weight_decay=args["weight_decay"])
    gen = torch.Generator().manual_seed(s*10007+202603)
    resume = dest/"resume.pt"
    history,best,elapsed = [],None,0.
    if not smoke:
        dest.mkdir(parents=True,exist_ok=True)
        if resume.exists():
            last = torch.load(resume,map_location="cpu",weights_only=True)
            need(last["identity"]==identity,"Changed resume")
            model.load_state_dict(last["model"])
            opt.load_state_dict(last["opt"])
            gen.set_state(last["rng"])
            history,best,elapsed = last["history"],last["best"],last["elapsed"]
            del last
    start = time.perf_counter()
    mask = torch.ones((mb,256),device="cuda",dtype=torch.bool)
    print(time.ctime(),p["stage"],s,a,params,"micro",mb,"from",len(history)*500,flush=True)
    for step in range(500*len(history)+1, 4 if smoke else 5001):
        model.train()
        scale = step/300 if step<=300 else 0.1+0.9*0.5*(1+math.cos(math.pi*((step-300)/4700)))
        for group in opt.param_groups:
            group["lr"] = args["lr"]*scale
        x,y = trainer.sample_random_batch(docs,weights,32,256,gen)
        opt.zero_grad(set_to_none=True)
        ces,rates = [],[]
        for xx,yy in zip(x.split(mb),y.split(mb)):
            logits,rate = model(xx.cuda(),mask,all_valid=True)
            ce = F.cross_entropy(logits.flatten(0,1),yy.cuda().flatten())
            ((ce+args["rate_lambda"]*rate)/args["grad_accum"]).backward()
            ces.append(ce.detach())
            rates.append(rate.detach())
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if smoke or step==10:
            torch.cuda.synchronize()
            print("step",step,"grad",float(norm),"peak MiB",torch.cuda.max_memory_allocated()//2**20,
                  "elapsed",round(time.perf_counter()-start,2),flush=True)
        if step%500:
            continue
        ev = trainer.evaluate_blocks(model,*val,old.DEVICE,batch_size=32)
        need(math.isfinite(ev["nll"]),"Invalid validation")
        history.append(dict(step=step,nll=ev["nll"],acc=ev["acc"],train_nll=float(torch.stack(ces).mean()),
                            rate_penalty=float(torch.stack(rates).mean()),grad_norm=float(norm),
                            peak_bytes=torch.cuda.max_memory_allocated(),
                            rng=hashlib.sha256(gen.get_state().numpy().tobytes()).hexdigest()))
        need(history[-1]["rng"]==p["reference_batches"][str(s)]["rng"][len(history)-1],"Batch mismatch")
        if best is None or ev["nll"]<best["nll"]:
            best = dict(**identity,best_step=step,nll=ev["nll"],
                        best_model={k:t.detach().cpu().clone() for k,t in model.state_dict().items()})
        seconds = elapsed+time.perf_counter()-start
        old.write_pt(resume,dict(identity=identity,model=model.state_dict(),opt=opt.state_dict(),rng=gen.get_state(),
                                 best=best,history=history,elapsed=seconds))
        print(f"{time.ctime()} seed{s} {a} {step} val={ev['nll']:.6f} elapsed={seconds:.1f}s",flush=True)
    if smoke:
        print(trainer.evaluate_blocks(model,val[0][:32],val[1][:32],old.DEVICE,batch_size=32),flush=True)
        return
    old.write_pt(dest/"best.pt",best)
    save(dest/"run.json",dict(**identity,checkpoint=sha(dest/"best.pt"),best_step=best["best_step"],
                              history=history,elapsed=elapsed+time.perf_counter()-start))


def verified(p,out,s,a):
    d = out/f"seed{s}"/a
    r = read(d/"run.json")
    h = r["history"]
    need(r["protocol"]==sha(out/"protocol.json") and r["checkpoint"]==sha(d/"best.pt")
         and (r["seed"],r["arm"],r["restore"])==(s,a,p["restore"][a])
         and [v["step"] for v in h]==list(range(500,5001,500))
         and min(h,key=lambda v:v["nll"])["step"]==r["best_step"]
         and [v["rng"] for v in h]==p["reference_batches"][str(s)]["rng"],"Invalid run")
    return r


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["k4","scale","both"])
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--scale-micro",type=int,default=8)
    args = parser.parse_args()
    base.configure()
    v3 = probe.backend()
    data = inputs()
    for stage in (NAMES if args.stage=="both" else [args.stage]):
        p = plan(stage,16 if stage=="k4" else args.scale_micro)
        out = old.LOCAL/p["name"]
        if args.smoke:
            train(p,v3,0,"OV_T4",data,out,True)
            continue
        out.mkdir(parents=True,exist_ok=True)
        if not (out/"protocol.json").exists():
            save(out/"protocol.json",p)
        need(p==read(out/"protocol.json"),"Changed protocol")
        for s,a in p["queue"]:
            if not (out/f"seed{s}"/a/"run.json").exists():
                train(p,v3,s,a,data,out)
            verified(p,out,s,a)
        from Diagnostics.diag_cuda_transfer import analyze
        analyze(p,v3,out)


if __name__=="__main__":
    if os.name=="nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        main()
    finally:
        if os.name=="nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
