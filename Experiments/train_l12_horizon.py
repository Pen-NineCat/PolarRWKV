"""Fresh 10k and 20k schedules, paired against the archived 5k expanded L12 run."""
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import time
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F

from Experiments.train_l8_scale_corpus import ANCHOR, DIGEST, LARGE, big
from Experiments.train_l12_diverse import (
    SEEDS, REPO_ROOT, base, need, old, probe, read, ref, save, sha, trainer,
)

STEPS = (5000,10000,20000)
ROOT = old.LOCAL/"rwkv7-l12-horizon-s012-v1"
PRED = REPO_ROOT/"Docs/Results/L12_训练预算_训练前预测.md"


def name(n):
    return f"rwkv7-l12-horizon-{n}-s012-v1"


def multiplier(step,total):
    need(1<=step<=total and total in STEPS,"Invalid schedule")
    return step/300 if step<=300 else 0.1+0.9*0.5*(1+math.cos(math.pi*((step-300)/(total-300))))


def exposure(docs,pairs,rng):
    counts = {}
    for i,(key,t) in enumerate(docs):
        starts = np.sort(pairs[pairs[:,0]==i,1])
        unique = int(256+np.minimum(np.diff(starts),256).sum()) if len(starts) else 0
        counts[key] = dict(draws=len(starts),unique=unique,targets=len(t)-1)
    total = sum(d["unique"] for d in counts.values())
    need(sum(d["draws"] for d in counts.values())==len(pairs),"Incorrect budget")
    return dict(rng=list(rng),sha256=hashlib.sha256(pairs.tobytes()).hexdigest(),works=counts,
                unique=total,repeated=1-total/(len(pairs)*256))


def extend(docs,s,previous,prefix):
    gen = torch.Generator().manual_seed(s*10007+202603)
    mass = big.weights(docs)
    schedule = np.empty((max(STEPS),32,2),dtype=np.int32)
    hashes,trace = [],{}
    for step,batch in enumerate(schedule,1):
        ids = torch.multinomial(mass,32,replacement=True,generator=gen).tolist()
        batch[:,0] = ids
        batch[:,1] = [torch.randint(0,len(docs[i][1])-256,(1,),generator=gen).item() for i in ids]
        if step%500==0:
            hashes.append(hashlib.sha256(gen.get_state().numpy().tobytes()).hexdigest())
        if step in STEPS:
            pairs = schedule[:step].reshape(-1,2)
            trace[step] = exposure(docs,pairs,hashes)
            if step==5000:
                need(trace[step]==previous and np.array_equal(pairs,prefix),"Different sampler prefix")
    return trace


def prepare():
    need(sha(LARGE)==DIGEST,"Baseline archive changed")
    p,orig,data,schedules = big.prepare()
    controls = {}
    with ZipFile(LARGE) as z:
        need(json.loads(z.read("protocol.json"))==p,"Different controls")
        for s in SEEDS:
            controls[str(s)] = {}
            for a in big.ARMS:
                info = json.loads(z.read(f"seed{s}/{a}/run.json"))
                need(info["best_step"]==5000 and [x["rng"] for x in info["history"]]==
                     p["reference_batches"][str(s)]["rng"],"Invalid control")
                controls[str(s)][a] = {k:info[k] for k in (*ANCHOR,"checkpoint","best_step")}
    traces = {s:extend(data[0],s,p["reference_batches"][str(s)],schedules["expanded",s]) for s in SEEDS}
    plans = {}
    for n in STEPS[1:]:
        q = dict(p,stage="horizon",name=name(n),args=dict(p["args"],max_steps=n),
                 controls=controls,reference_batches={str(s):traces[s][n] for s in SEEDS},
                 inputs={LARGE.name:DIGEST},prediction=sha(PRED),horizon_source=sha(Path(__file__)),
                 warmup=300,min_lr_ratio=.1)
        for key in ("traces","baseline"):
            del q[key]
        out = ROOT/str(n)
        out.mkdir(parents=True,exist_ok=True)
        protocol = out/"protocol.json"
        if not protocol.exists():
            save(protocol,q)
        need(read(protocol)==q,"Changed plan")
        plans[n] = q
        print("Prepared",n,sha(protocol),[traces[s][n]["unique"] for s in SEEDS],flush=True)
    return plans,orig,data,schedules


# Preserve the 5k CUDA update order in train_cuda_transfer, whose source hash is archived.
def train(p,v3,s,a,data,out,orig):
    docs,weights,val = data
    args,mb = p["args"],p["micro"]
    dest = out/f"seed{s}"/a
    steps = args['max_steps']
    state,meta = ref.initial(p,s,a,orig,big.weights(orig))
    model,layout = ref.build(p,v3,s,a,state)
    params = sum(t.numel() for t in model.parameters())
    identity = dict(**meta,seed=s,arm=a,protocol=sha(out/"protocol.json"),
                    params=params,layout=layout,restore=p["restore"][a])
    anchor = p["controls"][str(s)][a]
    need(all(identity[k]==anchor[k] for k in ANCHOR),"Calibration or layout drift")
    del state
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    opt = trainer.make_rwkv_optimizer(model,lr=args["lr"],weight_decay=args["weight_decay"])
    gen = torch.Generator().manual_seed(s*10007+202603)
    resume = dest/"resume.pt"
    history,best,elapsed = [],None,0.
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
    for step in range(500*len(history)+1, steps+1):
        model.train()
        scale = multiplier(step,steps)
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
        if step==10:
            torch.cuda.synchronize()
            print("step",step,"grad",float(norm),"peak MiB",torch.cuda.max_memory_allocated()//2**20,
                  "elapsed",round(time.perf_counter()-start,2),flush=True)
        if step%500:
            continue
        ev = trainer.evaluate_blocks(model,*val,old.DEVICE,batch_size=32)
        need(math.isfinite(ev["nll"]),"Invalid validation")
        history.append(dict(step=step,lr=args['lr']*scale,nll=ev["nll"],acc=ev["acc"],train_nll=float(torch.stack(ces).mean()),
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
    old.write_pt(dest/"best.pt",best)
    save(dest/"run.json",dict(**identity,checkpoint=sha(dest/"best.pt"),best_step=best["best_step"],
                              history=history,elapsed=elapsed+time.perf_counter()-start))


def verified(p,out,s,a):
    d = out/f"seed{s}"/a
    r = read(d/"run.json")
    h = r["history"]
    need(r["protocol"]==sha(out/"protocol.json") and r["checkpoint"]==sha(d/"best.pt")
         and (r["seed"],r["arm"],r["restore"])==(s,a,p["restore"][a])
         and [v["step"] for v in h]==list(range(500,p['args']['max_steps']+1,500))
         and min(h,key=lambda v:v["nll"])["step"]==r["best_step"]
         and [v["rng"] for v in h]==p["reference_batches"][str(s)]["rng"],"Invalid run")
    need(all(r[k]==p["controls"][str(s)][a][k] for k in ANCHOR),"Unpaired checkpoint")
    need(all(x["lr"]==p["args"]["lr"]*multiplier(x["step"],p["args"]["max_steps"]) for x in h),"LR drift")
    return r


def main():
    base.configure()
    v3 = probe.backend()
    plans,orig,data,schedules = prepare()
    for n,p in plans.items():
        out = ROOT/str(n)
        records = {}
        for s,a in p["queue"]:
            if not (out/f"seed{s}"/a/"run.json").exists():
                print(time.ctime(),"Budget",n,"seed",s,a,flush=True)
                train(big.view(p,a),v3,s,a,data,out,orig)
            records[s,a] = verified(p,out,s,a)
            print("Verified",n,s,a,records[s,a]["best_step"],flush=True)
        from Diagnostics.diag_l12_horizon import analyze
        analyze(n,p,v3,records,data[0],schedules)
    print(time.ctime(),"Both budgets complete",flush=True)


if __name__=="__main__":
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/"queue.lock").open("a+b") as lock:
        if os.name=="nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            main()
        finally:
            if os.name=="nt":
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
