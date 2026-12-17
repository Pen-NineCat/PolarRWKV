"""Five paired L8 arms, private CUDA backend, resumable every 500 updates."""
import ctypes
import hashlib
import math
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from Benchmarks.IO import _atomic_write_json as save
from Benchmarks.Paths import REPO_ROOT
from Diagnostics import diag_l8_matched_v3 as probe
from Experiments.train_l8_matched_wkv import base, previous, plan as reference
from Experiments.train_long_pairs import LOCAL, need, read, sha

NAME = "rwkv7-l8-cuda-sites-s012-v1"
OUT = LOCAL / NAME
PROTOCOL = OUT / "protocol.json"
PRED = REPO_ROOT / "Docs/Results/L8_CUDA_五组时序消融_训练前预测.md"
ARMS = {"matched": "matched", "O_T4": "o", "V_T4": "v", "IN_T4": "in", "WKV_T4": "all"}
SEEDS = base.SEEDS
trainer = base.trainer
DEVICE = torch.device("cuda")


def sources():
    files = [Path(__file__), Path(probe.__file__), PRED, Path(base.__file__),
             Path(trainer.__file__), Path(previous.wkv.__file__)]
    files += [REPO_ROOT / name for name in (
        "Experiments/train_lm.py", "Experiments/train_l8_matched_wkv.py",
        "Experiments/build_matched_v3.py", "Tests/check_matched_v3.py",
        "Experiments/train_l8_ablation.py", "Experiments/train_l8_payload_only.py",
        "Experiments/train_l8_wkv_t4.py", "Diagnostics/diag_long_pairs.py",
        "Diagnostics/diag_l8_gap.py", "Diagnostics/diag_l8_replay.py",
        "Diagnostics/diag_l8_matched_books.py", "Experiments/train_long_pairs.py")]
    result = {f.relative_to(REPO_ROOT).as_posix(): f for f in files}
    for f in [*probe.DEST.glob("*.py"), *probe.DEST.glob("csrc/*"), probe.DEST / "_C.pyd"]:
        result["private_v3/" + f.relative_to(probe.DEST).as_posix()] = f
    return result


def protocol():
    p = reference()
    config = dict(p["configs"]["matched_wkv_t4"], name="L8_cuda_matched")
    a = p["original"]["args"]
    need((a["batch_size"], a["grad_accum"], a["seq_len"], a["max_steps"], a["eval_every"],
          a["calib_blocks"]) == (32, 2, 256, 5000, 500, 256), "Unexpected schedule")
    names = list(ARMS)
    queue = [[s, name] for s in SEEDS for name in names[2*s:] + names[:2*s]]
    return dict(name=NAME, original=p["original"], reference_initial=p["reference_initial"],
                books=p["books"], refs=p["refs"], config=config, queue=queue, gpu=torch.cuda.get_device_name(),
                restore={a:list(probe.ARMS[b]) for a,b in ARMS.items()}, cuda=torch.version.cuda,
                sources={k: sha(f) for k,f in sources().items()})


def digest(state):
    h = hashlib.sha256()
    for k,t in state.items():
        h.update(k.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def initial(p, seed, docs, weights):
    model = base.build_model(p["config"], seed=seed, **base.SHAPE).to(DEVICE)
    g = torch.Generator().manual_seed(seed * 1009 + 777)
    x,y = trainer.sample_random_batch(docs, weights, 256, 256, g)
    vm = torch.ones_like(x, dtype=torch.bool)
    split = trainer.ByteLMSplit(name="cal", inputs=x, targets=y, valid_mask=vm, target_mask=vm,
                               work_names=("cal",), work_window_counts=(256,))
    model.calibrate(split, max_windows=256, batch_size=16)
    need(model.calibrated_state_sha256 == p["reference_initial"][str(seed)], "Calibration mismatch")
    return {k:t.cpu() for k,t in model.state_dict().items()}


def folder(seed, arm):
    return OUT / f"seed{seed}" / arm


def write_pt(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def verified(seed, arm):
    dest = folder(seed,arm)
    info = read(dest / "run.json")
    need(info["protocol"] == sha(PROTOCOL) and info["seed"] == seed and info["arm"] == arm
         and info["checkpoint"] == sha(dest/"best.pt"), "Run identity mismatch")
    history = info["history"]
    need([r["step"] for r in history] == list(range(500,5001,500)) and
         min(history,key=lambda r:r["nll"])["step"] == info["best_step"], "Invalid history")
    return info


def train(p, v3, seed, arm, state, docs, weights, val):
    dest = folder(seed,arm)
    dest.mkdir(parents=True,exist_ok=True)
    args = p["original"]["args"]
    model = probe.build(v3,p["config"],ARMS[arm],seed,state)
    need(digest(model.state_dict()) == digest(state) and sum(q.numel() for q in model.parameters())==4628645,
         "Initial state mismatch")
    opt = trainer.make_rwkv_optimizer(model, lr=args["lr"], weight_decay=args["weight_decay"])
    gen = torch.Generator().manual_seed(seed * 10007 + 202603)
    identity = dict(seed=seed,arm=arm,protocol=sha(PROTOCOL),initial=digest(state),
                    calibration=p["reference_initial"][str(seed)],restore=p["restore"][arm])
    resume = dest/"resume.pt"
    history, best, elapsed = [], None, 0.
    if resume.exists():
        last = torch.load(resume, map_location="cpu", weights_only=True)
        need(last["identity"] == identity, "Different resume metadata")
        model.load_state_dict(last["model"])
        opt.load_state_dict(last["opt"])
        gen.set_state(last["rng"])
        history, best, elapsed = last["history"], last["best"], last["elapsed"]
        del last
    start = time.perf_counter()
    mask = torch.ones((16,256),device=DEVICE,dtype=torch.bool)
    print("Training", seed,arm,"from",len(history)*500,flush=True)
    for step in range(500*len(history)+1,5001):
        model.train()
        scale = step/300 if step<=300 else 0.1+0.9*0.5*(1+math.cos(math.pi*((step-300)/4700)))
        for group in opt.param_groups:
            group["lr"] = args["lr"] * scale
        x,y = trainer.sample_random_batch(docs, weights, 32, 256, gen)
        opt.zero_grad(set_to_none=True)
        ces = []
        for xx,yy in zip(x.split(16),y.split(16)):
            logits,rate = model(xx.to(DEVICE), mask, all_valid=True)
            ce = F.cross_entropy(logits.flatten(0,1), yy.to(DEVICE).flatten())
            ((ce + args["rate_lambda"]*rate)/2).backward()
            ces.append(ce.detach())
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step%500:
            continue
        ev = trainer.evaluate_blocks(model,*val,DEVICE,batch_size=32)
        need(math.isfinite(ev["nll"]), "Invalid validation")
        history.append(dict(step=step,nll=ev["nll"],acc=ev["acc"],train_nll=float(sum(ces)/2),
                            grad_norm=float(norm),rng=hashlib.sha256(gen.get_state().numpy().tobytes()).hexdigest()))
        if best is None or ev["nll"] < best["nll"]:
            best = dict(**identity,best_step=step,nll=ev["nll"],
                        best_model={k:t.detach().cpu().clone() for k,t in model.state_dict().items()})
        seconds = elapsed + time.perf_counter()-start
        write_pt(resume,dict(identity=identity,model=model.state_dict(),opt=opt.state_dict(),rng=gen.get_state(),
                             best=best,history=history,elapsed=seconds))
        print(f"seed{seed} {arm} {step} val={ev['nll']:.6f} elapsed={seconds:.1f}s",flush=True)
    write_pt(dest/"best.pt",best)
    save(dest/"run.json",dict(**identity,checkpoint=sha(dest/"best.pt"),best_step=best["best_step"],
                              history=history,elapsed=elapsed+time.perf_counter()-start))


def main():
    base.configure()
    v3 = probe.backend()
    OUT.mkdir(parents=True,exist_ok=True)
    p = protocol()
    if not PROTOCOL.exists():
        save(PROTOCOL,p)
    need(read(PROTOCOL)==p, "Protocol changed")
    streams = trainer.load_gutenberg_streams(load_test=False)
    docs = streams["train"]
    weights = torch.tensor([max(1,len(s)-257) for _,s in docs],dtype=torch.float32)
    x,y = trainer.build_non_overlapping_blocks(streams["internal_val"],256)
    idx = torch.linspace(0,len(x)-1,1024,dtype=torch.long)
    val = x[idx],y[idx]
    for seed in SEEDS:
        state = None
        for s,arm in p["queue"]:
            if s!=seed:
                continue
            if not (folder(s,arm)/"run.json").exists():
                if state is None:
                    state = initial(p,s,docs,weights)
                train(p,v3,s,arm,state,docs,weights,val)
            verified(s,arm)
    from Diagnostics.diag_l8_cuda_sites import analyze
    analyze(p,v3)


if __name__ == "__main__":
    if os.name=="nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        main()
    finally:
        if os.name=="nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
