"""Paired L12 corpus extension. Keep the original calibrations and CUDA schedules."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from Experiments import diverse_corpus as corpus
from Experiments import train_l12_cuda_budget as control
from Experiments.train_l12_cuda_budget import (
    H,K,SCALE,SCALE_SHA,SEEDS,REPO_ROOT,base,diag,need,old,probe,ref,read,save,sha,
)

NAME = "rwkv7-l12-cuda-diverse-s012-v1"
OUT = old.LOCAL/NAME
PRED = REPO_ROOT/"Docs/Results/L12_扩充语料_训练前预测.md"
SUP = base.ARCHIVES/(control.NAME+".zip")
SUP_SHA = "4563be6c82e68ef0f18b44b710158fcb630ca52c04aa02fe7cc1473b4ff92a53"
ARMS = ("T4",K,H)
trainer = ref.trainer


def weights(docs):
    return torch.tensor([max(1,len(t)-257) for _,t in docs],dtype=torch.float32)


def trace(docs,s):
    """Replay the exact length-weighted sampler and measure unique target positions."""
    gen = torch.Generator().manual_seed(s*10007+202603)
    mass = weights(docs)
    schedule = np.empty((5000,32,2),dtype=np.int32)
    hashes = []
    for step in range(5000):
        ids = torch.multinomial(mass,32,replacement=True,generator=gen).tolist()
        schedule[step,:,0] = ids
        schedule[step,:,1] = [torch.randint(0,len(docs[i][1])-256,(1,),generator=gen).item() for i in ids]
        if (step+1)%500==0:
            hashes.append(hashlib.sha256(gen.get_state().numpy().tobytes()).hexdigest())
    pairs = schedule.reshape(-1,2)
    x,y = trainer.sample_random_batch(docs,mass,32,256,torch.Generator().manual_seed(s*10007+202603))
    check = torch.stack([docs[i][1][j:j+257] for i,j in pairs[:32]])
    need(torch.equal(x,check[:,:-1]) and torch.equal(y,check[:,1:]),"Trace mismatch")
    counts = {}
    for i,(key,t) in enumerate(docs):
        starts = np.sort(pairs[pairs[:,0]==i,1])
        unique = int(256+np.minimum(np.diff(starts),256).sum()) if len(starts) else 0
        counts[key] = dict(draws=len(starts),unique=unique,targets=len(t)-1)
    total = sum(d["unique"] for d in counts.values())
    need(sum(d["draws"] for d in counts.values())==160000,"Incorrect budget")
    return dict(rng=hashes,sha256=hashlib.sha256(schedule.tobytes()).hexdigest(),works=counts,
                unique=total,repeated=1-total/40960000),pairs


def baselines():
    need(sha(SUP)==SUP_SHA and sha(SCALE)==SCALE_SHA,"Changed L12 baselines")
    with ZipFile(SCALE) as z1,ZipFile(SUP) as z2:
        p = json.loads(z1.read("protocol.json"))
        b = json.loads(z2.read("protocol.json"))
        need(p==ref.plan("scale",16) and b==control.plan(),"Changed controls")
        refs = {}
        for s in SEEDS:
            refs[str(s)] = {}
            for a in ARMS:
                z = z1 if a=="T4" else z2
                r = json.loads(z.read(f"seed{s}/{a}/run.json"))
                refs[str(s)][a] = {k:r[k] for k in ("raw","initial","calibration_batch","params","layout","checkpoint","best_step")}
    return p,b,refs


def prepare():
    p,b,refs = baselines()
    streams = trainer.load_gutenberg_streams()
    orig = streams["train"]
    expanded,manifest = corpus.corpus(streams)
    x,y = trainer.build_non_overlapping_blocks(streams["internal_val"],256)
    idx = torch.linspace(0,len(x)-1,1024,dtype=torch.long)
    traces,schedules = {},{}
    for label,docs in (("original",orig),("expanded",expanded)):
        traces[label] = {}
        for s in SEEDS:
            summary,indices = trace(docs,s)
            if label=="original":
                need(summary["rng"]==p["reference_batches"][str(s)]["rng"],"Original RNG mismatch")
            traces[label][str(s)] = summary
            schedules[label,s] = indices
            print("Coverage",label,s,summary["unique"],flush=True)
    order = list(ARMS)
    protocol = dict(p,stage="diverse",name=NAME,baseline=refs,corpus=manifest,
        inputs={SCALE.name:SCALE_SHA,SUP.name:SUP_SHA,control.CUBE.name:control.CUBE_SHA},
        configs={"T4":p["configs"]["T4"],**b["configs"]},restore={"T4":p["restore"]["T4"],**b["restore"]},
        prediction=sha(PRED),traces=traces,reference_batches=traces["expanded"],
        diverse_source=sha(Path(__file__)),corpus_source=sha(Path(corpus.__file__)),
        queue=[[s,a] for s in SEEDS for a in order[s:]+order[:s]])
    return protocol,orig,(expanded,weights(expanded),(x[idx],y[idx])),schedules


def view(p,a):
    need(a in ARMS,"Unregistered arm")
    return dict(p,stage="scale" if a=="T4" else "k4")


def main():
    base.configure()
    v3 = probe.backend()
    OUT.mkdir(parents=True,exist_ok=True)
    p,orig,data,schedules = prepare()
    protocol = OUT/"protocol.json"
    if not protocol.exists():
        save(protocol,p)
    need(read(protocol)==p,"Changed protocol")
    print("Corpus",p["corpus"]["train_works"],p["corpus"]["total_bytes"],sha(protocol),flush=True)
    original_initial = ref.initial
    def initial(config,s,a,_docs,_weights):
        state,meta = original_initial(config,s,a,orig,weights(orig))
        need(all(meta[k]==p["baseline"][str(s)][a][k] for k in meta),"Different initial state")
        return state,meta
    records = {}
    with patch.object(ref,"initial",initial):
        for s,a in p["queue"]:
            if not (OUT/f"seed{s}"/a/"run.json").exists():
                ref.train(view(p,a),v3,s,a,data,OUT)
            info = ref.verified(p,OUT,s,a)
            anchor = p["baseline"][str(s)][a]
            need(all(info[k]==anchor[k] for k in ("raw","initial","calibration_batch","params","layout")),
                 "Unpaired training")
            records[s,a] = info
            print("Verified",s,a,info["best_step"],flush=True)
    from Diagnostics.diag_l12_diverse import analyze
    analyze(p,v3,records,orig,data[0],schedules)


if __name__=="__main__":
    if os.name=="nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        main()
    finally:
        if os.name=="nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
