"""Supplement the L12 CUDA screen with two original-budget variants."""
import ctypes
import json
import os
from pathlib import Path
from zipfile import ZipFile

from Diagnostics import diag_cuda_transfer as diag
from Experiments import train_cuda_transfer as ref
from Experiments.train_cuda_transfer import (
    REPO_ROOT, SEEDS, base, need, old, probe, read, save, sha,
)

NAME = "rwkv7-l12-cuda-k4-s012-v1"
OUT = old.LOCAL/NAME
PRED = REPO_ROOT/"Docs/Results/L12_K4_budget_训练前预测.md"
SCALE = base.ARCHIVES/(ref.NAMES["scale"]+".zip")
CUBE = base.ARCHIVES/(ref.NAMES["k4"]+".zip")
SCALE_SHA = "b36700795a794c2f3fc84f64592980a1049f816a1004cea4f2d565d50fb740d5"
CUBE_SHA = "7a96e07dbf78b4c4239d63f65565e271544eb0d2b4e303bd0f900ba5feb62559"
K,H = "K4_budget","K4_budget_OV_T4"
NEW = {K:K,H:"OV_T4"}


def paired(info,anchor):
    need(all(info[k]==anchor[k] for k in ("raw","calibration_batch","params","seed"))
         and [h["rng"] for h in info["history"]]==[h["rng"] for h in anchor["history"]],
         "Unpaired initialization or sample sequence")


def plan():
    need(sha(SCALE)==SCALE_SHA and sha(CUBE)==CUBE_SHA,"Baseline mismatch")
    with ZipFile(SCALE) as large, ZipFile(CUBE) as small:
        p = json.loads(large.read("protocol.json"))
        b = json.loads(small.read("protocol.json"))
        need(ref.plan("scale",16)==p and ref.plan("k4",16)==b,"Changed experiment definition")
        for z in (large,small):
            need(z.read("source/Diagnostics/diag_cuda_transfer.py")==Path(diag.__file__).read_bytes(),
                 "Changed scorer")
        anchors = {}
        for s in SEEDS:
            group = [json.loads(large.read(f"seed{s}/{a}/run.json")) for a in ref.SCREEN]
            for r in group:
                paired(r,group[0])
                need(r["initial"]==group[0]["initial"] and r["params"]==32701109,"Invalid controls")
            anchors[str(s)] = {k:group[0][k] for k in ("raw","calibration_batch","params","seed","history")}
    return dict(p,name=NAME,stage="k4",anchors=anchors,
                controls={SCALE.name:SCALE_SHA,CUBE.name:CUBE_SHA},
                restore={a:b["restore"][v] for a,v in NEW.items()},
                configs={a:b["configs"][v] for a,v in NEW.items()},
                queue=[[s,a] for s in SEEDS for a in ((K,H) if s%2==0 else (H,K))],
                prediction=sha(PRED),supplement=sha(Path(__file__)),scorer=sha(Path(diag.__file__)))


def main():
    base.configure()
    v3 = probe.backend()
    p = plan()
    OUT.mkdir(parents=True,exist_ok=True)
    protocol = OUT/"protocol.json"
    if not protocol.exists():
        save(protocol,p)
    need(read(protocol)==p,"Protocol mismatch")
    data = ref.inputs()
    infos = {}
    for s,a in p["queue"]:
        if not (OUT/f"seed{s}"/a/"run.json").exists():
            ref.train(p,v3,s,a,data,OUT)
        info = ref.verified(p,OUT,s,a)
        paired(info,p["anchors"][str(s)])
        infos[s,a] = info
        print("Verified training",s,a,info["best_step"],flush=True)
    from Diagnostics.diag_l12_cuda_budget import analyze
    analyze(p,v3,infos)


if __name__=="__main__":
    if os.name=="nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        main()
    finally:
        if os.name=="nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
