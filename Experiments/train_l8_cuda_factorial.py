"""Complete the private L8 CUDA factorial using only the two missing cells."""
import ctypes
import json
import os
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import torch

from Diagnostics import diag_l8_cuda_ov as supplement
from Experiments import train_l8_cuda_ov as ov
from Experiments.train_l8_cuda_ov import (
    REPO_ROOT, SEEDS, base, need, old, probe, read, save, score, sha, trainer,
)

NAME = "rwkv7-l8-cuda-factorial-s012-v1"
ARMS = {"IO_T4": ("in", "o"), "IV_T4": ("in", "v")}
OUT = old.LOCAL / NAME
PROTOCOL = OUT / "protocol.json"
PRED = REPO_ROOT / "Docs/Results/L8_CUDA_IO_IV_析因训练前预测.md"
SOURCE = base.ARCHIVES / (ov.NAME + ".zip")
DIGEST = "95b85af6b34dce9d90a18bff0c7affa0df470e6e2e419ccdcb77ba8c85884e03"


def check_pair(p, s, a, r):
    ref = p["paired_initial"][str(s)]
    need(r["seed"] == s and r["arm"] == a and r["initial"] == ref["initial"]
         and r["restore"] == p["restore"][a] and r["calibration"] == p["reference_initial"][str(s)]
         and [h["rng"] for h in r["history"]] == ref["rng"], f"Unmatched {s} {a}")


def plan():
    p = ov.plan()
    need(sha(SOURCE) == DIGEST, "OV source mismatch")
    with ZipFile(SOURCE) as z:
        need(p == json.loads(z.read("protocol.json")), "OV protocol changed")
        need(z.read("source/Diagnostics/diag_l8_cuda_ov.py") == Path(supplement.__file__).read_bytes(),
             "OV aggregation changed")
        for s in SEEDS:
            check_pair(p, s, ov.ARM, json.loads(z.read(f"seed{s}/{ov.ARM}/run.json")))
    queue = [[s,a] for s in SEEDS for a in (list(ARMS) if s%2==0 else list(reversed(ARMS)))]
    return dict(p, name=NAME, ov_archive=SOURCE.name, ov_digest=DIGEST,
                queue=queue, restore={a:list(t) for a,t in ARMS.items()},
                prediction=sha(PRED), launcher=sha(Path(__file__)), aggregation=sha(Path(supplement.__file__)))


def main():
    base.configure()
    v3 = probe.backend()
    p = plan()
    OUT.mkdir(parents=True, exist_ok=True)
    if not PROTOCOL.exists():
        save(PROTOCOL, p)
    need(p == read(PROTOCOL), "Factorial protocol mismatch")
    streams = trainer.load_gutenberg_streams(load_test=False)
    docs = streams["train"]
    weights = torch.tensor([max(1, len(s)-257) for _,s in docs], dtype=torch.float32)
    x,y = trainer.build_non_overlapping_blocks(streams["internal_val"],256)
    idx = torch.linspace(0,len(x)-1,1024,dtype=torch.long)
    val = x[idx],y[idx]
    with patch.multiple(old, OUT=OUT, PROTOCOL=PROTOCOL, ARMS=ARMS):
        for s,a in p["queue"]:
            if not (old.folder(s,a)/"run.json").exists():
                state = old.initial(p,s,docs,weights)
                need(old.digest(state) == p["paired_initial"][str(s)]["initial"], "Changed initial weights")
                old.train(p,v3,s,a,state,docs,weights,val)
            info = old.verified(s,a)
            check_pair(p,s,a,info)
            print("Verified",s,a,"best",info["best_step"],flush=True)
        from Diagnostics.diag_l8_cuda_factorial import analyze
        analyze(p,v3)


if __name__ == "__main__":
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        main()
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
