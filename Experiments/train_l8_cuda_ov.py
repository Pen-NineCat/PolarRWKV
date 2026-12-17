"""Supplement the five-arm CUDA experiment with OV only. Run from PolarRWKV."""
import ctypes
import json
import os
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import torch

from Diagnostics import diag_l8_cuda_sites as score
from Experiments import train_l8_cuda_sites as old
from Experiments.train_l8_cuda_sites import REPO_ROOT, SEEDS, base, need, probe, read, save, sha, trainer

NAME = "rwkv7-l8-cuda-ov-t4-s012-v1"
ARM = "OV_T4"
SITES = ("o", "v")
OUT = old.LOCAL / NAME
PROTOCOL = OUT / "protocol.json"
PRED = REPO_ROOT / "Docs/Results/L8_CUDA_OV_T4_训练前预测.md"
SOURCE = base.ARCHIVES / (old.NAME + ".zip")
DIGEST = "ff9ee0b3881633a9fe1de18f19263879220c5512e65365bff79162e8f1de32e8"


def plan():
    need(sha(SOURCE) == DIGEST, "Source experiment changed")
    p = old.protocol()
    with ZipFile(SOURCE) as z:
        need(p == json.loads(z.read("protocol.json")), "CUDA or protocol mismatch")
        need(z.read("source/Diagnostics/diag_l8_cuda_sites.py") == Path(score.__file__).read_bytes(),
             "Different scorer")
        paired = json.loads(z.read("analysis/paired.json"))
        need(len(paired["runs"]) == 15 and len(paired["books"]) == 90, "Short source panel")
        references = {}
        for s in SEEDS:
            group = [json.loads(z.read(f"seed{s}/{a}/run.json")) for a in old.ARMS]
            need(len({r["initial"] for r in group}) == 1 and
                 len({tuple(h["rng"] for h in r["history"]) for r in group}) == 1, "Unpaired source")
            references[str(s)] = dict(initial=group[0]["initial"], rng=[h["rng"] for h in group[0]["history"]])
    return dict(p, name=NAME, source_archive=SOURCE.name, source_digest=DIGEST,
                queue=[[s, ARM] for s in SEEDS], restore={ARM:list(SITES)}, paired_initial=references,
                prediction=sha(PRED), launcher=sha(Path(__file__)), scorer=sha(Path(score.__file__)))


def check(p, s):
    r = old.verified(s, ARM)
    control = p["paired_initial"][str(s)]
    need(r["restore"] == list(SITES) and r["initial"] == control["initial"] and
         r["calibration"] == p["reference_initial"][str(s)] and
         [h["rng"] for h in r["history"]] == control["rng"], "Pairing mismatch")
    return r


def main():
    base.configure()
    v3 = probe.backend()
    p = plan()
    OUT.mkdir(parents=True, exist_ok=True)
    if not PROTOCOL.exists():
        save(PROTOCOL, p)
    need(p == read(PROTOCOL), "Different OV protocol")
    streams = trainer.load_gutenberg_streams(load_test=False)
    docs = streams["train"]
    weights = torch.tensor([max(1, len(s)-257) for _,s in docs], dtype=torch.float32)
    x,y = trainer.build_non_overlapping_blocks(streams["internal_val"], 256)
    idx = torch.linspace(0, len(x)-1, 1024, dtype=torch.long)
    val = x[idx],y[idx]
    with patch.multiple(old, OUT=OUT, PROTOCOL=PROTOCOL, ARMS={ARM:SITES}):
        for s in SEEDS:
            if not (old.folder(s,ARM)/"run.json").exists():
                state = old.initial(p,s,docs,weights)
                need(old.digest(state) == p["paired_initial"][str(s)]["initial"], "Changed initialization")
                old.train(p,v3,s,ARM,state,docs,weights,val)
            print("Verified", s, "best", check(p,s)["best_step"], flush=True)
        from Diagnostics.diag_l8_cuda_ov import analyze
        analyze(p,v3)


if __name__ == "__main__":
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        main()
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
