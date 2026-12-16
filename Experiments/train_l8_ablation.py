"""Matched, from-scratch L8 site ablations against the frozen paired experiment."""

import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import torch

from Benchmarks.ByteLM import ByteLMSplit, E1Data, prepare_corpus
from Benchmarks.IO import _atomic_write_json
from Benchmarks.Paths import E1_DIR, REPO_ROOT
from Diagnostics.diag_l8_replay import ARCHIVE, FROZEN, OUT as REPLAY
from Experiments.budget import build_lm
from Experiments.train_lm_long import load_gutenberg_streams, run_long_lm_arm
from Experiments.train_long_pairs import (
    COUNTS, LOCAL, NAME as BASE_NAME, need, protocol, read, run_logged, sha,
)

NAME = "rwkv7-l8-site-ablation-s012-v1"
OUT = LOCAL / NAME
BASES = ("T4", "K4_budget")
RESTORE = {"D_T4": ("D",), "FFN_T4": ("f1", "f2"), "WKV_only": ("E", "f1", "f2", "D")}
ARMS = tuple(RESTORE)
SEEDS = (0, 1, 2)
SHAPE = dict(n_layers=8, width=256, heads=4, ff_width=512)
QUEUE = [(s, ARMS[(s + i) % 3]) for s in SEEDS for i in range(3)]


def ablations(configs):
    t4, budget = (configs[a] for a in BASES)
    result = {}
    for arm, sites in RESTORE.items():
        cfg = {**budget, "name": "L8_d256_" + arm + "_goose"}
        for site in sites:
            key = {"E": "e_mode", "D": "deep_mode", "f1": "f1_mode", "f2": "f2_mode"}[site]
            cfg[key] = t4[key]
        if "f2" in sites:
            cfg["f2_steps"] = t4["default_steps"]
        cfg["site_rate_targets"] = {k: v for k, v in budget["site_rate_targets"].items() if k not in sites}
        result[arm] = cfg
    return result


def baseline():
    need(sha(ARCHIVE) == FROZEN, "Unexpected L8 reference ZIP")
    with ZipFile(ARCHIVE) as z:
        prefix = "Results/" + BASE_NAME + "/"
        original = json.loads(z.read(prefix + "paired_protocol.json"))
        pairs = json.loads(z.read(prefix + "analysis/paired.json"))
    need(protocol() == original, "Different environment, data or training sources")
    return original, pairs


def plan():
    original, pairs = baseline()
    replay = read(REPLAY / "replay.json")
    need(replay["protocol"]["archive"] == FROZEN, "Unmatched baseline byte replay")
    return dict(name=NAME, reference=FROZEN, reference_hashes=pairs["hashes"], original=original,
                configs=ablations(original["configs"]), seeds=list(SEEDS), queue=[list(x) for x in QUEUE],
                launcher=sha(Path(__file__)), baseline_replay=sha(REPLAY / "replay.json"),
                primary="Paired test-256 accuracy in pp versus K4_budget and T4",
                secondary="NLL and Top-1 on E1/256/4K, within-word and Top-5 on 256, full validation shift-add",
                interpretation="Matched site packages include codebook, native calibration and rate loss. "
                               "WKV_only vs T4 isolates in/v/o as r/k are identical. No target retuning.")


def location(seed, arm):
    return OUT / f"seed{seed}" / arm


def configure():
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONUTF8="1")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def train(p, seed, arm):
    folder = location(seed, arm)
    folder.mkdir(parents=True, exist_ok=True)
    need(not (folder / "run.json").exists(), "Training record already exists")
    cfg = p["configs"][arm]
    args = dict(p["original"]["args"])
    need(args.pop("save_ckpt") and args["eval_test"], "Missing checkpoints or test protocol")
    args["device"] = torch.device(args["device"])
    streams = load_gutenberg_streams(E1_DIR, load_test=True)
    corpus = prepare_corpus(E1_DIR, load_test=True)
    # Write a partial result until all three protocols have finished.
    temp = folder / "pending.pt"
    rec = run_long_lm_arm(cfg, streams, corpus, seed=seed, ckpt_path=temp, **args)
    need(not (folder / "best.pt").exists(), "Refusing to replace existing weights")
    temp.rename(folder / "best.pt")
    _atomic_write_json(folder / "run.json", dict(record=rec, checkpoint_sha256=sha(folder / "best.pt"),
                                                protocol_sha256=sha(OUT / "protocol.json")))


def validate(p, seed, arm):
    folder = location(seed, arm)
    result = read(folder / "run.json")
    rec = result["record"]
    need(result["protocol_sha256"] == sha(OUT / "protocol.json"), "Unmatched run protocol")
    need(result["checkpoint_sha256"] == sha(folder / "best.pt"), "Unmatched run weights")
    need(rec["config"] == p["configs"][arm] and rec["seed"] == seed and rec["n_params"] == 4628645,
         "Unmatched run configuration")
    args = p["original"]["args"]
    need(all(rec[k] == args[k] for k in (*SHAPE, "seq_len", "max_steps", "batch_size",
                                         "grad_accum", "lr", "weight_decay")), "Schedule mismatch")
    need([r["step"] for r in rec["history"]] == list(range(500, 5001, 500)), "Incomplete training")
    need(min(rec["history"], key=lambda r: r["val_nll"])["step"] == rec["best_step"], "Selection mismatch")
    for field, count in COUNTS.items():
        score = rec[field]
        need(score.get("n_tokens", score.get("n_targets")) == count and 0 < score["nll"] < 20
             and 0 <= score["acc"] <= 1, "Invalid evaluation: " + field)
    state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    need(all(state[k] == rec[k] for k in ("config", "seed", "best_step")), "Wrong checkpoint metadata")
    model = build_lm(rec["config"], seed=seed, **SHAPE)
    model.load_state_dict(state["best_model"], strict=True)
    return rec, model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", nargs=2, metavar=("SEED", "ARM"))
    opts = parser.parse_args()
    configure()
    need(Path.cwd() == REPO_ROOT, "Run at experiment root")
    p = plan()
    path = OUT / "protocol.json"
    if path.exists():
        need(p == read(path), "Protocol changed")
    else:
        OUT.mkdir(parents=True, exist_ok=False)
        _atomic_write_json(path, p)
    if opts.job:
        s, arm = opts.job
        need((int(s), arm) in QUEUE, "Not a scheduled ablation")
        train(p, int(s), arm)
        return
    for s, arm in QUEUE:
        folder = location(s, arm)
        if not (folder / "run.json").exists():
            folder.mkdir(parents=True, exist_ok=True)
            need(not (folder / "best.pt").exists(), "Missing summary for checkpoint")
            print(f"Training {arm}, seed {s}", flush=True)
            run_logged([sys.executable, "-u", "-m", "Experiments.train_l8_ablation",
                        "--job", str(s), arm], folder)
        record, _ = validate(p, s, arm)
        print(f"Verified {arm} seed {s}, best step {record['best_step']}, "
              f"test256={100 * record['test_ctx']['acc']:.4f}%", flush=True)
    subprocess.run([sys.executable, "-u", "-m", "Diagnostics.diag_l8_ablation"], check=True)


if __name__ == "__main__":
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        main()
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
