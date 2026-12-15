"""Compare K4_budget and the frozen T4 Goose over all L8 validation blocks."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

from Benchmarks.IO import _atomic_write_json, _safe_arm_filename
from Benchmarks.Paths import RESULTS_DIR
from Experiments.budget import build_lm
from Experiments.train_lm_long import (
    build_non_overlapping_blocks, evaluate_blocks, get_long_lm_arm_configs, load_gutenberg_streams,
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget-dir", type=Path, required=True)
    args = parser.parse_args()
    ref = RESULTS_DIR / "rwkv7-long-lm-L8-d256-ctx256"
    old = ref / "summary_long_lm_2arm_L8_d256_ctx256_s5000_seeds0.json"
    new = args.budget_dir / "summary_long_lm_k4_budget_L8_d256_ctx256_s5000_seeds0.json"
    if sha(old) != "765940f1ee6a27d63cabfa3c924316a6bf3f3cbb6f47d0c0af4b3c57eeab82f1":
        raise ValueError("Archived L8 reference changed")
    baseline, budget = [json.loads(p.read_text(encoding="utf-8")) for p in (old, new)]
    fields = ("seeds", "n_layers", "width", "heads", "ff_width", "seq_len", "max_steps",
              "batch_size", "grad_accum", "lr", "weight_decay", "rate_lambda")
    if any(baseline[k] != budget[k] for k in fields):
        raise ValueError("L8 schedule mismatch")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda")
    streams = load_gutenberg_streams(load_test=False)
    x, y = build_non_overlapping_blocks(streams["internal_val"], 256)
    report = dict(reference_sha256=sha(old), candidate_sha256=sha(new))
    for arm, arm_set, directory, doc in (
        ("T4", "long_lm_spike_only", ref, baseline),
        ("K4_budget", "long_lm_k4_budget", args.budget_dir, budget),
    ):
        cfg, = get_long_lm_arm_configs(arm_set, n_layers=8, width=256)
        rec, = [r for r in doc["results"] if r["config"] == cfg and r["seed"] == 0]
        path = directory / "checkpoints" / f"seed0_{_safe_arm_filename(cfg['name'])}.pt"
        ckpt = torch.load(path, weights_only=True, map_location="cpu")
        if any(ckpt[k] != rec[k] for k in ("config", "seed", "best_step")):
            raise ValueError(f"Checkpoint mismatch: {path}")
        model = build_lm(cfg, **{k: rec[k] for k in ("n_layers", "width", "heads", "ff_width", "vocab_size", "seed")})
        model.load_state_dict(ckpt["best_model"], strict=True)
        score = evaluate_blocks(model.to(device), x, y, device, batch_size=32, collect_details=True,
                                detail_batches=math.ceil(len(x) / 32))
        if score["n_tokens"] != rec["val_ctx"]["n_tokens"]:
            raise ValueError("Unexpected validation token count")
        score["delta_nll"] = score["nll"] - rec["val_ctx"]["nll"]
        score["delta_pp"] = 100 * (score["acc"] - rec["val_ctx"]["acc"])
        report[arm] = dict(checkpoint_sha256=sha(path), **score)
        print(arm, score["n_tokens"], score["graded"], score["delta_nll"], score["delta_pp"], flush=True)
    report["saving_pct"] = 100 * (1 - report["K4_budget"]["graded"]["shift_add_per_syn"]
                                 / report["T4"]["graded"]["shift_add_per_syn"])
    _atomic_write_json(args.budget_dir / "full_val_cost.json", report)


if __name__ == "__main__":
    main()
