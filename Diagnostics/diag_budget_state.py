"""Re-score the archived state baselines and K4_budget using the same streaming evaluator."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from Benchmarks.IO import _atomic_write_json, _safe_arm_filename
from Benchmarks.Paths import RESULTS_DIR
from Experiments.budget import build_lm
from Experiments.state_tasks import build_state_task_splits
from Experiments.train_state_tasks import evaluate_state_split, get_state_arm_configs


REFERENCE = RESULTS_DIR / "state-tasks-l2-formal"
FROZEN = "20c0f1c7f396d7409d4f2a25a7f8bb3a73b7ca2e92d6c26c237cbd8e709d5a36"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(root, rec, splits, device):
    task, name = rec["task"], rec["name"]
    path = root / "checkpoints" / f"{task}_seed0_{_safe_arm_filename(name)}.pt"
    ckpt = torch.load(path, weights_only=True, map_location="cpu")
    if any(ckpt[key] != rec[key] for key in ("config", "task", "seed", "best_step")):
        raise ValueError(f"Wrong checkpoint: {path}")
    model = build_lm(rec["config"], n_layers=2, width=128, heads=4, ff_width=256,
                     vocab_size=rec["vocab_size"], seed=0)
    model.load_state_dict(ckpt["best_model"], strict=True)
    model.to(device)
    scores = {}
    for length, split in sorted(splits.items()):
        in_domain = length == min(splits)
        scored = evaluate_state_split(model, split, device, batch_size=64, collect_details=in_domain,
                                      eval_chunk_len=0 if in_domain else 64)
        archived = rec["eval_by_len"][str(length)]
        if any(scored[k] != archived[k] for k in ("tokens", "meta_counts")):
            raise ValueError(f"Evaluation masks differ: {task} {name} {length}")
        scored["delta_replay_pp"] = (scored["acc"] - archived["acc"]) * 100
        scored["delta_replay_nll"] = scored["nll"] - archived["nll"]
        scores[str(length)] = scored
    return dict(checkpoint_sha256=sha(path), best_step=rec["best_step"], scores=scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget-dir", type=Path, required=True)
    args = parser.parse_args()
    reference = REFERENCE / "summary_state_delta_ablation_L2_s1800_seeds0.json"
    candidate = args.budget_dir / "summary_state_k4_budget_L2_s1800_seeds0.json"
    if sha(reference) != FROZEN:
        raise ValueError("Archived state baseline changed")
    old, new = [json.loads(p.read_text(encoding="utf-8")) for p in (reference, candidate)]
    fields = ("seeds", "n_layers", "width", "heads", "ff_width", "max_steps", "batch_size",
              "lr", "rate_lambda", "eval_chunk_len")
    if (any(new[k] != old[k] for k in fields)
            or new["protocol"]["arms"] != get_state_arm_configs("state_k4_budget")
            or new["code_hashes"]["Experiments/state_tasks.py"] != old["code_hashes"]["state_tasks.py"]):
        raise ValueError("Unmatched state comparison")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda")
    report = dict(reference_sha256=FROZEN, candidate_sha256=sha(candidate), tasks={})
    for task in ("parity", "mqar_overwrite"):
        _, splits = build_state_task_splits(task, n_train=16384, n_eval=512, seed=0)
        rows = {}
        for name in ("spike:T4_sq", "cont:goose", "spot:K4_budget"):
            root, doc = (args.budget_dir, new) if name == "spot:K4_budget" else (REFERENCE, old)
            rec, = [r for r in doc["results"] if r["task"] == task and r["name"] == name]
            rows[name] = replay(root, rec, splits, device)
            scores = rows[name]["scores"]
            print(task, name, [(k, v["acc"], v["delta_replay_pp"]) for k, v in scores.items()], flush=True)
        report["tasks"][task] = rows
    _atomic_write_json(args.budget_dir / "replay.json", report)


if __name__ == "__main__":
    main()
