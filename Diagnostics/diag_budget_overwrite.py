"""Locate 4x dynamic-recall errors by read age and compare full and streamed predictions."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from Benchmarks.IO import _atomic_write_json, _safe_arm_filename
from Diagnostics.diag_budget_state import REFERENCE, sha
from Experiments.budget import build_lm
from Experiments.state_tasks import build_state_task_splits


@torch.no_grad()
def predict(model, split, chunk):
    output = []
    for x, valid in zip(split.inputs.split(64), split.valid_mask.split(64)):
        state = None
        predictions = []
        for ids, mask in zip(x.split(chunk, dim=1), valid.split(chunk, dim=1)):
            logits, _, state = model(ids.cuda(), mask.cuda(), state=state, return_state=True)
            predictions.append(logits.argmax(-1).cpu())
        output.append(torch.cat(predictions, dim=1))
    return torch.cat(output)


def analyze(split, pred):
    buckets = {}
    errors = Counter()
    sequences = set()
    for i, row in enumerate(split.inputs.tolist()):
        writes = {}
        for t, token in enumerate(row):
            if token == 1:
                writes.setdefault(row[t + 1], []).append((t + 2, row[t + 2]))
            elif token == 2:
                q = t + 1
                history = writes[row[q]]
                previous = history[-2][1] if len(history) > 1 else None
                pos, truth = history[-1]
                if not split.target_mask[i, q] or truth != split.targets[i, q]:
                    raise ValueError("Query decoding mismatch")
                age = q - pos
                band = "1-64" if age <= 64 else "65-128" if age <= 128 else "129+"
                group = buckets.setdefault(band, Counter())
                group["queries"] += 1
                guess = int(pred[i, q])
                if guess != truth:
                    sequences.add(i)
                    group["errors"] += 1
                    if previous is None:
                        errors["first_write"] += 1
                    elif guess == previous:
                        errors["matches_previous"] += 1
                    else:
                        errors["other_after_overwrite"] += 1
    if sum(v["queries"] for v in buckets.values()) != int(split.target_mask.sum()):
        raise ValueError("Missed a query")
    return dict(age=buckets, error_type=errors, affected_sequences=len(sequences))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget-dir", type=Path, required=True)
    root = parser.parse_args().budget_dir
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    replay = json.loads((root / "replay.json").read_text(encoding="utf-8"))["tasks"]["mqar_overwrite"]
    _, splits = build_state_task_splits("mqar_overwrite", eval_lens=[512], n_train=1, n_eval=512, seed=0)
    split = splits[512]
    report = {}
    for name, directory in [("spike:T4_sq", REFERENCE), ("spot:K4_budget", root)]:
        checkpoint = directory / "checkpoints" / f"mqar_overwrite_seed0_{_safe_arm_filename(name)}.pt"
        if sha(checkpoint) != replay[name]["checkpoint_sha256"]:
            raise ValueError("Checkpoint changed")
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = build_lm(ckpt["config"], vocab_size=split.vocab_size, n_layers=2,
                         width=128, heads=4, ff_width=256, seed=0)
        model.load_state_dict(ckpt["best_model"])
        model.cuda().eval()
        pred = predict(model, split, 64)
        full = predict(model, split, 512)
        mask = split.target_mask
        if int(((pred == split.targets) & mask).sum()) / int(mask.sum()) != replay[name]["scores"]["512"]["acc"]:
            raise ValueError("Streaming accuracy changed")
        report[name] = {**analyze(split, pred), "full_stream_disagreements": int(((pred != full) & mask).sum())}
    print(json.dumps(report, indent=2))
    _atomic_write_json(root / "overwrite.json", report)


if __name__ == "__main__":
    main()
