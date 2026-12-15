"""Matched synthetic recall probes at fixed key count, read lag and distractor writes."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch

from Benchmarks.IO import _atomic_write_json, _safe_arm_filename
from Diagnostics.diag_budget_state import REFERENCE, sha
from Experiments.budget import build_lm


def trials(n, seed):
    """Reuse a trial's prefix and ordered distractor writes across all conditions."""
    rng = random.Random(seed)
    inputs = {(slots, nw): [] for slots in (20, 40, 80) for nw in (6, 18)}
    answers = []
    for _ in range(n):
        keys = list(range(3, 19))
        rng.shuffle(keys)
        target = rng.choice(keys)
        others = [k for k in keys if k != target]
        values = {k: rng.randrange(19, 35) for k in keys}
        prefix = [token for k in keys for token in (1, k, values[k])]
        old = values[target]
        new = 19 + (old - 19 + rng.randrange(1, 16)) % 16
        prefix.extend([1, target, new])
        answers.append((new, old))
        writes = []
        for _ in range(18):
            k = rng.choice(others)
            values[k] = 19 + (values[k] - 19 + rng.randrange(1, 16)) % 16
            writes.append((1, k, values[k]))
        filler = [(2, rng.choice(others), rng.randrange(35, 43)) for _ in range(80)]
        for (slots, nw), rows in inputs.items():
            blocks = filler[:slots]
            for j, event in enumerate(writes[:nw]):
                blocks[((2 * j + 1) * slots) // (2 * nw)] = event
            rows.append(prefix + [t for block in blocks for t in block] + [2, target])
    return {k: torch.tensor(v) for k, v in inputs.items()}, torch.tensor(answers)


@torch.no_grad()
def read_last(model, tokens):
    predictions = []
    for batch in tokens.split(64):
        state = None
        for ids in batch.cuda().split(64, dim=1):
            logits, _, state = model(ids, torch.ones_like(ids, dtype=torch.bool), state=state, return_state=True)
        predictions.append(logits[:, -1].argmax(-1).cpu())
    return torch.cat(predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget-dir", type=Path, required=True)
    root = parser.parse_args().budget_dir
    replay = json.loads((root / "replay.json").read_text(encoding="utf-8"))["tasks"]["mqar_overwrite"]
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    cases, answers = trials(2048, seed=20261216)
    report = dict(n=len(answers), seed=20261216, cases={})
    for name, directory in [("spike:T4_sq", REFERENCE), ("spot:K4_budget", root)]:
        checkpoint = directory / "checkpoints" / f"mqar_overwrite_seed0_{_safe_arm_filename(name)}.pt"
        if sha(checkpoint) != replay[name]["checkpoint_sha256"]:
            raise ValueError("Checkpoint changed")
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = build_lm(ckpt["config"], vocab_size=43, n_layers=2, width=128, heads=4, ff_width=256, seed=0)
        model.load_state_dict(ckpt["best_model"])
        model.cuda().eval()
        for (slots, nw), tokens in cases.items():
            guess = read_last(model, tokens)
            key = f"lag{3 * slots + 2}_writes{nw}"
            case = report["cases"].setdefault(key, dict(sha256=hashlib.sha256(tokens.numpy().tobytes()).hexdigest()))
            case[name] = dict(errors=int((guess != answers[:, 0]).sum()), old_value=int((guess == answers[:, 1]).sum()))
            print(name, key, case[name], flush=True)
    _atomic_write_json(root / "delay_probe.json", report)


if __name__ == "__main__":
    main()
