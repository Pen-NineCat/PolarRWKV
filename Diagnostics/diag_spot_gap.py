"""Paired seed-0 L4 diagnostics. Only internal_val targets are scored."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from Benchmarks.ByteLM import BYTE_OFFSET
from PolarRWKV.v1.model import PolarRWKV7LM

from .diag_graded import L4_RUN, validation_windows

SPOT_DIR = L4_RUN.parent / "rwkv7-l4-spot-k34-v1/units_rwkv7_spot_L4_s5000"
CHECKPOINTS = {
    "T4": L4_RUN / "units_rwkv7_global_T4_sq_L4_s5000/seed0_mstep_global_T4_sq.pt",
    "K4": SPOT_DIR / "seed0_spot_K4_pot5_binary4.pt",
    "K3": SPOT_DIR / "seed0_spot_K3_pot5_binary4.pt",
}
TEMPS = (0.8, 0.9, 0.95, 0.975, 1.0, 1.025, 1.05, 1.1, 1.2)


def configure():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def load_model(name, device):
    path = CHECKPOINTS[name]
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if (ckpt["seed"], ckpt["best_step"]) != (0, 5000):
        raise ValueError(f"Unexpected checkpoint: {path}")
    cfg = {k: v for k, v in ckpt["config"].items() if k != "name"}
    model = PolarRWKV7LM(**cfg, seed=0, n_layers=4, width=128, heads=4, ff_width=256).to(device)
    model.load_state_dict(ckpt["best_model"])
    return model.eval().requires_grad_(False)


def inputs_info():
    return {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in CHECKPOINTS.items()}


@torch.no_grad()
def score(model, data, device):
    rows = []
    for start in range(0, len(data.inputs), 64):
        sl = slice(start, start + 64)
        mask = data.target_mask[sl].to(device)
        logits = model(data.inputs[sl].to(device), data.valid_mask[sl].to(device))[0][mask]
        y = data.targets[sl].to(device)[mask]
        pred = logits.argmax(1)
        confidence = logits.softmax(1).amax(1)
        losses = [F.cross_entropy(logits / t, y, reduction="none") for t in TEMPS]
        rows.append(torch.stack([pred.eq(y), confidence, *losses], dim=1))
    mat = torch.cat(rows).cpu().numpy().astype(np.float64)
    return {"ok": mat[:, 0].astype(bool), "conf": mat[:, 1], "grid": mat[:, 2:],
            "nll": mat[:, 2 + TEMPS.index(1.)]}


def book_indices(data):
    windows = np.repeat(np.arange(len(data.work_names)), data.work_window_counts)
    return np.repeat(windows, data.target_mask.sum(1).numpy())


def categories(data):
    mask = data.target_mask
    x = data.inputs[mask].numpy() - BYTE_OFFSET
    y = data.targets[mask].numpy() - BYTE_OFFSET
    def letter(c):
        return ((65 <= c) & (c <= 90)) | ((97 <= c) & (c <= 122))
    kind = np.select(
        [letter(y) & letter(x), letter(y), y == 32, np.isin(y, [9, 10, 13]),
         (48 <= y) & (y <= 57), (y >= 128) | (y < 0)],
        ["inside_word", "word_start", "space", "line_or_tab", "digit", "other_or_eos"],
        default="punctuation",
    )
    positions = mask.nonzero()[:, 1].numpy()
    pos = np.select([positions < 32, positions < 48], ["first_window", "32-47"], default="48-63")
    return kind, pos


def paired_blocks(diff, books, block_size=4096, draws=2000):
    """Paired non-overlapping block bootstrap, resampling separately within each book."""
    rng = np.random.default_rng(0)
    sums = np.zeros((draws, diff.shape[1] + 1))
    for book in np.unique(books):
        part = diff[books == book]
        starts = np.arange(0, len(part), block_size)
        counts = np.diff(np.append(starts, len(part)))
        blocks = np.column_stack((np.add.reduceat(part, starts, axis=0), counts))
        indices = rng.integers(len(blocks), size=(draws, len(blocks)))
        sums += blocks[indices].sum(axis=1)
    return np.percentile(sums[:, :-1] / sums[:, -1:], [2.5, 97.5], axis=0).T.tolist()


def crossfit_temperature(scores, books):
    chosen, total = [], 0.
    for b in np.unique(books):
        test = books == b
        idx = scores["grid"][~test].mean(0).argmin()
        chosen.append(TEMPS[idx])
        total += scores["grid"][test, idx].sum()
    return {"temperatures": chosen, "nll": total / len(books)}


def compare(ref, alt, books, names, kind, pos):
    won = ~ref["ok"] & alt["ok"]
    lost = ref["ok"] & ~alt["ok"]
    dn = alt["nll"] - ref["nll"]
    n = len(dn)

    def split(sel):
        m = int(sel.sum())
        gain, drop = int(won[sel].sum()), int(lost[sel].sum())
        return {"n": m, "gain": gain, "drop": drop,
                "delta_pp": 100 * (gain - drop) / m if m else None,
                "delta_nll": dn[sel].mean() if m else None,
                "contribution": dn[sel].sum() / n}

    def groups(labels):
        return {str(k): split(labels == k) for k in np.unique(labels)}

    confidence = (ref["conf"] + alt["conf"]) * 0.5
    return {
        "all": split(np.ones(n, dtype=bool)),
        "ci95_pp_nll": paired_blocks(np.column_stack(((won * 1. - lost) * 100, dn)), books),
        "book": {name: split(books == i) for i, name in enumerate(names)},
        "book_target": {name: {str(k): split((books == i) & (kind == k)) for k in np.unique(kind)}
                        for i, name in enumerate(names)},
        "target": groups(kind), "context": groups(pos),
        "both_correct": split(ref["ok"] & alt["ok"]),
        "both_wrong": split(~ref["ok"] & ~alt["ok"]),
        "lost": split(lost), "gained": split(won),
        "mean_confidence": groups(np.digitize(confidence, [0.25, 0.5, 0.75, 0.9])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    configure()
    data = validation_windows()
    books = book_indices(data)
    kind, pos = categories(data)
    report = {"sha256": inputs_info(), "books": data.work_names, "models": {}, "paired": {}}
    scores = {}
    for name in CHECKPOINTS:
        s = score(load_model(name, args.device), data, args.device)
        scores[name] = s
        report["models"][name] = {
            "nll": s["nll"].mean(), "accuracy": s["ok"].mean(), "confidence": s["conf"].mean(),
            "crossfit": crossfit_temperature(s, books),
        }
    for a, b in (("T4", "K4"), ("T4", "K3"), ("K3", "K4")):
        report["paired"][b + "-" + a] = compare(scores[a], scores[b], books, data.work_names, kind, pos)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
