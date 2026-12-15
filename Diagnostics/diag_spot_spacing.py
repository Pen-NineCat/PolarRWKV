"""Separate space vs LF selection from all other byte predictions. No refitting."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from torch.nn import functional as F

from Benchmarks.ByteLM import BYTE_OFFSET

from .diag_graded import validation_windows
from .diag_spot_gap import CHECKPOINTS, book_indices, configure, inputs_info, load_model, paired_blocks

SPACE, LF = BYTE_OFFSET + 32, BYTE_OFFSET + 10


def spacing_rows(logits, targets):
    """NLL = collapsed-alphabet NLL + conditional NLL(SP vs LF) on separators."""
    pred = logits.argmax(-1)
    nll = F.cross_entropy(logits, targets, reduction="none")
    merged = logits.clone()
    merged[:, SPACE] = torch.logaddexp(logits[:, SPACE], logits[:, LF])
    merged[:, LF] = -torch.inf
    labels = torch.where(targets == LF, SPACE, targets)
    coarse = F.cross_entropy(merged, labels, reduction="none")
    # For all non-separators the two losses are exactly equal by construction.
    conditional = torch.where(labels == SPACE, nll - coarse, 0.)
    return torch.stack([nll, conditional, pred == targets, merged.argmax(-1) == labels,
                        pred == SPACE, pred == LF], dim=1)


@torch.no_grad()
def evaluate(model, data, device, cut=0):
    chunks = []
    for start in range(0, len(data.inputs), 64):
        idx = (slice(start, start + 64), slice(cut, None))
        scored = data.target_mask[idx].to(device)
        logits = model(data.inputs[idx].to(device), data.valid_mask[idx].to(device))[0][scored]
        chunks.append(spacing_rows(logits, data.targets[idx].to(device)[scored]))
    return torch.cat(chunks).cpu().numpy().astype(np.float64)


def metrics(rows):
    nll, cond, ok, merged, space, lf = rows.mean(0)
    return dict(nll=nll, conditional=cond, merged_nll=nll-cond, accuracy=ok, merged_acc=merged,
                pred_space=space, pred_lf=lf)


def contrast(a, b, books):
    diff = b - a
    original = np.column_stack([diff[:, 2] * 100, diff[:, 0]])
    merged = np.column_stack([diff[:, 3] * 100, diff[:, 0] - diff[:, 1]])
    return {"delta_pp_nll": original.mean(0).tolist(), "merged_pp_nll": merged.mean(0).tolist(),
            "merged_ci": paired_blocks(merged, books)}


def context_groups(data):
    pos = torch.arange(data.inputs.shape[1]).expand_as(data.inputs)
    last = torch.where(data.inputs == LF, pos, -1).cummax(1).values
    gap = torch.where(last >= 0, pos - last, -1)[data.target_mask].numpy()
    return np.select([gap < 0, gap == 0, gap < 32, gap < 55],
                     ["no_LF", "just_LF", "1-31", "32-54"], default="55+")


def run(device):
    data = validation_windows()
    books = book_indices(data)
    y = data.targets[data.target_mask].numpy()
    has_prefix = data.target_mask.nonzero()[:, 1].numpy() >= 32
    distance = context_groups(data)
    report = {"sha256": inputs_info(), "models": {}, "vs_T4": {}}
    for name in CHECKPOINTS:
        model = load_model(name, device)
        full = evaluate(model, data, device)
        reset = evaluate(model, data, device, cut=32)
        if len(reset) != has_prefix.sum():
            raise ValueError("The shortened inputs must score the identical targets")
        if name == "T4":
            ref, ref_reset = full, reset
        report["models"][name] = {
            "all": metrics(full), "LF": metrics(full[y == LF]), "space": metrics(full[y == SPACE]),
            "with_prefix": metrics(full[has_prefix]), "reset": metrics(reset),
        }
        if name == "T4":
            continue
        record = {
            "all": contrast(ref, full, books),
            "with_prefix": contrast(ref[has_prefix], full[has_prefix], books[has_prefix]),
            "reset": contrast(ref_reset, reset, books[has_prefix]),
        }
        support = (full - ref)[has_prefix] - (reset - ref_reset)
        record["prefix_interaction_ci_pp_nll"] = paired_blocks(
            np.column_stack([support[:, 2]*100, support[:, 0]]), books[has_prefix]
        )
        for attr, labels in (("book", np.array(data.work_names)[books]), ("last_LF", distance)):
            record[attr] = {}
            for label in np.unique(labels):
                sel = labels == label
                diff = full[sel] - ref[sel]
                record[attr][str(label)] = {
                    "n": int(sel.sum()), "lf": int((y[sel] == LF).sum()),
                    "delta_pp": diff[:, 2].mean()*100, "merged_delta_pp": diff[:, 3].mean()*100,
                    "delta_nll": diff[:, 0].mean(), "conditional": diff[:, 1].mean(),
                    "conditional_contribution": diff[:, 1].sum()/len(y),
                }
        report["vs_T4"][name] = record
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    configure()
    print(json.dumps(run(args.device), indent=2, allow_nan=False))
