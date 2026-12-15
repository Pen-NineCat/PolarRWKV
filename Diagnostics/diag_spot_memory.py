"""Cross all 16 subsets of four prefix WKV states at the E1 scoring boundary."""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import torch

from .diag_graded import validation_windows
from .diag_spot_gap import configure, inputs_info, load_model, paired_blocks
from .diag_spot_spacing import spacing_rows


def state_batch(state, *, heads=False):
    """Cross layer states, or retain all states except one head at a time."""
    blocks = []
    for i, block in enumerate(state["blocks"]):
        if block["wkv"]["prev_s_in"] is not None:
            raise ValueError("Expected only residual token shifts")
        matrix = block["wkv"]["wkv"]
        masks = torch.arange(-1, 16, device=matrix.device)
        take = (masks >= 0) & ((masks & (1 << i)) != 0)
        def expand(t, keep):
            mask = keep.view(-1, *([1] * t.ndim))
            return (t.unsqueeze(0) * mask).flatten(0, 1)
        if heads:
            # Row 0 intact, then (layer, head) in row-major order. Keep all token shifts.
            keep = masks[:, None] != (4*i + torch.arange(4, device=matrix.device))
            matrices = (matrix.unsqueeze(0) * keep[:, None, :, None, None]).flatten(0, 1)
        else:
            matrices = expand(matrix, take)
        shift = masks >= (-1 if heads else 0)
        blocks.append({
            "tm_prev": expand(block["tm_prev"], shift),
            "cm_prev": expand(block["cm_prev"], shift),
            "wkv": {"wkv": matrices, "prev_s_in": None},
        })
    return {"blocks": blocks}


def decompose(values):
    """Return five additive gains: token shifts first, then mean WKV gains over all orders."""
    parts = [values[1] - values[0]]
    for i in range(4):
        delta = sum(
            (values[1 + (s | (1 << i))] - values[1 + s]) / (4 * math.comb(3, s.bit_count()))
            for s in range(16) if not s & (1 << i)
        )
        parts.append(delta)
    return np.stack(parts)


@torch.no_grad()
def evaluate(model, data, device, batch_size=32, *, heads=False):
    chunks = []
    for start in range(0, len(data.inputs), batch_size):
        sl = slice(start, start + batch_size)
        ids = data.inputs[sl].to(device)
        vm = data.valid_mask[sl].to(device)
        y = data.targets[sl, 32:].to(device)
        score = data.target_mask[sl, 32:].to(device)
        _, _, prefix = model(ids[:, :32], vm[:, :32], return_state=True)
        logits, _ = model(ids[:, 32:].repeat(17, 1), vm[:, 32:].repeat(17, 1),
                          state=state_batch(prefix, heads=heads))
        rows = spacing_rows(logits.flatten(0, 1), y.flatten().repeat(17)).view(17, len(ids), 32, -1)
        # Positive gains are better for all three columns.
        stacked = torch.stack((100 * rows[..., 2], -rows[..., 0], -rows[..., 1]), -1)
        chunks.append((stacked * score[None, :, :, None]).double().sum(2).cpu())
    return torch.cat(chunks, dim=1).numpy()


def run(device, *, heads=False):
    data = validation_windows()
    book = np.repeat(np.arange(len(data.work_names)), data.work_window_counts)
    counts = data.target_mask[:, 32:].sum(1).numpy()
    n = int(counts.sum())
    report = {"sha256": inputs_info(), "n": n, "models": {}}
    names = ["shift", "L0", "L1", "L2", "L3"]
    parts = {}
    for name in ("T4", "K4"):
        results = evaluate(load_model(name, device), data, device, heads=heads)
        means = results.sum(1) / n
        if heads:
            report["models"][name] = {
                "intact": means[0].tolist(),
                "remove_head": {f"L{i//4}.H{i%4}": (means[0] - means[i+1]).tolist() for i in range(16)},
            }
            continue
        parts[name] = decompose(results)
        np.testing.assert_allclose(parts[name].sum(0), results[-1] - results[0], atol=1e-9)
        report["models"][name] = {
            "reset": means[0].tolist(), "intact": means[-1].tolist(),
            "contribution": dict(zip(names, decompose(means).tolist())),
            "remove_one": {f"L{i}": (means[-1] - means[16 - (1 << i)]).tolist() for i in range(4)},
        }
    if heads:
        return report
    report["delta_K4_T4"] = {}
    for label, delta in zip(names, parts["K4"] - parts["T4"]):
        per_target = np.repeat(delta / counts[:, None].clip(min=1), counts, axis=0)
        report["delta_K4_T4"][label] = {
            "mean": (delta.sum(0) / n).tolist(),
            "ci": paired_blocks(per_target, np.repeat(book, counts)),
            "books": {b: (delta[book == i].sum(0) / counts[book == i].sum()).tolist()
                      for i, b in enumerate(data.work_names)},
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--heads", action="store_true")
    args = parser.parse_args()
    configure()
    print(json.dumps(run(args.device, heads=args.heads), indent=2, allow_nan=False))
