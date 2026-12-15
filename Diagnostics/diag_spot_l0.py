"""Paired L0 intervention checks on internal_val, with optional frozen residual probes."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import diag_spot_probes as probes
from .diag_graded import SITES, validation_windows
from .diag_spot_gap import CHECKPOINTS, SPOT_DIR, book_indices, categories, configure, load_model, paired_blocks
from .diag_spot_spacing import evaluate, metrics
from Experiments.train_lm import GradedAudit
from Experiments.train_spot_l0 import load_checkpoint
from PolarRWKV.v1.quantizer import PolarSpikeQuantizer


def score_with_cost(model, data, device):
    """Count each module separately before pooling layers with different codebooks."""
    counts = {}

    def counter(name):
        def hook(module, args, output):
            mag = output[0].abs()
            valid = args[1].reshape(*mag.shape[:2], *([1] * (mag.ndim - 2)))
            # The only two-term magnitudes in these arms are 3 and 9.
            counts[name] += torch.stack([
                torch.count_nonzero((mag > 0) & valid),
                torch.count_nonzero(((mag == 3) | (mag == 9)) & valid),
            ])
        return hook

    with ExitStack() as stack:
        for name, q in model.named_modules():
            if isinstance(q, PolarSpikeQuantizer):
                counts[name] = torch.zeros(2, dtype=torch.int64, device=device)
                stack.callback(q.register_forward_hook(counter(name)).remove)
        rows = evaluate(model, data, device)

    tokens = int(data.valid_mask.sum())
    audit, l0, active, den = GradedAudit(), {}, {}, {}
    for name, counts_q in counts.items():
        nz, double = counts_q.tolist()
        key = SITES[name.split(".")[-1]]
        slots = tokens * (model.ff_width if key == "f2" else model.width)
        den[key] = den.get(key, 0) + slots
        active[key] = active.get(key, 0) + nz
        audit.add(key, {"double_cnt": double})
        if name.startswith("blocks.0.") and key in ("f1", "f2"):
            l0[key] = {"active_frac": nz / slots, "double_frac": double / slots,
                       "shift_add_per_slot": (nz + double) / slots}
    sites = {k: {"active_frac": v / den[k]} for k, v in active.items()}
    graded = audit.finish(model, sites, den)["graded"]
    return rows, {"graded": graded, "L0": l0}


def paired(ref, alt, books, names, kind):
    delta = alt - ref
    ok = delta[:, 2]
    cols = np.column_stack((100 * ok, delta[:, 0], delta[:, 1], delta[:, 0] - delta[:, 1]))

    def split(sel):
        d = ok[sel]
        return {"n": len(d), "gain": int((d > 0).sum()), "drop": int((d < 0).sum()),
                "net": int(d.sum()), "delta_nll": float(delta[sel, 0].mean()),
                "delta_conditional": float(delta[sel, 1].mean())}

    by_book = {}
    for i, name in enumerate(names):
        mask = books == i
        by_book[name] = {"all": split(mask)}
        for label in np.unique(kind[mask]):
            by_book[name][str(label)] = split(mask & (kind == label))
    return {"all": split(slice(None)), "book": by_book,
            "delta_pp_nll_cond_merged": cols.mean(0).tolist(),
            "ci95_pp_nll_cond_merged": paired_blocks(cols, books)}


def recovery(t4, k4, alt, books, names):
    """Partition the net change vs K4 by whether T4 and K4 got that byte right."""
    t, k, a = (x[:, 2].astype(bool) for x in (t4, k4, alt))
    def split(sel):
        return {"recover_T4_only": int((sel & t & ~k & a).sum()),
                "lose_K4_only": int((sel & ~t & k & ~a).sum()),
                "gain_both_wrong": int((sel & ~t & ~k & a).sum()),
                "lose_both_right": int((sel & t & k & ~a).sum())}
    return {"all": split(True), **{name: split(books == i) for i, name in enumerate(names)}}


def frozen_probes(models, data, books, device, sample_seed):
    train = probes.training_windows(sample_seed)
    results, scores, by_book = {}, {}, {}
    kind = categories(data)[0]
    for label, model in models.items():
        # Keep the previous 13-head fit unchanged. Report only residual taps before D.
        thresholds = [models["T4"].deep_quant.theta, (models["K4"] if label == "T4" else model).deep_quant.theta]
        with ExitStack() as stack:
            ext = probes.Residuals(model, thresholds, stack)
            heads = probes.fit_heads(ext, train, device)
            values = probes.evaluate(ext, data, heads, device)
        results[label] = {k: row.mean(0, dtype=np.float64).tolist() for k, row in zip(probes.TAPS, values)}
        scores[label] = values[1:3, :, 0].copy()  # L0.WKV and L0.FFN
        by_book[label] = {}
        for i, name in enumerate(data.work_names):
            sel = books == i
            subsets = {"all": sel, "inside_word": sel & (kind == "inside_word"), "space": sel & (kind == "space")}
            by_book[label][name] = {k: scores[label][:, m].sum(1, dtype=np.int64).tolist()
                                    for k, m in subsets.items()}
        del values
    changes = {}
    for arm in ("f1", "f2"):
        before, after = (scores[arm] - scores["K4"]).astype(np.float64) * 100
        changes[arm] = paired_blocks(np.column_stack((before, after, after - before)), books)
    return {"sample_seed": sample_seed, "n_train": train[1].numel(), "acc_nll_cond": results,
            "L0_correct_before_after": by_book,
            "vs_K4_ci95_L0_before_after_gain_pp": changes}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(run_dir: Path, device, sample_seeds=()):
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    base = json.loads((SPOT_DIR.parent / "summary_rwkv7_spot_L4_s5000_seeds0.json").read_text(encoding="utf-8"))
    protocol = summary["protocol"]
    if (protocol["seed"], protocol["steps"], protocol["val_windows"], protocol["eval_test"]) != (0, 5000, 0, False):
        raise ValueError("Expected a full seed 0 ablation without test evaluation")
    for key in ("lr", "batch_size", "calib_windows", "eval_every", "rate_lambda"):
        if protocol[key] != base[key]:
            raise ValueError(f"K4 mismatch: {key}")
    for file, digest in protocol["code_sha256"].items():
        if sha256(Path(__file__).with_name(file)) != digest or base["code_sha256"].get(file, digest) != digest:
            raise ValueError(f"Source mismatch: {file}")
    if [r["site"] for r in summary["results"]] != ["f1", "f2"]:
        raise ValueError("Both completed ablations are required")
    models = {k: load_model(k, device) for k in ("T4", "K4")}
    digests = {k: sha256(CHECKPOINTS[k]) for k in models}
    archived = next(row for row in base["results"] if row["name"] == protocol["base"])
    expected = {"K4": archived}
    for rec in summary["results"]:
        site = rec["site"]
        path = run_dir / rec["checkpoint"]
        digests[site] = sha256(path)
        if digests[site] != rec["sha256"]:
            raise ValueError(f"Checkpoint mismatch: {site}")
        models[site] = load_checkpoint(path, device)
        expected[site] = rec

    data = validation_windows()
    books, kind = book_indices(data), categories(data)[0]
    report = {"n_val": len(books), "sha256": digests, "models": {}, "paired": {}}
    scores = {}
    for label, model in models.items():
        rows, cost = score_with_cost(model, data, device)
        scores[label] = rows
        report["models"][label] = values = {**metrics(rows), **cost}
        if label in expected:
            rec = expected[label]
            best = min(rec["history"], key=lambda r: r["val_nll"])
            if (best["step"] != rec["best_step"] or values["accuracy"] != best["val_acc"]
                    or abs(values["nll"] - best["val_nll"]) > 1e-7):
                raise ValueError(f"Validation mismatch: {label}")
    # The archive ran with details=True. Hard thresholds can flip at FP32 roundoff.
    for key, value in archived["val"]["graded"].items():
        if abs(report["models"]["K4"]["graded"][key] - value) > 1e-7:
            raise ValueError(f"K4 cost mismatch: {key}")
    for a, b in (("T4", "K4"), ("K4", "f1"), ("K4", "f2"), ("f1", "f2"), ("T4", "f1"), ("T4", "f2")):
        report["paired"][b + "-" + a] = paired(scores[a], scores[b], books, data.work_names, kind)
    report["recovery"] = {site: recovery(scores["T4"], scores["K4"], scores[site], books, data.work_names)
                          for site in ("f1", "f2")}
    report["probes"] = [frozen_probes(models, data, books, device, seed) for seed in sample_seeds]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--sample-seed", type=int, nargs="+", default=(), help="Refit probes per training sample")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    configure()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = run(args.run_dir, args.device, args.sample_seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
