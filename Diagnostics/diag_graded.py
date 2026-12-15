"""Read-only graded payload audits of the seed-0 byte LMs on internal_val."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import torch

from Benchmarks.ByteLM import ByteLMSplit, encode_document_windows
from Benchmarks.Paths import RESULTS_DIR
from Experiments.train_lm import evaluate_rwkv
from Experiments.train_lm_long import (
    CORPUS_SPECS, DEFAULT_DATA_DIR, EOS_ID, build_non_overlapping_blocks,
    compute_long_lm_ac_per_syn, encode_text_ids, strip_gutenberg,
)
from PolarRWKV.v1.model import PolarRWKV7LM
from PolarRWKV.v1.quantizer import PolarSpikeQuantizer

RUN = RESULTS_DIR / "rwkv7-long-lm-L8-d256-ctx256"
SUMMARY = RUN / "summary_long_lm_2arm_L8_d256_ctx256_s5000_seeds0.json"
CHECKPOINT = RUN / "checkpoints/seed0_rwkv7_L8_d256_T4_sq_goose.pt"
L4_RUN = RUN.parent / "rwkv7-l4-global-T4-sq"
SITES = {
    "embed_quant": "E", "deep_quant": "D", "in_quant": "in",
    "r_quant": "r", "k_quant": "k", "v_quant": "v", "o_quant": "o",
    "ffn_in_quant": "f1", "ffn_mid_quant": "f2",
}


def validation_books() -> list[tuple[str, str]]:
    """Use the archived windowing, reading only the three validation books."""
    manifest = json.loads((DEFAULT_DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    hashes = {w["work_id"]: w["body_sha256"] for w in manifest["works"]}
    docs = []
    for split, work, _, _ in CORPUS_SPECS:
        if split != "internal_val":
            continue
        path = DEFAULT_DATA_DIR / "raw" / f"{work}.txt"
        body = strip_gutenberg(path.read_text(encoding="utf-8", errors="replace"))
        if hashlib.sha256(body.encode()).hexdigest() != hashes[work]:
            raise ValueError(f"Corpus hash mismatch for {work}")
        docs.append((work, body))
    return docs


def validation_inputs() -> torch.Tensor:
    docs = [(work, torch.tensor(encode_text_ids(body) + [EOS_ID])) for work, body in validation_books()]
    return build_non_overlapping_blocks(docs, 256)[0]


def payload_counts(codes: torch.Tensor, squared: bool) -> torch.Tensor:
    """Absolute payload histogram. Only valid on unpadded T=4 quantizer outputs."""
    levels = (0, 1, 4, 9, 16) if squared else (0, 1, 2, 3, 4)
    mag = codes.abs()
    return torch.stack([torch.count_nonzero(mag == level) for level in levels])


def metrics(hist: list[int]) -> dict:
    """Bins index the underlying threshold count c=0..4, even for c² payloads."""
    total = sum(hist)
    nonzero = total - hist[0]
    double = hist[3]  # 3 = 2 + 1 or 9 = 8 + 1
    return {
        "spike_count_mean": sum(i * n for i, n in enumerate(hist)) / total,
        "active_frac": nonzero / total,
        "double_frac": double / total,
        "shift_add_per_slot": (nonzero + double) / total,
    }


def summarize(model: PolarRWKV7LM, counts: dict, tokens: int) -> dict:
    hist = {key: value.tolist() for key, value in counts.items()}
    if set(hist) != set(SITES.values()):
        raise ValueError("Incomplete set of quantizers")
    for site, bins in hist.items():
        width = model.ff_width if site == "f2" else model.width
        layers = 1 if site in ("E", "D") else model.n_layers
        if sum(bins) != tokens * width * layers:
            raise ValueError(f"Unexpected payload or slot count at {site}")
    sites = {key: metrics(bins) for key, bins in hist.items()}
    # Reuse exactly the archive's synapse weights for each rate, then take ratios.
    weighted = {
        field: compute_long_lm_ac_per_syn(model, {
            key: {"spike_count_mean": values[field]} for key, values in sites.items()
        })
        for field in next(iter(sites.values()))
    }
    raw = metrics([sum(col) for col in zip(*hist.values())])
    for row in [*sites.values(), weighted, raw]:
        active = row["active_frac"]
        row["zero_frac"] = 1 - active
        row["single_given_active"] = 1 - row["double_frac"] / active if active else None
    return {"tokens": tokens, "weighted": weighted, "raw": raw, "sites": sites, "count_hist": hist}


@torch.no_grad()
def audit(device: torch.device) -> dict:
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    rec = next(r for r in summary["results"] if r["name"] == "rwkv7:L8_d256_T4_sq_goose")
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if any(ckpt[k] != rec[k] for k in ("config", "seed", "best_step")):
        raise ValueError("Checkpoint metadata does not match summary")
    model = PolarRWKV7LM(
        **{k: v for k, v in rec["config"].items() if k != "name"},
        **{k: rec[k] for k in ("n_layers", "width", "heads", "ff_width", "vocab_size", "seed")},
    ).to(device)
    model.load_state_dict(ckpt["best_model"])
    model.eval()
    x = validation_inputs()
    if x.numel() != rec["val_ctx"]["n_tokens"]:
        raise ValueError("Validation window count mismatch")
    counts = defaultdict(lambda: torch.zeros(5, dtype=torch.int64, device=device))

    def hook_for(site):
        def collect(module, args, output):
            counts[site] += payload_counts(output[0], module.mode == "binary_sq")
        return collect

    result = {"checkpoint_sha256": hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
              "summary_sha256": hashlib.sha256(SUMMARY.read_bytes()).hexdigest()}
    with ExitStack() as stack:
        for name, module in model.named_modules():
            if isinstance(module, PolarSpikeQuantizer):
                if module.steps != 4 or module.mode not in ("binary", "binary_sq", "signed"):
                    raise ValueError(f"Expected T=4 baseline at {name}")
                site = SITES[name.split(".")[-1]]
                stack.callback(module.register_forward_hook(hook_for(site)).remove)
        for i, batch in enumerate(x.split(32), start=1):
            ids = batch.to(device)
            # Match evaluate_blocks, including its diagnostic path for the first four batches.
            model(ids, torch.ones_like(ids, dtype=torch.bool), details=(i <= 4), all_valid=True)
            if i == 4:
                prefix = summarize(model, counts, i * ids.numel())
                ref = rec["val_ctx"]
                prefix["max_archive_diff"] = max(
                    abs(prefix["sites"][site][key] - values[key])
                    for site, values in ref["sites"].items()
                    for key in ("active_frac", "spike_count_mean")
                )
                prefix["ac_archive_diff"] = abs(prefix["weighted"]["spike_count_mean"] - ref["ac_per_syn"])
                result["first_4_batches"] = prefix
    result["internal_val"] = summarize(model, counts, x.numel())
    return result


def validation_windows() -> ByteLMSplit:
    books = validation_books()
    windows = [encode_document_windows(body.encode()) for _, body in books]
    return ByteLMSplit(
        "internal_val", *(torch.cat(col) for col in zip(*windows)),
        work_names=tuple(work for work, _ in books),
        work_window_counts=tuple(len(w[0]) for w in windows),
    )


@torch.no_grad()
def audit_l4(device: torch.device) -> dict:
    """Re-evaluate only the internal split with the same aggregation as the new arms."""
    path = L4_RUN / "units_rwkv7_global_T4_sq_L4_s5000/seed0_mstep_global_T4_sq.pt"
    summary = L4_RUN / "summary_rwkv7_global_T4_sq_L4_s5000_seeds0.json"
    rec = json.loads(summary.read_text(encoding="utf-8"))["results"][0]
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if any(ckpt[k] != rec[k] for k in ("config", "seed", "best_step")):
        raise ValueError("L4 checkpoint metadata does not match summary")
    model = PolarRWKV7LM(
        **{k: v for k, v in rec["config"].items() if k != "name"},
        **{k: rec[k] for k in ("n_layers", "width", "heads", "ff_width", "seed")},
    ).to(device)
    model.load_state_dict(ckpt["best_model"])
    result = evaluate_rwkv(model, validation_windows(), device)
    if result["n_targets"] != rec["val"]["n_targets"]:
        raise ValueError("L4 validation target count mismatch")
    return {
        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "summary_sha256": hashlib.sha256(summary.read_bytes()).hexdigest(),
        "archive_val_nll_diff": result["nll"] - rec["val"]["nll"],
        "internal_val": result,
    }


@torch.no_grad()
def audit_spot_l4(path: Path, device: torch.device) -> dict:
    """Record magnitudes before projections. Count valid contexts, not just prediction targets."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    if cfg["mode"] != "spot":
        raise ValueError("Expected an L4 SPoT checkpoint")
    model = PolarRWKV7LM(
        **{k: v for k, v in cfg.items() if k != "name"},
        n_layers=4, width=128, heads=4, ff_width=256, seed=ckpt["seed"],
    ).to(device)
    model.load_state_dict(ckpt["best_model"])
    model.eval()
    data = validation_windows()
    counts, levels = {}, {}

    def hook_for(key):
        def collect(module, args, output):
            codes = output[0].abs()
            valid = args[1].view(*args[1].shape, *([1] * (codes.ndim - 2)))
            counts[key] += torch.stack([torch.count_nonzero((codes == m) & valid) for m in levels[key]])
        return collect

    with ExitStack() as stack:
        for name, q in model.named_modules():
            if not isinstance(q, PolarSpikeQuantizer):
                continue
            key = SITES[name.split(".")[-1]]
            levels[key] = list(range(q.steps + 1)) if q.mode == "binary" else [0] + [2**i for i in range(q.steps)]
            counts[key] = torch.zeros(len(levels[key]), device=device, dtype=torch.int64)
            stack.callback(q.register_forward_hook(hook_for(key)).remove)
        for ids, mask in zip(data.inputs.split(64), data.valid_mask.split(64)):
            model(ids.to(device), mask.to(device))

    tokens = int(data.valid_mask.sum())
    sites = {}
    for key, counter in counts.items():
        hist = counter.tolist()
        width = model.ff_width if key == "f2" else model.width
        total = tokens * width * (1 if key in ("E", "D") else model.n_layers)
        if sum(hist) != total:
            raise ValueError(f"Missing or unexpected payloads at {key}")
        nz = total - hist[0]
        sites[key] = {
            "hist": dict(zip(levels[key], hist)), "active_frac": nz / total,
            "top_given_active": hist[-1] / nz if nz else None,
        }
    return {"name": cfg["name"], "best_step": ckpt["best_step"], "valid_tokens": tokens,
            "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "sites": sites}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--baseline", choices=("l4", "l8"), default="l8")
    group.add_argument("--spot-l4", type=Path, help="L4 SPoT checkpoint for magnitude histograms")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    if args.spot_l4:
        result = audit_spot_l4(args.spot_l4, device)
    else:
        result = audit_l4(device) if args.baseline == "l4" else audit(device)
    print(json.dumps(result, indent=2))
