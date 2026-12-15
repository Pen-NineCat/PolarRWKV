"""Single-site L0 FFN ablations against the archived L4 K4 run. Validation only."""

from __future__ import annotations

import argparse
import hashlib
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from Diagnostics.diag_spot_gap import configure
from PolarRWKV.v1.model import PolarRWKV7LM
from PolarRWKV.v1.quantizer import (
    ACTIVE_TARGET, PolarSpikeQuantizer, _MIN_INIT_THETA,
    binary_spike, multi_binary_spike, multi_signed_event, multi_signed_spike,
)

from .train_lm import (
    BATCH_SIZE, CALIB_WINDOWS, DEFAULT_DATA_DIR, _atomic_write_json, evaluate_rwkv,
    make_rwkv_optimizer, prepare_corpus, spot_configs,
)

SITES = {"f1": ("ffn_in_quant", "signed"), "f2": ("ffn_mid_quant", "binary_sq")}


class FirstEventT4(PolarSpikeQuantizer):
    """Original four-level payload with the K4 first-crossing objective, scalar FFN only."""

    def __init__(self, mode: str):
        if mode not in ("signed", "binary_sq"):
            raise ValueError(mode)
        super().__init__(mode, steps=4, surrogate="mode_matched", norm="std")
        self.rate_target = ACTIVE_TARGET

    def _fit_theta_scalar(self, all_v, target_rate):
        # 512 windows x 64 tokens x at most 256 channels, below the quantile size limit.
        return torch.quantile(all_v, 1 - target_rate).clamp_min(_MIN_INIT_THETA).item()

    def forward(self, x, valid_mask, *, diagnostics=False, all_valid=False, invalid_mask=None):
        u = self._normalize(x, None) / self.theta
        if not all_valid:
            invalid = ~valid_mask if invalid_mask is None else invalid_mask
            if invalid.ndim == 2:
                invalid = invalid.unsqueeze(-1)
            u = u.masked_fill(invalid, 0.)
        kw = {"surrogate": self.surrogate, "alpha": self.surr_alpha}
        if self.mode == "signed":
            payload = multi_signed_spike(u, steps=4, **kw)
            active = multi_signed_event(u, steps=1, **kw)
        else:
            payload = multi_binary_spike(u, steps=4, squared=True, **kw)
            active = binary_spike(u, **kw)
        stats = None
        if diagnostics:
            stats = self._collect_stats(payload, active, u, valid_mask)
            stats["steps"] = 1.0
        return payload, active, stats


def build_model(site: str, seed: int = 0) -> PolarRWKV7LM:
    attr, mode = SITES[site]
    cfg = next(c for c in spot_configs() if c["default_steps"] == 4)
    model = PolarRWKV7LM(**{k: v for k, v in cfg.items() if k != "name"},
                        seed=seed, n_layers=4, width=128, heads=4, ff_width=256)
    block = model.blocks[0]
    quant = FirstEventT4(mode)
    quant.load_state_dict(getattr(block, attr).state_dict())
    setattr(block, attr, quant)
    setattr(block, site + "_mode", mode)
    return model


def load_checkpoint(path: Path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(ckpt["site"], ckpt["seed"]).to(device)
    model.load_state_dict(ckpt["best_model"])
    return model.eval().requires_grad_(False)


def run_site(site, data, device, output, protocol):
    # Keep the original K4 train_lm.py (and its archived hash) unchanged.
    start = time.perf_counter()
    seed = protocol["seed"]
    model = build_model(site, seed).to(device)
    model.calibrate(data.train, max_windows=CALIB_WINDOWS)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if params != 634709:
        raise ValueError(f"Unexpected parameter count: {params}")
    changed = getattr(model.blocks[0], SITES[site][0])
    theta_start = changed.theta.item()
    lr, steps = protocol["lr"], protocol["steps"]
    opt = make_rwkv_optimizer(model, lr=lr, weight_decay=0.01)
    gen = torch.Generator().manual_seed(seed * 10007 + 1337)
    warmup = min(300, max(1, steps // 6))
    history = []
    best = math.inf
    checkpoint = output / f"seed{seed}_L0_{site}.pt"
    for step in range(1, steps + 1):
        model.train()
        if step <= warmup:
            cur_lr = lr * (step / warmup)
        else:
            progress = (step - warmup) / (steps - warmup)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for group in opt.param_groups:
            group["lr"] = cur_lr
        train = data.train
        idx = torch.randint(0, len(train.inputs), (BATCH_SIZE,), generator=gen)
        ids, y, valid, scored = [x[idx].to(device) for x in
                                 (train.inputs, train.targets, train.valid_mask, train.target_mask)]
        opt.zero_grad(set_to_none=True)
        logits, rl = model(ids, valid)
        ce = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").reshape_as(y)[scored].mean()
        (ce + protocol["rate_lambda"] * rl).backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step % protocol["eval_every"] and step != steps:
            continue
        val = evaluate_rwkv(model, data.internal_val, device, max_windows=protocol["val_windows"],
                            collect_details=False)
        row = {"step": step, "val_nll": val["nll"], "val_acc": val["acc"], "train_batch_nll": ce.item(),
               "grad_norm": norm.item(), "theta": changed.theta.item()}
        history.append(row)
        if not math.isfinite(val["nll"]):
            raise ValueError(f"Nonfinite validation NLL at step {step}")
        if val["nll"] < best:
            best, best_step = val["nll"], step
            tmp = checkpoint.with_suffix(".tmp")
            torch.save({"seed": seed, "site": site, "best_step": step, "protocol": protocol,
                        "best_model": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, tmp)
            tmp.replace(checkpoint)
        _atomic_write_json(output / f"{site}_history.json", history)
        print(f"L0 {site} step={step} val_nll={val['nll']:.6f} acc={100*val['acc']:.4f}% "
              f"elapsed={time.perf_counter()-start:.1f}s", flush=True)
    return {"site": site, "mode": changed.mode, "theta_start": theta_start, "params": params,
            "history": history, "best_step": best_step, "checkpoint": checkpoint.name,
            "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    configure()
    cache = DEFAULT_DATA_DIR / "e1_windows_test0.pt"
    if not cache.is_file():
        raise FileNotFoundError(cache)
    data = prepare_corpus(DEFAULT_DATA_DIR, load_test=False)
    repo_root = Path(__file__).resolve().parents[1]
    files = ("Experiments/train_lm.py", "Experiments/train_spot_l0.py", "Diagnostics/diag_spot_gap.py")
    protocol = {
        "base": "spot:K4_pot5_binary4", "version": 1, "seed": 0, "device": args.device,
        "steps": 8 if args.smoke else 5000, "eval_every": 4 if args.smoke else 1000,
        "val_windows": 64 if args.smoke else 0, "batch_size": BATCH_SIZE, "calib_windows": CALIB_WINDOWS,
        "lr": 0.002, "rate_lambda": 0.5, "active_target": ACTIVE_TARGET, "eval_test": False,
        "cache_sha256": hashlib.sha256(cache.read_bytes()).hexdigest(),
        "code_sha256": {f: hashlib.sha256((repo_root / f).read_bytes()).hexdigest() for f in files},
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    _atomic_write_json(args.output_dir / "protocol.json", protocol)
    results = []
    for site in SITES:
        results.append(run_site(site, data, torch.device(args.device), args.output_dir, protocol))
        _atomic_write_json(args.output_dir / "summary.json", {"protocol": protocol, "results": results})


if __name__ == "__main__":
    from Benchmarks.ByteLM import ByteLMSplit, E1Data  # noqa: F401

    main()
