"""MultiNLI 1.0 depth-scaling and cross-architecture benchmark for PolarRWKV-7.

Reuses the MultiNLI 1.0 cache and stratified internal fit/val split from
``Benchmarks/MNLI.py`` (382,700 fit / 10,002 internal val; ``vocab_size=25,000``,
``max_len=96``) without opening held-out ``dev_matched`` / ``dev_mismatched`` unless
``--eval-dev`` is passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from Benchmarks.IO import _atomic_write_json, _safe_arm_filename
from Benchmarks.MNLI import BATCH_SIZE, CALIB_ROWS, MNLIData, MNLISplit, load_mnli
from Benchmarks.Paths import MNLI_DIR
from PolarRWKV.v1.model import PolarRWKV7Classifier

from .train_lm import make_rwkv_optimizer

VERSION = "polarrwkv7-mnli-v1"
DEFAULT_MNLI_DIR = MNLI_DIR


def get_mnli_arm_configs(arm_set: str) -> list[dict]:
    base_spike = {
        "mode": "signed",
        "r_mode": "binary",
        "k_mode": "binary",
        "v_mode": "signed",
        "o_mode": "signed",
        "in_mode": "signed",
        "e_mode": "signed",
        "f1_mode": "signed",
        "f2_mode": "binary_sq",
        "deep_mode": "signed",
        "embed_mode": "stateless",
        "use_delta": True,
        "surrogate": "mode_matched",
        "default_steps": 4,
        "depth_scaled_init": True,
    }
    base_cont = {
        "mode": "continuous",
        "embed_mode": "continuous",
        "use_delta": True,
        "surrogate": "atan",
        "default_steps": 1,
        "depth_scaled_init": True,
    }
    if arm_set == "mnli_smoke":
        return [
            {**base_spike, "name": "rwkv7:L2_T4_sq", "n_layers": 2, "use_v_first": False, "use_out_gate": False},
            {**base_spike, "name": "rwkv7:L6_T4_sq_goose", "n_layers": 6, "use_v_first": True, "use_out_gate": True},
        ]
    if arm_set == "mnli_depth_4arm":
        return [
            {**base_spike, "name": "rwkv7:L2_T4_sq", "n_layers": 2, "use_v_first": False, "use_out_gate": False},
            {**base_spike, "name": "rwkv7:L6_T4_sq", "n_layers": 6, "use_v_first": False, "use_out_gate": False},
            {**base_spike, "name": "rwkv7:L6_T4_sq_goose", "n_layers": 6, "use_v_first": True, "use_out_gate": True},
            {**base_cont, "name": "rwkv7:L6_cont_goose", "n_layers": 6, "use_v_first": True, "use_out_gate": True},
        ]
    if arm_set == "mnli_L8_extra":
        return [
            {**base_spike, "name": "rwkv7:L8_T4_sq", "n_layers": 8, "use_v_first": False, "use_out_gate": False},
            {**base_spike, "name": "rwkv7:L8_T4_sq_goose", "n_layers": 8, "use_v_first": True, "use_out_gate": True},
            {**base_cont, "name": "rwkv7:L8_cont_goose", "n_layers": 8, "use_v_first": True, "use_out_gate": True},
        ]
    if arm_set == "mnli_L8_wide_2arm":
        return [
            {**base_spike, "name": "rwkv7:L8_d256_T4_sq_goose", "n_layers": 8, "use_v_first": True, "use_out_gate": True},
            {**base_cont, "name": "rwkv7:L8_d256_cont_goose", "n_layers": 8, "use_v_first": True, "use_out_gate": True},
        ]
    raise ValueError(f"unknown mnli arm_set: {arm_set!r}")


def _trim_batch(
    tok: Tensor, vm: Tensor, sg: Tensor, pm: Tensor, hm: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Trim trailing all-False padding columns (bit-exact for causal trailing-padded sequences)."""
    max_l = int(vm.sum(dim=1).max().item())
    max_l = max(max_l, 1)
    if max_l < tok.shape[1]:
        return tok[:, :max_l], vm[:, :max_l], sg[:, :max_l], pm[:, :max_l], hm[:, :max_l]
    return tok, vm, sg, pm, hm


def compute_mnli_ac_per_syn(model: PolarRWKV7Classifier, sites: dict[str, dict]) -> float | None:
    """Compute exact synapse-weighted AC operations per synapse across all large linear GEMMs."""
    if not sites:
        return None
    d = model.width
    ff = model.ff_width
    L = model.n_layers
    H = model.heads
    dh = d // H
    lora = 16
    syn = {
        "E": d * d if model.embed_out is not None else 0,
        "in": L * (3 * d * d + 2 * d * lora + (d * lora if model.use_out_gate else 0))
        + (max(0, L - 1) * d * lora if model.use_v_first else 0),
        "r": L * H * dh * dh,
        "k": L * H * dh * dh,
        "v": L * H * dh * dh,
        "o": L * d * d,
        "f1": L * d * ff,
        "f2": L * ff * d,
        "D": (3 * d if model.pair_mode else 2 * d) * model.num_classes,
    }
    tot_ac, tot_syn = 0.0, 0.0
    for k, s in syn.items():
        if s <= 0 or k not in sites:
            continue
        tot_ac += s * float(sites[k]["spike_count_mean"])
        tot_syn += s
    return (tot_ac / tot_syn) if tot_syn > 0 else None


@torch.no_grad()
def evaluate_mnli(
    model: PolarRWKV7Classifier,
    split: MNLISplit,
    device: torch.device,
    *,
    batch_size: int = 256,
    max_rows: int = 0,
    collect_details: bool = True,
) -> dict:
    model.eval()
    n = len(split.labels) if max_rows <= 0 else min(len(split.labels), max_rows)
    loss_sum = 0.0
    preds_all: list[Tensor] = []

    site_acc: dict[str, list[float]] = {}
    wkv_acc: dict[int, dict[str, float]] = {}

    def add_site(key: str, d: dict[str, float] | None) -> None:
        if d is None or "events" not in d:
            return
        acc = site_acc.setdefault(key, [0.0, 0.0, 0.0, 0.0, 1.0])
        acc[0] += d["events"]
        acc[1] += d["neg"]
        acc[2] += d["denom"]
        acc[3] += d.get("nz", d["events"])
        acc[4] = d.get("steps", 1.0)

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        tok = split.tokens[s:e].to(device)
        vm = split.valid_mask[s:e].to(device)
        sg = split.seg_ids[s:e].to(device)
        pm = split.prem_mask[s:e].to(device)
        hm = split.hyp_mask[s:e].to(device)
        y = split.labels[s:e].to(device)
        tok, vm, sg, pm, hm = _trim_batch(tok, vm, sg, pm, hm)

        if collect_details:
            logits, _, stats = model(tok, vm, seg_ids=sg, prem_mask=pm, hyp_mask=hm, details=True)
        else:
            logits, _ = model(tok, vm, seg_ids=sg, prem_mask=pm, hyp_mask=hm, details=False)
            stats = None

        loss_sum += float(F.cross_entropy(logits, y, reduction="sum").item())
        preds_all.append(logits.argmax(dim=-1).cpu())

        if collect_details and stats is not None:
            add_site("E", stats["embed"])
            add_site("D", stats["deep"])
            for li, blk in enumerate(stats["blocks"]):
                for sname, sd in blk["sites"].items():
                    add_site(sname, sd)
                w = blk["wkv"]
                if w is not None:
                    wa = wkv_acc.setdefault(li, {"_n": 0.0})
                    wa["_n"] += 1.0
                    for k, v in w.items():
                        if k == "state_abs_max":
                            wa[k] = max(wa.get(k, 0.0), float(v))
                        else:
                            wa[k] = wa.get(k, 0.0) + float(v)

    preds = torch.cat(preds_all, dim=0)
    y_true = split.labels[:n]
    correct = preds == y_true
    ho = split.high_overlap[:n]
    neg = split.neg_asym[:n]

    def _masked_acc(mask: Tensor) -> float:
        cnt = int(mask.sum().item())
        return float(correct[mask].float().mean().item()) if cnt > 0 else 0.0

    out: dict = {
        "n": n,
        "nll": loss_sum / max(n, 1),
        "acc": float(correct.float().mean().item()),
        "acc_entail": _masked_acc(y_true == 0),
        "acc_neutral": _masked_acc(y_true == 1),
        "acc_contra": _masked_acc(y_true == 2),
        "acc_ho": _masked_acc(ho),
        "acc_ho_e": _masked_acc(ho & (y_true == 0)),
        "acc_ho_c": _masked_acc(ho & (y_true == 2)),
        "acc_neg": _masked_acc(neg),
    }

    if collect_details:
        sites = {}
        for k, (ev, ng, den, nz, steps) in site_acc.items():
            d = max(den, 1.0)
            sites[k] = {
                "rate": ev / d,
                "active_frac": nz / d,
                "spike_count_mean": (ev / d) * steps,
                "steps": int(steps),
                "neg_frac": ng / max(ev, 1.0),
            }
        wkv_layers = {}
        for li, wa in sorted(wkv_acc.items()):
            nb = max(wa["_n"], 1.0)
            wkv_layers[f"L{li}"] = {
                k: (v if k == "state_abs_max" else v / nb)
                for k, v in wa.items()
                if k != "_n"
            }
        out["sites"] = sites
        out["ac_per_syn"] = compute_mnli_ac_per_syn(model, sites)
        out["wkv_layers"] = wkv_layers
    return out


def run_mnli_arm(
    cfg: dict,
    data: MNLIData,
    *,
    seed: int,
    width: int,
    heads: int,
    ff_width: int,
    max_steps: int,
    batch_size: int,
    grad_accum: int,
    eval_every: int,
    calib_rows: int,
    lr: float,
    rate_lambda: float,
    eval_dev: bool,
    device: torch.device,
    ckpt_path: Path | None = None,
) -> dict:
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    n_layers = int(cfg["n_layers"])
    model = PolarRWKV7Classifier(
        vocab_size=data.vocab_size,
        num_classes=3,
        num_segments=2,
        n_layers=n_layers,
        width=width,
        heads=heads,
        ff_width=ff_width,
        mode=cfg["mode"],
        r_mode=cfg.get("r_mode"),
        k_mode=cfg.get("k_mode"),
        v_mode=cfg.get("v_mode"),
        o_mode=cfg.get("o_mode"),
        in_mode=cfg.get("in_mode"),
        e_mode=cfg.get("e_mode"),
        f1_mode=cfg.get("f1_mode"),
        f2_mode=cfg.get("f2_mode"),
        deep_mode=cfg.get("deep_mode"),
        embed_mode=cfg["embed_mode"],
        surrogate=cfg.get("surrogate", "mode_matched"),
        use_delta=cfg.get("use_delta", True),
        default_steps=cfg.get("default_steps", 4),
        use_v_first=cfg.get("use_v_first", False),
        use_out_gate=cfg.get("use_out_gate", False),
        depth_scaled_init=cfg.get("depth_scaled_init", True),
        pair_mode=True,
        seed=seed,
    ).to(device)
    model.calibrate_rows(
        data.fit.tokens,
        data.fit.valid_mask,
        seg_ids=data.fit.seg_ids,
        max_rows=min(len(data.fit.labels), calib_rows),
        batch_size=max(1, batch_size // max(1, grad_accum)),
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    backbone_params = n_params - model.token_embedding.weight.numel()

    opt = make_rwkv_optimizer(model, lr=lr, weight_decay=0.01)
    warmup = min(300, max(1, max_steps // 10))
    n_fit = len(data.fit.labels)
    gen = torch.Generator(device="cpu").manual_seed(seed * 10007 + 202601)

    history: list[dict] = []
    best_acc, best_nll, best_step = -1.0, float("inf"), 0
    best_state: dict[str, Tensor] | None = None
    train_loss_last, grad_norm_last = 0.0, 0.0

    eval_bs = 128 if width > 128 else 256
    for step in range(1, max_steps + 1):
        model.train()
        if step <= warmup:
            cur_lr = lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, max_steps - warmup)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        ga = max(1, int(grad_accum))
        if batch_size % ga != 0:
            raise ValueError(f"batch_size ({batch_size}) must be divisible by grad_accum ({ga})")
        mb = batch_size // ga
        idx_all = torch.randint(0, n_fit, (batch_size,), generator=gen)
        opt.zero_grad(set_to_none=True)
        ce_accum = 0.0
        for g_i in range(ga):
            idx = idx_all[g_i * mb : (g_i + 1) * mb]
            tok = data.fit.tokens[idx].to(device)
            vm = data.fit.valid_mask[idx].to(device)
            sg = data.fit.seg_ids[idx].to(device)
            pm = data.fit.prem_mask[idx].to(device)
            hm = data.fit.hyp_mask[idx].to(device)
            y = data.fit.labels[idx].to(device)
            tok, vm, sg, pm, hm = _trim_batch(tok, vm, sg, pm, hm)

            logits, rl = model(tok, vm, seg_ids=sg, prem_mask=pm, hyp_mask=hm)
            ce = F.cross_entropy(logits, y)
            loss = (ce + rate_lambda * rl) / float(ga)
            loss.backward()
            ce_accum += float(ce.item()) / float(ga)
        grad_norm_last = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True).item())
        opt.step()
        train_loss_last = ce_accum

        if (eval_every > 0 and step % eval_every == 0) or step == max_steps:
            ev = evaluate_mnli(model, data.internal_val, device, batch_size=eval_bs, collect_details=False)
            history.append(
                {
                    "step": step,
                    "val_acc": ev["acc"],
                    "val_nll": ev["nll"],
                    "val_ho": ev["acc_ho"],
                    "val_ho_c": ev["acc_ho_c"],
                    "val_neg": ev["acc_neg"],
                }
            )
            if ev["acc"] > best_acc or (ev["acc"] == best_acc and ev["nll"] < best_nll):
                best_acc = ev["acc"]
                best_nll = ev["nll"]
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        if ckpt_path is not None:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"config": cfg, "seed": seed, "best_step": best_step, "best_model": best_state}, ckpt_path)

    val = evaluate_mnli(model, data.internal_val, device, batch_size=eval_bs, collect_details=True)
    dev_m = (
        evaluate_mnli(model, data.dev_matched, device, batch_size=eval_bs, collect_details=False)
        if (eval_dev and data.dev_matched is not None)
        else None
    )
    dev_mm = (
        evaluate_mnli(model, data.dev_mismatched, device, batch_size=eval_bs, collect_details=False)
        if (eval_dev and data.dev_mismatched is not None)
        else None
    )

    elapsed = time.perf_counter() - t0
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "name": cfg["name"],
        "config": cfg,
        "seed": seed,
        "n_layers": n_layers,
        "width": width,
        "heads": heads,
        "ff_width": ff_width,
        "vocab_size": data.vocab_size,
        "n_params": n_params,
        "backbone_params": backbone_params,
        "max_steps": max_steps,
        "batch_size": batch_size,
        "best_step": best_step,
        "train_loss_last": train_loss_last,
        "grad_norm_last": grad_norm_last,
        "elapsed_s": elapsed,
        "peak_vram_mb": peak_vram_mb,
        "history": history,
        "val": val,
        "dev_matched": dev_m,
        "dev_mismatched": dev_mm,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="PolarRWKV-7 MultiNLI 1.0 Depth-Scaling & Cross-Arch Benchmark")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_MNLI_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--arm-set",
        default="mnli_depth_4arm",
        choices=("mnli_smoke", "mnli_depth_4arm", "mnli_L8_extra", "mnli_L8_wide_2arm"),
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--ff-width", type=int, default=256)
    parser.add_argument("--max-steps", type=int, default=4500)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--eval-every", type=int, default=750)
    parser.add_argument("--calib-rows", type=int, default=CALIB_ROWS)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--rate-lambda", type=float, default=0.50)
    parser.add_argument("--eval-dev", action="store_true")
    parser.add_argument("--save-ckpt", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)

    data = load_mnli(args.data_dir, val_size=10000, split_seed=202601, load_dev=args.eval_dev)
    arms = get_mnli_arm_configs(args.arm_set)
    pkg_dir = Path(__file__).resolve().parent
    code_hashes = {
        fn: hashlib.sha256((pkg_dir / fn).read_bytes()).hexdigest()
        for fn in ("quantizer.py", "wkv7.py", "model.py", "train_mnli.py")
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    units_dir = args.output_dir / f"units_{args.arm_set}_s{args.max_steps}"
    units_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    t_all = time.perf_counter()

    for seed in args.seeds:
        for cfg in arms:
            unit_path = units_dir / f"seed{seed}_{_safe_arm_filename(cfg['name'])}.json"
            if unit_path.exists():
                rec = json.loads(unit_path.read_text(encoding="utf-8"))
                if (not args.eval_dev) or (rec.get("dev_matched") is not None):
                    results.append(rec)
                    v = rec["val"]
                    print(f"[seed {seed}] {cfg['name']:<22} [cached] val_acc={v['acc']*100:.2f}% nll={v['nll']:.4f}", flush=True)
                    continue

            ckpt_path = (
                args.output_dir / "checkpoints" / f"seed{seed}_{_safe_arm_filename(cfg['name'])}.pt"
                if args.save_ckpt
                else None
            )
            rec = run_mnli_arm(
                cfg,
                data,
                seed=seed,
                width=args.width,
                heads=args.heads,
                ff_width=args.ff_width,
                max_steps=args.max_steps,
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                eval_every=args.eval_every,
                calib_rows=args.calib_rows,
                lr=args.lr,
                rate_lambda=args.rate_lambda,
                eval_dev=args.eval_dev,
                device=device,
                ckpt_path=ckpt_path,
            )
            _atomic_write_json(unit_path, rec)
            results.append(rec)

            v = rec["val"]
            wkv = v.get("wkv_layers", {})
            ne = [x["a_neg_eig_frac"] for x in wkv.values() if "a_neg_eig_frac" in x]
            ne_s = f"{100.0 * sum(ne) / len(ne):.1f}%" if ne else "n/a"
            ac_s = f"{v['ac_per_syn']:.3f}" if v.get("ac_per_syn") is not None else "FP32"
            print(
                f"[seed {seed}] {cfg['name']:<22} L={cfg['n_layers']} bb={rec['backbone_params']:>6} "
                f"val_acc={v['acc']*100:.2f}% nll={v['nll']:.4f} "
                f"HO={v['acc_ho']*100:.1f}% HO-E={v['acc_ho_e']*100:.1f}% HO-C={v['acc_ho_c']*100:.1f}% "
                f"Neg={v['acc_neg']*100:.1f}% negEig={ne_s} AC/syn={ac_s} ({rec['elapsed_s']:.1f}s)",
                flush=True,
            )

    summary = {
        "version": VERSION,
        "arm_set": args.arm_set,
        "seeds": args.seeds,
        "width": args.width,
        "heads": args.heads,
        "ff_width": args.ff_width,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "rate_lambda": args.rate_lambda,
        "eval_dev": args.eval_dev,
        "device": str(device),
        "elapsed_total_s": time.perf_counter() - t_all,
        "data_meta": data.meta,
        "code_hashes": code_hashes,
        "results": results,
    }
    seed_tag = "-".join(str(s) for s in args.seeds)
    summary_path = args.output_dir / f"summary_{args.arm_set}_s{args.max_steps}_seeds{seed_tag}.json"
    _atomic_write_json(summary_path, summary)
    print(f"Saved summary to {summary_path} (SHA-256: {hashlib.sha256(summary_path.read_bytes()).hexdigest()})", flush=True)


if __name__ == "__main__":
    main()
