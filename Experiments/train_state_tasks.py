"""Training, OOD length extrapolation, and mechanistic auditing on algorithmic state tasks.

Evaluates PolarRWKV-7 architectures (T=4+sq canonical backbone, RWKV-7 Goose v_first+out_gate,
T=1 baseline, no-delta ablation, and FP32 continuous ceiling) on:
  - ``parity``         : running 1-bit parity / toggle (TC^0 & negative-eigenvalue litmus test)
  - ``keyed_flipflop`` : multi-key selective SET / FLIP / NOOP / QUERY
  - ``mqar_overwrite`` : dynamic key-value overwrite associative recall

Supports optional streaming chunked evaluation (``--eval-chunk-len``) via persistent WKV-7
state carry-over to verify exact O(1)-memory length extrapolation.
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
from Benchmarks.Sources import source_hashes
from PolarRWKV.v1.model import PolarRWKV7LM

from .budget import budget_arm, budget_protocol, build_lm
from .state_tasks import StateTaskSplit, build_state_task_splits
from .train_lm import GradedAudit, make_rwkv_optimizer, spot_configs

VERSION = "polarrwkv7-state-tasks-v1"


def get_state_arm_configs(arm_set: str, *, site_rate_targets=None) -> list[dict]:
    if arm_set == "state_k4_budget":
        return [budget_arm(site_rate_targets)]
    if site_rate_targets is not None:
        raise ValueError("--site-rate-targets requires state_k4_budget")
    if arm_set == "state_spot":
        return spot_configs()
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
        "use_v_first": False,
        "use_out_gate": False,
    }
    cont_base = {
        "mode": "continuous",
        "embed_mode": "continuous",
        "use_delta": True,
        "surrogate": "atan",
        "default_steps": 1,
        "use_v_first": False,
        "use_out_gate": False,
    }
    if arm_set == "state_smoke":
        return [
            {**base_spike, "name": "spike:T4_sq_goose", "default_steps": 4, "use_v_first": True, "use_out_gate": True},
            {**cont_base, "name": "cont:goose", "use_v_first": True, "use_out_gate": True},
        ]
    if arm_set == "state_core":
        return [
            {**base_spike, "name": "spike:T4_sq_goose", "default_steps": 4, "use_v_first": True, "use_out_gate": True},
            {**base_spike, "name": "spike:T4_sq", "default_steps": 4},
            {**base_spike, "name": "spike:T1_delta", "f2_mode": "signed", "default_steps": 1},
            {**cont_base, "name": "cont:goose", "use_v_first": True, "use_out_gate": True},
        ]
    if arm_set == "state_delta_ablation":
        return get_state_arm_configs("state_core") + [
            {
                **base_spike,
                "name": "spike:T4_sq_nodelta",
                "default_steps": 4,
                "use_delta": False,
                "use_v_first": True,
                "use_out_gate": True,
            },
        ]
    raise ValueError(f"unknown state arm_set: {arm_set!r}")


@torch.no_grad()
def evaluate_state_split(
    model: PolarRWKV7LM,
    split: StateTaskSplit,
    device: torch.device,
    *,
    batch_size: int = 64,
    collect_details: bool = True,
    eval_chunk_len: int = 0,
) -> dict:
    """Evaluate model on a state-task split, optionally streaming with persistent state carry-over."""
    model.eval()
    n = len(split.inputs)
    loss_sum, correct, cnt = 0.0, 0, 0
    meta_corr = {k: 0 for k in split.meta_masks}
    meta_cnt = {k: 0 for k in split.meta_masks}

    site_acc: dict[str, list[float]] = {}
    audit = GradedAudit()
    wkv_acc: dict[int, dict[str, float]] = {}
    n_batches = 0

    def add_site(key: str, d: dict[str, float] | None) -> None:
        if d is None or "events" not in d:
            return
        audit.add(key, d)
        acc = site_acc.setdefault(key, [0.0, 0.0, 0.0, 0.0, 1.0])
        acc[0] += d["events"]
        acc[1] += d["neg"]
        acc[2] += d["denom"]
        acc[3] += d.get("nz", d["events"])
        acc[4] = d.get("steps", 1.0)

    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        inp = split.inputs[start:stop].to(device)
        tgt = split.targets[start:stop].to(device)
        vm = split.valid_mask[start:stop].to(device)
        tm = split.target_mask[start:stop].to(device)

        L = inp.shape[1]
        if eval_chunk_len > 0 and eval_chunk_len < L:
            # Exact O(1)-state streaming evaluation across chunks
            logits_chunks: list[Tensor] = []
            state = None
            for c0 in range(0, L, eval_chunk_len):
                c1 = min(c0 + eval_chunk_len, L)
                lg_c, _, state = model(inp[:, c0:c1], vm[:, c0:c1], state=state, return_state=True)
                logits_chunks.append(lg_c)
            logits = torch.cat(logits_chunks, dim=1)
            stats = None
            if collect_details:
                # One lightweight full pass on first batch only if streaming + details requested
                if n_batches == 0:
                    _, _, stats = model(inp, vm, details=True)
        else:
            if collect_details:
                logits, _, stats = model(inp, vm, details=True)
            else:
                logits, _ = model(inp, vm, details=False)
                stats = None

        ce = F.cross_entropy(logits.reshape(-1, model.vocab_size), tgt.reshape(-1), reduction="none").reshape_as(tgt)
        preds = logits.argmax(dim=-1)
        loss_sum += float(ce[tm].double().sum().item())
        correct += int((preds[tm] == tgt[tm]).sum().item())
        cnt += int(tm.sum().item())

        for mk, mv in split.meta_masks.items():
            mm = mv[start:stop].to(device) & tm
            m_n = int(mm.sum().item())
            if m_n > 0:
                meta_corr[mk] += int((preds[mm] == tgt[mm]).sum().item())
                meta_cnt[mk] += m_n

        n_batches += 1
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

    nll = loss_sum / max(cnt, 1)
    acc = correct / max(cnt, 1)
    out: dict = {
        "seq_len": split.seq_len,
        "nll": nll,
        "acc": acc,
        "tokens": cnt,
        "meta_acc": {
            mk: (meta_corr[mk] / meta_cnt[mk] if meta_cnt[mk] > 0 else None)
            for mk in split.meta_masks
        },
        "meta_counts": meta_cnt,
    }
    if collect_details:
        rates = {}
        for k, (ev, neg, den, nz, steps) in site_acc.items():
            d = max(den, 1.0)
            rates[k] = {
                "rate": ev / d,
                "active_frac": nz / d,
                "spike_count_mean": (ev / d) * steps,
                "steps": int(steps),
                "neg_frac": neg / max(ev, 1.0),
            }
        wkv_summary = {}
        for li, wa in sorted(wkv_acc.items()):
            nb = max(wa["_n"], 1.0)
            wkv_summary[f"L{li}"] = {
                k: (v if k == "state_abs_max" else v / nb)
                for k, v in wa.items()
                if k != "_n"
            }
        out["rates"] = rates
        out.update(audit.finish(model, rates, {k: acc[2] for k, acc in site_acc.items()}))
        out["wkv"] = wkv_summary
    return out


def compute_measured_ac_per_syn(model: PolarRWKV7LM, rates: dict[str, dict]) -> float | None:
    """Compute exact synapse-weighted AC operations per synapse across all large linear GEMMs."""
    if not rates:
        return None
    d = model.width
    ff = model.ff_width
    L = model.n_layers
    V = model.vocab_size
    site_syns = {
        "E": d * d if model.embed_out is not None else 0,
        "in": L * 3 * d * d,   # proj_r, proj_k, proj_v
        "o": L * d * d,        # out_proj
        "f1": L * d * ff,      # fc1
        "f2": L * ff * d,      # fc2
        "D": d * V,            # lm_head
    }
    total_ac = 0.0
    total_syn = 0.0
    for s, syn in site_syns.items():
        if syn <= 0 or s not in rates:
            continue
        total_ac += syn * float(rates[s]["spike_count_mean"])
        total_syn += syn
    return (total_ac / total_syn) if total_syn > 0 else None


def run_state_arm(
    cfg: dict,
    task: str,
    train_split: StateTaskSplit,
    eval_splits: dict[int, StateTaskSplit],
    *,
    seed: int,
    n_layers: int,
    width: int,
    heads: int,
    ff_width: int,
    max_steps: int,
    batch_size: int,
    eval_every: int,
    calib_windows: int,
    lr: float,
    rate_lambda: float,
    eval_chunk_len: int,
    device: torch.device,
    ckpt_path: Path | None = None,
) -> dict:
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model = build_lm(cfg, vocab_size=train_split.vocab_size, n_layers=n_layers,
                     width=width, heads=heads, ff_width=ff_width, seed=seed).to(device)
    model.calibrate(train_split, max_windows=min(len(train_split.inputs), calib_windows), batch_size=batch_size)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    opt = make_rwkv_optimizer(model, lr=lr, weight_decay=0.01)
    warmup = min(200, max(1, max_steps // 10))
    n_train = len(train_split.inputs)
    gen = torch.Generator(device="cpu").manual_seed(seed * 10007 + 4242)

    id_len = train_split.seq_len
    id_eval = eval_splits[id_len]
    history: list[dict] = []
    best_nll, best_step = float("inf"), 0
    best_state: dict[str, Tensor] | None = None
    train_loss_last, grad_norm_last = 0.0, 0.0

    for step in range(1, max_steps + 1):
        model.train()
        if step <= warmup:
            cur_lr = lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, max_steps - warmup)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        idx = torch.randint(0, n_train, (batch_size,), generator=gen)
        inp = train_split.inputs[idx].to(device)
        tgt = train_split.targets[idx].to(device)
        vm = train_split.valid_mask[idx].to(device)
        tm = train_split.target_mask[idx].to(device)

        opt.zero_grad(set_to_none=True)
        logits, rl = model(inp, vm)
        ce = F.cross_entropy(logits.reshape(-1, model.vocab_size), tgt.reshape(-1), reduction="none").reshape_as(tgt)
        ce_mean = ce[tm].mean()
        loss = ce_mean + rate_lambda * rl
        loss.backward()
        grad_norm_last = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True).item())
        opt.step()
        train_loss_last = float(ce_mean.item())

        if (eval_every > 0 and step % eval_every == 0) or step == max_steps:
            ev = evaluate_state_split(model, id_eval, device, batch_size=batch_size, collect_details=False)
            history.append({"step": step, "id_nll": ev["nll"], "id_acc": ev["acc"], "meta_acc": ev["meta_acc"]})
            if ev["nll"] < best_nll:
                best_nll = ev["nll"]
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        if ckpt_path is not None:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"config": cfg, "task": task, "seed": seed, "best_step": best_step, "best_model": best_state}, ckpt_path)

    eval_results: dict[str, dict] = {}
    for L_ev, sp in sorted(eval_splits.items()):
        res = evaluate_state_split(
            model,
            sp,
            device,
            batch_size=batch_size,
            collect_details=(L_ev == id_len),
            eval_chunk_len=(eval_chunk_len if L_ev > id_len else 0),
        )
        if L_ev == id_len and cfg["mode"] != "spot":
            res["ac_per_syn"] = compute_measured_ac_per_syn(model, res.get("rates", {}))
        eval_results[str(L_ev)] = res

    elapsed = time.perf_counter() - t0
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0
    return {
        "task": task,
        "name": cfg["name"],
        "config": cfg,
        "seed": seed,
        "n_layers": n_layers,
        "width": width,
        "heads": heads,
        "ff_width": ff_width,
        "vocab_size": train_split.vocab_size,
        "chance_acc": train_split.chance_acc,
        "n_params": n_params,
        "max_steps": max_steps,
        "best_step": best_step,
        "train_loss_last": train_loss_last,
        "grad_norm_last": grad_norm_last,
        "elapsed_s": elapsed,
        "peak_vram_mb": peak_vram_mb,
        "history": history,
        "eval_by_len": eval_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="PolarRWKV-7 Algorithmic State-Tracking & Overwrite Benchmark")
    parser.add_argument("--tasks", nargs="+", default=["parity", "keyed_flipflop", "mqar_overwrite"],
                        choices=("parity", "keyed_flipflop", "mqar_overwrite"))
    parser.add_argument("--arm-set", default="state_core",
                        choices=("state_smoke", "state_core", "state_delta_ablation", "state_spot", "state_k4_budget"))
    parser.add_argument("--site-rate-targets", type=json.loads, help='K4_budget overrides as JSON, e.g. {"v":0.48}')
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--ff-width", type=int, default=256)
    parser.add_argument("--train-len", type=int, default=0, help="0 uses task default (64 for parity, 128 others)")
    parser.add_argument("--eval-lens", type=int, nargs="+", default=None)
    parser.add_argument("--n-train", type=int, default=8192)
    parser.add_argument("--n-eval", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-steps", type=int, default=1500)
    parser.add_argument("--eval-every", type=int, default=300)
    parser.add_argument("--calib-windows", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--rate-lambda", type=float, default=0.50)
    parser.add_argument("--eval-chunk-len", type=int, default=0,
                        help="If >0, evaluate OOD lengths using streaming chunks of this size via state_cache")
    parser.add_argument("--save-ckpt", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)

    arms = get_state_arm_configs(args.arm_set, site_rate_targets=args.site_rate_targets)
    code_hashes = source_hashes("Experiments/train_lm.py", "Experiments/state_tasks.py", "Experiments/train_state_tasks.py")

    protocol = budget_protocol(args, arms, code_hashes) if args.arm_set == "state_k4_budget" else None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    units_dir = args.output_dir / f"units_{args.arm_set}_L{args.n_layers}_s{args.max_steps}"
    units_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    t_all = time.perf_counter()

    for task in args.tasks:
        for seed in args.seeds:
            tr_split, ev_splits = build_state_task_splits(
                task,
                train_len=(args.train_len if args.train_len > 0 else None),
                eval_lens=args.eval_lens,
                n_train=args.n_train,
                n_eval=args.n_eval,
                seed=seed,
            )
            data_hashes = {}
            if protocol:
                for key, split in [("train", tr_split), *ev_splits.items()]:
                    digest = hashlib.sha256()
                    for tensor in (split.inputs, split.targets, split.valid_mask, split.target_mask,
                                   *split.meta_masks.values()):
                        digest.update(tensor.contiguous().numpy().tobytes())
                    data_hashes[str(key)] = digest.hexdigest()
            for cfg in arms:
                unit_path = units_dir / f"{task}_seed{seed}_{_safe_arm_filename(cfg['name'])}.json"
                if unit_path.exists():
                    rec = json.loads(unit_path.read_text(encoding="utf-8"))
                    if protocol and (rec["config"] != cfg or rec["data_sha256"] != data_hashes):
                        raise ValueError(f"Cached budget run does not match: {unit_path}")
                    results.append(rec)
                    id_res = rec["eval_by_len"][str(tr_split.seq_len)]
                    print(f"[{task} s{seed}] {cfg['name']:<20} [cached] ID_acc={id_res['acc']*100:.2f}%", flush=True)
                    continue

                ckpt_path = (
                    args.output_dir / "checkpoints" / f"{task}_seed{seed}_{_safe_arm_filename(cfg['name'])}.pt"
                    if args.save_ckpt
                    else None
                )
                rec = run_state_arm(
                    cfg,
                    task,
                    tr_split,
                    ev_splits,
                    seed=seed,
                    n_layers=args.n_layers,
                    width=args.width,
                    heads=args.heads,
                    ff_width=args.ff_width,
                    max_steps=args.max_steps,
                    batch_size=args.batch_size,
                    eval_every=args.eval_every,
                    calib_windows=args.calib_windows,
                    lr=args.lr,
                    rate_lambda=args.rate_lambda,
                    eval_chunk_len=args.eval_chunk_len,
                    device=device,
                    ckpt_path=ckpt_path,
                )
                if protocol:
                    rec["data_sha256"] = data_hashes
                _atomic_write_json(unit_path, rec)
                results.append(rec)

                len_str = " | ".join(
                    f"L{L}={r['acc']*100:.1f}%" for L, r in rec["eval_by_len"].items()
                )
                id_res = rec["eval_by_len"][str(tr_split.seq_len)]
                wkv = id_res.get("wkv", {})
                ne = [v["a_neg_eig_frac"] for v in wkv.values() if "a_neg_eig_frac" in v]
                ne_s = f"{100.0 * sum(ne) / len(ne):.1f}%" if ne else "n/a"
                ac_s = f"{id_res['ac_per_syn']:.3f}" if id_res.get("ac_per_syn") is not None else "FP32"
                cost = f"Shift-AC/syn={id_res['graded']['shift_add_per_syn']:.3f}" if cfg["mode"] == "spot" else f"AC/syn={ac_s}"
                print(
                    f"[{task:<14} s{seed}] {cfg['name']:<20} {len_str} "
                    f"negEig={ne_s} {cost} ({rec['elapsed_s']:.1f}s)",
                    flush=True,
                )

    summary = {
        "version": VERSION,
        **({"protocol": protocol} if protocol else {}),
        "arm_set": args.arm_set,
        "tasks": args.tasks,
        "seeds": args.seeds,
        "n_layers": args.n_layers,
        "width": args.width,
        "heads": args.heads,
        "ff_width": args.ff_width,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "rate_lambda": args.rate_lambda,
        "eval_chunk_len": args.eval_chunk_len,
        "device": str(device),
        "elapsed_total_s": time.perf_counter() - t_all,
        "code_hashes": code_hashes,
        "results": results,
    }
    seed_tag = "-".join(str(s) for s in args.seeds)
    summary_path = args.output_dir / f"summary_{args.arm_set}_L{args.n_layers}_s{args.max_steps}_seeds{seed_tag}.json"
    _atomic_write_json(summary_path, summary)
    print(f"Saved summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
