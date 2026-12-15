"""Training, calibration, auditing, and sealed heldout evaluation for PolarRWKV-7 on 17-author Byte LM.

Uses the 17-author public-domain corpus pipeline from ``Benchmarks/ByteLM.py`` so every
PolarRWKV-7 arm is benchmarked head-to-head against the all-spiking Transformer champion
under identical data splits, sequence length (L=64), batch size (64), optimizer schedule,
and step budget.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from Benchmarks.ByteLM import BATCH_SIZE, CALIB_WINDOWS, ByteLMSplit, E1Data, prepare_corpus
from Benchmarks.IO import DEFAULT_DATA_DIR, _atomic_write_json, _safe_arm_filename
from Benchmarks.Sources import source_hashes
from PolarRWKV.v1.model import PolarRWKV7LM

VERSION = "polarrwkv7-byte-lm-v1"


def spot_configs(*, power_rk: bool = False) -> list[dict]:
    """Only new arms. Keep r/k and f2 independent of the signed codebook size."""
    rk = "pot" if power_rk else "binary"
    base = {
        "mode": "spot", "embed_mode": "stateless", "use_delta": True,
        "r_mode": rk, "k_mode": rk, "rk_steps": 4,
        "f2_mode": "pot", "f2_steps": 5, "surrogate": "mode_matched",
    }
    return [{**base, "name": f"spot:K{k}_pot5_{rk}4", "default_steps": k} for k in (3, 4)]


def synapse_weights(model: PolarRWKV7LM) -> dict[str, int]:
    """Same site weighting as the L8 graded payload audit."""
    d, ff, layers = model.width, model.ff_width, model.n_layers
    rank = model.blocks[0].wkv.w_down.out_features
    state = layers * model.heads * (d // model.heads) ** 2
    return {
        "E": d * d if model.embed_out is not None else 0,
        "in": layers * (3 * d * d + (2 + int(model.use_out_gate)) * d * rank)
              + ((layers - 1) * d * rank if model.use_v_first else 0),
        "r": state, "k": state, "v": state, "o": layers * d * d,
        "f1": layers * d * ff, "f2": layers * ff * d, "D": d * model.vocab_size,
    }


class GradedAudit:
    """Pool counts before dividing, including the partial final batch."""

    def __init__(self):
        self.double = {}
        self.levels = {}

    def add(self, key: str, stats: dict) -> None:
        if "double_cnt" in stats:
            self.double[key] = self.double.get(key, 0.0) + stats["double_cnt"]
        if "power_levels" in stats:
            self.levels[key] = int(stats["power_levels"])

    def finish(self, model, sites, denominators) -> dict:
        weights = synapse_weights(model)
        if set(self.double) != set(weights) or set(sites) != set(weights):
            return {}
        active = double = 0.0
        for key, weight in weights.items():
            row = sites[key]
            a = row["active_frac"]
            b = self.double[key] / max(denominators[key], 1)
            if key in self.levels:
                row["power_levels"] = self.levels[key]
            row["single_given_active"] = 1 - b / a if a else None
            row["shift_add_per_slot"] = a + b
            active += a * weight
            double += b * weight
        total = sum(weights.values())
        return {"graded": {
            "active_frac": active / total,
            "single_given_active": 1 - double / active if active else None,
            "shift_add_per_syn": (active + double) / total,
        }}


def make_rwkv_optimizer(model: PolarRWKV7LM, *, lr: float, weight_decay: float = 0.01) -> torch.optim.Optimizer:
    no_decay, decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if (
            p.ndim <= 1
            or "rho" in name
            or "center_bias" in name
            or name.startswith("lif_e.")
            or name.endswith(".w_base")
            or name.endswith(".a_base")
            or name.endswith(".bonus")
            or name.endswith(".out_gain")
        ):
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [{"params": decay, "weight_decay": weight_decay}]
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    all_cuda = bool(decay or no_decay) and all(p.is_cuda for p in decay + no_decay)
    return torch.optim.AdamW(groups, lr=lr, fused=all_cuda)


@torch.no_grad()
def evaluate_rwkv(
    model: PolarRWKV7LM,
    split: ByteLMSplit,
    device: torch.device,
    *,
    max_windows: int = 0,
    collect_details: bool = True,
) -> dict:
    model.eval()
    n_win = len(split.inputs) if max_windows <= 0 else min(len(split.inputs), max_windows)
    loss_sum, correct, cnt = 0.0, 0, 0
    site_acc: dict[str, list[float]] = {}
    audit = GradedAudit()
    wkv_acc: dict[int, dict[str, float]] = {}
    lif_e_acc: dict[str, float] | None = None
    lif_e_snap: dict[str, float] = {}

    def add_site(key: str, d: dict[str, float] | None) -> None:
        if d is None or "events" not in d:
            return
        audit.add(key, d)
        acc = site_acc.setdefault(key, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        acc[0] += d["events"]
        acc[1] += d["neg"]
        acc[2] += d["denom"]
        acc[3] += d.get("surr_zero_cnt", 0.0)
        acc[4] += d.get("mid_band_cnt", 0.0)
        acc[5] += d.get("mid_band_grad_sum", 0.0)
        acc[6] += d.get("nz", d["events"])
        acc[7] = d.get("steps", 1.0)

    n_batches = 0
    for start in range(0, n_win, BATCH_SIZE):
        stop = min(start + BATCH_SIZE, n_win)
        inp = split.inputs[start:stop].to(device)
        tgt = split.targets[start:stop].to(device)
        vm = split.valid_mask[start:stop].to(device)
        tm = split.target_mask[start:stop].to(device)

        if collect_details:
            logits, _, stats = model(inp, vm, details=True)
        else:
            logits, _ = model(inp, vm, details=False)
            stats = None

        ce = F.cross_entropy(logits.reshape(-1, model.vocab_size), tgt.reshape(-1), reduction="none").reshape_as(tgt)
        loss_sum += float(ce[tm].double().sum().item())
        correct += int((logits.argmax(dim=-1)[tm] == tgt[tm]).sum().item())
        cnt += int(tm.sum().item())
        n_batches += 1

        if collect_details and stats is not None:
            add_site("E", stats["embed"])
            add_site("D", stats["deep"])
            if stats["lif_e"] is not None:
                ld = stats["lif_e"]
                if lif_e_acc is None:
                    lif_e_acc = {
                        "events": 0.0, "neg": 0.0, "denom": 0.0,
                        "surr_zero_cnt": 0.0, "mid_band_cnt": 0.0, "mid_band_grad_sum": 0.0,
                        "carry_cnt": 0.0, "carry_pos_cnt": 0.0, "carry_outer_cnt": 0.0,
                        "carry_abs_sum": 0.0, "carry_abs_max": 0.0,
                    }
                for k in lif_e_acc:
                    if k == "carry_abs_max":
                        lif_e_acc[k] = max(lif_e_acc[k], ld[k])
                    else:
                        lif_e_acc[k] += ld[k]
                lif_e_snap = {
                    "theta": ld["theta"],
                    "beta_1_mean": ld["beta_1_mean"],
                    "beta_2_mean": ld["beta_2_mean"],
                    "beta_diff_mean": ld["beta_diff_mean"],
                }
            for b_idx, bst in enumerate(stats["blocks"]):
                for sname, sdict in bst["sites"].items():
                    add_site(sname, sdict)
                if bst["wkv"] is not None:
                    wa = wkv_acc.setdefault(
                        b_idx,
                        {
                            "w_mean": 0.0, "a_mean": 0.0, "a_neg_eig_frac": 0.0,
                            "state_frob_mean": 0.0, "state_abs_max": 0.0,
                            "kappa_empty_frac": 0.0, "k_empty_frac": 0.0,
                        },
                    )
                    for k, v in bst["wkv"].items():
                        if k == "state_abs_max":
                            wa[k] = max(wa[k], v)
                        else:
                            wa[k] += v

    nll = loss_sum / max(cnt, 1)
    sites_out = {}
    for k, (ev, ng, den, z0, mc, mg, nz, stp) in sorted(site_acc.items()):
        rate_val = ev / max(den, 1.0)
        sites_out[k] = {
            "rate": rate_val,
            "active_frac": nz / max(den, 1.0),
            "spike_count_mean": rate_val * stp,
            "steps": int(round(stp)),
            "neg_share": (ng / nz) if nz > 0 else 0.0,
            "surr_zero_frac": z0 / max(den, 1.0),
            "mid_band_grad_mean": (mg / mc) if mc > 0 else 0.0,
        }
    wkv_out = {}
    nb = max(n_batches, 1)
    for b_idx, wa in sorted(wkv_acc.items()):
        wkv_out[f"L{b_idx}"] = {
            k: (v if k == "state_abs_max" else v / nb)
            for k, v in wa.items()
        }
    lif_e_out = None
    if lif_e_acc is not None:
        den = max(lif_e_acc["denom"], 1.0)
        cc = max(lif_e_acc["carry_cnt"], 1.0)
        mc = lif_e_acc["mid_band_cnt"]
        lif_e_out = {
            "rate": lif_e_acc["events"] / den,
            "neg_share": (lif_e_acc["neg"] / lif_e_acc["events"]) if lif_e_acc["events"] > 0 else 0.0,
            "surr_zero_frac": lif_e_acc["surr_zero_cnt"] / den,
            "mid_band_grad_mean": (lif_e_acc["mid_band_grad_sum"] / mc) if mc > 0 else 0.0,
            "carry_pos_frac": lif_e_acc["carry_pos_cnt"] / cc,
            "carry_outer_frac": lif_e_acc["carry_outer_cnt"] / cc,
            "carry_abs_mean": lif_e_acc["carry_abs_sum"] / cc,
            "carry_abs_max": lif_e_acc["carry_abs_max"],
            **lif_e_snap,
        }
    return {
        "n_windows": n_win,
        "n_targets": cnt,
        "nll": nll,
        "bpb": nll / math.log(2.0),
        "ppl": math.exp(min(nll, 20.0)),
        "acc": correct / max(cnt, 1),
        "sites": sites_out,
        **audit.finish(model, sites_out, {key: acc[2] for key, acc in site_acc.items()}),
        "wkv_layers": wkv_out,
        "lif_e": lif_e_out,
    }


def get_rwkv_arm_configs(arm_set: str) -> list[dict]:
    if arm_set == "rwkv7_spot_k4":
        return [cfg for cfg in spot_configs() if cfg["default_steps"] == 4]
    if arm_set in ("rwkv7_spot", "rwkv7_spot_pot_rk"):
        return spot_configs(power_rk=arm_set == "rwkv7_spot_pot_rk")
    if arm_set == "rwkv7_smoke":
        return [
            {"name": "rwkv7:continuous", "mode": "continuous", "embed_mode": "continuous", "use_delta": True},
            {"name": "rwkv7:spike_delta_S", "mode": "signed", "embed_mode": "stateless", "use_delta": True},
            {"name": "rwkv7:spike_delta_S_lifE", "mode": "signed", "embed_mode": "lif_v3", "use_delta": True},
        ]
    if arm_set == "rwkv7_ladder":
        return [
            {"name": "rwkv7:continuous", "mode": "continuous", "embed_mode": "continuous", "use_delta": True},
            {"name": "rwkv7:spike_add", "mode": "signed", "embed_mode": "stateless", "use_delta": False},
            {"name": "rwkv7:spike_delta_B", "mode": "binary", "embed_mode": "stateless", "use_delta": True},
            {"name": "rwkv7:spike_delta_S", "mode": "signed", "embed_mode": "stateless", "use_delta": True},
            {"name": "rwkv7:spike_delta_S_lifE", "mode": "signed", "embed_mode": "lif_v3", "use_delta": True},
        ]
    if arm_set == "rwkv7_decoupled":
        return [
            {"name": "rwkv7:spike_delta_S_tied", "mode": "signed", "embed_mode": "lif_v3", "use_delta": True, "decouple_kappa": False},
            {"name": "rwkv7:spike_delta_S_decp", "mode": "signed", "embed_mode": "lif_v3", "use_delta": True, "decouple_kappa": True},
        ]
    if arm_set == "rwkv7_bs_ablation":
        # Orthogonal dissection of B vs S and tri_unit vs atan on all-spiking PolarRWKV-7 (all 634,709 params)
        return [
            {"name": "rwkv7:B_tri", "mode": "binary", "embed_mode": "stateless", "use_delta": True, "surrogate": "tri_unit"},
            {"name": "rwkv7:S_tri", "mode": "signed", "embed_mode": "stateless", "use_delta": True, "surrogate": "tri_unit"},
            {
                "name": "rwkv7:rkB_vS_fS_tri",
                "mode": "signed",
                "rk_mode": "binary",
                "v_mode": "signed",
                "ffn_mode": "signed",
                "embed_mode": "stateless",
                "use_delta": True,
                "surrogate": "tri_unit",
            },
            {
                "name": "rwkv7:rkS_vS_fB_tri",
                "mode": "signed",
                "rk_mode": "signed",
                "v_mode": "signed",
                "ffn_mode": "binary",
                "embed_mode": "stateless",
                "use_delta": True,
                "surrogate": "tri_unit",
            },
            {
                "name": "rwkv7:rkB_vS_fB_tri",
                "mode": "signed",
                "rk_mode": "binary",
                "v_mode": "signed",
                "ffn_mode": "binary",
                "embed_mode": "stateless",
                "use_delta": True,
                "surrogate": "tri_unit",
            },
            {
                "name": "rwkv7:rkB_vS_fB_atan",
                "mode": "signed",
                "rk_mode": "binary",
                "v_mode": "signed",
                "ffn_mode": "binary",
                "embed_mode": "stateless",
                "use_delta": True,
                "surrogate": "atan",
            },
        ]
    if arm_set == "rwkv7_rk_matched_core":
        # Focused 2-arm test: unbind r vs k + mode-matched surrogates (B->atan, S->tri_unit)
        return [
            {
                "name": "rwkv7:rB_kS_matched",
                "mode": "signed",
                "r_mode": "binary",
                "k_mode": "signed",
                "v_mode": "signed",
                "ffn_mode": "signed",
                "embed_mode": "stateless",
                "use_delta": True,
                "surrogate": "mode_matched",
            },
            {
                "name": "rwkv7:rB_kB_matched",
                "mode": "signed",
                "r_mode": "binary",
                "k_mode": "binary",
                "v_mode": "signed",
                "ffn_mode": "signed",
                "embed_mode": "stateless",
                "use_delta": True,
                "surrogate": "mode_matched",
            },
        ]
    if arm_set == "rwkv7_rk_matched":
        return get_rwkv_arm_configs("rwkv7_rk_matched_core") + [
            {
                "name": "rwkv7:rS_kB_matched",
                "mode": "signed",
                "r_mode": "signed",
                "k_mode": "binary",
                "v_mode": "signed",
                "ffn_mode": "signed",
                "embed_mode": "stateless",
                "use_delta": True,
                "surrogate": "mode_matched",
            },
            {
                "name": "rwkv7:rB_kS_decp_matched",
                "mode": "signed",
                "r_mode": "binary",
                "k_mode": "signed",
                "v_mode": "signed",
                "ffn_mode": "signed",
                "embed_mode": "stateless",
                "use_delta": True,
                "decouple_kappa": True,
                "surrogate": "mode_matched",
            },
        ]
    if arm_set == "rwkv7_key_recovery_smoke":
        # 3-arm diagnostic comparing baseline vs Remedy 1 (ch_balance) vs Remedy 1+2 (+rk_per_channel)
        return [
            {
                "name": "rwkv7:rB_kB_matched",
                "mode": "signed",
                "r_mode": "binary",
                "k_mode": "binary",
                "v_mode": "signed",
                "ffn_mode": "signed",
                "embed_mode": "stateless",
                "use_delta": True,
                "surrogate": "mode_matched",
                "ch_balance_weight": 0.0,
                "rk_per_channel": False,
            },
            {
                "name": "rwkv7:rB_kB_chrate",
                "mode": "signed",
                "r_mode": "binary",
                "k_mode": "binary",
                "v_mode": "signed",
                "ffn_mode": "signed",
                "embed_mode": "stateless",
                "use_delta": True,
                "surrogate": "mode_matched",
                "ch_balance_weight": 1.0,
                "rk_per_channel": False,
            },
            {
                "name": "rwkv7:rB_kB_chrate_chth",
                "mode": "signed",
                "r_mode": "binary",
                "k_mode": "binary",
                "v_mode": "signed",
                "ffn_mode": "signed",
                "embed_mode": "stateless",
                "use_delta": True,
                "surrogate": "mode_matched",
                "ch_balance_weight": 1.0,
                "rk_per_channel": True,
            },
        ]
    if arm_set == "rwkv7_key_recovery_main":
        return [get_rwkv_arm_configs("rwkv7_key_recovery_smoke")[-1]]
    if arm_set == "rwkv7_decp_matched":
        # Single-arm decoupled erasure key (kappa != k) on top of SOTA rB_kB_matched (reuse baseline)
        return [
            {
                "name": "rwkv7:rB_kB_decp_matched",
                "mode": "signed",
                "r_mode": "binary",
                "k_mode": "binary",
                "v_mode": "signed",
                "ffn_mode": "signed",
                "embed_mode": "stateless",
                "use_delta": True,
                "decouple_kappa": True,
                "surrogate": "mode_matched",
            },
        ]
    if arm_set == "rwkv7_gap_decomp":
        # 4-arm MECE Leave-One-Group-Continuous gap decomposition of the +0.2465 nats gap
        # between rB_kB_matched (1.6476) and continuous (1.4011). Reuses both formal anchors.
        # Partition of all 30 spiking sites:
        #   1) cont_rk    : r, k (8 sites) continuous
        #   2) cont_vo    : v, o (8 sites) continuous
        #   3) cont_ffn   : f1, f2 (8 sites) continuous (ReLU^2)
        #   4) cont_resid : E, in, D (6 sites) continuous (keeps embed_out for equal ~634k params)
        base = {
            "mode": "signed",
            "r_mode": "binary",
            "k_mode": "binary",
            "v_mode": "signed",
            "o_mode": "signed",
            "in_mode": "signed",
            "e_mode": "signed",
            "ffn_mode": "signed",
            "deep_mode": "signed",
            "embed_mode": "stateless",
            "use_delta": True,
            "surrogate": "mode_matched",
        }
        return [
            {**base, "name": "gap:cont_rk", "r_mode": "continuous", "k_mode": "continuous"},
            {**base, "name": "gap:cont_vo", "v_mode": "continuous", "o_mode": "continuous"},
            {**base, "name": "gap:cont_ffn", "ffn_mode": "continuous"},
            {**base, "name": "gap:cont_resid", "e_mode": "continuous", "in_mode": "continuous", "deep_mode": "continuous"},
        ]
    if arm_set == "rwkv7_ffn_decomp":
        # 2-arm split of the -0.1638 nats FFN gap (rB_kB_matched 1.6476 -> gap:cont_ffn 1.4838)
        # Reuses both formal anchors without retraining baselines.
        base = {
            "mode": "signed",
            "r_mode": "binary",
            "k_mode": "binary",
            "v_mode": "signed",
            "o_mode": "signed",
            "in_mode": "signed",
            "e_mode": "signed",
            "ffn_mode": "signed",
            "deep_mode": "signed",
            "embed_mode": "stateless",
            "use_delta": True,
            "surrogate": "mode_matched",
        }
        return [
            {**base, "name": "gap:cont_f1", "f1_mode": "continuous", "f2_mode": "signed"},
            {**base, "name": "gap:cont_f2", "f1_mode": "signed", "f2_mode": "continuous"},
        ]
    if arm_set == "rwkv7_mstep_compare":
        # 3-arm T=4 multi-step AC-only comparison: Local FFN (linear & squared) vs Global T=4.
        # All arms match rB_kB_matched at exact 634,709 params and per-step rate 0.20.
        # Reuses rB_kB_matched (1.6476), gap:cont_ffn (1.4838), and continuous (1.4011).
        base = {
            "mode": "signed",
            "r_mode": "binary",
            "k_mode": "binary",
            "v_mode": "signed",
            "o_mode": "signed",
            "in_mode": "signed",
            "e_mode": "signed",
            "f1_mode": "signed",
            "f2_mode": "binary",
            "deep_mode": "signed",
            "embed_mode": "stateless",
            "use_delta": True,
            "surrogate": "mode_matched",
        }
        return [
            {**base, "name": "mstep:ffn_T4", "default_steps": 1, "f1_steps": 4, "f2_steps": 4},
            {**base, "name": "mstep:ffn_T4_sq", "f2_mode": "binary_sq", "default_steps": 1, "f1_steps": 4, "f2_steps": 4},
            {**base, "name": "mstep:global_T4", "default_steps": 4, "f1_steps": 4, "f2_steps": 4},
        ]
    if arm_set == "rwkv7_hetero_T4":
        # 2-arm heterogeneous T=4 Pareto design (exact 634,709 params, 100% AC-only, zero retrained baselines):
        #   1) hetero:rk1_rest4_sq  : r,k stay lossless T=1 B(atan); f2 uses T=4 B^2 {0,1,4,9,16}; rest T=4 S(tri)
        #   2) hetero:wkv1_ioffn4_sq: ENTIRE WKV-7 (in,r,k,v,o) stays T=1; E,f1,D use T=4 S(tri), f2 uses T=4 B^2
        base = {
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
        }
        return [
            {**base, "name": "hetero:rk1_rest4_sq", "default_steps": 4, "rk_steps": 1},
            {
                **base,
                "name": "hetero:wkv1_ioffn4_sq",
                "default_steps": 1,
                "e_steps": 4,
                "f1_steps": 4,
                "f2_steps": 4,
                "d_steps": 4,
            },
        ]
    if arm_set == "rwkv7_hetero_T2":
        # 2-arm T=2 backbone middle-band exploration (exact 634,709 params, 100% AC-only):
        #   1) hetero:wkv2_ffn4_sq: WKV+IO unified T=2 (matched r/k & v/o), FFN f1=T=4 S, f2=T=4 B^2
        #   2) mstep:global_T2_sq : uniform T=2 everywhere with f2=T=2 B^2 {0,1,4} (~2.0x AC, ~12x vs FP32)
        base = {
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
        }
        return [
            {**base, "name": "hetero:wkv2_ffn4_sq", "default_steps": 2, "f1_steps": 4, "f2_steps": 4},
            {**base, "name": "mstep:global_T2_sq", "default_steps": 2},
        ]
    if arm_set == "rwkv7_global_T4_sq":
        # Single-arm T=4 global uniform ceiling with squared FFN f2 ({0,1,4,9,16}).
        # Exact 634,709 params, 100% AC-only; direct apples-to-apples partner to linear mstep:global_T4.
        base = {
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
        }
        return [
            {**base, "name": "mstep:global_T4_sq", "default_steps": 4},
        ]
    if arm_set == "rwkv7_goose_T4_sq":
        # RWKV-7 Goose mechanism upgrade (v_first value residual + output gate g_t) on top of
        # canonical T=4 + binary_sq backbone (reuses mstep:global_T4_sq without retraining).
        base = {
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
        }
        return [
            {**base, "name": "goose:T4_sq_vfirst_ogate", "use_v_first": True, "use_out_gate": True},
        ]
    raise ValueError(f"unknown rwkv arm_set: {arm_set!r}")


def run_rwkv_arm(
    cfg: dict,
    data_train: ByteLMSplit,
    data_val: ByteLMSplit,
    *,
    seed: int,
    n_layers: int,
    width: int,
    heads: int,
    ff_width: int,
    max_steps: int,
    eval_every: int,
    val_windows: int,
    calib_windows: int,
    lr: float,
    rate_lambda: float,
    surrogate: str,
    surr_alpha: float,
    device: torch.device,
    data_test: ByteLMSplit | None = None,
    ckpt_path: Path | None = None,
) -> dict:
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = PolarRWKV7LM(
        mode=cfg["mode"],
        rk_mode=cfg.get("rk_mode"),
        r_mode=cfg.get("r_mode"),
        k_mode=cfg.get("k_mode"),
        v_mode=cfg.get("v_mode"),
        o_mode=cfg.get("o_mode"),
        in_mode=cfg.get("in_mode"),
        e_mode=cfg.get("e_mode"),
        ffn_mode=cfg.get("ffn_mode"),
        f1_mode=cfg.get("f1_mode"),
        f2_mode=cfg.get("f2_mode"),
        deep_mode=cfg.get("deep_mode"),
        embed_mode=cfg["embed_mode"],
        lif_variant=cfg.get("lif_variant", "magnitude_pwl"),
        lif_reset=cfg.get("lif_reset", "none"),
        surrogate=cfg.get("surrogate", surrogate),
        surr_alpha=cfg.get("surr_alpha", surr_alpha),
        use_delta=cfg["use_delta"],
        decouple_kappa=cfg.get("decouple_kappa", False),
        use_token_shift=cfg.get("use_token_shift", True),
        rk_per_channel=cfg.get("rk_per_channel", False),
        ch_balance_weight=cfg.get("ch_balance_weight", 0.0),
        default_steps=cfg.get("default_steps", 1),
        e_steps=cfg.get("e_steps"),
        in_steps=cfg.get("in_steps"),
        rk_steps=cfg.get("rk_steps"),
        vo_steps=cfg.get("vo_steps"),
        f1_steps=cfg.get("f1_steps"),
        f2_steps=cfg.get("f2_steps"),
        d_steps=cfg.get("d_steps"),
        use_v_first=cfg.get("use_v_first", False),
        use_out_gate=cfg.get("use_out_gate", False),
        n_layers=n_layers,
        width=width,
        heads=heads,
        ff_width=ff_width,
        seed=seed,
    ).to(device)
    model.calibrate(data_train, max_windows=min(CALIB_WINDOWS, calib_windows))
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    opt = make_rwkv_optimizer(model, lr=lr, weight_decay=0.01)
    warmup = min(300, max(1, max_steps // 6))
    n_train = len(data_train.inputs)
    gen = torch.Generator(device="cpu").manual_seed(seed * 10007 + 1337)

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

        idx = torch.randint(0, n_train, (BATCH_SIZE,), generator=gen)
        inp = data_train.inputs[idx].to(device)
        tgt = data_train.targets[idx].to(device)
        vm = data_train.valid_mask[idx].to(device)
        tm = data_train.target_mask[idx].to(device)

        opt.zero_grad(set_to_none=True)
        logits, rl = model(inp, vm)
        ce = F.cross_entropy(logits.reshape(-1, model.vocab_size), tgt.reshape(-1), reduction="none").reshape_as(tgt)
        ce_mean = ce[tm].mean()
        loss = ce_mean + rate_lambda * rl
        loss.backward()
        grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step == max_steps:
            grad_norm_last = float(grad_norm_t.item())
            train_loss_last = float(ce_mean.item())

        if (eval_every > 0 and step % eval_every == 0) or step == max_steps:
            ev = evaluate_rwkv(model, data_val, device, max_windows=val_windows, collect_details=False)
            history.append({"step": step, "val_nll": ev["nll"], "val_bpb": ev["bpb"], "val_ppl": ev["ppl"], "val_acc": ev["acc"]})
            if cfg["mode"] == "spot" or cfg["name"] == "mstep:global_T4_sq":
                print(f"[{cfg['name']} seed {seed}] step {step}/{max_steps} val_nll={ev['nll']:.5f} "
                      f"val_acc={100*ev['acc']:.4f}% "
                      f"elapsed={time.perf_counter() - t0:.1f}s", flush=True)
            if ev["nll"] < best_nll:
                best_nll = ev["nll"]
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        if ckpt_path is not None:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"config": cfg, "seed": seed, "best_step": best_step, "best_model": best_state}, ckpt_path)

    val = evaluate_rwkv(model, data_val, device, max_windows=val_windows, collect_details=True)
    heldout = evaluate_rwkv(model, data_test, device, max_windows=0, collect_details=True) if data_test is not None else None
    elapsed = time.perf_counter() - t0
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device.type == "cuda" else 0.0
    return {
        "name": cfg["name"],
        "config": cfg,
        "seed": seed,
        "n_layers": n_layers,
        "width": width,
        "heads": heads,
        "ff_width": ff_width,
        "max_steps": max_steps,
        "best_step": best_step,
        "params": n_params,
        "peak_vram_mb": peak_vram_mb,
        "train_loss_last": train_loss_last,
        "grad_norm_last": grad_norm_last,
        "history": history,
        "val": val,
        "heldout_test": heldout,
        "elapsed_seconds": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="PolarRWKV-7 on 17-author Causal Byte LM")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("Results/rwkv7-smoke"))
    parser.add_argument(
        "--arm-set",
        choices=(
            "rwkv7_smoke",
            "rwkv7_spot",
            "rwkv7_spot_k4",
            "rwkv7_spot_pot_rk",
            "rwkv7_ladder",
            "rwkv7_decoupled",
            "rwkv7_bs_ablation",
            "rwkv7_rk_matched_core",
            "rwkv7_rk_matched",
            "rwkv7_key_recovery_smoke",
            "rwkv7_key_recovery_main",
            "rwkv7_decp_matched",
            "rwkv7_gap_decomp",
            "rwkv7_ffn_decomp",
            "rwkv7_mstep_compare",
            "rwkv7_hetero_T4",
            "rwkv7_hetero_T2",
            "rwkv7_global_T4_sq",
            "rwkv7_goose_T4_sq",
        ),
        default="rwkv7_smoke",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--ff-width", type=int, default=256)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--eval-every", type=int, default=30)
    parser.add_argument("--val-windows", type=int, default=64)
    parser.add_argument("--calib-windows", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--rate-lambda", type=float, default=0.50)
    parser.add_argument("--surrogate", default="atan")
    parser.add_argument("--surr-alpha", type=float, default=2.0)
    parser.add_argument("--eval-test", action="store_true")
    parser.add_argument("--save-ckpt", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)

    data: E1Data = prepare_corpus(args.data_dir, load_test=args.eval_test)
    arms = get_rwkv_arm_configs(args.arm_set)
    code_hashes = source_hashes("Experiments/train_lm.py")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    units_dir = args.output_dir / f"units_{args.arm_set}_L{args.n_layers}_s{args.max_steps}"
    units_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    t_all = time.perf_counter()
    for seed in args.seeds:
        for cfg in arms:
            unit_path = units_dir / f"seed{seed}_{_safe_arm_filename(cfg['name'])}.json"
            if unit_path.exists():
                rec = json.loads(unit_path.read_text(encoding="utf-8"))
                if (not args.eval_test) or (rec.get("heldout_test") is not None):
                    results.append(rec)
                    print(f"[seed {seed}] {cfg['name']:<24} [cached] val_nll={rec['val']['nll']:.4f}", flush=True)
                    continue

            rec = run_rwkv_arm(
                cfg,
                data.train,
                data.internal_val,
                seed=seed,
                n_layers=args.n_layers,
                width=args.width,
                heads=args.heads,
                ff_width=args.ff_width,
                max_steps=args.max_steps,
                eval_every=args.eval_every,
                val_windows=args.val_windows,
                calib_windows=args.calib_windows,
                lr=args.lr,
                rate_lambda=args.rate_lambda,
                surrogate=args.surrogate,
                surr_alpha=args.surr_alpha,
                device=device,
                data_test=(data.heldout_test if args.eval_test else None),
                ckpt_path=(units_dir / f"seed{seed}_{_safe_arm_filename(cfg['name'])}.pt" if args.save_ckpt else None),
            )
            _atomic_write_json(unit_path, rec)
            results.append(rec)

            val = rec["val"]
            wkv = val["wkv_layers"]
            w_mean = sum(d["w_mean"] for d in wkv.values()) / max(len(wkv), 1)
            a_mean = sum(d["a_mean"] for d in wkv.values()) / max(len(wkv), 1)
            neg_e = sum(d["a_neg_eig_frac"] for d in wkv.values()) / max(len(wkv), 1)
            s_max = max((d["state_abs_max"] for d in wkv.values()), default=0.0)
            rates = val["sites"]
            r_str = ",".join(f"{s}={rates[s]['rate']:.3f}" for s in ("r", "k", "v", "D") if s in rates) or "continuous"
            test_str = ""
            if rec["heldout_test"] is not None:
                ht = rec["heldout_test"]
                test_str = f" | TEST nll={ht['nll']:.4f} acc={ht['acc']*100:5.2f}%"
            print(
                f"[seed {seed}] {cfg['name']:<24} params={rec['params']:>7} "
                f"val_nll={val['nll']:.4f} ppl={val['ppl']:6.2f} acc={val['acc']*100:5.2f}%{test_str} "
                f"| {r_str} ; w={w_mean:.3f} a={a_mean:.3f} negEig={neg_e*100:4.1f}% |S|max={s_max:.2f} "
                f"({rec['elapsed_seconds']:.1f}s)",
                flush=True,
            )

    summary = {
        "version": VERSION,
        "arm_set": args.arm_set,
        "code_sha256": code_hashes,
        "seeds": args.seeds,
        "n_layers": args.n_layers,
        "width": args.width,
        "heads": args.heads,
        "ff_width": args.ff_width,
        "max_steps": args.max_steps,
        "batch_size": BATCH_SIZE,
        "calib_windows": min(CALIB_WINDOWS, args.calib_windows),
        "eval_every": args.eval_every,
        "val_windows": args.val_windows,
        "lr": args.lr,
        "rate_lambda": args.rate_lambda,
        "eval_test": args.eval_test,
        "device": str(device),
        "total_elapsed_seconds": time.perf_counter() - t_all,
        "results": results,
    }
    seed_tag = "-".join(str(s) for s in args.seeds)
    out_path = args.output_dir / f"summary_{args.arm_set}_L{args.n_layers}_s{args.max_steps}_seeds{seed_tag}.json"
    _atomic_write_json(out_path, summary)
    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"\nSaved: {out_path}\nSHA-256: {digest}", flush=True)


if __name__ == "__main__":
    main()
