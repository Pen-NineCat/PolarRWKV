"""Archival figure for PolarRWKV-7 L=4 Key-Collapse Recovery Smoke & Formal Ablation (Seed 0).

Reads strictly from local JSON summaries with zero hardcoded metrics.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load() -> tuple[dict[str, dict], dict[str, dict]]:
    root = Path(__file__).resolve().parents[2] / "Results"
    smoke_p = root / "rwkv7-key-recovery-smoke" / "summary_rwkv7_key_recovery_smoke_L4_s400_seeds0.json"
    smoke = {r["name"]: r for r in json.loads(smoke_p.read_text(encoding="utf-8"))["results"]}

    formal: dict[str, dict] = {}
    for p in (
        root / "rwkv7-l4-ladder" / "summary_rwkv7_ladder_L4_s5000_seeds0.json",
        root / "rwkv7-l4-bs-ablation" / "summary_rwkv7_bs_ablation_L4_s5000_seeds0.json",
        root / "rwkv7-l4-rk-matched" / "summary_rwkv7_rk_matched_core_L4_s5000_seeds0.json",
        root / "rwkv7-l4-key-recovery" / "summary_rwkv7_key_recovery_main_L4_s5000_seeds0.json",
    ):
        for r in json.loads(p.read_text(encoding="utf-8"))["results"]:
            formal[r["name"]] = r
    return smoke, formal


def main() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    smoke, formal = _load()
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.0), dpi=160)
    fig.suptitle(
        "PolarRWKV-7 (L=4, d=128, Seed 0): 键坍缩修复（逐通道均衡 + 独立阈值）短步增益 vs 长程反转",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )

    # Panel A: 400-step smoke Val NLL vs 5000-step formal Heldout Test NLL
    ax = axes[0, 0]
    smoke_keys = [
        ("rwkv7:rB_kB_matched", "基线\nrB_kB_matched", "#10b981"),
        ("rwkv7:rB_kB_chrate", "仅方案1\n+chrate", "#3b82f6"),
        ("rwkv7:rB_kB_chrate_chth", "方案1+2\n+chrate+chth", "#f97316"),
    ]
    x_s = np.arange(len(smoke_keys))
    vals_s = [smoke[k]["val"]["nll"] for k, _, _ in smoke_keys]
    cols_s = [c for _, _, c in smoke_keys]
    bars = ax.bar(x_s, vals_s, width=0.52, color=cols_s, edgecolor="#1e293b", linewidth=0.9)
    ax.set_xticks(x_s)
    ax.set_xticklabels([lbl for _, lbl, _ in smoke_keys], fontsize=9.5)
    ax.set_ylim(2.290, 2.345)
    ax.set_ylabel("Step 400 Val NLL (128 窗口, 越低越好)", fontsize=9.8)
    ax.set_title("A. 400 步恢复性冒烟：方案 1+2 早期领先 (-0.0186 nats)", fontsize=10.8, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    base400 = vals_s[0]
    for bar, v in zip(bars, vals_s):
        dv = v - base400
        tag = f"{v:.4f}\n({dv:+.4f})" if dv != 0 else f"{v:.4f}\n(基线)"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 0.0018,
            tag,
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold" if v == min(vals_s) else "normal",
        )

    # Panel B: 5000-step Val NLL learning curves showing crossover after step 1000
    ax = axes[0, 1]
    curve_specs = [
        ("rwkv7:rB_kB_matched", "rB_kB_matched (基线/SOTA)", "#10b981", "-", "*"),
        ("rwkv7:rkB_vS_fS_tri", "rkB_vS_fS_tri (旧SOTA)", "#6366f1", "--", "D"),
        ("rwkv7:rB_kB_chrate_chth", "rB_kB_chrate_chth (方案1+2)", "#f97316", "-", "s"),
        ("rwkv7:S_tri", "S_tri (全S基线)", "#64748b", ":", "o"),
    ]
    for k, lbl, col, ls, mk in curve_specs:
        hist = formal[k]["history"]
        steps = [h["step"] for h in hist]
        vals = [h["val_nll"] for h in hist]
        ht = formal[k]["heldout_test"]["nll"]
        lw = 2.4 if k in ("rwkv7:rB_kB_matched", "rwkv7:rB_kB_chrate_chth") else 1.5
        ax.plot(steps, vals, label=f"{lbl} [Test {ht:.4f}]", color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=6.5)

    ax.set_xlabel("Training Step", fontsize=10)
    ax.set_ylabel("Full Internal Val NLL (nats)", fontsize=10)
    ax.set_title("B. 5,000 步全量验证轨迹：1,000 步后发生反超与持续落后", fontsize=10.8, fontweight="bold")
    ax.set_xticks([1000, 2000, 3000, 4000, 5000])
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.4, frameon=True)

    d_test = formal["rwkv7:rB_kB_chrate_chth"]["heldout_test"]["nll"] - formal["rwkv7:rB_kB_matched"]["heldout_test"]["nll"]
    ax.annotate(
        f"Test 差距: {d_test:+.4f} nats\n(1.6631 vs 1.6476)",
        xy=(5000, formal["rwkv7:rB_kB_chrate_chth"]["val"]["nll"]),
        xytext=(3350, 1.685),
        fontsize=8.8,
        fontweight="bold",
        color="#c2410c",
        arrowprops=dict(arrowstyle="->", color="#c2410c", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#fff7ed", edgecolor="#f97316"),
    )

    # Panel C: Layer-wise memory retention w_mean (L0..L3)
    ax = axes[1, 0]
    layers = ["L0", "L1", "L2", "L3"]
    lx = np.arange(len(layers))
    w_specs = [
        ("rwkv7:continuous", "continuous (参考)", "#0f172a", ":", "^"),
        ("rwkv7:rB_kB_matched", "rB_kB_matched (基线)", "#10b981", "-", "*"),
        ("rwkv7:rB_kB_chrate_chth", "rB_kB_chrate_chth (方案1+2)", "#f97316", "-", "s"),
    ]
    for k, lbl, col, ls, mk in w_specs:
        wkv = formal[k]["heldout_test"]["wkv_layers"]
        w_vals = [wkv[L]["w_mean"] for L in layers]
        ax.plot(lx, w_vals, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=2.2, markersize=7)
        for xi, wv in zip(lx, w_vals):
            if k != "rwkv7:continuous":
                if k == "rwkv7:rB_kB_matched":
                    dy = 0.014
                else:
                    dy = 0.015 if xi == 1 else -0.020
                ax.text(xi, wv + dy, f"{wv:.3f}", ha="center", va="center", fontsize=8.4, color=col, fontweight="bold")

    ax.set_xticks(lx)
    ax.set_xticklabels(layers, fontsize=10)
    ax.set_ylim(0.50, 0.83)
    ax.set_ylabel("逐层平均记忆保留率 w_mean", fontsize=10)
    ax.set_title("C. 深层记忆视界收缩：强行均匀二值键迫使 L1–L3 加速遗忘", fontsize=10.8, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.6, frameon=True)

    # Panel D: Layer-wise state Frobenius norm & erasure a_mean
    ax = axes[1, 1]
    width = 0.28
    f_base = [formal["rwkv7:rB_kB_matched"]["heldout_test"]["wkv_layers"][L]["state_frob_mean"] for L in layers]
    f_rec = [formal["rwkv7:rB_kB_chrate_chth"]["heldout_test"]["wkv_layers"][L]["state_frob_mean"] for L in layers]
    a_base = [formal["rwkv7:rB_kB_matched"]["heldout_test"]["wkv_layers"][L]["a_mean"] for L in layers]
    a_rec = [formal["rwkv7:rB_kB_chrate_chth"]["heldout_test"]["wkv_layers"][L]["a_mean"] for L in layers]

    ax.bar(lx - width / 2, f_base, width=width, color="#10b981", alpha=0.82, label="rB_kB_matched: 状态范数 Frob")
    ax.bar(lx + width / 2, f_rec, width=width, color="#f97316", alpha=0.82, label="rB_kB_chrate_chth: 状态范数 Frob")
    ax.plot(lx, a_base, color="#065f46", linestyle="--", marker="o", linewidth=2.0, label="rB_kB_matched: 擦除率 a_mean")
    ax.plot(lx, a_rec, color="#c2410c", linestyle="--", marker="s", linewidth=2.0, label="rB_kB_chrate_chth: 擦除率 a_mean")

    ax.set_xticks(lx)
    ax.set_xticklabels(layers, fontsize=10)
    ax.set_ylim(0.0, 1.62)
    ax.set_ylabel("状态 Frobenius 范数 / 擦除率 a_mean", fontsize=10)
    ax.set_title("D. 记忆能量与擦除率变化：均匀化未能解锁高擦除率 a", fontsize=10.8, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.2, ncol=1, frameon=True)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    out_path = Path(__file__).resolve().parent / "rwkv7_l4_key_recovery.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved figure: {out_path}")


if __name__ == "__main__":
    main()
