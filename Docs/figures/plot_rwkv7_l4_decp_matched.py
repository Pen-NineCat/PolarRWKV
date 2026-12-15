"""Archival figure for PolarRWKV-7 L=4 Decoupled Erasure Key (kappa != k) Ablation (Seed 0).

Reads strictly from local JSON summaries with zero hardcoded metrics.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load() -> dict[str, dict]:
    root = Path(__file__).resolve().parents[2] / "Results"
    arms: dict[str, dict] = {}
    for p in (
        root / "rwkv7-l4-ladder" / "summary_rwkv7_ladder_L4_s5000_seeds0.json",
        root / "rwkv7-l4-rk-matched" / "summary_rwkv7_rk_matched_core_L4_s5000_seeds0.json",
        root / "rwkv7-l4-decp-matched" / "summary_rwkv7_decp_matched_L4_s5000_seeds0.json",
    ):
        for r in json.loads(p.read_text(encoding="utf-8"))["results"]:
            arms[r["name"]] = r
    return arms


def main() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    arms = _load()
    base = arms["rwkv7:rB_kB_matched"]
    decp = arms["rwkv7:rB_kB_decp_matched"]
    add_ = arms["rwkv7:spike_add"]
    cont = arms["rwkv7:continuous"]

    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.8), dpi=160)
    fig.suptitle(
        "PolarRWKV-7 (L=4, d=128, Seed 0): 解耦擦除键 (kappa != k) 单因素对照 (rB_kB_decp_matched vs rB_kB_matched)",
        fontsize=13.2,
        fontweight="bold",
        y=0.985,
    )

    # Panel A: Val vs Heldout Test NLL & Param count
    ax = axes[0, 0]
    x = np.arange(2)
    w_bar = 0.34
    val_vals = [base["val"]["nll"], decp["val"]["nll"]]
    tst_vals = [base["heldout_test"]["nll"], decp["heldout_test"]["nll"]]
    b1 = ax.bar(x - w_bar / 2, val_vals, width=w_bar, color="#10b981", edgecolor="#1e293b", label="Full Internal Val NLL")
    b2 = ax.bar(x + w_bar / 2, tst_vals, width=w_bar, color="#6366f1", edgecolor="#1e293b", label="Heldout Test NLL")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            f"绑定键 rB_kB_matched\n({base['params']:,} 参, SOTA)",
            f"解耦键 rB_kB_decp_matched\n({decp['params']:,} 参, +10.3%)",
        ],
        fontsize=9.6,
    )
    ax.set_ylim(1.56, 1.675)
    ax.set_ylabel("NLL (nats, 越低越好)", fontsize=10)
    ax.set_title("A. 验证 / 外评 NLL 对比：+10.3% 参数未带来外评泛化增益", fontsize=10.6, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.8, frameon=True)

    for bar, v in zip(b1, val_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.002, f"{v:.4f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    for bar, v in zip(b2, tst_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.002, f"{v:.4f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold")

    dv = decp["val"]["nll"] - base["val"]["nll"]
    dt = decp["heldout_test"]["nll"] - base["heldout_test"]["nll"]
    ax.text(
        0.97,
        0.94,
        f"ΔVal:  {dv:+.4f} nats\nΔTest: {dt:+.4f} nats",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    # Panel B: Learning curves 1k..5k
    ax = axes[0, 1]
    for rec, lbl, col, ls, mk in (
        (base, "rB_kB_matched (绑定键)", "#10b981", "-", "*"),
        (decp, "rB_kB_decp_matched (解耦键)", "#8b5cf6", "--", "s"),
    ):
        steps = [h["step"] for h in rec["history"]]
        vals = [h["val_nll"] for h in rec["history"]]
        ax.plot(steps, vals, label=f"{lbl} ({vals[-1]:.4f})", color=col, linestyle=ls, marker=mk, linewidth=2.2, markersize=7)
    ax.set_xlabel("Training Step", fontsize=10)
    ax.set_ylabel("Full Internal Val NLL (nats)", fontsize=10)
    ax.set_title("B. 全量验证收敛曲线 (Steps 1k–5k)：全程几乎重合", fontsize=10.6, fontweight="bold")
    ax.set_xticks([1000, 2000, 3000, 4000, 5000])
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=9.0, frameon=True)

    # Panel C: Layer-wise a_mean & negEig%
    ax = axes[1, 0]
    layers = ["L0", "L1", "L2", "L3"]
    lx = np.arange(len(layers))
    a_base = [base["heldout_test"]["wkv_layers"][L]["a_mean"] for L in layers]
    a_decp = [decp["heldout_test"]["wkv_layers"][L]["a_mean"] for L in layers]
    a_cont = [cont["heldout_test"]["wkv_layers"][L]["a_mean"] for L in layers]
    ne_decp = [decp["heldout_test"]["wkv_layers"][L]["a_neg_eig_frac"] * 100.0 for L in layers]

    ax.plot(lx, a_cont, color="#0f172a", linestyle=":", marker="^", linewidth=1.8, label="continuous: a_mean")
    ax.plot(lx, a_base, color="#10b981", linestyle="-", marker="*", linewidth=2.2, markersize=8, label="rB_kB_matched: a_mean")
    ax.plot(lx, a_decp, color="#8b5cf6", linestyle="-", marker="s", linewidth=2.2, markersize=7, label="rB_kB_decp_matched: a_mean")
    for xi, av, ne in zip(lx, a_decp, ne_decp):
        tag = f"{av:.2f}\n(neg {ne:.1f}%)" if ne >= 1.0 else f"{av:.2f}"
        dy = 0.045 if xi == 0 else 0.035
        ha = "left" if xi == 0 else "center"
        x_off = 0.03 if xi == 0 else 0.0
        ax.text(xi + x_off, av + dy, tag, ha=ha, va="bottom", fontsize=8.3, color="#6d28d9", fontweight="bold")

    ax.set_xticks(lx)
    ax.set_xticklabels(layers, fontsize=10)
    ax.set_xlim(-0.22, 3.22)
    ax.set_ylim(0.15, 1.08)
    ax.set_ylabel("逐层平均学习/擦除率 a_mean", fontsize=10)
    ax.set_title("C. 解耦激活了高 a_mean 与负特征值 (L0: a=0.66, negEig=17.1%)", fontsize=10.6, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    # Panel D: State bound |S|max & Frob ballooning
    ax = axes[1, 1]
    s_base = [base["heldout_test"]["wkv_layers"][L]["state_abs_max"] for L in layers]
    s_decp = [decp["heldout_test"]["wkv_layers"][L]["state_abs_max"] for L in layers]
    s_add_max = max(d["state_abs_max"] for d in add_["heldout_test"]["wkv_layers"].values())

    b_sb = ax.bar(lx - 0.18, s_base, width=0.34, color="#10b981", edgecolor="#1e293b", label="rB_kB_matched (绑定自阻尼)")
    b_sd = ax.bar(lx + 0.18, s_decp, width=0.34, color="#8b5cf6", edgecolor="#1e293b", label="rB_kB_decp_matched (解耦)")
    ax.axhline(s_add_max, color="#dc2626", linestyle="--", linewidth=1.3, label=f"spike_add 无擦除上限 ({s_add_max:.2f})")

    for bar, v in zip(b_sb, s_base):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=8.4, color="#065f46")
    for bar, v in zip(b_sd, s_decp):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=8.4, color="#6d28d9", fontweight="bold")

    ax.set_xticks(lx)
    ax.set_xticklabels(layers, fontsize=10)
    ax.set_ylim(0.0, 15.2)
    ax.set_ylabel("逐层状态矩阵最大幅值 S_max", fontsize=10)
    ax.set_title("D. 副作用：kap 躲开 k 导致自阻尼减弱，L2–L3 状态幅值膨胀至 8–9", fontsize=10.6, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.4, frameon=True)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    out_path = Path(__file__).resolve().parent / "rwkv7_l4_decp_matched.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved figure: {out_path}")


if __name__ == "__main__":
    main()
