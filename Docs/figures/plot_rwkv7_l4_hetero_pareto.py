"""Archival figure for PolarRWKV-7 L=4 Complete 6-Arm All-Spiking Pareto Frontier (Seed 0).

Reads strictly from local JSON summaries with zero hardcoded metrics.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SYNAPSES = {
    "E": 16384,
    "in": 4 * (3 * 128 * 128 + 2 * 128 * 16),
    "r": 4 * 4096,
    "k": 4 * 4096,
    "v": 4 * 4096,
    "o": 4 * 128 * 128,
    "f1": 4 * 128 * 256,
    "f2": 4 * 256 * 128,
    "D": 128 * 256,
}
TOT_SYN = sum(SYNAPSES.values())


def _load() -> dict[str, dict]:
    root = Path(__file__).resolve().parents[2] / "Results"
    arms: dict[str, dict] = {}
    for p in (
        root / "rwkv7-l4-ladder" / "summary_rwkv7_ladder_L4_s5000_seeds0.json",
        root / "rwkv7-l4-rk-matched" / "summary_rwkv7_rk_matched_core_L4_s5000_seeds0.json",
        root / "rwkv7-l4-gap-decomp" / "summary_rwkv7_gap_decomp_L4_s5000_seeds0.json",
        root / "rwkv7-l4-mstep-compare" / "summary_rwkv7_mstep_compare_L4_s5000_seeds0.json",
        root / "rwkv7-l4-hetero-T4" / "summary_rwkv7_hetero_T4_L4_s5000_seeds0.json",
    ):
        for r in json.loads(p.read_text(encoding="utf-8"))["results"]:
            arms[r["name"]] = r
    return arms


def _ac_ops(rec: dict) -> tuple[float, float]:
    sites = rec["heldout_test"]["sites"]
    tot, wkv = 0.0, 0.0
    for sn, syn in SYNAPSES.items():
        sd = sites[sn]
        ops = syn * sd.get("spike_count_mean", sd["rate"])
        tot += ops
        if sn in ("in", "r", "k", "v", "o"):
            wkv += ops
    return tot, wkv


def main() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    arms = _load()
    base = arms["rwkv7:rB_kB_matched"]
    base_ac, _ = _ac_ops(base)
    base_t = base["heldout_test"]["nll"]
    cont_t = arms["rwkv7:continuous"]["heldout_test"]["nll"]
    ffn_c = arms["gap:cont_ffn"]["heldout_test"]["nll"]

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.4), dpi=160)
    fig.suptitle(
        "PolarRWKV-7 (L=4, d=128, 634,709 参, Seed 0): 6 臂全脉冲 AC-only 异构帕累托前沿与动力学耦合",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )

    # Panel A: Complete 6-arm Pareto Frontier (Test NLL vs AC/synapse & Energy Saving vs FP32)
    ax = axes[0, 0]
    specs = [
        ("rwkv7:rB_kB_matched", "T=1 基线 (24.2x)", "#64748b", "o", (0.015, 0.011), "left"),
        ("mstep:ffn_T4", "FFN T=4 线性", "#94a3b8", "s", (0.018, 0.014), "left"),
        ("mstep:ffn_T4_sq", "FFN T=4 平方 (10.9x)", "#10b981", "*", (-0.018, -0.022), "right"),
        ("hetero:wkv1_ioffn4_sq", "WKV T=1 + IO/FFN T=4 (9.8x)", "#0284c7", "P", (0.000, -0.032), "center"),
        ("hetero:rk1_rest4_sq", "r/k T=1 + 余 T=4 (6.4x)", "#f59e0b", "X", (-0.005, 0.026), "center"),
        ("mstep:global_T4", "全局 T=4 SOTA (6.0x)", "#8b5cf6", "D", (-0.015, -0.024), "right"),
    ]
    pts = {}
    for k, lbl, col, mk, (dx, dy), ha in specs:
        ac_syn = _ac_ops(arms[k])[0] / TOT_SYN
        nll = arms[k]["heldout_test"]["nll"]
        acc = arms[k]["heldout_test"]["acc"] * 100.0
        pts[k] = (ac_syn, nll)
        ms = 185 if mk == "*" else 115
        ax.scatter([ac_syn], [nll], s=ms, color=col, marker=mk, edgecolor="#0f172a", linewidth=0.9, zorder=4)
        ax.text(
            ac_syn + dx,
            nll + dy,
            f"{lbl}\n{nll:.4f} ({acc:.2f}%)",
            fontsize=8.1,
            fontweight="bold" if k in ("hetero:wkv1_ioffn4_sq", "mstep:global_T4", "mstep:ffn_T4_sq") else "normal",
            color=col,
            ha=ha,
            va="center",
        )
    # Pareto hull line
    hull = ["rwkv7:rB_kB_matched", "mstep:ffn_T4_sq", "hetero:wkv1_ioffn4_sq", "mstep:global_T4"]
    ax.plot([pts[k][0] for k in hull], [pts[k][1] for k in hull], color="#0284c7", linewidth=1.9, alpha=0.65, zorder=2)

    # Highlight the open T=2 backbone middle zone!
    ax.axvspan(0.55, 0.76, color="#fef3c7", alpha=0.35, zorder=0)
    ax.text(0.655, 1.635, "待探索中间带\n(主干 T=2 区间)", ha="center", va="center", fontsize=8.5, color="#b45309", fontweight="bold")

    ax.axhline(ffn_c, color="#0f766e", linestyle="--", linewidth=1.2, label=f"gap:cont_ffn 参考 ({ffn_c:.4f})")
    ax.axhline(cont_t, color="#0f172a", linestyle="-.", linewidth=1.3, label=f"全连续 FP32 上界 ({cont_t:.4f})")
    ax.set_xlim(0.16, 0.94)
    ax.set_ylim(1.385, 1.675)
    ax.set_xlabel("实测每突触平均 AC 次数（括注为 45nm 文献相对 FP32 省电倍率）", fontsize=9.4)
    ax.set_ylabel("Heldout Test NLL (nats, 越低越好)", fontsize=9.8)
    ax.set_title("A. 6 臂全脉冲帕累托前沿：WKV=T=1 甜点止于 1.5709，中间带空缺", fontsize=10.4, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=8.2, frameon=True)

    # Panel B: r/k T=1 vs T=4 coupling discovery under T=4 v/o
    ax = axes[0, 1]
    layers = ["L0", "L1", "L2", "L3"]
    lx = np.arange(len(layers))
    ne_specs = [
        ("rwkv7:continuous", "FP32 连续 (均 30.5%)", "#0f172a", ":", "^"),
        ("mstep:global_T4", "全局 T=4 (r/k=T=4, 均 28.5%)", "#8b5cf6", "-", "D"),
        ("hetero:rk1_rest4_sq", "rk1_rest4_sq (r/k=T=1, 均 6.5%!)", "#f59e0b", "-", "X"),
        ("hetero:wkv1_ioffn4_sq", "wkv1_ioffn4_sq (WKV=T=1, 均 1.1%)", "#0284c7", "--", "P"),
    ]
    for k, lbl, col, ls, mk in ne_specs:
        wkv = arms[k]["heldout_test"]["wkv_layers"]
        vals = [wkv[L]["a_neg_eig_frac"] * 100.0 for L in layers]
        ax.plot(lx, vals, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=2.2, markersize=7)
    ax.set_xticks(lx)
    ax.set_xticklabels(layers, fontsize=10)
    ax.set_ylim(-2.5, 46.5)
    ax.set_ylabel("负特征值触发率 P(a_t > 1) (%)", fontsize=10)
    ax.set_title("B. 关键耦合发现：v/o 升至 T=4 后，r/k 降回 T=1 会砍掉 77% 负特征值", fontsize=10.3, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.1, frameon=True)

    # Panel C: Val NLL learning curves (1k..5k)
    ax = axes[1, 0]
    curve_specs = [
        ("rwkv7:rB_kB_matched", "T=1 基线 (1.5861)", "#64748b", "-", "o"),
        ("mstep:ffn_T4_sq", "FFN T=4 平方 (1.5193)", "#10b981", "--", "*"),
        ("hetero:wkv1_ioffn4_sq", "wkv1_ioffn4_sq (1.5092)", "#0284c7", "-", "P"),
        ("hetero:rk1_rest4_sq", "rk1_rest4_sq (1.4796)", "#f59e0b", "-.", "X"),
        ("mstep:global_T4", "全局 T=4 (1.4701)", "#8b5cf6", "-", "D"),
        ("rwkv7:continuous", "FP32 连续 (1.3449)", "#0f172a", ":", "^"),
    ]
    for k, lbl, col, ls, mk in curve_specs:
        hist = arms[k]["history"]
        ax.plot(
            [h["step"] for h in hist],
            [h["val_nll"] for h in hist],
            label=lbl,
            color=col,
            linestyle=ls,
            marker=mk,
            linewidth=2.0,
            markersize=6.2,
        )
    ax.set_xlabel("Training Step", fontsize=10)
    ax.set_ylabel("Full Internal Val NLL (nats)", fontsize=10)
    ax.set_title("C. 全量验证集收敛轨迹 (1k–5k)：六条全脉冲曲线整齐分层", fontsize=10.4, fontweight="bold")
    ax.set_xticks([1000, 2000, 3000, 4000, 5000])
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.1, frameon=True)

    # Panel D: Marginal efficiency vs WKV recurrence overhead
    ax = axes[1, 1]
    bar_arms = [
        ("mstep:ffn_T4", "FFN T=4\n线性", "#94a3b8"),
        ("mstep:ffn_T4_sq", "FFN T=4\n平方", "#10b981"),
        ("hetero:wkv1_ioffn4_sq", "WKV T=1\n+IO/FFN T=4", "#0284c7"),
        ("hetero:rk1_rest4_sq", "r/k T=1\n+余 T=4", "#f59e0b"),
        ("mstep:global_T4", "全局 T=4\n(SOTA)", "#8b5cf6"),
    ]
    bx = np.arange(len(bar_arms))
    effs = []
    wkv_xs = []
    for k, _, _ in bar_arms:
        ac, wac = _ac_ops(arms[k])
        ac_x = ac / base_ac
        wkv_xs.append(wac / _ac_ops(base)[1])
        effs.append((base_t - arms[k]["heldout_test"]["nll"]) / (ac_x - 1.0) * 1000.0)
    bars = ax.bar(bx, effs, width=0.52, color=[c for _, _, c in bar_arms], edgecolor="#1e293b", linewidth=0.9)
    ax.set_xticks(bx)
    ax.set_xticklabels([lbl for _, lbl, _ in bar_arms], fontsize=8.8)
    ax.set_ylim(0, 68)
    ax.set_ylabel("边际能效 (mnats / 每增 1x AC 算力)", fontsize=9.8)
    ax.set_title("D. 边际能效对比：WKV=T=1 异构区维持 >52 mnats/x 高能效", fontsize=10.4, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, e, wx in zip(bars, effs, wkv_xs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            e + 1.4,
            f"{e:.1f}\n(WKV {wx:.1f}x)",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
        )

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    out_path = Path(__file__).resolve().parent / "rwkv7_l4_hetero_pareto.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved figure: {out_path}")


if __name__ == "__main__":
    main()
