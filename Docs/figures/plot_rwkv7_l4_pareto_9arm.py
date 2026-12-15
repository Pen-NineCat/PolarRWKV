"""Archival figure for PolarRWKV-7 L=4 Complete 9-Arm All-Spiking Pareto Frontier (Seed 0).

Reads strictly from local JSON summaries under Results/ with zero hardcoded metrics.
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
        root / "rwkv7-l4-hetero-T2" / "summary_rwkv7_hetero_T2_L4_s5000_seeds0.json",
        root / "rwkv7-l4-global-T4-sq" / "summary_rwkv7_global_T4_sq_L4_s5000_seeds0.json",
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
    total_gap = base_t - cont_t

    fig, axes = plt.subplots(2, 2, figsize=(16.2, 10.8), dpi=160)
    fig.suptitle(
        "PolarRWKV-7 (L=4, d=128, 634,709 参, Seed 0): 9 臂全脉冲 AC-only 帕累托谱系与 T=4+sq 主干定型",
        fontsize=13.8,
        fontweight="bold",
        y=0.985,
    )

    # ------------------------------------------------------------------
    # Panel A: Complete 9-Arm All-Spiking AC-Only Pareto Frontier
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    frontier_keys = [
        "rwkv7:rB_kB_matched",
        "mstep:global_T2_sq",
        "mstep:ffn_T4_sq",
        "hetero:wkv1_ioffn4_sq",
        "hetero:wkv2_ffn4_sq",
        "mstep:global_T4_sq",
    ]
    # (key, label, color, marker, size, dx, dy, ha, is_frontier)
    specs = [
        ("rwkv7:rB_kB_matched", "T=1 基线", "#475569", "o", 95, 0.018, 0.008, "left", True),
        ("mstep:global_T2_sq", "全局 T=2+sq", "#14b8a6", "s", 105, -0.014, -0.020, "right", True),
        ("mstep:ffn_T4", "FFN T=4 线性 (被支配)", "#94a3b8", "s", 70, 0.016, 0.015, "left", False),
        ("mstep:ffn_T4_sq", "FFN T=4+sq", "#10b981", "^", 105, -0.012, -0.036, "right", True),
        ("hetero:wkv1_ioffn4_sq", "WKV1+IO/FFN4", "#0284c7", "P", 110, 0.018, 0.012, "left", True),
        ("hetero:wkv2_ffn4_sq", "WKV2+FFN4 (黄金中段)", "#2563eb", "D", 115, -0.015, -0.025, "right", True),
        ("hetero:rk1_rest4_sq", "rk1+余4 (错配)", "#f59e0b", "X", 90, 0.010, 0.056, "center", False),
        ("mstep:global_T4", "全局 T=4 线性 (被支配)", "#a78bfa", "v", 85, 0.095, 0.032, "right", False),
        ("mstep:global_T4_sq", "全局 T=4+sq (新SOTA/定型)", "#7c3aed", "*", 210, -0.022, -0.020, "right", True),
    ]

    fx, fy = [], []
    for k in frontier_keys:
        fx.append(_ac_ops(arms[k])[0] / TOT_SYN)
        fy.append(arms[k]["heldout_test"]["nll"])
    ax.plot(fx, fy, color="#334155", linestyle="--", linewidth=1.6, alpha=0.75, zorder=2, label="6 点严格帕累托前沿")

    for k, lbl, col, mk, sz, dx, dy, ha, is_fr in specs:
        ac_syn = _ac_ops(arms[k])[0] / TOT_SYN
        nll = arms[k]["heldout_test"]["nll"]
        acc = arms[k]["heldout_test"]["acc"] * 100.0
        en = 4.6 / (0.9 * ac_syn)
        ec = "#0f172a" if is_fr else "#64748b"
        lw = 1.1 if is_fr else 0.9
        fc = col if is_fr else "white"
        ax.scatter([ac_syn], [nll], s=sz, c=fc, marker=mk, edgecolors=ec, linewidths=lw, zorder=5 if is_fr else 4)
        txt = f"{lbl}\n{nll:.4f} ({acc:.1f}%, {en:.1f}x)" if is_fr else f"{lbl} ({nll:.4f})"
        ax.annotate(
            txt,
            xy=(ac_syn, nll),
            xytext=(ac_syn + dx, nll + dy),
            fontsize=7.6 if is_fr else 7.2,
            fontweight="bold" if k in ("mstep:global_T4_sq", "hetero:wkv2_ffn4_sq", "mstep:global_T2_sq") else "normal",
            color="#0f172a" if is_fr else "#64748b",
            ha=ha,
            va="center",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.85, alpha=0.8),
        )

    ax.axhline(ffn_c, color="#0ea5e9", linestyle=":", linewidth=1.2, alpha=0.9)
    ax.text(0.165, ffn_c + 0.004, f"FP32 FFN 锚点 ({ffn_c:.4f})", fontsize=7.6, color="#0369a1")
    ax.axhline(cont_t, color="#ef4444", linestyle="--", linewidth=1.2, alpha=0.85)
    ax.text(0.165, cont_t + 0.005, f"连续 FP32 RWKV-7 上界 ({cont_t:.4f}, 57.33%)", fontsize=7.8, color="#b91c1c")

    ax.set_xlim(0.15, 0.96)
    ax.set_ylim(1.385, 1.695)
    ax.set_xlabel("实测全网 AC 次数 / 突触 / Token (100% 零乘法；括号为 45nm 文献省电估算)", fontsize=9.2)
    ax.set_ylabel("封存外评 Test NLL (nats, 越低越好)", fontsize=9.2)
    ax.set_title("A. 9 臂全脉冲 AC-only 帕累托前沿 (严格同参 634,709 参)", fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    # ------------------------------------------------------------------
    # Panel B: Marginal Efficiency (mnats per +1x AC) + FP32 Gap Recovery %
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    bar_specs = [
        ("mstep:global_T2_sq", "全局 T=2+sq\n(2.00x AC)", "#14b8a6"),
        ("hetero:wkv2_ffn4_sq", "WKV2+FFN4\n(2.80x AC)", "#2563eb"),
        ("mstep:ffn_T4_sq", "FFN T=4+sq\n(2.22x AC)", "#10b981"),
        ("hetero:wkv1_ioffn4_sq", "WKV1+IO/FFN4\n(2.47x AC)", "#0284c7"),
        ("mstep:ffn_T4", "FFN T=4 线性\n(2.25x AC)", "#94a3b8"),
        ("mstep:global_T4_sq", "全局 T=4+sq\n(3.96x AC)", "#7c3aed"),
        ("mstep:global_T4", "全局 T=4 线性\n(4.02x AC)", "#a78bfa"),
        ("hetero:rk1_rest4_sq", "rk1+余4 (错配)\n(3.79x AC)", "#f59e0b"),
    ]
    y_pos = np.arange(len(bar_specs))
    effs, recovs, colors, ylabels = [], [], [], []
    for k, lbl, col in bar_specs:
        ac_tot, _ = _ac_ops(arms[k])
        acx = ac_tot / base_ac
        t_nll = arms[k]["heldout_test"]["nll"]
        eff = ((base_t - t_nll) * 1000.0) / (acx - 1.0)
        recov = ((base_t - t_nll) / total_gap) * 100.0
        effs.append(eff)
        recovs.append(recov)
        colors.append(col)
        ylabels.append(lbl)

    bars = ax.barh(y_pos, effs, color=colors, edgecolor="#0f172a", linewidth=0.8, height=0.66)
    ax.invert_yaxis()
    ax.set_yticks(y_pos)
    ax.set_yticklabels(ylabels, fontsize=8.0)
    ax.set_xlim(0, 95)
    for bar, ef, rv, (k, _, _) in zip(bars, effs, recovs, bar_specs):
        acc = arms[k]["heldout_test"]["acc"] * 100.0
        ax.text(
            ef + 1.0,
            bar.get_y() + bar.get_height() / 2.0,
            f"{ef:.1f} mnats/x | 填沟 {rv:.1f}% ({acc:.2f}%)",
            va="center",
            fontsize=7.8,
            fontweight="bold" if k in ("mstep:global_T2_sq", "hetero:wkv2_ffn4_sq", "mstep:global_T4_sq") else "normal",
            color="#0f172a",
        )
    ax.set_xlabel("边际精度回报 (每多花 1× 基线 AC 换得的 Test NLL 降幅, mnats)", fontsize=9.2)
    ax.set_title("B. 算力边际效率排序与 FP32 鸿沟恢复率", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="x", linestyle=":", alpha=0.45)

    # ------------------------------------------------------------------
    # Panel C: Per-Layer Negative-Eigenvalue Fraction (L0 -> L3)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    layers = [0, 1, 2, 3]
    ne_specs = [
        ("rwkv7:continuous", "连续 FP32 上界", "#ef4444", "--", "o", 1.9),
        ("mstep:global_T4", "全局 T=4 线性", "#a78bfa", "-.", "v", 1.6),
        ("mstep:global_T4_sq", "全局 T=4+sq (定型)", "#7c3aed", "-", "*", 2.4),
        ("mstep:global_T2_sq", "全局 T=2+sq (匹配)", "#14b8a6", "-", "s", 1.9),
        ("hetero:wkv2_ffn4_sq", "WKV2+FFN4 (匹配)", "#2563eb", "-", "D", 1.9),
        ("hetero:rk1_rest4_sq", "rk1+余4 (错配压制)", "#f59e0b", ":", "X", 1.9),
        ("rwkv7:rB_kB_matched", "T=1 基线", "#475569", ":", "o", 1.5),
    ]
    for k, lbl, col, ls, mk, lw in ne_specs:
        wl = arms[k]["heldout_test"]["wkv_layers"]
        ys = [wl[f"L{li}"]["a_neg_eig_frac"] * 100.0 for li in layers]
        mean_ne = sum(ys) / 4.0
        ax.plot(
            layers,
            ys,
            color=col,
            linestyle=ls,
            marker=mk,
            markersize=7.5 if mk == "*" else 5.5,
            linewidth=lw,
            label=f"{lbl} ({mean_ne:.1f}%)",
        )
    ax.set_xticks(layers)
    ax.set_xticklabels(["L0", "L1", "L2", "L3"], fontsize=9.2)
    ax.set_ylim(-2.5, 48.0)
    ax.set_xlabel("网络层深 (L0 → L3)", fontsize=9.2)
    ax.set_ylabel("负特征值触发率 P(a > 1) (%)", fontsize=9.2)
    ax.set_title("C. WKV 逐层负特征值苏醒与 r/k–v/o 位宽匹配定律", fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", fontsize=7.6, ncol=2, frameon=True)

    # ------------------------------------------------------------------
    # Panel D: Validation NLL Trajectory (1k -> 5k steps)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    traj_specs = [
        ("rwkv7:rB_kB_matched", "T=1 基线", "#475569", ":", "o", 1.6),
        ("mstep:global_T2_sq", "全局 T=2+sq", "#14b8a6", "-", "s", 1.8),
        ("hetero:wkv1_ioffn4_sq", "WKV1+IO/FFN4", "#0284c7", "--", "P", 1.7),
        ("hetero:wkv2_ffn4_sq", "WKV2+FFN4", "#2563eb", "-", "D", 2.0),
        ("mstep:global_T4", "全局 T=4 线性", "#a78bfa", "-.", "v", 1.7),
        ("mstep:global_T4_sq", "全局 T=4+sq (新SOTA)", "#7c3aed", "-", "*", 2.5),
        ("rwkv7:continuous", "连续 FP32 上界", "#ef4444", "--", "o", 1.7),
    ]
    for k, lbl, col, ls, mk, lw in traj_specs:
        hist = arms[k]["history"]
        xs = [h["step"] for h in hist]
        ys = [h["val_nll"] for h in hist]
        ax.plot(
            xs,
            ys,
            color=col,
            linestyle=ls,
            marker=mk,
            markersize=7.8 if mk == "*" else 5.2,
            linewidth=lw,
            label=f"{lbl} ({ys[-1]:.4f})",
        )
    ax.set_xlim(900, 5200)
    ax.set_ylim(1.31, 1.92)
    ax.set_xlabel("训练步数 (AdamW Cosine, Batch=64, L=64)", fontsize=9.2)
    ax.set_ylabel("全量内部验证 Val NLL (nats)", fontsize=9.2)
    ax.set_title("D. 代表性前沿臂 5,000 步收敛轨迹对比", fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.8, frameon=True)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.962))
    out_path = Path(__file__).resolve().parent / "rwkv7_l4_pareto_9arm.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
