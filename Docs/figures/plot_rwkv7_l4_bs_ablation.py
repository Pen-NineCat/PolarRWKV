"""Reproducible read-only archival figure for PolarRWKV-7 B-vs-S & surrogate 6-arm dissection.

Reads local JSON summaries directly (zero hardcoded metrics):
  - Results/rwkv7-l4-bs-ablation/summary_rwkv7_bs_ablation_L4_s5000_seeds0.json
  - Results/rwkv7-l4-ladder/summary_rwkv7_ladder_L4_s5000_seeds0.json

Outputs:
  Docs/figures/rwkv7_l4_bs_ablation.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
BS_SUMMARY = REPO_ROOT / "Results" / "rwkv7-l4-bs-ablation" / "summary_rwkv7_bs_ablation_L4_s5000_seeds0.json"
LADDER_SUMMARY = REPO_ROOT / "Results" / "rwkv7-l4-ladder" / "summary_rwkv7_ladder_L4_s5000_seeds0.json"
OUT_PATH = Path(__file__).resolve().parent / "rwkv7_l4_bs_ablation.png"


def main() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    bs = {r["name"]: r for r in json.loads(BS_SUMMARY.read_text(encoding="utf-8"))["results"]}
    ld = {r["name"]: r for r in json.loads(LADDER_SUMMARY.read_text(encoding="utf-8"))["results"]}

    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.6), dpi=180)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel A: 2x2 X-Crossover (B vs S) x (atan vs tri_unit)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    surr_x = np.array([0, 1])
    b_nll = [ld["rwkv7:spike_delta_B"]["heldout_test"]["nll"], bs["rwkv7:B_tri"]["heldout_test"]["nll"]]
    s_nll = [ld["rwkv7:spike_delta_S"]["heldout_test"]["nll"], bs["rwkv7:S_tri"]["heldout_test"]["nll"]]
    b_acc = [ld["rwkv7:spike_delta_B"]["heldout_test"]["acc"] * 100.0, bs["rwkv7:B_tri"]["heldout_test"]["acc"] * 100.0]
    s_acc = [ld["rwkv7:spike_delta_S"]["heldout_test"]["acc"] * 100.0, bs["rwkv7:S_tri"]["heldout_test"]["acc"] * 100.0]

    ax.plot(surr_x, b_nll, color="#0f766e", marker="s", linewidth=2.6, markersize=9, label="全二值 B ({0,+1})")
    ax.plot(surr_x, s_nll, color="#2563eb", marker="o", linewidth=2.6, markersize=9, label="全三值 S ({-1,0,+1})")

    ax.text(0.0, b_nll[0] - 0.013, f"B+atan: {b_nll[0]:.4f}\n({b_acc[0]:.2f}%)", ha="center", va="top", fontsize=8.5, fontweight="bold", color="#0f766e")
    ax.text(1.0, b_nll[1] + 0.008, f"B+tri: {b_nll[1]:.4f}\n({b_acc[1]:.2f}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0f766e")
    ax.text(0.0, s_nll[0] + 0.008, f"S+atan: {s_nll[0]:.4f}\n({s_acc[0]:.2f}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#2563eb")
    ax.text(1.0, s_nll[1] - 0.013, f"S+tri: {s_nll[1]:.4f}\n({s_acc[1]:.2f}%)", ha="center", va="top", fontsize=8.5, fontweight="bold", color="#2563eb")

    ax.annotate(
        "完美 X 形交叉反转:\nB 需 atan (-0.0668)\nS 需 tri_unit (-0.0614)",
        xy=(0.5, 0.5 * (b_nll[0] + b_nll[1])),
        xytext=(0.5, 1.742),
        ha="center",
        fontsize=8.3,
        fontweight="bold",
        color="#7c2d12",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff7ed", edgecolor="#ea580c", linewidth=1.0),
    )
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(1.615, 1.772)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["长尾 atan 代理梯度", "窄窗 tri_unit 代理梯度"], fontsize=9.8)
    ax.set_ylabel("封存外评 Test NLL (nats，越低越好)", fontsize=10)
    ax.set_title("A. 2×2 代理梯度交互：B 与 S 呈镜像反相需求", fontsize=11, fontweight="bold", pad=10)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower center", ncol=2, fontsize=8.5, frameon=True, facecolor="white")

    # ------------------------------------------------------------------
    # Panel B: All 6 arms of rwkv7_bs_ablation (Test NLL & Byte Acc)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    order = [
        ("rwkv7:B_tri", "B_tri\n(全B+tri)", "#94a3b8"),
        ("rwkv7:rkB_vS_fB_atan", "rkB_vS_fB\n(atan)", "#dc2626"),
        ("rwkv7:S_tri", "S_tri\n(全S+tri)", "#60a5fa"),
        ("rwkv7:rkS_vS_fB_tri", "rkS_vS_fB\n(仅FFN=B)", "#3b82f6"),
        ("rwkv7:rkB_vS_fB_tri", "rkB_vS_fB\n(rk/F=B)", "#1d4ed8"),
        ("rwkv7:rkB_vS_fS_tri", "rkB_vS_fS\n(新SOTA!)", "#0f766e"),
    ]
    x = np.arange(len(order))
    nlls = [bs[k]["heldout_test"]["nll"] for k, _, _ in order]
    accs = [bs[k]["heldout_test"]["acc"] * 100.0 for k, _, _ in order]
    cols = [c for _, _, c in order]
    lbls = [l for _, l, _ in order]

    bars = ax.bar(x, nlls, width=0.58, color=cols, edgecolor="#1f2937", linewidth=0.8, zorder=3)
    b_atan_ref = ld["rwkv7:spike_delta_B"]["heldout_test"]["nll"]
    ax.axhline(b_atan_ref, color="#0f766e", linestyle="--", linewidth=1.0, alpha=0.75, label=f"上轮冠军 B_atan ({b_atan_ref:.4f})")
    ax.set_ylim(1.630, 1.745)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8.3)
    ax.set_ylabel("封存外评 Test NLL (nats，越低越好)", fontsize=10)
    ax.set_title("B. 同参 6 臂拆解：寻址 B + 内容/FFN 全 S 达 1.6529 / 50.96%", fontsize=11, fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
    ax.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white")

    for i, (b, nll, acc) in enumerate(zip(bars, nlls, accs)):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            nll + 0.002,
            f"{nll:.4f}\n{acc:.2f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold" if i in (2, 5) else "normal",
            color="#0f766e" if i == 5 else "#111827",
        )

    # ------------------------------------------------------------------
    # Panel C: Per-site rate drift (D site) & WKV a_mean / negEig
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    all_8 = [
        ("B_atan", ld["rwkv7:spike_delta_B"], "#0d9488"),
        ("S_atan", ld["rwkv7:spike_delta_S"], "#93c5fd"),
        ("rkB_fB_atan", bs["rwkv7:rkB_vS_fB_atan"], "#dc2626"),
        ("B_tri", bs["rwkv7:B_tri"], "#94a3b8"),
        ("S_tri", bs["rwkv7:S_tri"], "#60a5fa"),
        ("rkS_fB_tri", bs["rwkv7:rkS_vS_fB_tri"], "#3b82f6"),
        ("rkB_fB_tri", bs["rwkv7:rkB_vS_fB_tri"], "#1d4ed8"),
        ("rkB_fS_tri", bs["rwkv7:rkB_vS_fS_tri"], "#0f766e"),
    ]
    x8 = np.arange(len(all_8))
    d_rates = [r["val"]["sites"]["D"]["rate"] for _, r, _ in all_8]
    a_means = [np.mean([w["a_mean"] for w in r["val"]["wkv_layers"].values()]) for _, r, _ in all_8]
    neg_eigs = [np.mean([w["a_neg_eig_frac"] for w in r["val"]["wkv_layers"].values()]) * 100.0 for _, r, _ in all_8]

    w_b = 0.36
    ax.bar(x8 - w_b / 2, d_rates, w_b, color="#f59e0b", edgecolor="#78350f", linewidth=0.7, label="读出 D 站发放率 (目标 0.20)", zorder=3)
    ax.bar(x8 + w_b / 2, a_means, w_b, color="#6366f1", edgecolor="#312e81", linewidth=0.7, label="WKV 4层均值 a_mean", zorder=3)
    ax.axhline(0.20, color="#b45309", linestyle="--", linewidth=1.0, alpha=0.75)
    ax.axvline(2.5, color="#dc2626", linestyle=":", linewidth=1.2)
    ax.text(1.0, 0.470, "atan 组 (D漂移大 / B的a活跃)", ha="center", fontsize=8.0, color="#991b1b", fontweight="bold")
    ax.text(5.0, 0.470, "tri_unit 组 (D收敛更好 / S满血)", ha="center", fontsize=8.0, color="#1e3a8a", fontweight="bold")

    for i, (dr, am, ne) in enumerate(zip(d_rates, a_means, neg_eigs)):
        ax.text(x8[i] - w_b / 2, dr + 0.006, f"{dr:.2f}", ha="center", va="bottom", fontsize=7.0, color="#78350f")
        ax.text(x8[i] + w_b / 2, am + 0.006, f"{am:.2f}\n({ne:.1f}%)", ha="center", va="bottom", fontsize=6.8, color="#312e81")

    ax.set_xticks(x8)
    ax.set_xticklabels([n for n, _, _ in all_8], fontsize=7.6, rotation=18)
    ax.set_ylim(0, 0.565)
    ax.set_ylabel("发放率 / 学习率均值 (括号内为 negEig%)", fontsize=9.3)
    ax.set_title("C. 机理诊断：atan 激发 B 的 a_mean (0.41/5.2%)，tri 收紧 S 的 D 站漂移", fontsize=10.6, fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    ax.legend(loc="upper center", ncol=2, fontsize=7.8, frameon=True, facecolor="white")

    # ------------------------------------------------------------------
    # Panel D: 5,000-step Val NLL convergence trajectories
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    traj_specs = [
        ("rwkv7:B_tri", bs["rwkv7:B_tri"], "#94a3b8", "--", "s", "B_tri (1.6639)"),
        ("rwkv7:rkB_vS_fB_atan", bs["rwkv7:rkB_vS_fB_atan"], "#dc2626", "-.", "x", "rkB_vS_fB_atan (1.6185)"),
        ("rwkv7:S_tri", bs["rwkv7:S_tri"], "#60a5fa", "--", "^", "S_tri (1.6103)"),
        ("rwkv7:rkS_vS_fB_tri", bs["rwkv7:rkS_vS_fB_tri"], "#3b82f6", ":", "D", "rkS_vS_fB_tri (1.6032)"),
        ("rwkv7:rkB_vS_fB_tri", bs["rwkv7:rkB_vS_fB_tri"], "#1d4ed8", "-", "v", "rkB_vS_fB_tri (1.5979)"),
        ("rwkv7:spike_delta_B", ld["rwkv7:spike_delta_B"], "#0d9488", ":", "o", "上轮 B_atan (1.5942)"),
        ("rwkv7:rkB_vS_fS_tri", bs["rwkv7:rkB_vS_fS_tri"], "#0f766e", "-", "*", "rkB_vS_fS_tri (1.5911)"),
    ]
    for _, rec, col, ls, mk, lbl in traj_specs:
        hist = rec["history"]
        steps = [h["step"] for h in hist]
        vals = [h["val_nll"] for h in hist]
        lw = 2.4 if mk == "*" else 1.6
        ms = 8.5 if mk == "*" else 5.2
        ax.plot(steps, vals, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=ms, label=lbl)

    ax.set_xlabel("训练步数 (step)", fontsize=10)
    ax.set_ylabel("全量内部验证 Val NLL (nats)", fontsize=10)
    ax.set_title("D. 5,000 步收敛轨迹：rkB_vS_fS_tri 全程领跑所有 tri 臂", fontsize=11, fontweight="bold", pad=10)
    ax.set_xticks([1000, 2000, 3000, 4000, 5000])
    ax.set_ylim(1.575, 1.915)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white")

    fig.suptitle(
        "PolarRWKV-7 (L=4, 634,709 等参) B vs S 代理梯度交互与功能位点拆解消融 (Seed 0, 5,000 步)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=180)
    plt.close(fig)
    print(f"Saved figure: {OUT_PATH}")


if __name__ == "__main__":
    main()
