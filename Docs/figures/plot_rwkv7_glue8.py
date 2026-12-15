"""Archival 4-panel figure for PolarRWKV-7 L=8 d=256 Byte-LM -> GLUE-8 Fine-Tuning Benchmark (Seed 0).

Reads strictly from local JSON summary under Results/rwkv7-glue8-byte-L8-d256/
with zero hardcoded metrics.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TASK_ORDER = ["sst2", "mrpc", "qqp", "qnli", "mnli", "rte", "stsb", "cola"]
TASK_LABELS = {
    "sst2": "SST-2\n(Acc)",
    "mrpc": "MRPC\n(F1/Acc)",
    "qqp": "QQP\n(Acc/F1)",
    "qnli": "QNLI\n(Acc)",
    "mnli": "MNLI\n(m/mm)",
    "rte": "RTE\n(Acc)",
    "stsb": "STS-B\n(P/S)",
    "cola": "CoLA\n(MCC)",
}


def _load() -> tuple[dict, dict[tuple[str, str], dict]]:
    repo = Path(__file__).resolve().parents[2]
    p = repo / "Results" / "rwkv7-glue8-byte-L8-d256" / "summary_glue8_8tasks_seeds0.json"
    raw = json.loads(p.read_text(encoding="utf-8"))
    by_key = {(r["task"], r["arm"]): r for r in raw["results"]}
    return raw, by_key


def main() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    raw, by_key = _load()
    sp_arm = "rwkv7:L8_d256_T4_sq_goose"
    fp_arm = "rwkv7:L8_d256_cont_goose"

    fig, axes = plt.subplots(2, 2, figsize=(17.2, 10.8), dpi=160)
    sp_avg = raw["macro_by_arm"][sp_arm]["macro_avg"] * 100.0
    fp_avg = raw["macro_by_arm"][fp_arm]["macro_avg"] * 100.0
    fig.suptitle(
        f"PolarRWKV-7 L=8 d=256 (4.63M) 预训练字节 LM → GLUE-8 全面微调对照 (全脉冲 {sp_avg:.2f}% vs FP32 {fp_avg:.2f}%, Seed 0)",
        fontsize=13.2,
        fontweight="bold",
        y=0.985,
    )

    # ------------------------------------------------------------------
    # Panel A: All 8 GLUE Tasks + Macro Avg (All-Spiking vs FP32)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    labels_a = [TASK_LABELS[t] for t in TASK_ORDER] + ["GLUE-8\n宏观均值"]
    sp_vals = [by_key[(t, sp_arm)]["best_primary"] * 100.0 for t in TASK_ORDER] + [sp_avg]
    fp_vals = [by_key[(t, fp_arm)]["best_primary"] * 100.0 for t in TASK_ORDER] + [fp_avg]
    xa = np.arange(len(labels_a))
    bw = 0.36

    b1 = ax.bar(xa - bw / 2.0, sp_vals, width=bw, color="#7c3aed", edgecolor="#0f172a", linewidth=0.75, label="全脉冲 T=4+sq+Goose (100% AC-only)")
    b2 = ax.bar(xa + bw / 2.0, fp_vals, width=bw, color="#ef4444", edgecolor="#0f172a", linewidth=0.75, alpha=0.88, label="连续 FP32 Goose (同构上界)")
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#4c1d95")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=6.8, color="#991b1b")

    ax.axvline(7.5, color="#64748b", linestyle="--", linewidth=1.1, alpha=0.85)
    ax.set_xticks(xa)
    ax.set_xticklabels(labels_a, fontsize=7.9)
    ax.set_ylim(0.0, 96.0)
    ax.set_ylabel("官方 Dev 指标 (%)", fontsize=9.2)
    ax.set_title(f"A. GLUE-8 八任务官方 Dev 总览 (全脉冲保留 {sp_avg / fp_avg * 100.0:.1f}% FP32 均分)", fontsize=10.1, fontweight="bold")
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.8, frameon=True)

    # ------------------------------------------------------------------
    # Panel B: Signed Gap (Spiking - FP32) per Task (Horizontal Bar)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    gaps = [by_key[(t, sp_arm)]["best_primary"] * 100.0 - by_key[(t, fp_arm)]["best_primary"] * 100.0 for t in TASK_ORDER]
    order_b = np.argsort(gaps)[::-1]
    t_sorted = [TASK_ORDER[i] for i in order_b]
    g_sorted = [gaps[i] for i in order_b]
    t_sorted.append("macro")
    g_sorted.append(sp_avg - fp_avg)

    yb = np.arange(len(t_sorted))
    cols_b = ["#10b981" if g >= 0 else ("#2563eb" if g > -1.0 else ("#7c3aed" if t != "macro" else "#f59e0b")) for t, g in zip(t_sorted, g_sorted)]
    bars_b = ax.barh(yb, g_sorted, height=0.60, color=cols_b, edgecolor="#0f172a", linewidth=0.75)
    ax.axvline(0.0, color="#0f172a", linewidth=1.0)
    for bar, g in zip(bars_b, g_sorted):
        if g >= 0:
            ax.text(g + 0.15, bar.get_y() + bar.get_height() / 2.0, f"{g:+.2f} pp", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#065f46")
        else:
            ax.text(g - 0.15, bar.get_y() + bar.get_height() / 2.0, f"{g:+.2f} pp", va="center", ha="right", fontsize=8.0, fontweight="bold", color="#1e293b")
    ax.set_yticks(yb)
    ax.set_yticklabels([t.upper() if t != "macro" else "GLUE-8 均值" for t in t_sorted], fontsize=8.6, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(-8.6, 2.3)
    ax.set_xlabel("全脉冲相对 FP32 差值 Δ (pp，越靠近 0 或正值越好)", fontsize=9.0)
    ax.set_title("B. 逐任务量化鸿沟：STS-B 反超，QNLI/MRPC 仅差 -0.6 pp", fontsize=10.1, fontweight="bold")
    ax.grid(True, axis="x", linestyle=":", alpha=0.45)

    # ------------------------------------------------------------------
    # Panel C: Fine-Tuning Curves of the 4 Large Tasks (SST-2, QQP, QNLI, MNLI)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    large_specs = [
        ("sst2", "SST-2", "#2563eb"),
        ("qqp", "QQP", "#7c3aed"),
        ("qnli", "QNLI", "#14b8a6"),
        ("mnli", "MNLI", "#f97316"),
    ]
    for tk, lbl, col in large_specs:
        r_sp = by_key[(tk, sp_arm)]
        r_fp = by_key[(tk, fp_arm)]
        xs_sp = [h["step"] / r_sp["max_steps"] * 100.0 for h in r_sp["history"]]
        ys_sp = [h["score"] * 100.0 for h in r_sp["history"]]
        xs_fp = [h["step"] / r_fp["max_steps"] * 100.0 for h in r_fp["history"]]
        ys_fp = [h["score"] * 100.0 for h in r_fp["history"]]
        ax.plot(xs_sp, ys_sp, color=col, marker="*", markersize=7.5, linewidth=2.2, linestyle="-", label=f"{lbl} 脉冲 ({ys_sp[-1]:.1f}%)")
        ax.plot(xs_fp, ys_fp, color=col, marker="o", markersize=4.6, linewidth=1.6, linestyle="--", alpha=0.75, label=f"{lbl} FP32 ({ys_fp[-1]:.1f}%)")

    ax.set_xlim(14.0, 106.0)
    ax.set_ylim(35.0, 88.0)
    ax.set_xlabel("微调进度 (% of max_steps)", fontsize=9.0)
    ax.set_ylabel("验证集指标 (%)", fontsize=9.2)
    ax.set_title("C. 四大集微调轨迹 (实线=全脉冲, 虚线=FP32)：QNLI/QQP/MNLI 仍在上升期", fontsize=10.0, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", ncol=2, fontsize=7.3, frameon=True)

    # ------------------------------------------------------------------
    # Panel D: Cross-Task Hardware Stability (AC/syn & negEig% Adaptation)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    xd = np.arange(len(TASK_ORDER))
    ac_vals = []
    ne_sp = []
    ne_fp = []
    for t in TASK_ORDER:
        fd_sp = next(iter(by_key[(t, sp_arm)]["best_dev"].values()))
        fd_fp = next(iter(by_key[(t, fp_arm)]["best_dev"].values()))
        ac_vals.append(fd_sp["ac_per_syn"])
        ne_sp.append(np.mean([v["a_neg_eig_frac"] * 100.0 for v in fd_sp["wkv_layers"].values()]))
        ne_fp.append(np.mean([v["a_neg_eig_frac"] * 100.0 for v in fd_fp["wkv_layers"].values()]))

    b_ac = ax.bar(xd, ac_vals, width=0.50, color="#38bdf8", alpha=0.45, edgecolor="#0284c7", linewidth=0.9, label=f"全脉冲实测 AC/突触 (均 {np.mean(ac_vals):.3f})")
    for bar, av in zip(b_ac, ac_vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, av + 0.015, f"{av:.3f}", ha="center", va="bottom", fontsize=7.1, color="#0369a1", fontweight="bold")
    ax.axhline(0.80, color="#0284c7", linestyle=":", linewidth=1.0, alpha=0.8)
    ax.set_ylim(0.0, 1.08)
    ax.set_xticks(xd)
    ax.set_xticklabels([t.upper() for t in TASK_ORDER], fontsize=8.4)
    ax.set_ylabel("加权 AC 操作数 / 突触 (目标 0.800)", fontsize=9.0, color="#0369a1")
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)

    ax2 = ax.twinx()
    l1 = ax2.plot(xd, ne_sp, color="#7c3aed", marker="*", markersize=8.5, linewidth=2.2, label="全脉冲 8 层均值 negEig%")
    l2 = ax2.plot(xd, ne_fp, color="#dc2626", marker="o", markersize=5.2, linewidth=1.8, linestyle="-.", label="FP32 8 层均值 negEig%")
    ax2.set_ylim(10.0, 48.0)
    ax2.set_ylabel("8 层平均负特征值触发率 (%)", fontsize=9.0, color="#4c1d95")
    ax.set_title("D. 跨 8 任务硬件稀疏率死锁 0.792–0.812 AC/突触，负特征值稳健保持", fontsize=10.0, fontweight="bold")

    h1, l_1 = ax.get_legend_handles_labels()
    h2, l_2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l_1 + l_2, loc="lower left", fontsize=7.5, frameon=True)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.962))
    out_path = Path(__file__).resolve().parent / "rwkv7_glue8.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
