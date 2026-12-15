"""Archival 4-panel figure for PolarRWKV-7 Algorithmic State-Tracking & Dynamic Overwrite Suite (Seed 0).

Reads strictly from Results/state-tasks-l2-formal/summary_state_delta_ablation_L2_s1800_seeds0.json
with zero hardcoded metrics.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ARM_META = [
    ("spike:T4_sq", "T=4+sq (定型主干, AC=0.80)", "#7c3aed", "-", "*", 2.4, 9.0),
    ("spike:T4_sq_goose", "T=4+sq+Goose (AC=0.80)", "#2563eb", "--", "D", 1.9, 6.0),
    ("cont:goose", "FP32 连续上界 (Goose)", "#ef4444", "-.", "o", 1.9, 5.8),
    ("spike:T1_delta", "T=1 基线 (AC=0.20)", "#14b8a6", ":", "s", 1.9, 5.8),
    ("spike:T4_sq_nodelta", "T=4+sq 无擦除 (No-Delta)", "#f59e0b", ":", "X", 2.0, 6.8),
]


def _load() -> dict[tuple[str, str], dict]:
    p = (
        Path(__file__).resolve().parents[2]
        / "Results"
        / "state-tasks-l2-formal"
        / "summary_state_delta_ablation_L2_s1800_seeds0.json"
    )
    data = json.loads(p.read_text(encoding="utf-8"))
    return {(r["task"], r["name"]): r for r in data["results"]}


def main() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    res = _load()
    fig, axes = plt.subplots(2, 2, figsize=(16.2, 10.6), dpi=160)
    fig.suptitle(
        "PolarRWKV-7 (L=2, d=128, Seed 0): 三大算法状态追踪、动态覆写与 4× 流式长度外推压测",
        fontsize=13.8,
        fontweight="bold",
        y=0.985,
    )

    # ------------------------------------------------------------------
    # Panel A: Parity OOD Length Extrapolation (64 -> 128 -> 256)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    lens_p = ["64", "128", "256"]
    xp = np.arange(len(lens_p))
    for key, lbl, col, ls, mk, lw, ms in ARM_META:
        eb = res[("parity", key)]["eval_by_len"]
        ys = [eb[L]["acc"] * 100.0 for L in lens_p]
        lq256 = eb["256"]["meta_acc"]["last_quarter"] * 100.0
        ax.plot(
            xp,
            ys,
            color=col,
            linestyle=ls,
            marker=mk,
            linewidth=lw,
            markersize=ms,
            label=f"{lbl} (L256={ys[-1]:.1f}%, 尾段={lq256:.1f}%)",
        )
    ax.axhline(50.0, color="#64748b", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.text(1.52, 50.9, "随机猜测底线 (50.0%)", fontsize=7.8, color="#475569")
    ax.set_xticks(xp)
    ax.set_xticklabels(["L=64 (ID)", "L=128 (2× OOD)", "L=256 (4× OOD)"], fontsize=9.2)
    ax.set_ylim(46.0, 104.0)
    ax.set_ylabel("奇偶状态预测准确率 (%)", fontsize=9.2)
    ax.set_title(r"A. Running Parity ($\mathrm{TC}^0$ 负特征值试金石与 4× 外推)", fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower left", fontsize=7.5, frameon=True)

    # ------------------------------------------------------------------
    # Panel B: Keyed Flip-Flop 4x OOD (L=512) Set vs Flip Breakdown
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    short_names = ["T=4+sq\n(定型)", "T=4+sq\n+Goose", "FP32\n连续", "T=1\n基线", "T=4+sq\nNo-Delta"]
    xb = np.arange(len(ARM_META))
    w = 0.34
    set_vals, flip_vals = [], []
    for key, *_ in ARM_META:
        ma = res[("keyed_flipflop", key)]["eval_by_len"]["512"]["meta_acc"]
        set_vals.append(ma["query_after_set"] * 100.0)
        flip_vals.append(ma["query_after_flip"] * 100.0)

    b1 = ax.bar(xb - w / 2, set_vals, width=w, color="#0ea5e9", edgecolor="#0f172a", linewidth=0.8, label="SET 后查询 (Delta 覆写 a≈1)")
    b2 = ax.bar(xb + w / 2, flip_vals, width=w, color="#7c3aed", edgecolor="#0f172a", linewidth=0.8, label="FLIP 后查询 (Householder 反射 a≈2)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.35,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold" if h < 95.0 else "normal",
                color="#0f172a",
            )
    ax.set_xticks(xb)
    ax.set_xticklabels(short_names, fontsize=8.6)
    ax.set_ylim(84.0, 106.0)
    ax.set_ylabel("L=512 (4× 流式 OOD) 查询准确率 (%)", fontsize=9.2)
    ax.set_title("B. Keyed Flip-Flop (4 键 SET/FLIP 选择性状态追踪 @ L=512)", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper center", ncol=2, fontsize=7.8, frameon=True)

    # ------------------------------------------------------------------
    # Panel C: MQAR Overwrite OOD Length Extrapolation (128 -> 256 -> 512)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    lens_m = ["128", "256", "512"]
    xm = np.arange(len(lens_m))
    for key, lbl, col, ls, mk, lw, ms in ARM_META:
        eb = res[("mqar_overwrite", key)]["eval_by_len"]
        ys = [eb[L]["acc"] * 100.0 for L in lens_m]
        fw = eb["512"]["meta_acc"]["query_first_write"] * 100.0
        ov = eb["512"]["meta_acc"]["query_overwritten"] * 100.0
        ax.plot(
            xm,
            ys,
            color=col,
            linestyle=ls,
            marker=mk,
            linewidth=lw,
            markersize=ms,
            label=f"{lbl} (L512={ys[-1]:.1f}%, 首写={fw:.1f}%/覆写={ov:.1f}%)",
        )
    ax.set_xticks(xm)
    ax.set_xticklabels(["L=128 (ID)", "L=256 (2× 流式)", "L=512 (4× 流式)"], fontsize=9.2)
    ax.set_ylim(88.0, 101.6)
    ax.set_ylabel("键值检索准确率 (%; 16 值随机=6.25%)", fontsize=9.2)
    ax.set_title("C. Dynamic KV-Overwrite MQAR (多覆写动态擦除与 4× 外推)", fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="lower left", fontsize=7.2, frameon=True)

    # ------------------------------------------------------------------
    # Panel D: Mechanistic Audit — State Peak |S|_max (log) & negEig%
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    tasks_d = [("parity", "Parity"), ("keyed_flipflop", "Flip-Flop"), ("mqar_overwrite", "MQAR-OW")]
    xt = np.arange(len(tasks_d))
    bw = 0.155
    for idx, (key, lbl, col, _, _, _, _) in enumerate(ARM_META):
        smaxs = []
        nes = []
        for tk, _ in tasks_d:
            eb = res[(tk, key)]["eval_by_len"]
            id_L = sorted(eb.keys(), key=int)[0]
            wkv = eb[id_L]["wkv"]
            smaxs.append(max(v["state_abs_max"] for v in wkv.values()))
            nes.append(sum(v["a_neg_eig_frac"] for v in wkv.values()) / len(wkv) * 100.0)
        offset = (idx - 2.0) * bw
        bars = ax.bar(
            xt + offset,
            smaxs,
            width=bw * 0.92,
            color=col,
            edgecolor="#0f172a",
            linewidth=0.75,
            label=lbl.split(" (")[0],
        )
        for bar, sm, ne in zip(bars, smaxs, nes):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                sm * 1.08,
                f"{sm:.1f}\n({ne:.0f}%)",
                ha="center",
                va="bottom",
                fontsize=6.7,
                fontweight="bold" if key == "spike:T4_sq_nodelta" else "normal",
                color="#0f172a",
            )
    ax.set_yscale("log")
    ax.set_ylim(0.8, 220.0)
    ax.set_xticks(xt)
    ax.set_xticklabels([t[1] for t in tasks_d], fontsize=9.5)
    ax.set_ylabel("矩阵状态峰值 S_max (对数轴；括号内为 negEig %)", fontsize=9.0)
    ax.set_title("D. Delta 擦除谱稳定性 vs 无擦除状态爆炸 (全三任务)", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.6, ncol=2, frameon=True)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.962))
    out_path = Path(__file__).resolve().parent / "rwkv7_state_tasks.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
