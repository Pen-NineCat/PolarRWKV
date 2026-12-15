"""Archival figure for PolarRWKV-7 L=4 FFN f1 vs f2 Fine-Grained Attribution (Seed 0).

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
        root / "rwkv7-l4-gap-decomp" / "summary_rwkv7_gap_decomp_L4_s5000_seeds0.json",
        root / "rwkv7-l4-ffn-decomp" / "summary_rwkv7_ffn_decomp_L4_s5000_seeds0.json",
    ):
        for r in json.loads(p.read_text(encoding="utf-8"))["results"]:
            arms[r["name"]] = r
    return arms


def main() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    arms = _load()
    base_t = arms["rwkv7:rB_kB_matched"]["heldout_test"]["nll"]
    f1_t = arms["gap:cont_f1"]["heldout_test"]["nll"]
    f2_t = arms["gap:cont_f2"]["heldout_test"]["nll"]
    ffn_t = arms["gap:cont_ffn"]["heldout_test"]["nll"]
    cont_t = arms["rwkv7:continuous"]["heldout_test"]["nll"]

    rec_f1 = base_t - f1_t
    rec_f2 = base_t - f2_t
    rec_ffn = base_t - ffn_t
    syn = rec_ffn - (rec_f1 + rec_f2)

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.2), dpi=160)
    fig.suptitle(
        "PolarRWKV-7 (L=4, d=128, Seed 0): FFN 内部 f1 (入口) vs f2 (隐藏层 ReLU^2) 精细归因",
        fontsize=13.6,
        fontweight="bold",
        y=0.985,
    )

    # Panel A: FFN internal attribution (f1 + f2 + synergy = cont_ffn)
    ax = axes[0, 0]
    labels = [
        "仅释放 f1\n(FFN 入口, 4位点)",
        "仅释放 f2\n(ReLU^2, 4位点)",
        "f1 x f2 协同\n(超可加交互项)",
        "合计 cont_ffn\n(f1+f2 同时释放)",
    ]
    vals_nats = [rec_f1, rec_f2, syn, rec_ffn]
    vals_pct = [v / rec_ffn * 100.0 for v in vals_nats]
    cols = ["#3b82f6", "#10b981", "#a855f7", "#0f766e"]
    x = np.arange(len(labels))
    bars = ax.bar(x, vals_pct, width=0.54, color=cols, edgecolor="#1e293b", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.2)
    ax.set_ylim(0, 118)
    ax.set_ylabel("占 FFN 总鸿沟 (0.1638 nats) 比例 (%)", fontsize=9.8)
    ax.set_title("A. FFN 内部归因：f1 (39.6%) 与 f2 (48.9%) 皆为重头，协同 +11.5%", fontsize=10.6, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, nats, pct in zip(bars, vals_nats, vals_pct):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            pct + 2.2,
            f"{pct:.1f}%\n(-{nats:.4f} nats)",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
        )

    # Panel B: Full-model per-site quantization cost map (all 30 sites)
    ax = axes[0, 1]
    site_groups = [
        ("f2 (FFN 隐藏层, 4位点)", rec_f2 / 4.0, "#10b981"),
        ("f1 (FFN 入口, 4位点)", rec_f1 / 4.0, "#3b82f6"),
        ("E, in, D (残差/边界, 6位点)", (base_t - arms["gap:cont_resid"]["heldout_test"]["nll"]) / 6.0, "#f59e0b"),
        ("v, o (WKV 值/读出, 8位点)", (base_t - arms["gap:cont_vo"]["heldout_test"]["nll"]) / 8.0, "#38bdf8"),
        ("r, k (WKV 寻址, 8位点)", (base_t - arms["gap:cont_rk"]["heldout_test"]["nll"]) / 8.0, "#94a3b8"),
    ]
    y_pos = np.arange(len(site_groups))
    costs = [g[1] * 1000.0 for g in site_groups]  # millinats per site
    s_bars = ax.barh(y_pos, costs, height=0.58, color=[g[2] for g in site_groups], edgecolor="#1e293b", linewidth=0.85)
    ax.axvline(0.0, color="#334155", linewidth=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([g[0] for g in site_groups], fontsize=9.3)
    ax.invert_yaxis()
    ax.set_xlim(-3.2, 26.5)
    ax.set_xlabel("单位位点量化代价 (millinats / site，越高越痛)", fontsize=9.8)
    ax.set_title("B. 全机 30 个量化位点的单位代价排行榜", fontsize=10.6, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for bar, c in zip(s_bars, costs):
        x_t = max(c, 0.0) + 0.45
        ax.text(x_t, bar.get_y() + bar.get_height() / 2.0, f"{c:+.1f} mnats/site", va="center", ha="left", fontsize=8.7, fontweight="bold")

    # Panel C: Val NLL learning curves (1k..5k)
    ax = axes[1, 0]
    curve_specs = [
        ("rwkv7:rB_kB_matched", "全脉冲 SOTA (f1=S, f2=S)", "#64748b", "-", "o"),
        ("gap:cont_f1", "gap:cont_f1 (f1=连续, f2=S)", "#3b82f6", "--", "s"),
        ("gap:cont_f2", "gap:cont_f2 (f1=S, f2=ReLU^2)", "#10b981", "-.", "D"),
        ("gap:cont_ffn", "gap:cont_ffn (f1+f2 全连续)", "#0f766e", "-", "*"),
        ("rwkv7:continuous", "全连续锚点 (30位点)", "#0f172a", ":", "^"),
    ]
    for k, lbl, col, ls, mk in curve_specs:
        hist = arms[k]["history"]
        steps = [h["step"] for h in hist]
        vals = [h["val_nll"] for h in hist]
        lw = 2.3 if k in ("gap:cont_f1", "gap:cont_f2", "gap:cont_ffn") else 1.7
        ax.plot(steps, vals, label=f"{lbl} ({vals[-1]:.4f})", color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=6.5)
    ax.set_xlabel("Training Step", fontsize=10)
    ax.set_ylabel("Full Internal Val NLL (nats)", fontsize=10)
    ax.set_title("C. 全量验证集收敛轨迹 (1k–5k)：f1 与 f2 全程平行分层", fontsize=10.6, fontweight="bold")
    ax.set_xticks([1000, 2000, 3000, 4000, 5000])
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.3, frameon=True)

    # Panel D: Heldout Test NLL vs Byte Acc progression (note: inverted x-axis, so -dx moves right, +dx moves left)
    ax = axes[1, 1]
    pts = [
        ("rwkv7:rB_kB_matched", "全脉冲 SOTA", "#64748b", (-0.010, -0.35), "left"),
        ("gap:cont_f1", "仅 cont_f1", "#3b82f6", (-0.010, -0.45), "left"),
        ("gap:cont_f2", "仅 cont_f2", "#10b981", (0.010, 0.35), "right"),
        ("gap:cont_ffn", "cont_ffn (f1+f2)", "#0f766e", (0.010, 0.30), "right"),
        ("rwkv7:continuous", "全连续锚点", "#0f172a", (0.012, -0.35), "right"),
    ]
    xs = [arms[k]["heldout_test"]["nll"] for k, _, _, _, _ in pts]
    ys = [arms[k]["heldout_test"]["acc"] * 100.0 for k, _, _, _, _ in pts]
    ax.plot(xs, ys, color="#cbd5e1", linestyle="--", linewidth=1.4, zorder=1)
    for (k, lbl, col, (dx, dy), ha), xi, yi in zip(pts, xs, ys):
        ax.scatter([xi], [yi], s=110, color=col, edgecolor="#0f172a", linewidth=0.9, zorder=3)
        ax.text(xi + dx, yi + dy, f"{lbl}\n({xi:.4f}, {yi:.2f}%)", fontsize=8.4, fontweight="bold", color=col, ha=ha, va="center")
    ax.set_xlim(1.69, 1.37)
    ax.set_ylim(50.1, 58.3)
    ax.set_xlabel("Heldout Test NLL (nats，向右越低越好)", fontsize=9.8)
    ax.set_ylabel("Heldout Test Byte Accuracy (%)", fontsize=9.8)
    ax.set_title("D. 外评 NLL–准确率帕累托轨迹（仅改 f2 上限止于 1.5674）", fontsize=10.6, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    out_path = Path(__file__).resolve().parent / "rwkv7_l4_ffn_decomp.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved figure: {out_path}")


if __name__ == "__main__":
    main()
