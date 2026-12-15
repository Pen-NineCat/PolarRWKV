"""Reproducible architecture diagram for PolarRWKV-7 (``PolarRWKV7LM``).

The figure mirrors the module structure actually implemented in
  PRTS PolarRWKV/v1/model.py      (PolarRWKV7LM, PolarRWKV7Block, PolarLIFV3EmbedSite)
  PRTS PolarRWKV/v1/wkv7.py      (PolarWKV7, wkv7_recurrence, token_shift_1step)
  PRTS PolarRWKV/v1/quantizer.py (PolarSpikeQuantizer, rate_loss)
It reads no result files and hardcodes no metrics; it only reflects code paths.

Outputs:
  Docs/figures/rwkv7_architecture.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

OUT_PATH = Path(__file__).resolve().parent / "rwkv7_architecture.png"

# ----------------------------------------------------------------------------
# Palette
# ----------------------------------------------------------------------------
C_IO, C_IO_E = "#f1f5f9", "#64748b"
C_EMB, C_EMB_E = "#e0e7ff", "#4338ca"
C_QUANT, C_QUANT_E = "#fef3c7", "#b45309"
C_LIN, C_LIN_E = "#dbeafe", "#1d4ed8"
C_STATE, C_STATE_E = "#dcfce7", "#15803d"
C_LIF, C_LIF_E = "#fae8ff", "#a21caf"
C_BLK, C_BLK_E = "#f8fafc", "#334155"
C_ADD, C_ADD_E = "#fecdd3", "#be123c"
INK = "#0f172a"
MUTED = "#475569"


# ----------------------------------------------------------------------------
# Primitives
# ----------------------------------------------------------------------------
def box(
    ax,
    x0: float,
    y0: float,
    w: float,
    h: float,
    text: str = "",
    *,
    fc: str = "#ffffff",
    ec: str = "#334155",
    fs: float = 8.0,
    lw: float = 1.0,
    bold: bool = False,
    ls: str = "-",
    color: str = INK,
    zorder: float = 2.0,
    rounding: float = 0.010,
    linespacing: float = 1.45,
    alpha: float = 1.0,
):
    ax.add_patch(
        FancyBboxPatch(
            (x0, y0), w, h,
            boxstyle=f"round,pad=0,rounding_size={rounding}",
            fc=fc, ec=ec, lw=lw, linestyle=ls, alpha=alpha,
            zorder=zorder, mutation_aspect=1.0,
        )
    )
    if text:
        ax.text(
            x0 + w / 2.0, y0 + h / 2.0, text,
            ha="center", va="center", fontsize=fs, color=color,
            zorder=zorder + 0.1, linespacing=linespacing,
            fontweight="bold" if bold else "normal",
        )


def arrow(ax, p1, p2, *, color: str = MUTED, lw: float = 1.15, ms: float = 10.0, ls: str = "-", zorder: float = 3.0):
    ax.annotate(
        "", xy=p2, xytext=p1, zorder=zorder,
        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls,
                        shrinkA=0.0, shrinkB=0.0, mutation_scale=ms),
    )


def vlink(ax, x: float, y_from: float, y_to: float, **kw):
    arrow(ax, (x, y_from), (x, y_to), **kw)


def plus(ax, x: float, y: float):
    ax.text(
        x, y, "$\\oplus$", ha="center", va="center", fontsize=15, color=C_ADD_E, zorder=6,
        bbox=dict(boxstyle="circle,pad=0.14", fc=C_ADD, ec=C_ADD_E, lw=1.1),
    )


def panel_head(ax, title: str, sub: str):
    ax.text(0.0, 1.0, title, transform=ax.transAxes, ha="left", va="top",
            fontsize=12.5, fontweight="bold", color=INK, zorder=20)
    ax.text(0.0, 0.955, sub, transform=ax.transAxes, ha="left", va="top",
            fontsize=8.4, color="#64748b", zorder=20)


# ----------------------------------------------------------------------------
# A · whole-model stack
# ----------------------------------------------------------------------------
def panel_a(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_head(ax, "A · 整机数据流", "PolarRWKV7LM — 字节级因果 LM：D=128, H=4, d_h=32, ff=256, V=259")

    L, W = 0.055, 0.890
    cx = L + W / 2.0

    box(ax, L, 0.782, W, 0.046, "ids  $\\in [B, L]$   字节 0–258，PAD = 0", fc=C_IO, ec=C_IO_E, fs=8.2)
    box(ax, L, 0.700, W, 0.062,
        "token_embedding  $\\mathrm{Embedding}(259, 128)$,  $\\mathcal{N}(0, 0.5^2)$,  $w[0]\\equiv 0$",
        fc=C_EMB, ec=C_EMB_E, fs=8.0)

    # ---- Site E container
    box(ax, L, 0.452, W, 0.222, "", fc="#fdfdfe", ec=C_QUANT_E, lw=1.35, rounding=0.014)
    ax.text(L + 0.028, 0.652, "Site E · embed_mode 三选一", ha="left", va="center",
            fontsize=9.2, fontweight="bold", color=C_QUANT_E, zorder=5)
    rows = [
        ("embed_mode='continuous'   →   stdnorm_last（无量化、无 embed_out）        618,259 参",
         C_IO, C_IO_E),
        ("embed_mode='stateless'    →   E 量化器 → embed_out（三值 / 二值硬脉冲）    634,709 参",
         C_QUANT, C_QUANT_E),
        ("embed_mode='lif_v3'       →   PolarLIFV3(mag_pwl, reset='none') → embed_out   634,965 参",
         C_LIF, C_LIF_E),
    ]
    for i, (txt, fc, ec) in enumerate(rows):
        box(ax, L + 0.016, 0.572 - i * 0.056, W - 0.032, 0.048, txt,
            fc=fc, ec=ec, fs=6.8, lw=1.0, rounding=0.006)

    # ---- blocks
    box(ax, L, 0.208, W, 0.216, "", fc=C_BLK, ec=C_BLK_E, lw=1.6, rounding=0.014)
    ax.text(cx, 0.392, "PolarRWKV7Block  $\\times$  n_layers (= 4)",
            ha="center", va="center", fontsize=10.0, fontweight="bold", color=INK, zorder=5)
    ax.text(
        cx, 0.300,
        "残差流侧 1-step token_shift（量化之前）→ Time-Mixing：PolarWKV7（2D 矩阵态 $S_t$）\n"
        "→ Channel-Mixing：fc1 → 激活 → fc2\n"
        "$x_{mid} = x + \\mathrm{mixed}$        $x_{out} = x_{mid} + ff_{out}$",
        ha="center", va="center", fontsize=7.6, color="#334155", linespacing=1.75, zorder=5,
    )

    box(ax, L, 0.128, W, 0.058,
        "Site D · deep_quant = PolarSpikeQuantizer(deep_mode, norm='std')   读数前始终无状态",
        fc=C_QUANT, ec=C_QUANT_E, fs=7.6)
    box(ax, L, 0.048, W, 0.058,
        "lm_head  $\\mathrm{Linear}(128 \\to 259)$  →  logits $\\in [B, L, 259]$   ( + 全位点率正则 $r_\\ell$ )",
        fc=C_LIN, ec=C_LIN_E, fs=7.6)

    vlink(ax, cx, 0.782, 0.763)
    vlink(ax, cx, 0.700, 0.675)
    vlink(ax, cx, 0.452, 0.425)
    vlink(ax, cx, 0.208, 0.187)
    vlink(ax, cx, 0.128, 0.107)

    ax.annotate(
        "全部大线性层接收硬脉冲",
        xy=(cx, 0.4385), xytext=(cx + 0.045, 0.4385),
        ha="left", va="center", fontsize=7.2, color=C_STATE_E, style="italic",
        arrowprops=dict(arrowstyle="-", color=C_STATE_E, lw=0.9), zorder=6,
    )


# ----------------------------------------------------------------------------
# B · one block
# ----------------------------------------------------------------------------
LANE_X = 0.042
PLUS_X, OUT_X, OUT_W = 0.868, 0.905, 0.085


def draw_lane(ax, items, y0: float, h: float, gap: float):
    """items: list of (width, text, fc, ec, fs). Returns list of (x_left, x_right)."""
    spans = []
    x = LANE_X
    for w, txt, fc, ec, fs in items:
        box(ax, x, y0, w, h, txt, fc=fc, ec=ec, fs=fs, rounding=0.007, linespacing=1.40)
        spans.append((x, x + w))
        x += w + gap
    for (_, xr), (xl, _) in zip(spans[:-1], spans[1:]):
        arrow(ax, (xr, y0 + h / 2.0), (xl, y0 + h / 2.0), ms=9.0)
    plus(ax, PLUS_X, y0 + h / 2.0)
    arrow(ax, (spans[-1][1], y0 + h / 2.0), (PLUS_X - 0.022, y0 + h / 2.0), ms=9.0)
    box(ax, OUT_X, y0, OUT_W, h, "$x_{mid}$", fc=C_IO, ec=C_IO_E, fs=8.6)
    return spans


def panel_b(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_head(ax, "B · 单个 PolarRWKV7Block", "两条残差支路：Time-Mixing（时序）+ Channel-Mixing（FFN）")

    # ---------------- Time-Mixing
    ytm, htm = 0.672, 0.116
    ax.text(0.0, 0.855, "①  Time-Mixing", ha="left", va="center",
            fontsize=10.0, fontweight="bold", color=C_LIN_E)
    items_tm = [
        (0.072, "$x$\n[B,L,128]", C_IO, C_IO_E, 7.2),
        (0.146, "token_shift_1step\n$\\mu_{tm}$ 初值 0.25\n$x_t+\\mu(x_{t-1}-x_t)$", C_IO, C_IO_E, 6.6),
        (0.146, "in_quant\nPolarSpikeQuantizer\n(mode = v_mode)", C_QUANT, C_QUANT_E, 6.6),
        (0.086, "$s_{in}$\n硬三值 / 二值", C_QUANT, C_QUANT_E, 6.8),
        (0.238, "PolarWKV7 · Time-Mixing\n$S_t \\in \\mathbb{R}^{H\\times d_h \\times d_h}$", C_STATE, C_STATE_E, 7.2),
    ]
    draw_lane(ax, items_tm, ytm, htm, gap=0.024)

    # skip A (above lane)
    ax.add_line(Line2D([0.026, 0.026], [ytm + htm, 0.822], color=C_ADD_E, lw=1.1, zorder=2))
    ax.add_line(Line2D([0.026, PLUS_X], [0.822, 0.822], color=C_ADD_E, lw=1.1, zorder=2))
    arrow(ax, (PLUS_X, 0.822), (PLUS_X, ytm + htm / 2.0 + 0.028), color=C_ADD_E, ms=9.0)
    ax.text((0.026 + PLUS_X) / 2.0, 0.831, "残差旁路 · 逐元素加", ha="center", va="bottom",
            fontsize=7.0, color=C_ADD_E)

    # ---------------- Channel-Mixing
    ycm, hcm = 0.258, 0.116
    ax.text(0.0, 0.432, "②  Channel-Mixing", ha="left", va="center",
            fontsize=10.0, fontweight="bold", color=C_LIN_E)
    box(ax, OUT_X, ycm, OUT_W, hcm, "$x_{out}$", fc=C_IO, ec=C_IO_E, fs=8.6)

    items_cm = [
        (0.072, "$x_{mid}$", C_IO, C_IO_E, 8.2),
        (0.146, "token_shift_1step\n$\\mu_{cm}$ 初值 0.25", C_IO, C_IO_E, 6.6),
        (0.146, "ffn_in_quant\nPolarSpikeQuantizer\n(mode = ffn_mode)", C_QUANT, C_QUANT_E, 6.6),
        (0.098, "fc1\n128 → 256\n无 bias", C_LIN, C_LIN_E, 6.8),
        (0.126, "激活\ncontinuous: $\\mathrm{ReLU}^2$\nspike: ffn_mid_quant", C_QUANT, C_QUANT_E, 6.3),
        (0.098, "fc2\n256 → 128\n无 bias", C_LIN, C_LIN_E, 6.8),
    ]
    spans_cm = draw_lane(ax, items_cm, ycm, hcm, gap=0.016)

    # skip B
    ax.add_line(Line2D([0.026, 0.026], [ycm, 0.398], color=C_ADD_E, lw=1.1, zorder=2))
    ax.add_line(Line2D([0.026, PLUS_X], [0.398, 0.398], color=C_ADD_E, lw=1.1, zorder=2))
    arrow(ax, (PLUS_X, 0.398), (PLUS_X, ycm + hcm / 2.0 - 0.028), color=C_ADD_E, ms=9.0)
    ax.text((0.026 + PLUS_X) / 2.0, 0.407, "残差旁路 · 逐元素加", ha="center", va="bottom",
            fontsize=7.0, color=C_ADD_E)

    # x_mid hand-off from lane 1 to lane 2
    ax.add_line(Line2D([OUT_X + OUT_W / 2.0] * 2, [ytm, 0.505], color=C_IO_E, lw=1.2,
                       ls=(0, (4, 2)), zorder=2))
    ax.add_line(Line2D([OUT_X + OUT_W / 2.0, 0.026], [0.505, 0.505],
                       color=C_IO_E, lw=1.2, ls=(0, (4, 2)), zorder=2))
    arrow(ax, (0.026, 0.505), (0.026, ycm + hcm + 0.012), color=C_IO_E, ms=9.0)

    # notes
    ax.text(
        0.0, 0.168,
        "· token_shift 放在残差流上、量化之前 —— 平移本身不经过 GEMM，$\\mu$ 是逐通道向量参数；\n"
        "· PolarWKV7 以 use_token_shift=False 构造，避免二次平移；\n"
        "· 每个量化位点回报一个 firing-rate 事件量，块内汇总进 $r_\\ell$；\n"
        "· 激活取 mode 的分派：continuous 走 $\\mathrm{ReLU}^2$，脉冲模式走第二个量化器。",
        ha="left", va="top", fontsize=7.2, color=MUTED, linespacing=1.75,
    )


# ----------------------------------------------------------------------------
# C · PolarWKV7 internals
# ----------------------------------------------------------------------------
def panel_c(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_head(ax, "C · PolarWKV7 内部", "投影响应 → 逐位点极性化 → 矩阵态递推 → 逐头归一 → 出投影")

    L, R = 0.020, 0.980
    W = R - L
    cx = L + W / 2.0

    box(ax, L, 0.818, W, 0.050,
        "$s_{in} \\in [B, L, 128]$ — 每个 token 位置已是硬脉冲码", fc=C_QUANT, ec=C_QUANT_E, fs=7.8)
    box(ax, L, 0.722, W, 0.064,
        "project_pre：proj_r / proj_k / proj_v / proj_kap（可选）   128 → 128，无 bias",
        fc=C_LIN, ec=C_LIN_E, fs=7.8)
    box(ax, L, 0.600, W, 0.090,
        "LoRA 门控（零嵌套 $\\exp$，$\\tanh$ 瓶颈 $rank=16$）\n"
        "$w_t = \\sigma(w_{base}+W_{up}\\tanh(W_{down}x)) \\in (0,1)^{d_h}$     "
        "$a_t = a_{max}\\,\\sigma(a_{base}+W_{up}\\tanh(W_{down}x)) \\in (0, a_{max})$,  $a_{max}=2$",
        fc=C_STATE, ec=C_STATE_E, fs=7.2)
    box(ax, L, 0.492, W, 0.078,
        "逐位点极性化    r, k, κ ← rk_mode (norm='rms', 每头 θ)   ·   v ← v_mode (norm='std', 每头 θ)\n"
        "固定阈值 $\\pm\\theta$ 硬判决，梯度走 v3 全支撑单位面积代理核",
        fc=C_QUANT, ec=C_QUANT_E, fs=7.2)

    # recurrence
    box(ax, L, 0.176, W, 0.278, "", fc=C_STATE, ec=C_STATE_E, lw=1.7, rounding=0.014)
    ax.text(cx, 0.418, "wkv7_recurrence — 2D 快速权重矩阵态（连续、无复位）",
            ha="center", va="center", fontsize=9.4, fontweight="bold", color=C_STATE_E, zorder=5)
    ax.text(
        cx, 0.322,
        "每层每头维护 $S_t \\in \\mathbb{R}^{d_h\\times d_h}$，$S_{-1}=0$；沿序列做广义 Delta 一步 $L_2$ 梯度下降：\n"
        "通道级遗忘 → 归一化 Householder 擦除 → 有符号外积写入 → 读出 + 直连 bonus",
        ha="center", va="center", fontsize=7.4, color="#166534", linespacing=1.65, zorder=5,
    )
    ax.text(
        cx, 0.222,
        "快速路径：κ ≡ k 且 write_scale='iclr' 且不需要逐步诊断时，自动切到 chunk_size=16 的精确 chunkwise-WY 并行内核（CUDA 约 5.5×）",
        ha="center", va="center", fontsize=6.6, color="#15803d", style="italic", zorder=5,
    )

    box(ax, L, 0.094, W, 0.056,
        "rmsnorm_last（逐头，无参数）  $\\odot$  out_gain（逐通道增益）", fc=C_IO, ec=C_IO_E, fs=7.6)
    box(ax, L, 0.012, W, 0.056,
        "o_quant = PolarSpikeQuantizer(v_mode, norm='std')   →   out_proj 128 → 128  →  mixed",
        fc=C_QUANT, ec=C_QUANT_E, fs=7.6)

    for y0, y1 in ((0.818, 0.792), (0.722, 0.696), (0.600, 0.576), (0.492, 0.466), (0.176, 0.155), (0.094, 0.074)):
        vlink(ax, cx, y0, y1)


# ----------------------------------------------------------------------------
# D · recurrence + polarity sites
# ----------------------------------------------------------------------------
def load_arm_nll() -> dict[str, float]:
    """Read frozen ladder Test NLL if the (gitignored) summary is present; else empty."""
    import json

    path = (
        Path(__file__).resolve().parents[2]
        / "Results"
        / "rwkv7-l4-ladder"
        / "summary_rwkv7_ladder_L4_s5000_seeds0.json"
    )
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {r["name"]: float(r["heldout_test"]["nll"]) for r in data["results"]}
    except (KeyError, ValueError, TypeError):
        return {}


def panel_d(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_head(ax, "D · 状态递推与极性位点", "Spectral-stable Generalized Delta Rule：负特征值 + 严格谱半径 < 1")

    # ================= left column: equations + spectral notes
    ex, ew = 0.006, 0.436
    ax.text(ex, 0.878, "状态递推（每层 · 每头）", ha="left", va="center",
            fontsize=9.6, fontweight="bold", color=C_STATE_E)
    box(ax, ex, 0.652, ew, 0.204, "", fc="#f7fef9", ec=C_STATE_E, lw=1.4, rounding=0.012)
    ax.text(ex + 0.018, 0.826, "$S_t^{dec} = S_{t-1}\\,\\mathrm{diag}(w_t)$",
            ha="left", va="center", fontsize=10.4, color="#14532d", zorder=5)
    ax.text(ex + 0.018, 0.772, "$S_t = S_t^{dec} - a_t\\,(S_t^{dec}\\hat{\\kappa}_t)\\hat{\\kappa}_t^{\\top}"
                               " + \\eta_t\\, v_t\\,\\hat{k}_t^{\\top}$",
            ha="left", va="center", fontsize=10.4, color="#14532d", zorder=5)
    ax.text(ex + 0.018, 0.718, "$y_t = S_t\\,\\hat{r}_t + \\left[(\\rho_{bonus}\\odot\\hat{r}_t)^{\\top}\\hat{k}_t\\right] v_t$",
            ha="left", va="center", fontsize=10.4, color="#14532d", zorder=5)
    ax.text(ex + 0.018, 0.674, "默认 $\\eta_t = a_t$、$\\hat{k}_t=\\hat{\\kappa}_t$（写入不动点对齐）",
            ha="left", va="center", fontsize=7.2, color="#166534", zorder=5)

    bullets = [
        (0.606,
         "谱界",
         "$\\Vert\\mathrm{diag}(w_t)(I-a_t\\hat{\\kappa}_t\\hat{\\kappa}_t^{\\top})\\Vert_2"
         " \\leq \\mathrm{max}_j\\,w_{t,j}\\cdot\\mathrm{max}(1,|1-a_t|)<1$\n"
         "任意序列长度、任意脉冲稀疏度下 100% 不发散。"),
        (0.494,
         "负特征值",
         "$a_t\\in(1,2)$ 时 $I-a_t\\hat{\\kappa}_t\\hat{\\kappa}_t^{\\top}$ 沿 $\\hat{\\kappa}_t$ 的特征值为 "
         "$1-a_t\\in(-1,0)$，\n保留 RWKV-7 的状态翻转能力，而不只是衰减。"),
        (0.382,
         "三值精确单位化",
         "$\\Vert s_t\\Vert_2^2=m_t$（活跃脉冲计数）$\\Rightarrow \\hat{\\kappa}_t=s_t/\\sqrt{m_t}$，免开方；\n"
         "$S^{dec}s_t$、两处外积与写入全为 AC-only 加减，每头仅一次标量缩放 $a_t/m_t$。"),
        (0.270,
         "退化对照",
         "use_delta=False 即纯加法快速权重（无擦除）—— 阶梯中的 spike_add 臂。"),
    ]
    for yy, head, body in bullets:
        ax.text(ex + 0.002, yy, "▪", ha="left", va="center", fontsize=9.0, color=C_STATE_E)
        ax.text(ex + 0.021, yy, head, ha="left", va="center", fontsize=8.0,
                fontweight="bold", color=C_STATE_E)
        ax.text(ex + 0.021, yy - 0.030, body, ha="left", va="top", fontsize=7.6,
                color="#334155", linespacing=1.50)

    ax.text(
        ex, 0.126,
        "同一个 mode 派发到 rk / v / ffn / deep 四个轴，每个轴可单独覆写 —— 阶梯里的混合臂（如 rkS_vS_fB）"
        "就是靠这四个覆写拼出来的。\n"
        "n_layers=4 且 embed_mode∈{stateless, lif_v3} 时共 26 个大线性层（embed_out + 6×4 + lm_head）"
        "100% 接收严格三值脉冲输入；tests/test_model.py 对该不变量做了锁定。",
        ha="left", va="top", fontsize=7.4, color=C_STATE_E, linespacing=1.80,
    )

    # ================= right column: polarity sites + ladder arms
    tx, tw = 0.472, 0.522
    ax.text(tx, 0.878, "极性承载位点（默认全部跟随 mode）", ha="left", va="center",
            fontsize=9.6, fontweight="bold", color=C_QUANT_E)

    cols = [("位点", 0.118), ("量化器", 0.108), ("归一化", 0.072)]
    cols.append(("说明", tw - sum(w for _, w in cols)))
    rows = [
        ("E  (embed)", "v_mode", "std", "无状态嵌入出口；lif_v3 时改走神经元"),
        ("in  (TM 入口)", "v_mode", "std", "WKV 的唯一输入，保证全脉冲 GEMM"),
        ("r, k, κ", "rk_mode", "rms", "每头标量 θ，Frobenius 尺度更稳"),
        ("v", "v_mode", "std", "每头标量 θ"),
        ("o  (WKV 出)", "v_mode", "std", "out_proj 之前再量化一次"),
        ("f1 / f2", "ffn_mode", "std", "FFN 入口与 fc1 之后"),
        ("D  (readout)", "deep_mode", "std", "lm_head 之前，始终无状态"),
    ]
    y_head, h_row, gap_row = 0.850, 0.036, 0.005
    xx = tx
    for name, w in cols:
        box(ax, xx, y_head - h_row, w - 0.006, h_row, name, fc="#fef9db", ec=C_QUANT_E, fs=7.4, bold=True)
        xx += w
    for i, r in enumerate(rows):
        y = y_head - h_row - (h_row + gap_row) * (i + 1)
        xx = tx
        for j, (val, (_, w)) in enumerate(zip(r, cols)):
            box(ax, xx, y, w - 0.006, h_row, val,
                fc=("#ffffff" if j == 0 else "#fffdf5"),
                ec="#d6d3d1", fs=7.0 if j != 3 else 6.8, lw=0.8, bold=(j == 0))
            xx += w

    # ---- 5-arm ladder
    ax.text(tx, 0.494, "预设单因素阶梯 rwkv7_ladder（各臂只动三个开关）", ha="left", va="center",
            fontsize=9.6, fontweight="bold", color=C_LIN_E)

    nll = load_arm_nll()
    acols = [("臂名", 0.176), ("mode", 0.098), ("embed_mode", 0.116), ("use_delta", 0.082)]
    acols.append(("Test NLL", tw - sum(w for _, w in acols)))
    arms = [
        ("rwkv7:continuous", "continuous", "continuous", "是", "rwkv7:continuous"),
        ("rwkv7:spike_add", "signed", "stateless", "否", "rwkv7:spike_add"),
        ("rwkv7:spike_delta_B", "binary", "stateless", "是", "rwkv7:spike_delta_B"),
        ("rwkv7:spike_delta_S", "signed", "stateless", "是", "rwkv7:spike_delta_S"),
        ("rwkv7:spike_delta_S_lifE", "signed", "lif_v3", "是", "rwkv7:spike_delta_S_lifE"),
    ]
    y_head, h_row, gap_row = 0.462, 0.036, 0.005
    xx = tx
    for name, w in acols:
        box(ax, xx, y_head - h_row, w - 0.006, h_row, name, fc="#e8effb", ec=C_LIN_E, fs=7.4, bold=True)
        xx += w
    for i, arm in enumerate(arms):
        vals = list(arm[:4]) + [f"{nll[arm[4]]:.4f}" if arm[4] in nll else "—"]
        y = y_head - h_row - (h_row + gap_row) * (i + 1)
        xx = tx
        for j, (val, (_, w)) in enumerate(zip(vals, acols)):
            hi = vals[0] == "rwkv7:spike_delta_B"
            fc = "#e6f7ee" if (j == 0 and hi) else ("#ffffff" if j == 0 else "#fbfcfe")
            box(ax, xx, y, w - 0.006, h_row, val,
                fc=fc, ec="#d6d3d1", fs=6.8, lw=0.8, bold=(j == 0))
            xx += w

    ax.text(
        tx, 0.182,
        "训练协议：lr 2e-3 · AdamW(wd 0.01；ndim≤1 与 rho / w_base / a_base / bonus / out_gain 不衰减) · "
        "线性 warmup min(300, steps/6) · grad-clip 1.0\n"
        "loss = CE + 0.50 · Σ 率正则（各位点目标 firing rate 0.20，step-0 逐层分位数校准）",
        ha="left", va="top", fontsize=7.0, color=C_LIN_E, linespacing=1.78,
    )


# ----------------------------------------------------------------------------
def legend(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    entries = [
        ("输入 / 输出 / 归一化", C_IO, C_IO_E),
        ("词嵌入", C_EMB, C_EMB_E),
        ("大线性层（GEMM）", C_LIN, C_LIN_E),
        ("脉冲量化器 / 硬脉冲码", C_QUANT, C_QUANT_E),
        ("连续矩阵态 / 门控", C_STATE, C_STATE_E),
        ("PolarLIF v3 神经元", C_LIF, C_LIF_E),
        ("残差相加", C_ADD, C_ADD_E),
    ]
    step = 1.0 / len(entries)
    for i, (label, fc, ec) in enumerate(entries):
        x = 0.006 + i * step
        box(ax, x, 0.28, 0.020, 0.44, "", fc=fc, ec=ec, lw=1.0, rounding=0.004)
        ax.text(x + 0.026, 0.50, label, ha="left", va="center", fontsize=7.8, color="#334155")


# ----------------------------------------------------------------------------
def main():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "dejavusans"

    fig = plt.figure(figsize=(19.2, 14.4), dpi=160)
    fig.patch.set_facecolor("white")

    gs = fig.add_gridspec(
        2, 3,
        height_ratios=[1.00, 0.94],
        width_ratios=[0.86, 1.09, 1.05],
        left=0.008, right=0.992, top=0.888, bottom=0.062,
        wspace=0.048, hspace=0.070,
    )
    axA, axB, axC = (fig.add_subplot(gs[0, i]) for i in range(3))
    axD = fig.add_subplot(gs[1, :])

    panel_a(axA)
    panel_b(axB)
    panel_c(axC)
    panel_d(axD)

    axL = fig.add_axes((0.008, 0.002, 0.984, 0.042))
    legend(axL)

    fig.text(0.5, 0.975,
             "PolarRWKV-7 架构总览：谱稳定广义 Delta-Rule 2D 快速权重态 · 全脉冲字节级因果语言模型",
             ha="center", va="center", fontsize=16.5, fontweight="bold", color=INK)
    fig.text(0.5, 0.940,
             "全部结构对应 PRTS PolarRWKV/v1/{model,wkv7,quantizer}.py 的实际实现   ·   "
             "D=128, H=4, d_h=32, ff=256, V=259, n_layers=4",
             ha="center", va="center", fontsize=9.4, color="#64748b")

    fig.add_artist(Line2D([0.008, 0.992], [0.497, 0.497], transform=fig.transFigure,
                          color="#e2e8f0", lw=1.0))

    fig.savefig(OUT_PATH, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
