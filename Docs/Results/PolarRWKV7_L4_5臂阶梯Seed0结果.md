# PolarRWKV-7 `L=4` 五臂单因素阶梯（Seed 0, 5,000 步）正式对比结果

> **实验定位**：在完全相同的 17 作者公版英语字节流语料（`L=64, B=64, 5,000` 步）、同等层数与宽度（`L=4, d=128, H=4, ff=256`）及近等参数量（`618k–635k` vs 全脉冲 Transformer 冠军 `635,968`）下，首次将 **PolarRWKV-7（谱稳定广义 Delta-Rule 2D 矩阵状态）** 与刚刚创下纪录的全脉冲无 Softmax Transformer 冠军（`v3:S4_mag_none_atan`, `Test 1.7226 / 48.55%`）同台正面对决，并通过 5 臂单因素阶梯拆解「连续浮点上限」「Delta 擦除 vs 纯加法」「单尾二值 `B` vs 真三值 `S`」及「叠加前端 1D `PolarLIFV3`」的各自效应。

---

## 1. 实验配置与溯源

- **入口脚本**：[train_lm.py](../../Experiments/train_lm.py)（`--arm-set rwkv7_ladder --seeds 0 --n-layers 4 --width 128 --heads 4 --ff-width 256 --max-steps 5000 --eval-every 1000 --val-windows 0 --calib-windows 512 --lr 2e-3 --rate-lambda 0.50 --surrogate atan --surr-alpha 2.0 --eval-test --save-ckpt`）
- **核心算子**：[wkv7.py](https://github.com/Pen-NineCat/PRTS/blob/9362ad457ac4a020b4d2ec91d0baaae8636ad47b/PolarRWKV/v1/wkv7.py)（$a_t \in (0, 2)$ 谱稳定 Householder 擦除 + 稀疏脉冲精确计数归一化）与 [model.py](https://github.com/Pen-NineCat/PRTS/blob/9362ad457ac4a020b4d2ec91d0baaae8636ad47b/PolarRWKV/v1/model.py)（脉冲模式下全部大线性层输入经单测审计 100% 为严格硬脉冲）。
- **硬件与确定性**：RTX 4060 Laptop GPU，FP32（无 TF32），`torch.use_deterministic_algorithms(True)`，`CUBLAS_WORKSPACE_CONFIG=':4096:8'`；总耗时 `232.2 min`，峰值显存 `728–1,032 MB`。
- **本地原始汇总（gitignored）**：`Results/rwkv7-l4-ladder/summary_rwkv7_ladder_L4_s5000_seeds0.json`（SHA-256 `6ff61a00846b56d990abfe65f330abf17e0a96d8b391ae3eb423e8790903c444`）。
- **可复现诊断图**：[plot_rwkv7_l4_ladder.py](../figures/plot_rwkv7_l4_ladder.py) $\to$ [rwkv7_l4_ladder.png](../figures/rwkv7_l4_ladder.png)。

---

## 2. 跨架构总表（`L=4`, 17 作者语料, 5,000 步, Seed 0）

| 架构 / 臂名 | 参数量 | 全量 Val NLL (Acc) | **封存 Test NLL (PPL)** | **Test Acc** | vs Transformer v3 冠军 (`1.7226`) | 4 层均值 `w` / `a` / `negEig` | 最大 $\lvert S_t\rvert_{\max}$ | 单臂耗时 |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| *参照：Transformer v2 冠军 (`qk:SSSS`)* | `635,968` | `1.6787` (`49.52%`) | `1.7378` (`5.69`) | `48.01%` | `+0.0152` | — | — | `21.9 min` |
| *参照：Transformer v3 冠军 (`none+atan`)* | `635,968` | `1.6647` (`50.10%`) | `1.7226` (`5.60`) | `48.55%` | `0.0000` | — | — | `22.6 min` |
| `rwkv7:spike_delta_S_lifE`（三值 + 前端 LIF） | `634,965` | `1.7024` (`49.38%`) | `1.7557` (`5.79`) | `47.94%` | `+0.0331` | `0.669` / `0.278` / `0.5%` | `1.91` | `56.0 min` |
| `rwkv7:spike_add`（无擦除加法三值） | `634,709` | `1.6825` (`49.58%`) | `1.7382` (`5.69`) | `48.17%` | `+0.0156` | `0.681` / `0.500` / `0.0%` | `13.37` | `35.8 min` |
| `rwkv7:spike_delta_S`（全脉冲三值 Delta） | `634,709` | `1.6707` (`50.01%`) | `1.7264` (`5.62`) | `48.44%` | `+0.0038` | `0.677` / `0.284` / `0.2%` | `2.14` | `49.5 min` |
| **`rwkv7:spike_delta_B`（全脉冲二值 Delta）** | **`634,709`** | **`1.5942` (`52.11%`)** | **`1.6534` (`5.22`)** | **`50.53%`** | **`-0.0693` (`+1.98 pp`)** | `0.728` / `0.344` / `2.0%` | **`1.81`** | `47.7 min` |
| `rwkv7:continuous`（连续浮点锚点） | `618,259` | `1.3449` (`58.71%`) | **`1.4011` (`4.06`)** | **`57.33%`** | `-0.3215` | `0.628` / `0.805` / `32.0%` | `4.50` | `43.2 min` |

---

## 3. 四条核心科学发现

![PolarRWKV-7 五臂单因素阶梯 vs 全脉冲 Transformer 冠军](../figures/rwkv7_l4_ladder.png)

### 3.1 全脉冲 RWKV-7 历史性掀翻全脉冲 Transformer 天花板（首破封存外评 50.5%！）
- 在参数量还略少 `1,259` 个（`634,709` vs `635,968`）、同样零 Softmax / 零 GELU / 全部大线性层 100% 稀疏硬脉冲输入的严格条件下，**`rwkv7:spike_delta_B`** 取得 **`Val 1.5942 (52.11%) / Test 1.6534 (PPL 5.22, 50.53%)`**，以 **`-0.0693 nats (+1.98 pp)`** 的压倒性优势正面击败全脉冲 Transformer 终极冠军 `v3:S4_mag_none_atan (1.7226 / 48.55%)`，从第 1,000 步开始即全面领跑直至终点。
- 同时，仅 `618k` 参数的连续浮点 **`rwkv7:continuous`** 达到惊人的 **`Test 1.4011 (PPL 4.06, 57.33%)`**，且 4 层从浅到深呈现出极其干净的动力学分层：`w_mean` 由 `0.532 → 0.709`，`a_mean` 由 `0.665 → 0.947`，**负特征值触发率 $P(a_t > 1)$ 由 `22.6% → 43.2%`**——证明越深的语义层越重度依赖高强度 Delta 覆写与负特征值状态翻转。

### 3.2 Delta 擦除的双重价值：性能飞跃 + 7× 状态控幅
- 对比 `rwkv7:spike_add`（无擦除纯加法）与 Delta 臂：
  - 关闭擦除后，2D 状态矩阵在 `L1 / L3` 膨胀至 **`11.58 / 13.37`**（存在明显跨步记忆混叠）；
  - 开启谱稳定广义 Delta 擦除后，全部 3 个脉冲 Delta 臂的 $\lvert S_t\rvert_{\max}$ 被精准压制在 **`1.81–2.14`** 紧凑区间（甚至比连续臂 `4.50` 更稳），且 `spike_delta_S` 相对 `spike_add` 改善 `-0.0118 nats`、`spike_delta_B` 改善高达 **`-0.0848 nats`**。

### 3.3 架构耦合律：为何在 Transformer 上大杀四方的 `E:PolarLIFV3` 在 RWKV-7 上反而退化 `+0.0293`？
- `rwkv7:spike_delta_S_lifE`（`1.7557`）劣于无状态前端的 `rwkv7:spike_delta_S`（`1.7264`）达 `+0.0293 nats`，且模型自发将 `lif_e` 的外区衰减压低至 `0.467`（低于 Transformer 上的 `0.555`），试图“关闭”冗余的 1D 标量低通滤波。
- **物理原因清晰**：Transformer 本身缺乏逐层局部时序递推，极度依赖前端 1D LIF 平滑字节；而 RWKV-7 每层原生自带 `1-step token_shift` + 2D 矩阵 Delta 状态，提前在输入口叠一层 1D 低通标量 LIF 反而糊掉了原始字节边界、削弱了第 0 层 WKV-7 的精准键值辨识。

### 3.4 核心待解悬念与巨大优化空间：`spike_delta_B` 为何领先 `spike_delta_S` `-0.0730 nats`？
本次 `rwkv7:spike_delta_B (1.6534)` 与 `rwkv7:continuous (1.4011)` 之间仍有 `0.252 nats` 的巨大红利可挖，而 `spike_delta_B` 领先 `spike_delta_S (1.7264)` 达 `-0.0730 nats` 暴露了三处立即可攻克的精准改进点：
1. **无状态位点代理梯度错配**：本次将全网 **30+ 个无状态量化位点**全换成了长尾 `atan`；对 `signed` 而言，80% 静默通道都在 $u=0$ 处叠加双峰梯度（`mg = 0.29`），且末端 `D` 位点活动率漂移至 `0.334`（而 `B` 的单峰 `g_pos` 在负半轴大幅衰减，`mg = 0.14` 且更接近 `ReLU`）。
2. **双尾阈值 $\theta$ 引发的 4 层链式梯度缩水**：在相同 `r = 0.20` 约束下，`signed` 双尾阈值 $\theta \approx 1.28$ 为 `binary` 单尾 $\theta \approx 0.84$ 的 `1.52×`，在 `u / theta` 链式反传过 4 层后令 `signed` 梯度尺度显著偏小，间接压低了 WKV-7 门控学习（`L0 a_mean: S=0.314` vs `B=0.576`）。
3. **FFN 与 WKV 的代数分工被整网捆绑**：RWKV-7 的 Channel-Mixing 原生偏爱单侧非负激活（`ReLU^2`），与 `binary {0, +1}` 天然契合；而 WKV-7 的键值快速权重绑定/擦除是否适合 **混合分工（如 `FFN = binary` + `WKV (r, k, v) = signed` 或 `r/k = B, v/D = S`）**，以及将 `wkv7_recurrence` 从 Python `einsum` 升级为 `torch.matmul` / `torch.compile` 提速 3–5×，将是下一阶段冲击 **`Test < 1.55`** 的最佳突破口。
