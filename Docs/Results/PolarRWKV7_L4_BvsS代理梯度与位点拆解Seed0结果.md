# PolarRWKV-7 `L=4` `B` vs `S` 代理梯度交互与功能位点拆解消融（Seed 0, 5,000 步）

> **实验定位**：针对上一轮 `rwkv7_ladder` 中全二值 `B_atan (1.6534)` 意外大幅领先全三值 `S_atan (1.7264)` 达 `-0.0730 nats` 的悬念，在引入 `chunk_size=16` 精确 Chunkwise-WY 提速（整模型提速 ~1.9×，单臂 `25–29 min`）后，保持精确同参 **`634,709`** 与完全相同的 17 作者字节语料 5,000 步协议，对「代理梯度族（`tri_unit` vs `atan`）」与「功能位点模式（寻址 `r/k`、内容 `E/in/v/o/D`、通道混合 `FFN`）」执行 6 臂正交拆解。

---

## 1. 实验配置与溯源

- **入口脚本**：[train_lm.py](../../Experiments/train_lm.py)（`--arm-set rwkv7_bs_ablation --seeds 0 --n-layers 4 --width 128 --heads 4 --ff-width 256 --max-steps 5000 --eval-every 1000 --val-windows 0 --calib-windows 512 --lr 2e-3 --rate-lambda 0.50 --eval-test --save-ckpt`）
- **加速内核**：[wkv7.py](https://github.com/Pen-NineCat/PRTS/blob/9362ad457ac4a020b4d2ec91d0baaae8636ad47b/PolarRWKV/v1/wkv7.py)（`chunk_size=16` 精确 Chunkwise-WY，单测校验前向误差 `7.15e-07`、反向误差 `1.04e-05`）。
- **本地原始汇总（gitignored）**：`Results/rwkv7-l4-bs-ablation/summary_rwkv7_bs_ablation_L4_s5000_seeds0.json`（SHA-256 `a2173e51f6a8bdab802cdab608a388cc0b89a9e26ee942465497d2e2a74b949f`，总耗时 `163.6 min`）。
- **可复现诊断图**：[plot_rwkv7_l4_bs_ablation.py](../figures/plot_rwkv7_l4_bs_ablation.py) $\to$ [rwkv7_l4_bs_ablation.png](../figures/rwkv7_l4_bs_ablation.png)。

---

## 2. 六臂完整结果总表（连同上轮 `atan` 锚点，全部 `634,709` 等参）

| 臂名 | `r/k` | `E/in/v/o/D` | `FFN` | 代理梯度 | 全量 Val NLL (Acc) | **封存 Test NLL (PPL)** | **Test Acc** | `D` 站发放率 | 4 层均值 `w` / `a` / `negEig` |
|---|---|---|---|---|---:|---:|---:|---:|---|
| *上轮：`rwkv7:spike_delta_S`* | `S` | `S` | `S` | `atan` | `1.6707` (`50.01%`) | `1.7264` (`5.62`) | `48.44%` | `0.334` | `0.677` / `0.284` / `0.2%` |
| `rwkv7:B_tri` | `B` | `B` | `B` | `tri_unit` | `1.6639` (`50.69%`) | `1.7202` (`5.59`) | `49.23%` | `0.263` | `0.738` / `0.342` / `3.0%` |
| `rwkv7:rkB_vS_fB_atan` | `B` | `S` | `B` | `atan` | `1.6185` (`51.22%`) | `1.6793` (`5.36`) | `49.62%` | `0.337` | `0.703` / `0.406` / `5.2%` |
| `rwkv7:S_tri` | `S` | `S` | `S` | `tri_unit` | `1.6103` (`52.08%`) | `1.6650` (`5.29`) | `50.66%` | `0.287` | `0.723` / `0.305` / `0.3%` |
| `rwkv7:rkS_vS_fB_tri` | `S` | `S` | `B` | `tri_unit` | `1.6032` (`52.16%`) | `1.6620` (`5.27`) | `50.69%` | `0.287` | `0.726` / `0.333` / `0.5%` |
| `rwkv7:rkB_vS_fB_tri` | `B` | `S` | `B` | `tri_unit` | `1.5979` (`52.51%`) | `1.6539` (`5.23`) | `50.87%` | `0.286` | `0.706` / `0.318` / `1.2%` |
| *上轮：`rwkv7:spike_delta_B`* | `B` | `B` | `B` | `atan` | `1.5942` (`52.11%`) | `1.6534` (`5.22`) | `50.53%` | `0.283` | `0.728` / `0.344` / `2.0%` |
| **`rwkv7:rkB_vS_fS_tri`（新 SOTA）** | **`B`** | **`S`** | **`S`** | **`tri_unit`** | **`1.5911` (`52.52%`)** | **`1.6529` (`5.22`)** | **`50.96%`** | `0.284` | `0.716` / `0.321` / `0.8%` |

---

## 3. 三条决定性机制发现

![PolarRWKV-7 B vs S 代理梯度交互与功能位点拆解消融](../figures/rwkv7_l4_bs_ablation.png)

### 3.1 2×2 X 形双交叉定律彻底破案：无状态 `S` 必须配 `tri_unit`，`B` 必须配 `atan`！
- **全三值 `S` 换回窄窗 `tri_unit` 瞬间满血复活**：`S_atan (1.7264 / 48.44%)` $\to$ **`S_tri (1.6650 / 50.66%)`**，单因素净赚 **`-0.0614 nats (+2.22 pp)`**，在相同 `tri_unit` 下以 **`-0.0552 nats (+1.43 pp)`** 强力反杀全二值 `B_tri (1.7202 / 49.23%)`！
- **全二值 `B` 则呈镜像反相需求**：`B_atan (1.6534 / 50.53%)` 领先 `B_tri (1.7202 / 49.23%)` 达 **`-0.0668 nats (+1.30 pp)`**——单尾 `{0,+1}` 在 `tri_unit` 下负半轴（约 69% 区域）零梯度死区过大，极度依赖 `atan` 长尾救活；而 `rkB_vS_fB_atan` 虽因 `S` 位点被 `atan` 噪声拖累掉到 `1.6793`，但它的 WKV 学习率与负特征值激活度却是全部脉冲臂最高（**`a_mean = 0.406, negEig = 5.2%`**），印证 `atan` 确实大幅激活了 `B` 位点。

### 3.2 功能位点归属清晰：内容与 FFN 均归 `S`，`r/k` 捆绑下 `B` 创全脉冲新 SOTA
- 在统一 `tri_unit` 下，对比 5 个臂的边际主效应：
  1. **内容主干 `E/in/v/o/D`**：`S` 压倒 `B` 约 **`-0.055 nats / +1.43 pp`**；
  2. **通道混合 `FFN`**：`rkB_vS_fS_tri (Val 1.5911 / Test 1.6529 / 50.96%)` 略优于 `rkB_vS_fB_tri (Val 1.5979 / Test 1.6539 / 50.87%)`，`FFN = S` 依然是最优选择；
  3. **寻址端 `r/k`**：在 `all S` 基础上把 `r/k` 换为 `B` 净赚 **`-0.0121 nats`**，即便此时 `r/k = B` 仍吃着不利的 `tri_unit`，`rwkv7:rkB_vS_fS_tri` 仍创下全项目全脉冲新 SOTA **`Test 1.6529 / 50.96%`**（领先全脉冲 Transformer 终极冠军 `1.7226` 达 **`-0.0697 nats / +2.41 pp`**）。

### 3.3 下一步最直接的突破方向（直指 `Test < 1.60`）
1. **彻底解绑 `r_mode` 与 `k_mode`**：`r`（Receptance 非负读出门）与 `k`（正交快速权重写入/擦除键）物理角色截然不同，需单独检验 **`r = B, k = S`** vs `r = B, k = B` vs `r = S, k = B`；
2. **分模式匹配代理梯度（Mode-Matched Surrogates）**：让模型内部 **`B` 位点使用 `atan`、`S` 位点使用 `tri_unit`**，同时消除“混跑同一代理梯度必坑一方”的结构损耗；
3. 顺带可测试适度提高 `D` 站率正则权重（把 `D` 从 `0.284` 严锁回 `0.200`）或启用 `decouple_kappa=True` 解耦擦除键。
