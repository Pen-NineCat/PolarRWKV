# SpikeRWKV 与 PolarRWKV 对比

> 语料：Zotero 条目 `zotero://user/0/item/ZI3F7NVK`（含 14 页 PDF，索引覆盖 14/14 页，complete）与工作区 `PolarRWKV/` 设计/结果文档。页面标签不可用，论文证据定位到全文 chunk 与章节；仓库证据定位到文件行号。

## 0. Zotero 检索结果与语料状态

- `zotero://user/0/item/ZI3F7NVK`：journalArticle，Zhang / Shen / Wang，2025，含 PDF（`attachment/7YEG8ATL`）——本次分析所用全文；无 annotation。
- `zotero://user/0/item/6K2HBHMK`：conferencePaper，Zhang，2025，DOI `10.65286/icic.v21i4.29534`，无附件——与上方同题，属重复条目；PDF 页脚显示为 *2025 International Conference on Intelligent Computing (ICIC 2025)*。
- 论文全文共 35,071 字符、27 个 chunk，已按 `fulltext` 窗口读完（`isTruncated=false`）。

## 1. SpikeRWKV 速览

**出处**：Yulu Zhang, Qianzi Shen, Zijian Wang, 2025, ICIC 2025（PDF 页眉为会议名，Zotero 条目类型记为 journalArticle）。

**一句话贡献**：把 RWKV-6（Eagle/Finch）经 ANN→SNN 转换，用"多头脉冲编码"以 $l$ 层并行脉冲层 × $T$ 个时间步的均值强度表示输入值，并用 spiking flag 承载正负极性，在 WikiText 与 5-shot NLU 上以较低估算能耗保持接近连续 RWKV 的精度。

### 机制要点（全文证据）

- **基座与转换路线**："SpikeRWKV is RWKV6 [19] converted spiking neural networks."（§3.1，fulltext chunk 8/27）
- **编码方式**："the input is converted into the average spike intensity of $l$ layers of neurons within $T$ time steps"（§3.4，chunk 11/27）。
- **精度—能耗关系**：$l$ 为数值分解位数，"when $l=6$, the input value is decomposed into 6 bit segments (2 integer bits and 4 fractional bits)"；"The product $T\times l$ quantifies the precision level ... while inducing linear growth in energy consumption"（§3.4，chunk 12/27）。
- **极性**：用 "spiking flag" 记录转换值的正负，"unifies all synaptic weights as positive values, thereby significantly simplifying circuit design"（§3.3，chunk 9–10/27）；即符号走独立标志位，突触权重保持正值。
- **RWKV 主体**："we still use the subsequent Time Mixing method in RWKV6 for calculation"（§3.5，chunk 13/27）；输入脉冲经加权计数后进入 Time Mixing。
- **神经元**：IF 神经元，带阈值与减法复位（§3.2，chunk 7–8/27）。

### 精度结果

Table 1（§4.2，WikiText PPL / BPC，越低越好）：

| 方法 | $T$ | $l$ | WikiText-103 PPL / BPC | WikiText-2 PPL / BPC |
|---|---:|---:|---|---|
| RWKV（连续基线） | – | – | 12.73 / 3.4119 | 11.55 / 3.4789 |
| SNN-RWKV-3（重复编码） | 3 | – | 16.67 / 3.5243 | 13.67 / 3.7197 |
| SNN-RWKV-4（重复编码） | 4 | – | 13.59 / 3.5025 | 13.02 / 3.6874 |
| SpikeRWKV-3L | 3 | 1 | 12.90 / 3.4115 | 11.71 / 3.4792 |
| **SpikeRWKV-4L（原文称最优）** | 4 | 1 | **12.12 / 3.4118** | 12.10 / 3.4789 |
| SpikeRWKV-5L | 5 | 1 | 12.53 / 3.4119 | 12.18 / 3.4790 |

Table 2（§4.3，5-shot NLU accuracy %，节选）：

| 方法 | ARC_test | ARC_train | XCOPA_test | XCOPA_val | PIQA_train | PIQA_valid | Wino_dev | Wino_train |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RWKV | 30.33 | 26.81 | 51.00 | 50.00 | 52.85 | 48.83 | 56.17 | 57.89 |
| SNN-RWKV-3 | 25.93 | 25.87 | 50.00 | 50.00 | 52.96 | 45.21 | 56.38 | 45.45 |
| SNN-RWKV-4 | 30.33 | 25.17 | 50.00 | 55.00 | 56.16 | 49.24 | 51.75 | 33.33 |
| SpikeRWKV-3L | 29.67 | 27.51 | 51.00 | 45.00 | 47.22 | 50.41 | 52.73 | 50.00 |
| SpikeRWKV-4L | 33.63 | 24.01 | 45.00 | 55.00 | 50.76 | 48.66 | 54.04 | 55.00 |
| SpikeRWKV-5L | 33.41 | 25.87 | 45.00 | 55.00 | 47.14 | 50.15 | 56.25 | 59.37 |

### 能耗口径与结果

- 公式：$E_{\text{ann}} = C_{\text{in}} \times E_{\text{MAC}}$，$E_{\text{snn}} = C_{\text{in}} \times f_r \times T \times l \times E_{\text{AC}}$；$EE = E_{\text{ann}}/E_{\text{snn}}$（§4.3，chunk 24/27）。
- 参数：45nm，$E_{\text{MAC}}=4.6$ pJ，$E_{\text{AC}}=0.9$ pJ；原文自述"only accounts for fundamental computational energy consumption, while excluding memory access energy"（chunk 24/27）。
- Table 3 平均 EE：SpikeRWKV-3L **4.88**、4L **2.63**、5L **1.79**；4L "reducing energy consumption by nearly 80% compared to ANNs"（§4.3，chunk 25/27）。
- 摘要中的 3.15× / 3.88× / 8.3% / 5.7% 与 Table 1–3 数值不完全吻合（Table 1 最优 4L 相对 RWKV 仅 −4.8% PPL，BPC 基本持平；Table 3 平均 EE 为 2.63），引用时需注明口径差异。

## 2. PolarRWKV 速览（工作区）

**定位**：直接训练（非 ANN→SNN 转换）的全脉冲 RWKV-7 (Goose)。核心状态为逐头二维快速权重矩阵 $S_t \in \mathbb{R}^{d_h\times d_h}$，按谱稳定广义 Delta Rule 擦除/写入（[设计文档](https://github.com/Pen-NineCat/PRTS/blob/9362ad457ac4a020b4d2ec91d0baaae8636ad47b/Docs/Architecture/polarrwkv7.md)）：

$$S_t = S_t^{\text{dec}} - a_t\bigl(S_t^{\text{dec}}\hat{\kappa}_t\bigr)\hat{\kappa}_t^\top + \eta_t v_t\hat{k}_t^\top,\qquad S_t^{\text{dec}}=S_{t-1}\operatorname{diag}(w_t)$$

- **脉冲化方式**：五模式量化器（binary / signed 等），$T$ 步多脉冲 + 向量化代理梯度；9 类位点可独立配置模式与步数（[Handoff](./Handoff/Current.md#L7-L9)）。
- **全脉冲实现**："全脉冲模式下全部大线性层 $W_r, W_k, W_v, W_o, fc1, fc2, lm_{\text{head}}$ 均接收稀疏三值脉冲输入"（[设计文档](https://github.com/Pen-NineCat/PRTS/blob/9362ad457ac4a020b4d2ec91d0baaae8636ad47b/Docs/Architecture/polarrwkv7.md)）；$f_2$ 采用精确无死区平方脉冲 $\{0,1,4,9,16\}$（[L4 结果](./Results/PolarRWKV7_L4_主干T2与9臂帕累托总览Seed0结果.md#L11)）。
- **$O(1)$ 流式状态**：增量状态递推，4K 字节流外推 16 块零漂移，状态范数稳在 $14.1\pm0.2$（[L8 结果](./Results/PolarRWKV7_L8_d256_长上下文4K因果字节LM标度律Seed0结果.md#L29-L43)）。

### 代表结果（Seed 0，本地封存外评）

| 实验 | 规模 | 指标 | AC/突触 | 45nm 估算省电 |
|---|---|---|---|---|
| L=4, d=128, T=4+sq（byte LM） | 634,709 参 | Test NLL 1.5179 / PPL 4.56 / Acc 54.02%（FP32 锚点 1.4011 / 57.33%） | 0.837 | 6.1× |
| L=8, d=256, T=4+sq+goose（byte LM） | 4.63M 参 | 冻结 E1(64) NLL 1.3424 / PPL 3.83 / 58.98%；4K 流式 1.3122 / 60.03% | 0.808 | ~6.3× |
| MNLI 1.0 L=8 d=256 T=4+sq+goose | 4.50M 主干 | 内部 Val 59.02% / NLL 0.8910 | 0.799 | – |
| ACL IMDb L=6 d=256 T=4+sq+goose | – | TEST512 86.48% | – | – |
| 状态追踪（parity/keyed_flipflop/mqar_overwrite） | L=2 | 4× 外推 99.7% / 100.0% / 99.9% | – | – |

> 口径说明：AC/突触、倍率、NLL/Acc 为仓库封存外评实测；45nm 省电为基于 Horowitz (2014) 文献值（0.9 pJ/AC vs 4.6 pJ/MAC）的理论算力能效比，"不代表实际 GPU 墙钟功耗"（[L4 结果](./Results/PolarRWKV7_L4_主干T2与9臂帕累托总览Seed0结果.md#L23)）。

## 3. 对比矩阵

| 维度 | SpikeRWKV | PolarRWKV |
|---|---|---|
| 基座模型 | RWKV-6（Eagle/Finch），ANN→SNN 转换 | RWKV-7（Goose），从零直接训练 |
| 训练/转换 | 预训练 RWKV 输入经脉冲编码，IF 神经元 + 加权脉冲计数进入 Time Mixing（chunk 8、13/27） | 代理梯度端到端训练，五模式量化器 + 率正则（Handoff L7） |
| 脉冲表示 | 主干 $l$ 层并行脉冲层 × $T$ 步，取值由平均脉冲强度表示；$T\times l$ 控制精度与能耗（chunk 11–12/27） | 稀疏三值 $\{-1,0,+1\}$ 与二值 $\{0,+1\}$ 位点可选；$T$ 步多脉冲；FFN $f_2$ 用平方脉冲（设计文档 L34–44） |
| 正负极性 | 独立 "spiking flag" 标志位记录符号，突触权重统一为正（chunk 9–10/27） | 符号直接编码在脉冲值内（有符号三值），状态矩阵与读出均带符号 |
| 时间/状态机制 | 沿用 RWKV-6 Time Mixing（token shift/ddlerp），脉冲化输入加权（chunk 13/27） | 2D 快速权重矩阵 $S_t$ + 广义 Delta Rule（擦除 $\hat{\kappa}$ / 写入 $k$），谱半径严格 <1（设计文档 L19–33） |
| 状态与长程 | 论文未报告流式状态外推、长上下文长度或 $O(1)$ 解码指标 | 显式 $O(1)$ 增量状态；4K（16× 训练窗）流式外推，状态范数稳定 |
| 模型规模/细节 | 论文未报告参数量、训练数据规模、优化器/步数、硬件 | 0.63M–4.63M 参，全部配置与随机种子/步数在结果文档中列明 |
| 语言建模评测 | WikiText-103 / WikiText-2，token 级 PPL、BPC，配连续 RWKV 与 SNN-RWKV 基线 | 17 作者古腾堡字节级语境，NLL / BPB / PPL / byte Acc，配同规模 FP32 RWKV-7 锚点 |
| 下游任务 | ARC、XCOPA、PIQA、WinoGrande 5-shot | MultiNLI 1.0、ACL IMDb、算法状态追踪（parity/keyed_flipflop/mqar_overwrite） |
| 能耗口径 | $E_{\text{snn}} = C_{\text{in}} f_r T l E_{\text{AC}}$，仅计基础计算，明确排除访存（chunk 24/27） | 实测 AC/突触（按 638,976 突触/token 加权火灾率），同样用 45nm 文献值折算理论省电，排除墙钟功耗 |
| 能效结论 | 平均 EE 4.88（3L）/ 2.63（4L）/ 1.79（5L） | AC/syn 0.808–0.837，同口径折算 EE ≈ 6.1–6.3× |
| 证据等级 | 同行会议论文（ICIC 2025），全文完整；摘要数字与表格不一致 | 本地 seed-0 封存外评与交接文档，未见同行评审，但协议/种子/参数/AC 统计可复核 |

## 4. 同口径能效换算（推断，非原文陈述）

两文共用 45nm 文献值，若按 SpikeRWKV 的 $EE=E_{\text{ann}}/E_{\text{snn}}$ 且把 PolarRWKV 的 `AC/突触` 视为 $f_r T l$，则

$$EE = \frac{E_{\text{MAC}}}{(\text{AC/突触})\times E_{\text{AC}}}=\frac{4.6}{0.9\times(\text{AC/突触})}$$

- PolarRWKV L4 `T=4+sq`：$4.6/(0.9\times0.837)=6.11$；
- PolarRWKV L8 `T=4+sq+goose`：$4.6/(0.9\times0.808)=6.33$。

两者在**各自计量的算子范围**内均高于 SpikeRWKV 报告的平均 EE（4L 2.63、3L 4.88）。但这只是文献值换算，不能等同实测硬件功耗；且两者计量的算子范围与模型规模不同（SpikeRWKV 只计输入加权过程，PolarRWKV 按全网格突触计数），不能据此直接判定整机能效排序。

## 5. 关键差异解读

1. **路线差异**：SpikeRWKV 是转换式（RWKV-6 权重 → 脉冲编码 → IF 神经元），PolarRWKV 是从零训练的原生脉冲 RWKV-7；前者依赖预训练连续模型和编码保真度，后者在脉冲约束下共同学习状态动力学。
2. **状态机制差异**：SpikeRWKV 沿用 RWKV-6 的 Time Mixing，论文没有对递推状态做脉冲友好的结构性改造；PolarRWKV 的核心贡献恰在脉冲友好的二维 Delta Rule 状态（三值键/值的稀疏 AC-only 擦写、谱稳定性、负特征值翻转）。
3. **极性处理的两种方案**：SpikeRWKV 用独立 sign flag + 全正权重（便于硬件，但符号信息外置）；PolarRWKV 把符号放进脉冲值与状态本身（有符号三值），并用 `r/k` 二值化换取非负寻址结构（Handoff L62 的消融结论）。
4. **精度—能耗旋钮**：SpikeRWKV 用 $T\times l$（层间并行脉冲分解）调节精度；PolarRWKV 用每站点模式 × $T$ 步的异构配置 + 平方脉冲 FFN 调出帕累托前沿（Handoff L34–38）。两者是同一权衡的不同实现，可互相借鉴：SpikeRWKV 的分层并行分解 vs PolarRWKV 的位点异构步数。
5. **评测可比性**：SpikeRWKV 是 token 级 WikiText PPL/BPC，PolarRWKV 是字节级自建语料 NLL/BPB，量纲、词表、语料、模型规模都不同，**不能把 12.12 PPL 与 3.83 PPL / 1.3424 NLL 直接排名**。SpikeRWKV 也未报告参数量与训练细节，复现性信息弱于 PolarRWKV。

## 6. 证据缺口与注意事项

- SpikeRWKV 摘要的 3.15× / 3.88× / 8.3% / 5.7% 与 Table 1–3 不一致，本文按表格原始数值引用，摘要数字仅作原文陈述记录。
- SpikeRWKV 未报告：参数量、训练协议、硬件实测功耗、长上下文/状态外推指标、脉冲发放率 $f_r$ 的具体取值（正文未给出）。
- SpikeRWKV 能耗只覆盖输入加权，排除访存与硬件优化；PolarRWKV 的换算同样是 45nm 文献估算而非墙钟功耗。
- PolarRWKV 结果为 Seed 0 单次封存外评；模型规模 0.63M–4.63M，远小于"Large Language Model"语境，跨论文比较时需注明规模差异。
- Zotero 存在同题两条记录（ZI3F7NVK journalArticle 有 PDF；6K2HBHMK conferencePaper 有 DOI 无附件），建议后续在文库治理时合并。

## 7. 引文

```bibtex
@article{zhang_spikerwkvenergy-efficient_2025,
  title = {SpikeRWKV:Energy-efficient Large Language Model with Spiking Neural Network},
  abstract = {Spiking Neural Networks (SNNs), as the third generation of neural networks, hold great promise for enhancing the energy efficiency of large language models (LLMs) due to their event-driven computation. ...},
  language = {en},
  author = {Zhang, Yulu and Shen, Qianzi and Wang, Zijian},
  year = {2025},
  file = {PDF:C\...\Zotero\storage\7YEG8ATL\...pdf:application/pdf}
}
```
