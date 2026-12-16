# L8 WKV_T4 三种子配对实验预测

WKV_T4 在 K4_budget 上把每层 in、v、o 恢复为 T4 的四步有符号编码、模式匹配代理梯度、原生校准和 0.20 发放率目标。r、k 保持现有四步二值。E、f1、f2、D 继续使用 K4_budget。使用种子 0、1、2 和原 L8 Goose 5,000 步协议，按原内部验证 NLL 选点。同种子 T4 和 K4_budget 使用原归档中冻结的检查点。

## 预先写下的预测

- **词内优先恢复**。在新作者书目上，WKV_T4 相对 K4_budget 的词内 Top-1 提升应为正，并大于其他位置的 Top-1 提升。词内恢复有两个前提。首先，K4_budget 相对 T4 确实存在词内差距。其次，WKV_T4 在该组位置提高准确率。若前提不成立，仍报告原始配对差值。若 WKV_T4 超过 T4，恢复比例可大于 100%。
- **其他准确率指标**。预测整体验证书目 Top-1 有正向变化。Top-5 作为描述性指标，预期词内 Top-1 的改善大于词内 Top-5，符合首选候选排序发生改变的解释。另报 256 窗口平均 NLL。
- **移位加**。恢复 in、v、o 后，预计每突触移位加介于 K4_budget 和 T4 之间，保留 K4_budget 相对 T4 原节省量的一半以上。这是事前的工程预期。保留比例按三种子均值计算，即 `(T4 开销 − WKV_T4 开销) / (T4 开销 − K4_budget 开销)`。

## 冻结书目与评分规则

选用同一时期六位新作者各一部英文小说。按项目数据清单与既有诊断记录核对作者和书目。所有模型使用同一份已冻结的原始 UTF-8 文本和正文清洗规则。运行清单固定原始文件与正文的 SHA-256。

| Project Gutenberg 编号 | 作者 | 书名 |
|---|---|---|
| 1260 | Charlotte Brontë | [Jane Eyre](https://www.gutenberg.org/ebooks/1260) |
| 550 | George Eliot | [Silas Marner](https://www.gutenberg.org/ebooks/550) |
| 2701 | Herman Melville | [Moby Dick](https://www.gutenberg.org/ebooks/2701) |
| 73 | Stephen Crane | [The Red Badge of Courage](https://www.gutenberg.org/ebooks/73) |
| 541 | Edith Wharton | [The Age of Innocence](https://www.gutenberg.org/ebooks/541) |
| 4276 | Elizabeth Gaskell | [North and South](https://www.gutenberg.org/ebooks/4276) |

复用原 256 窗口评估。每部书从 BOS 开始非重叠分块，尾部不足 256 个目标字节的短块舍弃。保留正文排版。连续 ASCII 字母视为词，非首字母位置归为词内，剩余全部目标位置归为其他。固定书目后按全部可用完整窗口计分。

每个种子先在每本书内计算词内与其他位置的准确率，再给六本书等权。主要比较是 WKV_T4 减 K4_budget 的词内差值，以及“词内差值减其他差值”。同时报告三对种子、均差、精确双侧符号翻转 p 值和描述性配对 t 区间。两项差值在三种子均同向时，记为按预定规则方向一致。仅均值同向时，记为方向相符且种子间有分歧。建模重复单位是训练种子。三个种子的精确双侧 p 值最小为 0.25。报告逐书差值与按字节汇总的敏感性结果。

新书目只用于最终评分。同种子移位加开销与原基线的全量内部验证成本审计配对，统一使用 4,552 个 256 窗口和实际载荷统计。
