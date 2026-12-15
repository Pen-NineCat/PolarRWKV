# K4_budget 的 L8 长上下文与 4K 流式复验

**4K 流式测试时，K4_budget 比 T4 的 NLL 低 0.002588，准确率低 0.0098 个百分点。** 全量 256 窗口验证集上，按突触加权的移位加项数估算减少 22.03%。三个测试长度均出现 NLL 改善、Top-1 略降。只有一对训练种子，不能判定准确率等效或稳定提升。保留 T4 作为对照。

## 测试集

复用原 L8 Goose 的 T4 和连续模型，两个脉冲模型各 4,628,645 个参数。准确率按目标字节统计。差值均为 K4_budget 减 T4，NLL 使用自然对数，准确率差以百分点表示。表内先求差再舍入。

| 上下文 | 目标数 | T4 NLL | K4_budget NLL | 差值 | T4 准确率 | K4_budget 准确率 | 差值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| E1 64 | 950,772 | 1.342368 | 1.341248 | −0.001120 | 58.9758% | 58.8734% | −0.1023 |
| 窗口 256 | 950,528 | 1.336493 | 1.335173 | −0.001320 | 59.3623% | 59.2644% | −0.0978 |
| 流式 4,096 | 946,176 | 1.312190 | 1.309602 | −0.002588 | 60.0333% | 60.0235% | −0.0098 |

连续 Goose 的三个测试 NLL 依次为 1.313541、1.305076、1.277305。4K 流式按 256 分块，六个位置区间中 K4_budget 的 NLL 均低于 T4。最后 2,048 个位置从 1.30496 降至 1.30194。同一本书内的区间相关，不能当成六次独立重复。NLL 计入模型给正确字节的概率，Top-1 只看排名第一的字节，两者方向可以不同。

## 内部验证与载荷估算

| 上下文 | T4 NLL | K4_budget NLL | T4 准确率 | K4_budget 准确率 |
|---|---:|---:|---:|---:|
| E1 64 | 1.289451 | 1.286621 | 60.1062% | 60.2418% |
| 窗口 256 | 1.296566 | 1.296095 | 60.1296% | 60.1791% |
| 流式 4,096 | 1.275968 | 1.275418 | 60.7129% | 60.7227% |

验证集准确率三项均略高，测试集均略低。检查点按固定验证子集 NLL 选择，两臂均选到第 5,000 步。没有按测试结果调整目标。

| 全量 256 窗口诊断 | T4 | K4_budget |
|---|---:|---:|
| 加权非零比例 | 45.48% | 39.47% |
| 非零载荷中单项比例 | 87.91% | 99.31% |
| 移位加项数 / 突触 | 0.509734 | 0.397432 |

训练摘要沿用旧脚本，仅前四批启用详细统计。另用同一评估器对两个检查点的 4,552 个窗口、1,165,312 个目标全部启用诊断，得到上表。全诊断相对原评分路径的 NLL 偏差依次为 +0.0000224、+0.0000326，准确率偏差为 −0.0015、−0.0085 个百分点。只用该次复算比较载荷，精度取原协议。算术项数不能直接折算成芯片延迟、吞吐或能耗。

## 复现

PRTS [v0.2.0](https://github.com/Pen-NineCat/PRTS/commit/d4f0543a7523ac94dc6de1b6db91e4cf76dde793)，实验仓库本地标签 `rwkv7-k4-budget-v2-s0`。直接使用七个默认训练目标，复用原始校准、Goose 的跨层值混合与输出门、深度缩放初始化。确定性 CUDA FP32，训练 40.96M 字节。原始输出在 `../LocalData/PolarRWKV/rwkv7-long-k4-budget-l8-d256-s0-v2`，未归档。复跑另用新目录。

```powershell
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
$out = "../LocalData/PolarRWKV/replay-long-budget"
uv run --locked python -m Experiments.train_lm_long --arm-set long_lm_k4_budget --seeds 0 --n-layers 8 --width 256 --heads 4 --ff-width 512 --seq-len 256 --max-steps 5000 --batch-size 32 --grad-accum 2 --eval-every 500 --calib-blocks 256 --lr 0.0015 --weight-decay 0.05 --rate-lambda 0.50 --eval-test --save-ckpt --device cuda --output-dir $out
uv run --locked python -m Diagnostics.diag_budget_long --budget-dir $out
```

| 文件 | SHA-256 |
|---|---|
| E1 manifest.json | `f380e3f263d3635c290e2d02a11397af2978cfd27a87d15e91df7dbb1c05815b` |
| e1_windows_test1.pt | `1afaabc79eda90de5f9a07a9d2e1de722089a33cf217407147a0fdc78f4bde81` |
| 原 L8 基线摘要 | `765940f1ee6a27d63cabfa3c924316a6bf3f3cbb6f47d0c0af4b3c57eeab82f1` |
| K4_budget 摘要 | `efdf9258e9f4ee8c507e242dbf6dd37c0574058f23e717d60aa1fee55c1a4588` |
| K4_budget 检查点 | `0f07a100343d0f54c079e3904317106e12c5c0509e5307004ec5c419ace1d3ae` |
| full_val_cost.json | `b1a7f135213ca4b9e1117d317798f44467c06af0468632b07526f0da2008552c` |
