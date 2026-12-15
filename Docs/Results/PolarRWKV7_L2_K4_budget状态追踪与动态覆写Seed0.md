# K4_budget 的奇偶追踪与动态覆写复验

**种子 0 的两项任务都能外推到训练长度的 4 倍。** 奇偶追踪全部答对。动态覆写的 40,463 个查询中，K4_budget 错 62 个，T4 错 24 个。差异主要集中在写入与查询相隔超过 128 个 token 的位置。单个训练种子不足以判断稳定性或等效性。

## 长度外推

按目标位置计算准确率。尾段指最后四分之一，覆写列只计同一键至少写过两次的查询。

| 任务 | 模型 | 训练长度 | 2 倍 | 4 倍 | 4 倍尾段或覆写 | 训练长度移位加项数 / 突触 |
|---|---|---:|---:|---:|---:|---:|
| 奇偶追踪 | T4 | 100% | 100% | 99.6834% | 98.9105% | 0.50398 |
| 奇偶追踪 | K4_budget | 100% | 100% | 100% | 100% | 0.39884 |
| 奇偶追踪 | 连续 Goose | 100% | 100% | 98.3879% | 93.8446% | — |
| 动态覆写 | T4 | 100% | 99.9945% | 99.9407% | 99.9598% | 0.51498 |
| 动态覆写 | K4_budget | 100% | 99.9723% | 99.8468% | 99.8633% | 0.40317 |
| 动态覆写 | 连续 Goose | 100% | 99.9225% | 99.3228% | 99.4049% | — |

复用[原始 L2 协议](PolarRWKV7_L2_算法状态追踪与动态覆写Seed0结果.md)的 `spike:T4_sq` 和 `cont:goose` 检查点，统一重新评分。六个检查点在三个长度上的准确率都与各自摘要一致，NLL 最大绝对偏差小于 0.00000016。按相同突触权重估算，K4_budget 的移位加项数分别少 **20.86%** 与 **21.71%**。连续模型未换算。旧表中的逐步 AC 次数与这里的移位加项数口径不同。未测芯片速度或能耗。

## 动态覆写的错误分布

长度 512，间隔按查询键的位置减去该键最新一次写入值的位置计算。两臂各自比较 64 个 token 一块和整段前向，所有查询的 Top-1 均一致。

| 间隔 | 查询数 | T4 错误 | K4_budget 错误 |
|---|---:|---:|---:|
| 1–64 | 24,861 | 0 | 0 |
| 65–128 | 9,492 | 0 | 3 |
| 129 及以上 | 6,110 | 24 | 59 |

- 多出的 38 次错误中，首次写入查询多 2 次，覆写查询多 36 次。覆写查询占总查询的 92.2%，单看次数难以定位擦除问题。
- K4_budget 有 12 次答成该键上一个值，另有 39 次覆写后答成其他值，11 次只写过一次。T4 对应为 2、13、9 次。答中旧值也可能是巧合。
- 两臂分别有 46 和 19 条序列出现错误，同一序列中的查询相关。长度 128 训练时默认启用 8 个键，512 评估时启用 16 个键。后续可固定键数，分别控制延迟和干扰写入次数，区分长间隔遗忘与多键干扰。

训练长度下，奇偶任务的负特征值占比在 K4_budget 两层分别为 25.30%、37.15%，T4 为 0%、12.65%。动态覆写的状态绝对值峰值分别为 17.24 和 7.93。峰值来自训练长度，无法直接解释长序列上的具体错误。

## 固定键数的补充对照

在查看上面的错误分布后，另生成 2,048 条共享前缀。每条先写入 16 个不同的键，然后改写目标键一次。延迟期间只写其他键，其余位置填入对其他键的查询和噪声。最后一次查询目标键。下表是每组 2,048 次查询的错误数。

| 查询间隔 | T4，6 次干扰写入 | K4_budget，6 次 | T4，18 次干扰写入 | K4_budget，18 次 |
|---|---:|---:|---:|---:|
| 62 | 0 | 1 | 0 | 0 |
| 122 | 0 | 1 | 0 | 0 |
| 242 | 8 | 1 | 7 | 6 |

固定这些条件后，单独延长间隔没有复现原来的相对差距。新对照只改写目标一次，延迟段也没有重复查询目标，不能代表原任务的全部历史。还需要区分目标键多次更新、干扰密度和不同种子的影响。各条件共享样本，不应合并当作独立重复。

## 复现

架构为 PRTS [v0.2.0](https://github.com/Pen-NineCat/PRTS/commit/d4f0543a7523ac94dc6de1b6db91e4cf76dde793)，实验代码使用本地标签 `rwkv7-k4-budget-v2-s0`。沿用 L4 的七个默认目标，全程不按新任务调参。L2、宽 128、4 头、FFN 256，奇偶长度 64、覆写长度 128。各 16,384 条训练样本，每个评估长度 512 条，确定性 FP32，按训练长度的评估 NLL 选点。原长度得分参与选点，长序列未参与。

在 PolarRWKV 根目录运行，复跑时指定新目录。原始输出位于 `../LocalData/PolarRWKV/rwkv7-state-k4-budget-l2-s0-v2`，未归档。每个任务的 `data_sha256` 记录输入、目标及掩码的组合哈希。

```powershell
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
$out = "../LocalData/PolarRWKV/replay-state-budget"
uv run --locked python -m Experiments.train_state_tasks --tasks parity mqar_overwrite --arm-set state_k4_budget --seeds 0 --n-layers 2 --width 128 --heads 4 --ff-width 256 --batch-size 64 --lr 0.003 --rate-lambda 0.50 --eval-chunk-len 64 --save-ckpt --device cuda --max-steps 1800 --eval-every 300 --n-train 16384 --n-eval 512 --calib-windows 256 --output-dir $out
uv run --locked python -m Diagnostics.diag_budget_state --budget-dir $out
uv run --locked python -m Diagnostics.diag_budget_overwrite --budget-dir $out
uv run --locked python -m Diagnostics.diag_budget_delay --budget-dir $out
```

| 文件 | SHA-256 |
|---|---|
| 原基线摘要 | `20c0f1c7f396d7409d4f2a25a7f8bb3a73b7ca2e92d6c26c237cbd8e709d5a36` |
| summary_state_k4_budget_L2_s1800_seeds0.json | `38768a1f19d856a5f21beb86f283daa70a4cc1771b54dee2999d87adcda0c94e` |
| replay.json | `e4207ad728e27d263a8cfcbf1b82c17ff3973d404bc2867f7af7ac92165703d8` |
| overwrite.json | `01fdb7fa33ccd3923be2443c97d205037774490b2e9e742bf22e36197b895573` |
| delay_probe.json | `eafca5b746c1bf0b31294b2d15ccc1bfedaae3dc53f676ecd7f3e6db6967c89a` |
