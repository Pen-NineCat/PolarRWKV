# PolarRWKV-7 L4 字节 LM 的 SPoT K3 与 K4 消融（Seed 0）

**优先用 K4 做下一轮状态追踪。** 两个新臂的验证集估算开销相差不到 0.001 项移位加/突触，K4 测试 NLL 低 0.01083 nats。相比同参的旧 $T=4$ 基线，K4 测试 NLL 高 0.01576 nats，准确率低 0.17 个百分点，验证集估算移位加项数少 21.60%。当前 CUDA 量化器微基准未观察到加速。

后续[内部验证集配对与模块诊断](PolarRWKV7_L4_SPoT准确率与换行损失诊断Seed0.md)将 Top-1 净变化与空格/换行概率损失分开分析，含四层缓存组合及逐头干预。

## 实验设计

复用[既有 L4 结果](PolarRWKV7_L4_主干T2与9臂帕累托总览Seed0结果.md)和检查点。两个新臂均为 $L=4,d=128,H=4,d_h=32,d_{\mathrm{ff}}=256$，634,709 参数，无 Goose。E1 的 17 作者古腾堡字节流，窗长 64，步幅 32，批量 64，校准 512 窗。AdamW、余弦调度、峰值学习率 $0.002$，正则权重 $0.50$，确定性 FP32、禁 TF32。每 1,000 步在完整内部验证集选点，两臂均取第 5,000 步。封存测试集共 29,713 窗、950,772 个计分目标。

- `E/in/v/o/f1/D` 使用 `spot`，K3 的绝对值为 $0,1,2,4$，K4 增加 8。`f2` 均用 `pot K5`，取 $0,1,2,4,8,16$。`r/k` 固定 `binary T4`，仍可输出 3。
- 两种幂码均按等距阈值计 $c$，非零时幅度 $2^{c-1}$，校准与正则目标为首档事件率 0.40。载荷代理梯度权重依次为 $1,1,2,4,8$，事件梯度只来自首档。`mode_matched` 为 `spot` 选 `tri_unit`，为 `pot` 及 `binary` 选 `atan`。旧模式仍以 $E[c]/T$ 为目标统计量，目标值 0.20。
- K3 与 K4 仅改变有符号码本档数。与旧基线相比，码本和正则同时变化，且旧基线源码早于本次运行。不能把全部变化归因于幂码。这里只有一个种子。

## 实测精度与按载荷估算的算术开销

| 方案 | 验证 NLL | 测试 NLL | 测试 PPL | 测试准确率 | 验证非零率 | 非零中单项占比 | 验证移位加项/突触 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 旧 signed T4 + binary_sq | 1.45847 | 1.51789 | 4.563 | 54.02% | 46.12% | 87.76% | 0.51762 |
| SPoT K3 + PoT K5 | 1.48390 | 1.54448 | 4.686 | 53.71% | 40.19% | 99.26% | 0.40489 |
| SPoT K4 + PoT K5 | 1.47623 | 1.53365 | 4.635 | 53.85% | 40.28% | 99.25% | 0.40582 |

精度按归档摘要读取。后三列在 36,434 个内部验证窗上按[载荷审计](PolarRWKV7_L8_T4分级载荷审计Seed0.md)的权重公式代入 L4 尺寸，按有效输入位置统计，含重叠上下文。每个非零载荷至少计一项，幅度 3 或 9 多计一项。旧模型复算仅作成本对照，复算验证 NLL 与旧记录相差 $-6.65\times10^{-6}$。不能用此前按阈值数计的 0.837 AC/突触直接计算节省比例。

K4 的测试集移位加估算为 0.40642，K3 为 0.40557。验证集上 K4 的层平均负特征值占比为 8.27%，低于 K3 的 16.42%，最大状态绝对值为 12.42，较 K3 的 7.82 更大。需用无重置 `parity` 尾段和 `mqar_overwrite` 覆写位点检验状态保持，不能从短窗 LM 推断长程表现。

## 最高档利用率

按检查点重新前向，在 2,331,611 个有效验证输入位置统计每类位点非零载荷中达到最大幅度的比例。有符号位点的最大幅度分别为 4 和 8，`f2` 均为 16。

| 位点 | K3 | K4 |
|---|---:|---:|
| E | 8.69% | 2.07% |
| in | 13.75% | 6.81% |
| v | 20.23% | 7.10% |
| o | 29.96% | 17.38% |
| f1 | 16.58% | 9.07% |
| D | 18.65% | 8.34% |
| f2 | 24.59% | 24.67% |

K4 的新增档在 `o` 最常用。只看这份统计无法判断哪个位点贡献了 NLL 改善。另用 `rwkv7_spot_pot_rk` 将 `r/k` 改成 `pot K4`，两个 30 步短测在 128 个验证窗上均得到 100% 单项覆盖，估算开销分别为 0.40045、0.39942。该组未做正式精度对照。

## 验证与运行

RTX 4060 Laptop GPU，PyTorch 2.14.1+cu132，Eager FP32。单个量化器使用 $64\times64$ 个位置，含标准化、载荷和事件前向、输入与阈值参数反向。预热 10 次，取 5 组各 50 次的单次平均耗时中位数。宽度 128 时 `signed T4 / spot K3 / spot K4` 分别为 1.387 / 1.677 / 1.556 ms。宽度 256 时 `binary_sq T4 / pot K5` 分别为 1.370 / 1.641 ms。该测量不代表端到端速度、硬件周期或能耗。

[单元测试](../../Tests/test_spot.py)覆盖四种代理梯度、独立载荷与事件梯度、阈值参数、校准、填充、分块及混合位点。FP32 在校准样本上可能跨越硬阈值，例如首层 `k` 的整窗值为 3.0、分块值为 2.999999，随后输出发生分歧。独立 FP32 输入与同一校准样本的 FP64 分块对照通过。未改旧 `binary` 的比较规则。

在仓库根运行。重跑使用新目录，避免旧结果缓存。原运行的本地目录为 `Results/rwkv7-l4-spot-k34-v1/`。

```powershell
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$py = '.\.venv\Scripts\python.exe'
& $py -m unittest discover -s Tests
& $py Tests/bench_spot.py --device cuda
& $py -m Diagnostics.diag_graded --baseline l4 --device cuda
& $py -m Experiments.train_lm --arm-set rwkv7_spot --output-dir Results/rwkv7-l4-spot-k34-replay `
  --seeds 0 --n-layers 4 --width 128 --heads 4 --ff-width 256 --max-steps 5000 --eval-every 1000 `
  --val-windows 0 --calib-windows 512 --lr 2e-3 --rate-lambda 0.50 --surr-alpha 2.0 --save-ckpt --eval-test --device cuda
$units = 'Results/rwkv7-l4-spot-k34-replay/units_rwkv7_spot_L4_s5000'
Get-ChildItem -LiteralPath $units -Filter '*.pt' | ForEach-Object {
    & $py -m Diagnostics.diag_graded --spot-l4 $_.FullName --device cuda
}
```

| 原始文件 | SHA-256 |
|---|---|
| `summary_rwkv7_spot_L4_s5000_seeds0.json` | `db8203e03463d7d7afc4dec2b6e8a539d0df4e475e51835576ca61247ce69b55` |
| `seed0_spot_K3_pot5_binary4.pt` | `4b449703d059f498439ff37dccb9a2ffa6cc15488e406d25ae99a4470986f766` |
| `seed0_spot_K4_pot5_binary4.pt` | `53bd76ee2aed9d85f4375f328886b6deb6bfc21eae74c895586ac5342cdfdeaa` |
| 复用 `seed0_mstep_global_T4_sq.pt` | `687e36f9d5221968653ff6998191cf0164467bbeed93f62725dc6ab52717becb` |
