# Release record

## Local scale and corpus factorial, 2026-12-19

The [predictions](Results/L8_L12_规模语料交互_训练前预测.md) at `35ec151` preceded 12 new CUDA runs. The [paired results](Results/L8_L12_规模语料与量化方案配对结果.md), [interpretation](Results/L8_L12_规模语料交互解读.md) and [offline viewer](Results/L8_L12_规模语料交互.html) combine those runs with 24 archived controls. All three schemes gained more from the expanded corpus at L12 than at L8. The budget OV variant gained an extra 0.584 E1 and 0.421 six-book Top-1 points from scaling after expansion. L8 now uses a newly trained CUDA T4 denominator.

- Local archive `Results/archives/rwkv7-l8-l12-scale-corpus-s012-v1.zip` (208,612,982 bytes, 129 manifest entries)
- SHA-256 `87a43d72f24325536c629ce711e28655b2a598b6d0e3c21c01f04f85a92b3730`
- Run `python -m Experiments.train_l8_scale_corpus` and verify with `python -m Diagnostics.verify_l8_scale_corpus`. The latter checks the four referenced archives and independently solves the 36-run design for 48 metrics. Private v3 remains experimental.

## Local L12 corpus expansion, 2026-12-19

The [predictions](Results/L12_扩充语料_训练前预测.md) at `3d3bf87` preceded training. The [paired report](Results/L12_扩充语料_三种子配对结果.md) and [interpretation](Results/L12_扩充语料_泛化解读.md) compare nine new and nine archived checkpoints. All 54 paired book hit counts rose at unchanged training length. The budget OV variant gained 1.4713 E1 and 1.5249 six-book Top-1 points over its original corpus run and saved an estimated 23.851% of shift-adds versus expanded T4. No expanded L8 arm was run. The private v3 backend remains experimental.

- Local archive `Results/archives/rwkv7-l12-cuda-diverse-s012-v1.zip` (1,115,552,850 bytes, 143 manifest entries), SHA-256 `72f1fd665f3f7309e45076690e1daf275619b350bd20ed3923ce585b5ed4a16d`
- The 41 audited editions are included under `corpus/` and identified in the [manifest](Results/L12_diverse_books.tsv). The original L12 and L8 archives remain separate. Run `python -m Experiments.train_l12_diverse` with the pinned local data, then `python -m Diagnostics.verify_l12_diverse` for independent checks.

## Local L12 budget supplement, 2026-12-18

The [predictions](Results/L12_K4_budget_训练前预测.md) were committed at `2b3bd9a`. The [five-arm comparison](Results/L12_CUDA_K4_budget_五组配对结果.md) adds six checkpoints to the earlier nine-model screen. Both new arms satisfied the prespecified quality criteria and exceeded 20% estimated shift-add savings in each seed. K4_budget saved 25.057% and the budget OV variant saved 23.770%. The [interpretation](Results/L12_K4_budget_选型与扩模解读.md) covers cost weighting and the [fixed-window diagnostic](Results/L8到L12_固定训练窗与字节类型诊断.md). Three replayed hit totals differed by at most two out of 950,528. Primary comparisons retain the original scores. The private CUDA backend remains experimental.

- Supplement `Results/archives/rwkv7-l12-cuda-k4-s012-v1.zip` (732,313,983 bytes, 67 manifest entries), SHA-256 `4563be6c82e68ef0f18b44b710158fcb630ca52c04aa02fe7cc1473b4ff92a53`
- Diagnostic `Results/archives/rwkv7-l12-fixed-capacity-v1.zip`, SHA-256 `df3ddf5420bf3b11179635edb0335046d01893e10f31a22c830cdbbc8b491aa7`
- Reproduce with `python -m Experiments.train_l12_cuda_budget`, verify both L12 archives with `python -m Diagnostics.verify_l12_cuda_budget`. The fixed-window diagnostic also depends on the L8 archives.

## Local v4 candidate screen, 2026-12-18

The [L12 screen](Results/V4候选_L12_CUDA_三种子扩模.md) covers nine new runs and 54 book scores on a 32,701,109-parameter byte model. It uses the private v3 CUDA backend, leaves v3 open for revision and keeps v2 unchanged. The [cross-scheme and scale diagnosis](Results/V4候选_跨策略与扩模诊断.md) records the decision and post-hoc checks separately.

Both matched and OV_T4 passed the engineering criteria. Compared with matched, OV_T4 gained 0.0393 E1 and 0.0224 six-book Top-1 points. Matched had lower mean NLL and saved 11.207% of estimated shift-adds against T4, compared with 9.446% for OV_T4. Both archives were independently verified using `python -m Diagnostics.verify_cuda_transfer rwkv7-l8-cuda-k4-cube-s012-v1.zip rwkv7-v4-screen-l12-d512-s012-v1.zip`.

- Local archive `Results/archives/rwkv7-v4-screen-l12-d512-s012-v1.zip` (1,098,271,958 bytes, 74 manifest entries)
- SHA-256 `b36700795a794c2f3fc84f64592980a1049f816a1004cea4f2d565d50fb740d5`

## Local K4_budget replication, 2026-12-18

The [pre-training predictions](Results/L8_K4与V4候选_训练前预测.md) at `a7c4e0e` cover both this experiment and the scale screen. The [K4_budget factorial](Results/L8_CUDA_K4_budget_跨策略析因.md) contains 24 new L8 runs, 144 book scores, all seven effects and paired changes against the matched cube. The [leave-one-seed-out check](Results/L8_CUDA_K4_budget_种子敏感性.md) was added after scoring and is stored separately in Git. All three seeds remain in the primary analysis.

The output effect was positive for every seed in both schemes on both panels. The predicted negative v by o interaction reversed in K4_budget on all six books, with mixed signs across seeds. OV_T4 gained 0.2403 and 0.2224 Top-1 points over K4_budget on E1 and the book macro average. It saved 20.119% of estimated shift-adds against the historical T4 weights scored with CUDA. The comparison also changes calibration and the f2 codebook. It does not isolate regularization alone.

- Local archive `Results/archives/rwkv7-l8-cuda-k4-cube-s012-v1.zip` (415,442,107 bytes, 122 manifest entries)
- SHA-256 `7a96e07dbf78b4c4239d63f65565e271544eb0d2b4e303bd0f900ba5feb62559`

## Local L8 CUDA temporal factorial, 2026-12-18

The [predictions](Results/L8_CUDA_IO_IV_析因训练前预测.md) were committed at `6038923` before six new runs completed the eight combinations. The [paired factorial report](Results/L8_CUDA_时序三因素二水平析因结果.md) reuses the two CUDA archives below. The experiment leaves v3 open for revision and v2 unchanged.

IO_T4 and IV_T4 saved 7.600% and 7.083% of estimated shift-adds against T4. Restoring in cost an average 3.656 percentage points of savings. Its six-book Top-1 effect averaged −0.0920 points within words and +0.0916 elsewhere. Both v and o had positive mean Top-1 effects on all six books. Their interaction was negative on all six. Across books the in-by-v interaction was more negative than in-by-o, reversing the predicted order. The three-way estimate changed sign across seeds. These comparisons are exploratory.

The supplement contains the six selected checkpoints, all 24 run rows, 144 book rows, 28 paired comparisons, and within-seed factorial and conditional contrasts. Independent linear solves reproduced all seven estimates for each seed and metric.

- Local archive `Results/archives/rwkv7-l8-cuda-factorial-s012-v1.zip` (103,763,697 bytes, 35 manifest entries)
- SHA-256 `4c27e64c43f8b2ff463c5c07f364033c0cd68ad90c72a6ee50dacb46896741f1`

## Local L8 CUDA OV_T4 supplement, 2026-12-17

The [predictions](Results/L8_CUDA_OV_T4_训练前预测.md) were committed at `03da759` before training. The [paired results](Results/L8_CUDA_OV_T4_三种子配对结果.md) add three OV_T4 runs to the five archived CUDA controls. The v3 architecture remains open for revision.

OV_T4 reached 59.4943% E1 Top-1 and 59.1492% equal-book Top-1. The gains over matched were 61.2% and 61.9% of the summed single-site gains. Restoring in on top of OV reduced the respective means by 0.1222 and 0.0648 percentage points. Seed 2 showed small increases on both panels. The paired 95% t intervals for both interactions and both conditional in effects include zero.

Estimated shift-add savings against the re-evaluated T4 checkpoints were 10.048% for OV and 6.398% for WKV. The in site accounted for 0.018196 of the 0.018573 extra weighted shift-adds per synapse. The supplement includes all 18 run rows and 108 book rows. The five control groups and CUDA extension remain in the source archive below.

- Local archive `Results/archives/rwkv7-l8-cuda-ov-t4-s012-v1.zip` (51,857,839 bytes, 22 manifest entries)
- SHA-256 `95b85af6b34dce9d90a18bff0c7affa0df470e6e2e419ccdcb77ba8c85884e03`

## Local L8 CUDA site ablations, 2026-12-17

The [pre-training predictions](Results/L8_CUDA_五组时序消融_训练前预测.md) were committed at `dedd7c7`. The [paired report](Results/L8_CUDA_五组时序消融_三种子结果.md) covers 15 new training runs and 90 book scores. This experiment records a private CUDA implementation for reproducibility. The v3 architecture remains open for revision and v2 is unchanged.

O_T4 led E1 Top-1 at 59.4712% and retained 11.328% estimated shift-add savings against the original T4 checkpoints rescored on CUDA. V_T4 led the equal-book mean at 59.1084% and retained 10.725% savings. The V_T4 minus O_T4 paired changes were −0.0660 points on E1 and +0.0124 points on the book panel. Both 95% paired t intervals include zero. Even excluding seed 1 as an exploratory sensitivity check, O_T4 and V_T4 both improved on matched in both evaluations.

The [FP32 diagnostic](Results/L8_CUDA_FP32数值差异定位.md) isolates same-device operator effects with a fixed batch. The supplement includes the diagnostic script and raw counts.

- Local archive `Results/archives/rwkv7-l8-cuda-sites-s012-v1.zip` (259,500,838 bytes, 87 manifest entries)
- SHA-256 `ff9ee0b3881633a9fe1de18f19263879220c5512e65365bff79162e8f1de32e8`

## Local L8 matched-gradient temporal T4, 2026-12-17

The [paired report](Results/PolarRWKV7_L8_匹配梯度下时序分支T4三种子复核.md) compares three new runs against the frozen payload_matched baseline. Only in, v and o in each of eight layers return to T4 values and their corresponding surrogate gradients. Mean Top-1 rose by 0.1458 percentage points on E1 and 0.0965 points across six equally weighted books. Both paired 95% t intervals include zero. Within-word gains did not consistently exceed gains elsewhere. Estimated shift-add savings against T4 fell from 11.71% to 6.50%.

- Source tag `rwkv7-l8-matched-wkv-t4-s012-v1` at `13daa7ea2f5f3d2c521e7a8afe96df67184154bc`
- Local archive `Results/archives/rwkv7-l8-matched-wkv-t4-s012-v1.zip` (51,910,159 bytes)
- SHA-256 `9203f5b3dd0c68a65f60c50ad93ef9e9df18d62f31e48c39ebb2e220fbaba4b0`

## Local L8 matched-gradient comparison on six authors, 2026-12-17

The [six-book comparison](Results/PolarRWKV7_L8_四档幂码匹配梯度六书复核.md) reuses the previous WKV_T4 book-level results and scores three frozen payload_matched checkpoints on the same texts. Each book has equal weight. The supplement includes the scoring scripts, archive hashes, all 72 book-level rows and paired statistics. The underlying checkpoints and books remain in their source archives.

The matched-gradient model averaged 0.0313 percentage points above T4 and 0.0782 points below WKV_T4 on 256-window Top-1. Within-word targets contributed 0.0288 points of the WKV_T4 advantage and other targets contributed 0.0494 points. Contributions use each book's total target count as denominator before averaging across books and seeds.

- Local archive `Results/archives/rwkv7-l8-matched-books-s012-v1.zip` (37,964 bytes)
- SHA-256 `8d531390499266d53001715b695aabca22f87d63815a92cc2d10f9bb4b7576a3`

## Local L8 payload gradients, calibration and rate loss, 2026-12-17

The [three-seed diagnosis](Results/PolarRWKV7_L8_发放值代理梯度与训练规则_三种子诊断.md) follows the [frozen comparison plan](Results/PolarRWKV7_L8_发放值代理梯度与训练规则_实验协议.md). The archive includes nine new checkpoints, 18 metric rows, validation cost audits and the matched reference records.

Matching the payload surrogate to the actual code jumps recovered 0.7364 percentage points on test-256 Top-1, or 95.34% of the original T4 deficit. Relative to this matched control, changing only calibration shifted accuracy by −0.0188 points. Changing only the rate regularizer shifted it by −0.0904 points and raised estimated shift-add savings relative to T4 from 11.71% to 21.96%. The rate intervention includes the event definition and site targets. The four-level f2 code and calibration propagation differ from K4_budget.

- Experiment tag `rwkv7-l8-payload-mechanisms-s012-v1` at `5a7c893a8808e5f7e4261d047a0e09d26083cfbc`
- Local archive `Results/archives/rwkv7-l8-payload-mechanisms-s012-v1.zip` (155,531,821 bytes)
- SHA-256 `fb2e16694598611e53f084c07353d6833fca620087705040b808aaacbf63dd68`

## Local L8 forward-payload control, 2026-12-17

This [three-seed report](Results/PolarRWKV7_L8_仅改发放值_三种子结果.md) uses the [frozen payload-only protocol](Results/PolarRWKV7_L8_仅改发放值_实验协议.md). Independent CUDA calibration of the native T4 model reproduced the initial quantizer parameter hashes for all three runs. The verified archive includes all three new checkpoints and references the original paired baseline archive.

Against T4, mean test-256 NLL increased by 0.027321 and Top-1 declined by 0.7724 percentage points. The active fraction remained close to T4 at 45.45% versus 45.39%. The fraction of nonzero payloads that use one shift-add term increased from 87.89% to 99.42%. On the full internal validation set, the resulting shift-add estimate was 10.18% below T4. The original T4 proxy gradients and training rate targets apply throughout the control.

- Experiment tag `rwkv7-l8-payload-only-s012-v1` at `d0c82556c81838b0ea6fe380b00e89d028788f70`
- Local archive `Results/archives/rwkv7-l8-payload-only-s012-v1.zip` (51,885,709 bytes)
- SHA-256 `550a55035dd704dc5b498051668edc1c34bec5b2264c57189ee3107358e03b38`

## Local L8 WKV_T4 on six new authors, 2026-12-17

The [registered predictions](Results/PolarRWKV7_L8_WKV_T4_实验预测.md) precede the [new-author report](Results/PolarRWKV7_L8_WKV_T4_新书目三种子配对.md). The archive includes the three WKV_T4 checkpoints, the six frozen Gutenberg texts and their hashes, and 54 book-level records from the three arms and three seeds. The six T4 and K4_budget weights remain in the original paired archive.

WKV_T4 improved within-word Top-1 against K4_budget in all three seeds, by 0.2128 percentage points on average across authors. The improvement exceeded the change at other positions on average and in two seeds. The paired comparison restores the full T4 configuration at in, v and o. The original forward-payload question has a separate [frozen protocol](Results/PolarRWKV7_L8_仅改发放值_实验协议.md).

- Experiment tag `rwkv7-l8-wkv-t4-s012-v1` at `1c35e099a758d050538d5a159baa6d708ebcd5eb`
- PRTS `v0.2.0` at `d4f0543a7523ac94dc6de1b6db91e4cf76dde793`
- Local archive `Results/archives/rwkv7-l8-wkv-t4-s012-v1.zip` (53,891,298 bytes)
- SHA-256 `13b265bd0d613e8528603b7de1226a0aea28cc74f5f1701aa49f08e172653d21`

## Local L8 site ablations, 2026-12-16

The [paired report](Results/PolarRWKV7_L8_三位点消融与双基线三种子配对.md) covers nine new runs and reuses all six T4 and K4_budget baselines below. The [interpretation and statistical checks](Results/PolarRWKV7_L8_位点消融解读与显著性.md) accompany the archive in Git. The nine checkpoints, per-seed measurements for all fifteen models, source snapshot, audit files and generated report were verified against the internal manifest. The original six checkpoints remain in the paired archive.

- Experiment tag `rwkv7-l8-ablation-s012-v1` at `8d7166d3b14b7ae3501bddbb212c66dc124447e8`
- PRTS `v0.2.0` at `d4f0543a7523ac94dc6de1b6db91e4cf76dde793`
- Local archive `Results/archives/rwkv7-l8-site-ablation-s012-v1.zip` (155,565,379 bytes)
- SHA-256 `69be0a8e68233178b714c1ecb857b43119ebfd712ca547a7c942d78a958594d9`

## Local L8 validation and test diagnosis, 2026-12-16

The [byte-level diagnosis](Results/PolarRWKV7_L8_K4_budget验证与测试准确率差异诊断.md) uses the six frozen checkpoints in the paired archive below. The local supplement includes scripts, tests, aggregated JSON results and the report. The original paired archive remains unchanged.

- Archive `Results/archives/rwkv7-long-paired-l8-gap-s012-v1.zip`
- SHA-256 `9e0a7c7c7b55c4901b9780a7ceac856008054d3f3347443813de8f8fd6b17f46`

## Local L8 Goose paired archive, 2026-12-16

The [L8 paired report](Results/PolarRWKV7_L8_K4_budget与T4三种子配对复验.md) covers T4 and K4_budget on seeds 0, 1 and 2. The archive is local to this workspace. No remote release was created.

- Experiment tag `rwkv7-l8-paired-v2-s012-r1` at `4f7829fb3f626b4f5a73e86e1db82395bfd6220a`
- PRTS `v0.2.0` at `d4f0543a7523ac94dc6de1b6db91e4cf76dde793` for the new runs
- Archive `Results/archives/rwkv7-long-paired-l8-d256-s012-v2.zip` (103,695,735 bytes)
- SHA-256 `d44149afb48522d5e000fc3eaecb3eac3d16fa6b6bacbe7e25dc697b18454da7`

The ZIP includes six checkpoints, original summaries, a full validation cost audit, the paired protocol, source files, per-seed metrics and a SHA-256 manifest. The T4 seed 0 summary predates the repository split. The first new T4 run used the initial launcher. Its launch manifest and source are under `initial-launch/`. The revised launcher staged logs outside fresh output directories before starting K4_budget. Model, data and training settings remained identical across launches.

Unpack from the repository root to inspect `Results/rwkv7-long-paired-l8-d256-s012-v2/analysis/`. Check the separate `.zip.sha256` digest before unpacking. The E1 corpus is covered by the data archive below.

## PolarRWKV experiments v0.1.0

- PRTS architecture version: `v0.1.0`
- PRTS commit: `0b652df0aafbc630cfbeddd6c20b83fff7250b3e`
- PolarRWKV experiment tag: `rwkv7-v0.1.0`
- Local data and results: `Data/` and `Results/` (ignored by Git)

### Release assets

- `polar-rwkv-data-e1-v0.1.0.zip` — 27.2 MB
  - SHA-256: `37c53e34e782d514c5051660a271aa15edacaa8dfa8f2b03866c2c4c3e05e7b9`
- `polar-rwkv-data-mnli-v0.1.0.zip` — 358.3 MB
  - SHA-256: `93cdc0a23eaf22eb3b1575dcb6da2500b72e0580493c99a385679486e186b021`
- `polar-rwkv-data-glue-imdb-v0.1.0.zip` — 159.1 MB
  - SHA-256: `f6abbba698e6464bea4de49f164b617f03fb88d16947b8c731ff731a885ce3be`
- `polar-rwkv-results-v0.1.0.zip` — 700.5 MB
  - SHA-256: `912bf4cd52144a2170089323aed6027ae1b30b14218bdac6fb4e7a73d8cb292e`
- `SHA256SUMS.txt`

The archives unpack to the repository-relative `Data/` and `Results/` directories. Datasets remain subject to their original licenses; the archives are provided for reproducibility of the reported experiments.

The result summaries retain the source hashes recorded at the time of the original runs. Re-freezing those hashes against the reorganized PRTS source is a separate provenance update.
