# PolarRWKV

Experiment repository for the PolarRWKV architecture.

The architecture implementation lives in [PRTS](https://github.com/Pen-NineCat/PRTS). This repository contains the experiment protocols, training and diagnostic scripts, tests, figures, and result notes for PolarRWKV.

The PRTS dependency is pinned in `pyproject.toml` and `uv.lock` to [`d4f0543`](https://github.com/Pen-NineCat/PRTS/commit/d4f0543a7523ac94dc6de1b6db91e4cf76dde793) (tag `v0.2.0`). This snapshot keeps the v1 operators and adds [PolarRWKV v2 presets](https://github.com/Pen-NineCat/PRTS/blob/d4f0543a7523ac94dc6de1b6db91e4cf76dde793/Docs/Architecture/polarrwkv7_v2.md). The earlier `rwkv7-v0.1.0` experiment tag retains the original dependency and lockfile for runs pinned to PRTS `0b652df`.

Use `state_k4_budget` in `Experiments.train_state_tasks` or `long_lm_k4_budget` in `Experiments.train_lm_long`. Both accept partial overrides such as `--site-rate-targets '{"v":0.48}'` and save the resolved settings in a fresh output directory. The original T4 arms remain available through `state_core` and `long_lm_spike_only`. See the [state-task replication](Docs/Results/PolarRWKV7_L2_K4_budget状态追踪与动态覆写Seed0.md) and [L8 streaming replication](Docs/Results/PolarRWKV7_L8_K4_budget长上下文与流式外推Seed0.md) for the training and evaluation commands.

## Layout

- `Benchmarks/` — shared data loaders, constants, and repository paths
- `Experiments/` — training, calibration, evaluation, and state-task experiments
- `Diagnostics/` — post-hoc diagnostics and audit programs
- `Tests/` — experiment and integration tests
- `Docs/Results/` — result notes and archived figures
- `Docs/figures/` — figure scripts and generated PNGs
- `Docs/Handoff/` — interface and coupling notes
- `Docs/Notes/` — discussion notes
- `Docs/Release.md` — release versions, archive names, and checksums
- `Data/` — local datasets (ignored by Git)
- `Results/` — local experiment outputs (ignored by Git)

## Development

```powershell
uv sync --locked
uv run --locked python -m unittest discover -s Tests
```

Experiment data is not stored in Git. Expected local locations include `Data/e1_gutenberg/`, `Data/multinli_1.0/`, `Data/glue/`, `Data/imdb/`, `Data/SST-2.zip`, and `Data/aclImdb_v1.tar.gz`. Experiment outputs go to `Results/`, including the cross-architecture reference summaries under `Results/reference/`. Release archive names and checksums are recorded in [Docs/Release.md](Docs/Release.md).

Figure scripts only need `matplotlib` and the local summaries under `Results/`. The architecture design notes live in PRTS under [`Docs/Architecture`](https://github.com/Pen-NineCat/PRTS/tree/d4f0543a7523ac94dc6de1b6db91e4cf76dde793/Docs/Architecture).

## License

This repository is under [MIT](LICENSE.txt) license.
