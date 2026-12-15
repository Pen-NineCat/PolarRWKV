# PolarRWKV

Experiment repository for the PolarRWKV architecture.

The architecture implementation lives in [PRTS](https://github.com/Pen-NineCat/PRTS). This repository contains the experiment protocols, training and diagnostic scripts, tests, figures, and result notes for PolarRWKV.

The PRTS dependency is pinned in `pyproject.toml` and `uv.lock` to PRTS commit [`0b652df`](https://github.com/Pen-NineCat/PRTS/commit/0b652df0aafbc630cfbeddd6c20b83fff7250b3e) (tag `v0.1.0`). The current implementation is `PolarRWKV` architecture version v1 (the PolarRWKV-7 design).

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

Figure scripts only need `matplotlib` and the local summaries under `Results/`. The architecture design notes live in PRTS under [`Docs/Architecture`](https://github.com/Pen-NineCat/PRTS/tree/0b652df0aafbc630cfbeddd6c20b83fff7250b3e/Docs/Architecture).

## License

This repository is under [MIT](LICENSE.txt) license.
