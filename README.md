# dynmfm-vi

Coordinate-Ascent (CAVI) and Stochastic Variational Inference (SVI) for **Dynamic Mixtures of Finite Mixtures (MFM)** across conjugate exponential-family component models, plus Python/R Telescoping Sampler references and reproducible paper benchmarks.

## Installation

```bash
pip install -e .
```

Optional R prerequisites (only needed when running the reference R Telescoping Sampler in CAVI benchmarks): `Rscript` on `PATH` with `MASS`, `mvtnorm`, `bayesm`, `jsonlite`, and `telescope` (for LCA/categorical benchmarks).

## Repository Layout

```text
src/dynmfm_vi/       Installable library (MFM cores, component families, baselines, samplers)
experiments/         Reproducible CAVI & SVI paper benchmarks, figure scripts, data prep
tests/               Unit and smoke tests
paper/               Reserved for the latest manuscript .tex (theory & benchmark specs)
data/                Gitignored local datasets
outputs/             Gitignored generated CSV/DAT/TeX/JSON/PNG outputs
```

## Datasets

Large benchmark datasets live under `data/` (gitignored):
- Synthetic (`hetero8`, `sim4`) and `fear` are generated directly in code.
- `data/thyroid/thyroid.csv` is cached or exported via `Rscript` (`mclust::thyroid`).
- `data/pendigits/` auto-downloads from UCI if missing.
- `data/statlog/` (`sat.tst`, `sat.trn`) for Statlog Landsat SOIL.
- `data/zoo/zoo_clean.npz`: regenerate with `python -m experiments.data_prep.prepare_zoo`.
- `data/newsgroups20/ng20_v2000.npz`: regenerate with `python -m experiments.data_prep.prepare_newsgroups20`.
- `data/cifar_dinov2/` and `data/dbpedia14/`: precomputed DINOv2 / BGE embeddings (share externally if needed).

## Running Paper Benchmarks

```bash
# CAVI suite (Hetero8, Thyroid, Fear, Soil) -> outputs/cavi_benchmarks/
python -m experiments.cavi.run_benchmarks --workers 6
python -m experiments.cavi.run_benchmarks --skip-ts --workers 6   # without R
python -m experiments.cavi.make_figures --skip-ts

# Additional CAVI paper studies
python -m experiments.cavi.run_soil --stages 3A 3B 3C 3D --workers 6
python -m experiments.cavi.make_soil_figures --all
python -m experiments.cavi.run_zoo --workers 6
python -m experiments.cavi.run_sep_vs_shared --workers 6
python -m experiments.cavi.run_hetero8_scaling --workers 6

# SVI suite (CIFAR-10, Pendigits, DBPedia-14, 20 Newsgroups, vMF768) -> outputs/svi_benchmarks/
python -m experiments.svi.run_benchmarks --suite all --workers 6
python -m experiments.svi.make_figures
```

## Running Tests

```bash
python tests/test_imports_and_smoke.py
python tests/test_multinomial_atoms.py
python tests/test_overdispersed_atoms.py
python tests/test_ts_sampler.py
```
