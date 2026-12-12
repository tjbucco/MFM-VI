# AGENTS.md — Repository Map & Conventions

## Scope Rules (Token Efficiency)
- **Do not scan or read `data/` or `outputs/`** (large binary/cached datasets and generated artifacts).
- Use `paper/` (latest `.tex` manuscript) as the authoritative reference for theory, notation, hyperparameters (`tab:app_hparams`), and current paper experiments.
- Run commands from repo root with `dynmfm-vi` installed (`pip install -e .`) or `PYTHONPATH=src;.`.

## Directory Map

### `src/dynmfm_vi/` — Core Library
- `mfm.py`: `_MFMCore`, `_CAVIMFMCore`, and Separate-Dirichlet MFM classes (`CAVI_MFM_*`, `SVI_MFM_*`).
- `tied_mfm.py`: `_TiedMFMCore`, `_CAVITiedMFMCore`, and Shared-Dirichlet (Tied) MFM classes (`CAVI_TiedMFM_*`, `TiedMFM_*`) with O(BT) local step and exact atom sorting.
- `baselines.py`: `_MixtureSVICore`, `_MixtureCAVICore`, `DPWeights`, `FiniteWeights`, `DPMixture*`, `FiniteMixture*` baselines.
- `init_utils.py`: `multiscale_k_schedule`, `sample_random_active_k`, `init_beta_atoms*`, `init_wishart_atoms*`.
- `families/`: Conjugate exponential-family atom mixins:
  - `gaussian.py` (`NormalWishartAtoms`, `IndependentNormalWishartAtoms`)
  - `studentt.py` (`StudentTAtoms`, `IndependentStudentTAtoms`)
  - `categorical.py` (`DirichletCategoricalAtoms`, `encode_categorical_onehot`)
  - `multinomial.py` (`DirichletMultinomialAtoms`)
  - `vmf.py` (`VonMisesFisherAtoms`)
  - `negbin.py` (`NegativeBinomialAtoms`)
  - `betabernoulli.py` (`BetaBernoulliAtoms`, `sample_kplus`)
  - `wishart.py` (`ZeroMeanWishartAtoms`)
- `samplers/`:
  - `ts_python.py`: Pure-Python `TelescopingSamplerDynMFM` (`hierarchical_f` and `niw_gamma`).
  - `postprocess.py`: Label-switching postprocessor `postprocess_ts` / `PostprocessedTS`.
  - `r_bridge.py`: `find_rscript`, `run_r_ts_once`, `run_r_gaussian_ts`, `run_r_lca_ts`.
  - `r_scripts/`: Reference R scripts (`TS_sampler_dynMFM_mult.R`, `Postprocessing_TS_mult.R`, `run_original_ts_r.R`, `run_lca_ts_r.R`).

### `experiments/` — Paper Benchmarks & Figures
- `common/paths.py`: `REPO_ROOT`, `DATA_DIR`, `OUTPUTS_DIR`.
- `common/datasets.py`: Synthetic generators (`generate_hetero8`, `generate_sim4_data`), `load_thyroid_data`, `load_fear_data`, `load_soil_split`, `load_pendigits`, prior builders.
- `common/metrics.py`: `kplus`, `extract_cavi_params`, `match_and_score_params`, `match_profiles_to_stern`, `align_labels`, `write_dat_and_csv`.
- `common/cavi_runners.py`: `run_cavi_once`, `run_mfm_cavi_once`, `run_gaussian_cavi_methods`, `run_categorical_cavi_methods`.
- `cavi/`: `run_benchmarks.py`, `run_soil.py`, `run_zoo.py`, `run_sep_vs_shared.py`, `run_hetero8_scaling.py`, `make_figures.py`, `make_soil_figures.py`, `export_latex.py`.
- `svi/`: `run_benchmarks.py`, `make_figures.py`, `export_latex.py`.
- `data_prep/`: `prepare_newsgroups20.py`, `prepare_zoo.py`.

### `tests/` — Verification Scripts
- `test_imports_and_smoke.py`: Import checks + 5-iter smoke fits across families.
- `test_multinomial_atoms.py`: Dirichlet-Multinomial KL, ELBO monotonicity, recovery.
- `test_overdispersed_atoms.py`: vMF Bessel accuracy + vMF / NegBin CAVI & SVI tests.
- `test_ts_sampler.py`: Bartlett Wishart/InvWishart + Python Telescoping Sampler checks.

## Modeling Conventions
- MFM prior defaults: `K - 1 ~ BNB(1, 4, 3)` truncated at `T`, `alpha ~ Gamma(a0=1.0, b0=0.3)`.
- Prefer `TiedMFM_*` / `CAVI_TiedMFM_*` with `sort_atoms=True` for large `T` (shared-Dirichlet prefix approximation); `CAVI_MFM_*` is the untied separate-Dirichlet reference.
- Adding a new component family: create a mixin in `src/dynmfm_vi/families/`, export in `families/__init__.py`, and compose with `_CAVIMFMCore`, `_TiedMFMCore`/`_CAVITiedMFMCore`, and `compose`/`compose_cavi` in `mfm.py`, `tied_mfm.py`, `baselines.py`, and `__init__.py`.
