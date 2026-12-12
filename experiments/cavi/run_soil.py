#!/usr/bin/env python
"""Publication-grade CAVI benchmark suite for Statlog Landsat SOIL (sat.tst / sat.trn).

Runs two complementary, 100%-fair CAVI benchmarks on full 6-class Statlog SOIL
(central pixel 4 spectral bands, cols 16:20, N_fit=2000 on sat.tst, N_held=4435 on sat.trn):
  1. SOIL-StudentTIndep (primary): center4_std, IndependentStudentTAtoms (df=6, sG=6)
  2. SOIL-GaussIndep (companion + MCMC): center4_yj, IndependentNormalWishartAtoms (sG=8) + Python TS

Stages:
  3A : 10-trial CAVI benchmark (MFM_shared, MFM_sep, DP, SFM01, SFM1, FMELBO) for SOIL-StudentTIndep
  3B : 10-trial CAVI benchmark + 5-trial pure-Python TS for SOIL-GaussIndep
  3C : Truncation invariance (T in {15,20,25,30}) & StudentTIndep prior sensitivity (sG, df)
  3D : Export .csv / .dat / .json / .tex tables and 5 publication figures (.png)

Usage:
    python run_soil_cavi_benchmark.py --stages 3A 3B 3C 3D --workers 6
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["LOKY_MAX_CPU_COUNT"] = "6"

import argparse
import json
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import betanbinom, multivariate_normal
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)
from sklearn.preprocessing import PowerTransformer, StandardScaler

from dynmfm_vi.baselines import (
    DPMixtureCAVI_GaussianIndep,
    DPMixtureCAVI_StudentTIndep,
    FiniteMixtureCAVI_GaussianIndep,
    FiniteMixtureCAVI_StudentTIndep,
)
from dynmfm_vi.mfm import CAVI_MFM_GaussianIndep, CAVI_MFM_StudentTIndep
from dynmfm_vi.samplers.postprocess import postprocess_ts
from dynmfm_vi.samplers.ts_python import TelescopingSamplerDynMFM
from dynmfm_vi.tied_mfm import CAVI_TiedMFM_GaussianIndep, CAVI_TiedMFM_StudentTIndep
from experiments.common import DATA_DIR, OUTPUTS_DIR

OUT_DIR = OUTPUTS_DIR / "soil_cavi"
DATA_OUT_DIR = OUT_DIR / "Data"

SEEDS_10 = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
SEEDS_5 = [42, 43, 44, 45, 46]
T_DEFAULT = 20
N_RESTARTS = 15
MAX_ITER = 400
TOL = 1e-5
N_MC = 10000
A0, B0 = 1.0, 0.3
K_TRUE = 6

CLASS_ORDER = [1, 3, 4, 7, 2, 5]
CLASS_NAMES = {1: "RS", 2: "CC", 3: "GS", 4: "DGS", 5: "SVS", 7: "VDGS"}

_DATA_CACHE: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def load_soil_split(mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (Y_fit, y_fit, Y_held, y_held) where scaler/transform is fit strictly on sat.tst."""
    if mode in _DATA_CACHE:
        return _DATA_CACHE[mode]
    stat_dir = DATA_DIR / "statlog"
    tst = np.loadtxt(stat_dir / "sat.tst")
    trn = np.loadtxt(stat_dir / "sat.trn")
    X_fit, y_fit = tst[:, 16:20], tst[:, 36].astype(int)
    X_held, y_held = trn[:, 16:20], trn[:, 36].astype(int)
    if mode == "std":
        tf = StandardScaler().fit(X_fit)
    elif mode == "yj":
        tf = PowerTransformer(method="yeo-johnson", standardize=True).fit(X_fit)
    else:
        raise ValueError(f"Unknown transform mode: {mode}")
    Y_fit = np.ascontiguousarray(tf.transform(X_fit), dtype=np.float64)
    Y_held = np.ascontiguousarray(tf.transform(X_held), dtype=np.float64)
    _DATA_CACHE[mode] = (Y_fit, y_fit, Y_held, y_held)
    return Y_fit, y_fit, Y_held, y_held


def build_indep_G0(Y: np.ndarray, sG: float) -> np.ndarray:
    p = Y.shape[1]
    R0 = np.maximum(np.ptp(Y, axis=0), 1e-8)
    c0 = 2.5 + 0.5 * (p - 1.0)
    g0 = 0.5 + 0.5 * (p - 1.0)
    return (float(sG) * g0 / c0) * np.diag(1.0 / (R0 ** 2))


def _pad_pmf(pmf, length: int) -> np.ndarray:
    out = np.zeros(length, dtype=float)
    arr = np.asarray(pmf, dtype=float)
    n = min(length, arr.size)
    out[:n] = arr[:n]
    return out


def _write_dat_and_csv(df: pd.DataFrame, data_dir: Path, stem: str):
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / f"{stem}.csv"
    dat_path = data_dir / f"{stem}.dat"
    df.to_csv(csv_path, index=False, float_format="%.6f")
    with open(dat_path, "w", encoding="utf-8") as f:
        f.write(" ".join(df.columns) + "\n")
        for _, row in df.iterrows():
            vals = []
            for col in df.columns:
                v = row[col]
                if pd.isna(v):
                    vals.append("nan")
                elif isinstance(v, (int, np.integer)):
                    vals.append(str(int(v)))
                elif isinstance(v, (float, np.floating)):
                    vals.append(f"{float(v):.6f}")
                else:
                    vals.append(str(v).replace(" ", "_"))
            f.write(" ".join(vals) + "\n")
    return csv_path, dat_path


def assign_observations(model, Y_obs: np.ndarray) -> np.ndarray:
    E = model._expected_log_lik(Y_obs)
    if hasattr(model, "_E_log_eta"):
        kmap = int(np.argmax(model.pi)) + 1
        lp = model._E_log_eta(kmap)[None, :] + E[:, :kmap]
        return np.argmax(lp, axis=1)
    if hasattr(model, "_prefix"):
        psi_a, _, _, _ = model._prefix()
        kmap = int(np.argmax(model.pi)) + 1
        lp = psi_a[:kmap][None, :] + E[:, :kmap]
        return np.argmax(lp, axis=1)
    lp = model._E_log_weights()[None, :] + E
    return np.argmax(lp, axis=1)


def _eval_model(model, elapsed: float, Y_held: np.ndarray, y_true: np.ndarray, y_held: np.ndarray, seed: int, T: int) -> tuple[dict, dict]:
    ps = model.posterior_summaries(n_samples=N_MC, seed=seed)
    z_fit = np.asarray(ps["assignments"], dtype=int).ravel()
    z_held = assign_observations(model, Y_held)
    ekp = float(ps["E_K_plus"])
    mode = int(ps["K_plus_mode"])
    metrics = dict(
        Kplus=ekp,
        MAE=abs(ekp - K_TRUE),
        mode=mode,
        exact=int(mode == K_TRUE),
        ARI=float(adjusted_rand_score(y_true, z_fit)),
        AMI=float(adjusted_mutual_info_score(y_true, z_fit)),
        NMI=float(normalized_mutual_info_score(y_true, z_fit)),
        PLL_heldout=float(model.predictive_log_lik(Y_held)),
        ARI_heldout=float(adjusted_rand_score(y_held, z_held)),
        NMI_heldout=float(normalized_mutual_info_score(y_held, z_held)),
        time=float(elapsed),
    )
    pmfs = dict(q_Kplus=_pad_pmf(ps["K_plus_pmf"], T).tolist())
    if "q_K" in ps:
        pmfs["q_K"] = _pad_pmf(ps["q_K"], T).tolist()
    return metrics, pmfs


def _run_cavi_trial(args_tuple) -> tuple[dict, dict]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "6"

    anchor, tr, seed = args_tuple
    if anchor == "studentt":
        Y_fit, y_fit, Y_held, y_held = load_soil_split("std")
        sG, df_val = 6.0, 6.0
        cls_mfm_sh = CAVI_TiedMFM_StudentTIndep
        cls_mfm_sp = CAVI_MFM_StudentTIndep
        cls_dp = DPMixtureCAVI_StudentTIndep
        cls_sfm = FiniteMixtureCAVI_StudentTIndep
        fam_kw = dict(df=df_val)
    elif anchor == "gauss":
        Y_fit, y_fit, Y_held, y_held = load_soil_split("yj")
        sG = 8.0
        cls_mfm_sh = CAVI_TiedMFM_GaussianIndep
        cls_mfm_sp = CAVI_MFM_GaussianIndep
        cls_dp = DPMixtureCAVI_GaussianIndep
        cls_sfm = FiniteMixtureCAVI_GaussianIndep
        fam_kw = {}
    else:
        raise ValueError(anchor)

    G0 = build_indep_G0(Y_fit, sG)
    T = T_DEFAULT
    common = dict(T=T, G0=G0, use_hyperprior=True, n_inner=1, init="multiscale_random", random_state=seed, **fam_kw)
    mfm_prior = dict(a0=A0, b0=B0, alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0)

    row = dict(trial=tr + 1, seed=seed, K_true=K_TRUE, T=T)
    pmfs = {}

    for key, cls, extra in (
        ("MFM_shared", cls_mfm_sh, dict(**mfm_prior, sort_atoms=True)),
        ("MFM_sep", cls_mfm_sp, dict(**mfm_prior, sort_atoms=True, keep_r_tol=0.0)),
        ("DP", cls_dp, dict(s1=A0, s2=B0)),
        ("SFM01", cls_sfm, dict(alpha0=0.01 * T)),
        ("SFM1", cls_sfm, dict(alpha0=1.0 * T)),
    ):
        t0 = time.perf_counter()
        m = cls(Y_fit, **common, **extra).fit(max_iter=MAX_ITER, tol=TOL, n_restarts=N_RESTARTS, verbose=False)
        dt = time.perf_counter() - t0
        met, p_d = _eval_model(m, dt, Y_held, y_fit, y_held, seed, T)
        for k, v in met.items():
            row[f"{key}_{k}"] = v
        pmfs[f"{key}_qKp"] = p_d["q_Kplus"]
        if "q_K" in p_d:
            pmfs[f"{key}_qK"] = p_d["q_K"]

    # FM-ELBO across k = 1..T
    elbos = np.empty(T, dtype=float)
    cands = []
    t_fm = 0.0
    for k in range(1, T + 1):
        t1 = time.perf_counter()
        ckw = dict(common)
        ckw["T"] = k
        mk = cls_sfm(Y_fit, **ckw, alpha0=1.0 * k).fit(max_iter=MAX_ITER, tol=TOL, n_restarts=N_RESTARTS, verbose=False)
        t_fm += time.perf_counter() - t1
        elbos[k - 1] = float(mk.elbo()[0])
        cands.append(mk)
    lp = betanbinom.logpmf(np.arange(T, dtype=int), 1.0, 4.0, 3.0)
    lpost = (lp - logsumexp(lp)) + elbos
    best_mk = cands[int(np.argmax(lpost))]
    met_f, pf_d = _eval_model(best_mk, t_fm, Y_held, y_fit, y_held, seed, T)
    for k, v in met_f.items():
        row[f"FMELBO_{k}"] = v
    pmfs["FMELBO_qKp"] = pf_d["q_Kplus"]
    pmfs["FMELBO_qK"] = np.exp(lpost - logsumexp(lpost)).tolist()
    return row, pmfs


def _run_ts_trial(args_tuple) -> tuple[dict, dict]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "6"

    tr, seed = args_tuple
    Y_fit, y_fit, Y_held, y_held = load_soil_split("yj")
    sG = 8.0
    ts = TelescopingSamplerDynMFM(
        Y_fit, model="hierarchical_f", trunc=100, k0=15, init_means="kmeans", random_state=seed
    )
    ts.G0 = (sG * ts.g0 / ts.c0) * np.diag(1.0 / (ts.R0 ** 2))
    res = ts.run(n_sim=15000, store_burnin=False, burnin_frac=0.2, verbose=False)
    pp = postprocess_ts(
        res, Y_fit, burnin_frac=0.2, random_state=seed, S_true=y_fit, fallback_hungarian=True, verbose=False
    )
    pll_held = float(res.predictive_log_lik(Y_held, burnin_frac=0.2, thin=100))

    # Held-out assignments from relabeled posterior mean Gaussian mixture
    K_occ = pp.mu_mean.shape[0]
    lp = np.empty((len(Y_held), K_occ), dtype=float)
    w = np.maximum(pp.eta_mean, 1e-12)
    w = w / w.sum()
    for k in range(K_occ):
        sig = 0.5 * (pp.sig_mean[k] + pp.sig_mean[k].T) + 1e-8 * np.eye(Y_held.shape[1])
        lp[:, k] = np.log(w[k]) + multivariate_normal.logpdf(Y_held, mean=pp.mu_mean[k], cov=sig)
    z_held = np.argmax(lp, axis=1)

    z_fit = np.asarray(pp.S_mode, dtype=int).ravel()
    ekp = float(pp.E_K_plus)
    mode = int(pp.K_plus_mode)
    row = dict(
        trial=tr + 1,
        seed=seed,
        TS_Kplus=ekp,
        TS_MAE=abs(ekp - K_TRUE),
        TS_mode=mode,
        TS_exact=int(mode == K_TRUE),
        TS_ARI=float(pp.ari),
        TS_AMI=float(adjusted_mutual_info_score(y_fit, z_fit)),
        TS_NMI=float(pp.nmi),
        TS_PLL_heldout=pll_held,
        TS_ARI_heldout=float(adjusted_rand_score(y_held, z_held)),
        TS_NMI_heldout=float(normalized_mutual_info_score(y_held, z_held)),
        TS_ess_K=float(pp.ess_K),
        TS_ess_K_plus=float(pp.ess_K_plus),
        TS_time=float(res.elapsed_sec),
    )
    pmfs = dict(
        TS_pKp=_pad_pmf(pp.p_Kplus, T_DEFAULT).tolist(),
        TS_pK=_pad_pmf(pp.p_K, T_DEFAULT).tolist(),
    )
    return row, pmfs


def _run_10trial_cavi(anchor: str, ckpt_path: Path, workers: int) -> dict:
    existing = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {"rows": [], "pmfs": {}}
    done_trials = {r["trial"]: r for r in existing["rows"]}
    pmfs_by_trial = {int(k): v for k, v in existing["pmfs"].items()}
    todo = [(anchor, tr, seed) for tr, seed in enumerate(SEEDS_10) if (tr + 1) not in done_trials]
    print(f"\n[10-trial CAVI: {anchor}] done={len(done_trials)}/10, todo={len(todo)}", flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run_cavi_trial, t) for t in todo]
            for fut in as_completed(futs):
                row, p_d = fut.result()
                tr_id = int(row["trial"])
                done_trials[tr_id] = row
                pmfs_by_trial[tr_id] = p_d
                rows_sorted = [done_trials[k] for k in sorted(done_trials)]
                ckpt_path.write_text(
                    json.dumps(dict(rows=rows_sorted, pmfs=pmfs_by_trial), indent=2), encoding="utf-8"
                )
                print(
                    f"  [{anchor}] tr={tr_id}/10 | MFM_sh: K+={row['MFM_shared_Kplus']:.2f} ARI={row['MFM_shared_ARI']:.3f} | "
                    f"DP: K+={row['DP_Kplus']:.2f} ARI={row['DP_ARI']:.3f} | "
                    f"SFM01: K+={row['SFM01_Kplus']:.2f} ARI={row['SFM01_ARI']:.3f} | "
                    f"FMELBO: K+={row['FMELBO_Kplus']:.2f} ARI={row['FMELBO_ARI']:.3f}",
                    flush=True,
                )
    rows_sorted = [done_trials[k] for k in sorted(done_trials)]
    return dict(rows=rows_sorted, pmfs=pmfs_by_trial)


def _run_ts5(ckpt_path: Path, workers: int) -> dict:
    existing = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {"rows": [], "pmfs": {}}
    done_trials = {r["trial"]: r for r in existing["rows"]}
    pmfs_by_trial = {int(k): v for k, v in existing["pmfs"].items()}
    todo = [(tr, seed) for tr, seed in enumerate(SEEDS_5) if (tr + 1) not in done_trials]
    print(f"\n[5-trial Python TS: gauss] done={len(done_trials)}/5, todo={len(todo)}", flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=min(workers, len(todo))) as ex:
            futs = [ex.submit(_run_ts_trial, t) for t in todo]
            for fut in as_completed(futs):
                row, p_d = fut.result()
                tr_id = int(row["trial"])
                done_trials[tr_id] = row
                pmfs_by_trial[tr_id] = p_d
                rows_sorted = [done_trials[k] for k in sorted(done_trials)]
                ckpt_path.write_text(
                    json.dumps(dict(rows=rows_sorted, pmfs=pmfs_by_trial), indent=2), encoding="utf-8"
                )
                print(
                    f"  [TS] tr={tr_id}/5 | K+={row['TS_Kplus']:.2f} ARI={row['TS_ARI']:.3f} "
                    f"ESS(K+)={row['TS_ess_K_plus']:.1f} t={row['TS_time']:.1f}s",
                    flush=True,
                )
    rows_sorted = [done_trials[k] for k in sorted(done_trials)]
    return dict(rows=rows_sorted, pmfs=pmfs_by_trial)


def _run_ablation_one(task: dict) -> dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "6"

    anchor = task["anchor"]
    T = int(task["T"])
    sG = float(task["sG"])
    seed = int(task["seed"])
    if anchor == "studentt":
        Y_fit, y_fit, Y_held, y_held = load_soil_split("std")
        df_val = float(task["df"])
        cls_mfm, cls_dp, cls_sfm = CAVI_TiedMFM_StudentTIndep, DPMixtureCAVI_StudentTIndep, FiniteMixtureCAVI_StudentTIndep
        fam_kw = dict(df=df_val)
    else:
        Y_fit, y_fit, Y_held, y_held = load_soil_split("yj")
        df_val = float("nan")
        cls_mfm, cls_dp, cls_sfm = CAVI_TiedMFM_GaussianIndep, DPMixtureCAVI_GaussianIndep, FiniteMixtureCAVI_GaussianIndep
        fam_kw = {}

    G0 = build_indep_G0(Y_fit, sG)
    common = dict(T=T, G0=G0, use_hyperprior=True, n_inner=1, init="multiscale_random", random_state=seed, **fam_kw)
    mfm_prior = dict(a0=A0, b0=B0, alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0)

    row = dict(
        task_id=task["task_id"], kind=task["kind"], anchor=anchor, T=T, sG=sG, df=df_val, seed=seed
    )
    for key, cls, extra in (
        ("MFM_shared", cls_mfm, dict(**mfm_prior, sort_atoms=True)),
        ("DP", cls_dp, dict(s1=A0, s2=B0)),
        ("SFM01", cls_sfm, dict(alpha0=0.01 * T)),
        ("SFM1", cls_sfm, dict(alpha0=1.0 * T)),
    ):
        t0 = time.perf_counter()
        m = cls(Y_fit, **common, **extra).fit(max_iter=MAX_ITER, tol=TOL, n_restarts=N_RESTARTS, verbose=False)
        dt = time.perf_counter() - t0
        met, _ = _eval_model(m, dt, Y_held, y_fit, y_held, seed, T)
        for k, v in met.items():
            row[f"{key}_{k}"] = v
    return row


def run_stage_3C(workers: int):
    # Truncation sweep T in {15, 20, 25, 30} for both anchors, plus prior sensitivity for StudentTIndep
    tasks = []
    for anchor, sG, df_v in (("studentt", 6.0, 6.0), ("gauss", 8.0, float("nan"))):
        for T in (15, 20, 25, 30):
            for seed in SEEDS_5:
                tasks.append(dict(
                    task_id=f"trunc|{anchor}|T={T}|sG={sG:g}|df={df_v}|{seed}",
                    kind="truncation", anchor=anchor, T=T, sG=sG, df=df_v, seed=seed,
                ))
    for sG in (4.0, 5.0, 6.0, 7.0, 8.0):
        for seed in SEEDS_5:
            tasks.append(dict(
                task_id=f"prior_sG|studentt|T=20|sG={sG:g}|df=6|{seed}",
                kind="prior_sG", anchor="studentt", T=20, sG=sG, df=6.0, seed=seed,
            ))
    for df_v in (4.0, 6.0, 10.0):
        for seed in SEEDS_5:
            tasks.append(dict(
                task_id=f"prior_df|studentt|T=20|sG=6|df={df_v:g}|{seed}",
                kind="prior_df", anchor="studentt", T=20, sG=6.0, df=df_v, seed=seed,
            ))

    ckpt_path = OUT_DIR / "_ckpt_ablations.csv"
    existing = pd.read_csv(ckpt_path) if ckpt_path.exists() else pd.DataFrame()
    done_ids = set(existing["task_id"].tolist()) if not existing.empty else set()
    todo = [t for t in tasks if t["task_id"] not in done_ids]
    print(f"\n[Stage 3C Ablations] total={len(tasks)}, done={len(tasks) - len(todo)}, todo={len(todo)}", flush=True)
    rows = existing.to_dict(orient="records") if not existing.empty else []
    if todo:
        t0 = time.perf_counter()
        done = 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run_ablation_one, t) for t in todo]
            for fut in as_completed(futs):
                r = fut.result()
                rows.append(r)
                done += 1
                if done % 10 == 0 or done == len(todo):
                    pd.DataFrame(rows).to_csv(ckpt_path, index=False)
                    dt = time.perf_counter() - t0
                    eta = (len(todo) - done) * dt / max(done, 1)
                    print(
                        f"  [3C] {done}/{len(todo)} ({dt:.1f}s, ETA {eta:.1f}s) | "
                        f"{r['kind']}/{r['anchor']}/T={r['T']}/sG={r['sG']}/df={r['df']}/s={r['seed']} "
                        f"MFM_K+={r['MFM_shared_Kplus']:.2f} ARI={r['MFM_shared_ARI']:.3f}",
                        flush=True,
                    )
    df_ab = pd.DataFrame(rows)
    df_ab.to_csv(ckpt_path, index=False)
    return df_ab


def _summarize_trials(rows: list[dict], methods: list[str]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    out = []
    for m in methods:
        if f"{m}_Kplus" not in df.columns or df[f"{m}_Kplus"].dropna().empty:
            continue
        s = df.dropna(subset=[f"{m}_Kplus"])
        out.append(dict(
            method=m,
            K_true=K_TRUE,
            n_trials=len(s),
            E_K_plus=float(s[f"{m}_Kplus"].mean()),
            E_K_plus_sd=float(s[f"{m}_Kplus"].std(ddof=0)),
            MAE_K_plus=float(s[f"{m}_MAE"].mean()),
            MAE_K_plus_sd=float(s[f"{m}_MAE"].std(ddof=0)),
            exact_pct=100.0 * float(s[f"{m}_exact"].mean()),
            ARI=float(s[f"{m}_ARI"].mean()),
            ARI_sd=float(s[f"{m}_ARI"].std(ddof=0)),
            AMI=float(s[f"{m}_AMI"].mean()),
            NMI=float(s[f"{m}_NMI"].mean()),
            PLL_heldout=float(s[f"{m}_PLL_heldout"].mean()),
            ARI_heldout=float(s[f"{m}_ARI_heldout"].mean()),
            ARI_heldout_sd=float(s[f"{m}_ARI_heldout"].std(ddof=0)),
            NMI_heldout=float(s[f"{m}_NMI_heldout"].mean()),
            time_s=float(s[f"{m}_time"].mean()),
            time_sd=float(s[f"{m}_time"].std(ddof=0)),
        ))
    return pd.DataFrame(out)


def _mean_pmf_df(pmf_dict: dict, keys: list[str], T: int = T_DEFAULT) -> pd.DataFrame:
    df = pd.DataFrame({"k": np.arange(1, T + 1)})
    for k in keys:
        arrs = [_pad_pmf(v[k], T) for v in pmf_dict.values() if k in v]
        if arrs:
            df[k] = np.mean(np.vstack(arrs), axis=0)
    return df


def _make_latex_table(sum_st: pd.DataFrame, sum_g: pd.DataFrame) -> str:
    label_map = {
        "MFM_shared": r"\textcolor{red}{\textbf{MFM-CAVI (shared)}}",
        "MFM_sep": r"\textcolor{red}{MFM-CAVI (untied)}",
        "TS": r"TS (Python)",
        "DP": r"DP-CAVI",
        "SFM01": r"SFM-CAVI ($e_0 = 0.01$)",
        "SFM1": r"SFM-CAVI ($e_0 = 1.0$)",
        "FMELBO": r"FM-ELBO",
    }
    lines = [
        r"\begin{table}[h!]",
        r"\centering",
        r"\caption{Statlog Landsat \textsc{Soil} CAVI benchmark ($N = 2{,}000$ fit on \texttt{sat.tst}, $N_{\text{held}} = 4{,}435$ on \texttt{sat.trn}, $p = 4$, $K_{\text{true}} = 6$, mean $\pm$ 1 SD across 10 trials; 5 trials for TS).}",
        r"\label{tab:soil_cavi_benchmark}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Specification & Method & $\mathbb{E}[K_+]$ & $\mathrm{MAE}(K_+)$ & Exact (\%) & ARI & ARI$_{\text{held}}$ & $\mathrm{PLL}_{\text{held}}$ & Time (s) \\",
        r"\midrule",
    ]
    for spec_name, df_s in (
        (r"\textsc{Soil} (\texttt{center4\_std}, Student-$t$ Indep., $\nu=6, s_G=6$)", sum_st),
        (r"\textsc{Soil} (\texttt{center4\_yj}, Gauss Indep., $s_G=8$)", sum_g),
    ):
        first = True
        for _, r in df_s.iterrows():
            sp_str = spec_name if first else ""
            first = False
            m_str = label_map.get(r["method"], r["method"])
            lines.append(
                f"{sp_str} & {m_str} & ${r['E_K_plus']:.2f} \\pm {r['E_K_plus_sd']:.2f}$ & "
                f"${r['MAE_K_plus']:.2f}$ & ${r['exact_pct']:.0f}\\%$ & "
                f"${r['ARI']:.3f} \\pm {r['ARI_sd']:.3f}$ & ${r['ARI_heldout']:.3f}$ & "
                f"${r['PLL_heldout']:.3f}$ & ${r['time_s']:.2f}$ \\\\"
            )
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.extend([r"\end{tabular}%", r"}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def run_stage_3D():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_OUT_DIR.mkdir(parents=True, exist_ok=True)

    st_data = json.loads((OUT_DIR / "_ckpt_studentt_10trials.json").read_text(encoding="utf-8"))
    g_data = json.loads((OUT_DIR / "_ckpt_gauss_10trials.json").read_text(encoding="utf-8"))
    ts_path = OUT_DIR / "_ckpt_gauss_ts5.json"
    ts_data = json.loads(ts_path.read_text(encoding="utf-8")) if ts_path.exists() else None

    st_rows = st_data["rows"]
    st_sum = _summarize_trials(st_rows, ["MFM_shared", "MFM_sep", "DP", "SFM01", "SFM1", "FMELBO"])
    st_pmfs = _mean_pmf_df(
        st_data["pmfs"],
        ["MFM_shared_qKp", "MFM_shared_qK", "MFM_sep_qKp", "MFM_sep_qK", "DP_qKp", "SFM01_qKp", "SFM1_qKp", "FMELBO_qKp", "FMELBO_qK"],
    )
    _write_dat_and_csv(pd.DataFrame(st_rows), DATA_OUT_DIR, "soil_studentt_indep_trials")
    _write_dat_and_csv(st_sum, DATA_OUT_DIR, "soil_studentt_indep_summary")
    _write_dat_and_csv(st_pmfs, DATA_OUT_DIR, "soil_studentt_indep_pmfs")

    # Merge TS into Gauss rows by trial
    g_rows = [dict(r) for r in g_data["rows"]]
    g_pmfs_raw = {int(k): dict(v) for k, v in g_data["pmfs"].items()}
    if ts_data is not None:
        ts_by_tr = {int(r["trial"]): r for r in ts_data["rows"]}
        for r in g_rows:
            if int(r["trial"]) in ts_by_tr:
                r.update(ts_by_tr[int(r["trial"])])
        for k, v in ts_data["pmfs"].items():
            g_pmfs_raw.setdefault(int(k), {}).update(v)

    g_sum = _summarize_trials(g_rows, ["MFM_shared", "MFM_sep", "TS", "DP", "SFM01", "SFM1", "FMELBO"])
    g_pmfs = _mean_pmf_df(
        g_pmfs_raw,
        ["MFM_shared_qKp", "MFM_shared_qK", "MFM_sep_qKp", "MFM_sep_qK", "TS_pKp", "TS_pK", "DP_qKp", "SFM01_qKp", "SFM1_qKp", "FMELBO_qKp", "FMELBO_qK"],
    )
    _write_dat_and_csv(pd.DataFrame(g_rows), DATA_OUT_DIR, "soil_gauss_indep_trials")
    _write_dat_and_csv(g_sum, DATA_OUT_DIR, "soil_gauss_indep_summary")
    _write_dat_and_csv(g_pmfs, DATA_OUT_DIR, "soil_gauss_indep_pmfs")

    # Ablations
    df_ab = pd.read_csv(OUT_DIR / "_ckpt_ablations.csv")
    trunc_rows = []
    for anchor in ("studentt", "gauss"):
        sub = df_ab[(df_ab["kind"] == "truncation") & (df_ab["anchor"] == anchor)]
        for T, grp in sub.groupby("T"):
            for m in ("MFM_shared", "DP", "SFM01", "SFM1"):
                trunc_rows.append(dict(
                    anchor=anchor, T=int(T), method=m,
                    E_K_plus=float(grp[f"{m}_Kplus"].mean()), E_K_plus_sd=float(grp[f"{m}_Kplus"].std(ddof=0)),
                    MAE=float(grp[f"{m}_MAE"].mean()), exact_pct=100.0 * float(grp[f"{m}_exact"].mean()),
                    ARI=float(grp[f"{m}_ARI"].mean()), ARI_sd=float(grp[f"{m}_ARI"].std(ddof=0)),
                    ARI_heldout=float(grp[f"{m}_ARI_heldout"].mean()),
                ))
    df_trunc = pd.DataFrame(trunc_rows)
    _write_dat_and_csv(df_trunc[df_trunc["anchor"] == "studentt"], DATA_OUT_DIR, "soil_studentt_indep_truncation")
    _write_dat_and_csv(df_trunc[df_trunc["anchor"] == "gauss"], DATA_OUT_DIR, "soil_gauss_indep_truncation")

    sens_rows = []
    for kind, param in (("prior_sG", "sG"), ("prior_df", "df")):
        sub = df_ab[df_ab["kind"] == kind]
        for val, grp in sub.groupby(param):
            for m in ("MFM_shared", "DP", "SFM01", "SFM1"):
                sens_rows.append(dict(
                    sweep=kind, param_val=float(val), method=m,
                    E_K_plus=float(grp[f"{m}_Kplus"].mean()), E_K_plus_sd=float(grp[f"{m}_Kplus"].std(ddof=0)),
                    MAE=float(grp[f"{m}_MAE"].mean()), exact_pct=100.0 * float(grp[f"{m}_exact"].mean()),
                    ARI=float(grp[f"{m}_ARI"].mean()), ARI_sd=float(grp[f"{m}_ARI"].std(ddof=0)),
                    ARI_heldout=float(grp[f"{m}_ARI_heldout"].mean()),
                ))
    df_sens = pd.DataFrame(sens_rows)
    _write_dat_and_csv(df_sens, DATA_OUT_DIR, "soil_studentt_indep_prior_sens")

    (OUT_DIR / "soil_cavi_table.tex").write_text(_make_latex_table(st_sum, g_sum), encoding="utf-8")
    (OUT_DIR / "soil_cavi_benchmark_results.json").write_text(
        json.dumps(
            dict(
                studentt_summary=st_sum.to_dict(orient="records"),
                gauss_summary=g_sum.to_dict(orient="records"),
                truncation=df_trunc.to_dict(orient="records"),
                prior_sensitivity=df_sens.to_dict(orient="records"),
            ),
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 105)
    print("SOIL-StudentTIndep (center4_std, df=6, sG=6, 10 trials)")
    print("=" * 105)
    print(st_sum.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n" + "=" * 105)
    print("SOIL-GaussIndep (center4_yj, sG=8, 10 VI trials / 5 TS trials)")
    print("=" * 105)
    print(g_sum.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # ---- Publication Figures ----
    colors = {
        "MFM_shared": "#d62728", "MFM_sep": "#ff6b6b", "TS": "#ff7f0e",
        "DP": "#1f77b4", "SFM01": "#2ca02c", "SFM1": "#4d4d4d", "FMELBO": "#9467bd",
    }
    labels = {
        "MFM_shared": "MFM-CAVI (shared)", "MFM_sep": "MFM-CAVI (untied)", "TS": "TS (Python)",
        "DP": "DP-CAVI", "SFM01": "SFM (e0=0.01)", "SFM1": "SFM (e0=1.0)", "FMELBO": "FM-ELBO",
    }

    # Fig 1: K+ and K PMFs
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), constrained_layout=True)
    for row_i, (title, pmf_df, has_ts) in enumerate([
        ("SOIL-StudentTIndep (center4_std, df=6, sG=6)", st_pmfs, False),
        ("SOIL-GaussIndep (center4_yj, sG=8)", g_pmfs, True),
    ]):
        ax_kp, ax_k = axes[row_i]
        k_vals = pmf_df["k"].to_numpy()
        for m in (["MFM_shared", "MFM_sep", "TS", "DP", "SFM01", "SFM1"] if has_ts else ["MFM_shared", "MFM_sep", "DP", "SFM01", "SFM1"]):
            col = "TS_pKp" if m == "TS" else f"{m}_qKp"
            if col in pmf_df.columns:
                ax_kp.plot(k_vals, pmf_df[col], marker="o", ms=3.5, lw=1.8 if "MFM" in m else 1.3, color=colors[m], label=labels[m])
        ax_kp.axvline(K_TRUE, color="black", ls="--", lw=1.2, label="K_true=6")
        ax_kp.set_title(f"{title}: Posterior q(K_+)")
        ax_kp.set_xlabel("K_+")
        ax_kp.set_ylabel("Probability")
        ax_kp.set_xlim(1, 16)
        ax_kp.grid(alpha=0.25)
        ax_kp.legend(fontsize=8)

        for m, col in [("MFM_shared", "MFM_shared_qK"), ("MFM_sep", "MFM_sep_qK"), ("FMELBO", "FMELBO_qK"), ("TS", "TS_pK")]:
            if col in pmf_df.columns:
                ax_k.plot(k_vals, pmf_df[col], marker="s", ms=3.5, lw=1.7, color=colors[m], label=labels[m])
        ax_k.axvline(K_TRUE, color="black", ls="--", lw=1.2, label="K_true=6")
        ax_k.set_title(f"{title}: Posterior q(K)")
        ax_k.set_xlabel("K")
        ax_k.set_ylabel("Probability")
        ax_k.set_xlim(1, 16)
        ax_k.grid(alpha=0.25)
        ax_k.legend(fontsize=8)
    fig.savefig(OUT_DIR / "fig_soil_kplus_pmf.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Metrics comparison
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), constrained_layout=True)
    for row_i, (title, df_s) in enumerate([
        ("StudentTIndep (center4_std)", st_sum),
        ("GaussIndep (center4_yj)", g_sum),
    ]):
        x = np.arange(len(df_s))
        c_list = [colors[m] for m in df_s["method"]]
        m_names = [labels[m] for m in df_s["method"]]

        ax = axes[row_i, 0]
        ax.bar(x, df_s["E_K_plus"], yerr=df_s["E_K_plus_sd"], color=c_list, alpha=0.85, capsize=3)
        ax.axhline(K_TRUE, color="black", ls="--", lw=1.3, label="K_true=6")
        ax.set_xticks(x)
        ax.set_xticklabels(m_names, rotation=28, ha="right", fontsize=8)
        ax.set_ylabel("E[K_+]")
        ax.set_title(f"{title}: E[K_+] (+/- SD)")
        ax.grid(alpha=0.25, axis="y")

        ax = axes[row_i, 1]
        w = 0.38
        ax.bar(x - w / 2, df_s["ARI"], w, yerr=df_s["ARI_sd"], color=c_list, alpha=0.9, capsize=2, label="sat.tst (fit)")
        ax.bar(x + w / 2, df_s["ARI_heldout"], w, color=c_list, alpha=0.45, hatch="//", edgecolor="black", label="sat.trn (held)")
        ax.set_xticks(x)
        ax.set_xticklabels(m_names, rotation=28, ha="right", fontsize=8)
        ax.set_ylim(0.3, 0.72)
        ax.set_ylabel("ARI")
        ax.set_title(f"{title}: ARI (fit vs held-out)")
        ax.legend(fontsize=7.5)
        ax.grid(alpha=0.25, axis="y")

        ax = axes[row_i, 2]
        ax.bar(x, df_s["time_s"], color=c_list, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(m_names, rotation=28, ha="right", fontsize=8)
        ax.set_ylabel("Runtime (s)")
        ax.set_title(f"{title}: Runtime per trial")
        ax.grid(alpha=0.25, axis="y")
    fig.savefig(OUT_DIR / "fig_soil_metrics_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Truncation invariance
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5), constrained_layout=True)
    for row_i, (anc, title) in enumerate([("studentt", "StudentTIndep (center4_std)"), ("gauss", "GaussIndep (center4_yj)")]):
        sub = df_trunc[df_trunc["anchor"] == anc]
        for m in ("MFM_shared", "DP", "SFM01", "SFM1"):
            sm = sub[sub["method"] == m].sort_values("T")
            axes[row_i, 0].errorbar(sm["T"], sm["E_K_plus"], yerr=sm["E_K_plus_sd"], marker="o", lw=1.8, capsize=3, color=colors[m], label=labels[m])
            axes[row_i, 1].errorbar(sm["T"], sm["ARI"], yerr=sm["ARI_sd"], marker="o", lw=1.8, capsize=3, color=colors[m], label=labels[m])
        axes[row_i, 0].axhline(K_TRUE, color="black", ls="--", lw=1.2)
        axes[row_i, 0].set_title(f"{title}: E[K_+] vs Truncation T")
        axes[row_i, 0].set_xlabel("Truncation T")
        axes[row_i, 0].set_ylabel("E[K_+]")
        axes[row_i, 0].set_xticks([15, 20, 25, 30])
        axes[row_i, 0].grid(alpha=0.25)
        axes[row_i, 0].legend(fontsize=8)

        axes[row_i, 1].set_title(f"{title}: ARI vs Truncation T")
        axes[row_i, 1].set_xlabel("Truncation T")
        axes[row_i, 1].set_ylabel("ARI")
        axes[row_i, 1].set_xticks([15, 20, 25, 30])
        axes[row_i, 1].grid(alpha=0.25)
    fig.savefig(OUT_DIR / "fig_soil_truncation_invariance.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Fig 4: Prior sensitivity (StudentTIndep)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5), constrained_layout=True)
    for col_i, (swp, xlab, ttl) in enumerate([
        ("prior_sG", "Scale multiplier s_G (df=6)", "Sensitivity to s_G"),
        ("prior_df", "Degrees of freedom df (s_G=6)", "Sensitivity to df"),
    ]):
        sub = df_sens[df_sens["sweep"] == swp]
        for m in ("MFM_shared", "DP", "SFM01", "SFM1"):
            sm = sub[sub["method"] == m].sort_values("param_val")
            axes[0, col_i].errorbar(sm["param_val"], sm["E_K_plus"], yerr=sm["E_K_plus_sd"], marker="o", lw=1.8, capsize=3, color=colors[m], label=labels[m])
            axes[1, col_i].errorbar(sm["param_val"], sm["ARI"], yerr=sm["ARI_sd"], marker="o", lw=1.8, capsize=3, color=colors[m], label=labels[m])
        axes[0, col_i].axhline(K_TRUE, color="black", ls="--", lw=1.2)
        axes[0, col_i].set_title(f"StudentTIndep: {ttl} (E[K_+])")
        axes[0, col_i].set_ylabel("E[K_+]")
        axes[0, col_i].grid(alpha=0.25)
        axes[0, col_i].legend(fontsize=8)
        axes[1, col_i].set_title(f"StudentTIndep: {ttl} (ARI)")
        axes[1, col_i].set_xlabel(xlab)
        axes[1, col_i].set_ylabel("ARI")
        axes[1, col_i].grid(alpha=0.25)
    fig.savefig(OUT_DIR / "fig_soil_prior_sensitivity.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Fig 5: Representative trial (seed=50) Confusion matrices + 2D PCA cluster scatter for StudentTIndep
    rep_seed = 50
    Y_fit, y_fit, _, _ = load_soil_split("std")
    G0 = build_indep_G0(Y_fit, 6.0)
    common = dict(T=T_DEFAULT, G0=G0, use_hyperprior=True, n_inner=1, df=6.0, init="multiscale_random", random_state=rep_seed)
    mfm_prior = dict(a0=A0, b0=B0, alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0)
    z_map = {}
    for key, cls, extra in (
        ("MFM_shared", CAVI_TiedMFM_StudentTIndep, dict(**mfm_prior, sort_atoms=True)),
        ("DP", DPMixtureCAVI_StudentTIndep, dict(s1=A0, s2=B0)),
        ("SFM01", FiniteMixtureCAVI_StudentTIndep, dict(alpha0=0.01 * T_DEFAULT)),
    ):
        m = cls(Y_fit, **common, **extra).fit(max_iter=MAX_ITER, tol=TOL, n_restarts=N_RESTARTS, verbose=False)
        z_map[key] = np.asarray(m.posterior_summaries(n_samples=N_MC, seed=rep_seed)["assignments"], dtype=int).ravel()

    emb = PCA(n_components=2, random_state=42).fit_transform(Y_fit)
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.8), constrained_layout=True)
    cmap10 = plt.get_cmap("tab10")
    cmap20 = plt.get_cmap("tab20")

    # Top row: PCA scatter (True, MFM, DP, SFM01)
    ax0 = axes[0, 0]
    for idx_c, c in enumerate(CLASS_ORDER):
        mask = y_fit == c
        ax0.scatter(emb[mask, 0], emb[mask, 1], s=7, alpha=0.65, color=cmap10(idx_c), label=CLASS_NAMES[c])
    ax0.set_title("True Soil Classes (K=6)")
    ax0.set_xlabel("PC1")
    ax0.set_ylabel("PC2")
    ax0.legend(fontsize=7.5, markerscale=2)
    ax0.grid(alpha=0.2)

    trial_stats = {}
    for col_i, key in enumerate(["MFM_shared", "DP", "SFM01"], 1):
        ax = axes[0, col_i]
        z = z_map[key]
        uniq, cnts = np.unique(z, return_counts=True)
        order = uniq[np.argsort(-cnts)]
        for k_i, k in enumerate(order):
            mask = z == k
            ax.scatter(emb[mask, 0], emb[mask, 1], s=7, alpha=0.65, color=cmap20(k_i % 20))
        ari_v = adjusted_rand_score(y_fit, z)
        trial_stats[key] = (len(uniq), ari_v)
        ax.set_title(f"{labels[key]}\nK_occ={len(uniq)}, ARI={ari_v:.3f}")
        ax.set_xlabel("PC1")
        ax.grid(alpha=0.2)

    # Bottom row: Confusion matrices + dynamic summary text
    axes[1, 0].axis("off")
    st_mfm = st_sum[st_sum["method"] == "MFM_shared"].iloc[0]
    st_dp = st_sum[st_sum["method"] == "DP"].iloc[0]
    st_sfm = st_sum[st_sum["method"] == "SFM01"].iloc[0]
    axes[1, 0].text(
        0.03, 0.5,
        f"SOIL-StudentTIndep\n(center4_std, df=6, sG=6)\n"
        f"Representative Trial (seed={rep_seed}):\n"
        f"  MFM: K_occ={trial_stats['MFM_shared'][0]}, ARI={trial_stats['MFM_shared'][1]:.3f}\n"
        f"  DP:  K_occ={trial_stats['DP'][0]}, ARI={trial_stats['DP'][1]:.3f} (merges GS/DGS/VDGS)\n"
        f"  SFM: K_occ={trial_stats['SFM01'][0]}, ARI={trial_stats['SFM01'][1]:.3f} (splits RS/SVS)\n\n"
        f"10-Trial Mean (sat.tst / held sat.trn):\n"
        f"  MFM: E[K+]={st_mfm['E_K_plus']:.2f}, ARI={st_mfm['ARI']:.3f} / {st_mfm['ARI_heldout']:.3f}\n"
        f"  DP:  E[K+]={st_dp['E_K_plus']:.2f}, ARI={st_dp['ARI']:.3f} / {st_dp['ARI_heldout']:.3f}\n"
        f"  SFM: E[K+]={st_sfm['E_K_plus']:.2f}, ARI={st_sfm['ARI']:.3f} / {st_sfm['ARI_heldout']:.3f}",
        fontsize=9, va="center", bbox=dict(boxstyle="round", facecolor="#f5f5f5", edgecolor="#cccccc"),
    )
    for col_i, key in enumerate(["MFM_shared", "DP", "SFM01"], 1):
        ax = axes[1, col_i]
        z = z_map[key]
        clusters = np.unique(z)
        C = np.array([[int(np.sum((y_fit == c) & (z == k))) for k in clusters] for c in CLASS_ORDER])
        dom, sz = C.argmax(axis=0), C.sum(axis=0)
        ord_c = np.lexsort((-sz, dom))
        C = C[:, ord_c]
        ax.imshow(C, cmap="Blues", aspect="auto")
        for r_i in range(C.shape[0]):
            for c_i in range(C.shape[1]):
                if C[r_i, c_i] > 0:
                    ax.text(c_i, r_i, str(C[r_i, c_i]), ha="center", va="center", fontsize=7.5,
                            color="white" if C[r_i, c_i] > 0.55 * C.max() else "black")
        ax.set_yticks(range(len(CLASS_ORDER)))
        ax.set_yticklabels([CLASS_NAMES[c] for c in CLASS_ORDER], fontsize=8)
        ax.set_xticks(range(len(clusters)))
        ax.set_xticklabels([f"c{i + 1}" for i in range(len(clusters))], fontsize=7.5)
        ax.set_xlabel("Cluster (sorted)")
        ax.set_title(f"{labels[key]} Contingency")
    fig.savefig(OUT_DIR / "fig_soil_confusion_and_pca.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nAll Phase 3 outputs written to {OUT_DIR}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stages", nargs="+", default=["3A", "3B", "3C", "3D"], choices=["3A", "3B", "3C", "3D"])
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_OUT_DIR.mkdir(parents=True, exist_ok=True)

    if "3A" in args.stages:
        _run_10trial_cavi("studentt", OUT_DIR / "_ckpt_studentt_10trials.json", args.workers)
    if "3B" in args.stages:
        _run_10trial_cavi("gauss", OUT_DIR / "_ckpt_gauss_10trials.json", args.workers)
        _run_ts5(OUT_DIR / "_ckpt_gauss_ts5.json", args.workers)
    if "3C" in args.stages:
        run_stage_3C(args.workers)
    if "3D" in args.stages:
        run_stage_3D()


if __name__ == "__main__":
    main()
