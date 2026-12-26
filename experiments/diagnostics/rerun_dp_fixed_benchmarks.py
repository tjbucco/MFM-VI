#!/usr/bin/env python
"""Phase 1 (Case A Fix): Re-run all affected DP-CAVI / DP-SVI benchmarks with fixed uniform stick init.

Uses the updated DPWeights._init_weights_prior() (gamma1=1, gamma2=[T-1,...,1]) in
src/dynmfm_vi/baselines.py and writes all results to experiments/diagnostics/dp_fixed_benchmarks/
WITHOUT touching outputs/.

Suites (matching exact Table tab:app_hparams protocols):
  cavi        : Hetero8 (10 trials), Thyroid (10), Fear (10), Soil (10)
  svi         : Pendigits (10 seeds), PBMC-8 (10), CIFAR-10 vMF (10), DBPedia-14 vMF (10)
  prefix      : Table tab:app_prefix_sorting DP rows (su in {0,5,25}) on Hetero8 (10), Pendigits (5), CIFAR-10 (5)
  truncT      : Table tab:app_ablation_truncT DP rows on Pendigits T in {15,25,40,60,80} (5 seeds)
  nscaling    : Hetero8 N-scaling DP-SVI rows N in {500,1000,2000,10000,50000} (5 trials)
  vmf_cifar   : CIFAR-10 vMF kappa sweep (3 seeds, 8 restarts, 120 iters, 9 kappas)
  vmf_dbpedia : DBPedia-14 vMF kappa sweep (3 seeds, 10 restarts, 120 iters, 9 kappas)
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "6")

import argparse
import gc
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, silhouette_score

from dynmfm_vi.baselines import (
    DPMixtureCAVI_Categorical,
    DPMixtureCAVI_GaussianIndep,
    DPMixtureCAVI_StudentTIndep,
    DPMixtureSVI_GaussianIndep,
    DPMixtureSVI_Multinomial,
    DPMixtureSVI_vMF,
)
from experiments.common import (
    DATA_DIR,
    FEAR_CAT_SIZES,
    assign_observations,
    build_indep_G0,
    extract_active_categorical_profiles,
    generate_hetero8,
    kplus,
    load_fear_data,
    load_pendigits,
    load_soil_split,
    load_thyroid_data,
    match_profiles_to_stern,
)
from experiments.data_prep.prepare_zhengmix8eq import prepare_zhengmix8eq_split
from experiments.svi.run_benchmarks import (
    _chunked_assign,
    _ensure_dbpedia14_centered_memmaps,
    _eval_kplus,
    _indep_G0,
    _preprocess_cifar_vmf,
    _stratified_subset,
)

OUT_DIR = Path(__file__).resolve().parent / "dp_fixed_benchmarks"


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def _mean_pairwise_ari(parts: list[np.ndarray]) -> float:
    m = len(parts)
    if m < 2:
        return float("nan")
    vals = [float(adjusted_rand_score(parts[i], parts[j])) for i in range(m) for j in range(i + 1, m)]
    return float(np.mean(vals))


def _cos_sil(model, X_tr_sub: np.ndarray, D_cos: np.ndarray) -> float:
    z = np.asarray(model.assign(X_tr_sub), dtype=np.int32)
    k_act = len(np.unique(z))
    if 2 <= k_act < len(z):
        return float(silhouette_score(D_cos, z, metric="precomputed"))
    return float("nan")


# ---------------------------------------------------------------------
# 1. CAVI main DP rows
# ---------------------------------------------------------------------
def _cavi_dp_worker(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    bench, tr = args_tuple
    inf_seed = 42 + tr

    if bench == "Hetero8":
        Y, z_true, _, _, _ = generate_hetero8(N=500, p=4, spacing=5.5, seed=12345 + 100 * tr)
        Y_te, _, _, _, _ = generate_hetero8(N=1000, p=4, spacing=5.5, seed=912345 + tr)
        G0 = build_indep_G0(Y, 20.0)
        T, K_true = 25, 8
        t0 = time.perf_counter()
        m = DPMixtureCAVI_GaussianIndep(
            Y, T=T, s1=1.0, s2=0.3, G0=G0, use_hyperprior=True, n_inner=1, init="kmeans", random_state=inf_seed
        ).fit(max_iter=500, tol=1e-6, n_restarts=5, verbose=False)
        dt = time.perf_counter() - t0
        ps = m.posterior_summaries(n_samples=10000, seed=inf_seed)
        z_hat = np.asarray(ps["assignments"], dtype=int)
        return dict(
            benchmark=bench, trial=tr + 1, seed=inf_seed, K_true=K_true,
            E_K_plus=float(ps["E_K_plus"]), MAE=float(abs(ps["E_K_plus"] - K_true)),
            exact=int(ps["K_plus_mode"] == K_true),
            ARI=float(adjusted_rand_score(z_true, z_hat)), ARI_held=float("nan"),
            AMI=float(adjusted_mutual_info_score(z_true, z_hat)),
            Stern_MAE=float("nan"),
            PLL=float(m.predictive_log_lik(Y_te)),
            E_alpha=float(ps["E_alpha"]), time_s=float(dt),
        )

    if bench == "Thyroid":
        Y, z_true, _, _ = load_thyroid_data(None, None)
        G0 = build_indep_G0(Y, 12.0)
        T, K_true = 20, 3
        t0 = time.perf_counter()
        m = DPMixtureCAVI_GaussianIndep(
            Y, T=T, s1=1.0, s2=0.3, G0=G0, use_hyperprior=True, n_inner=1, init="kmeans", random_state=inf_seed
        ).fit(max_iter=500, tol=1e-6, n_restarts=10, verbose=False)
        dt = time.perf_counter() - t0
        ps = m.posterior_summaries(n_samples=10000, seed=inf_seed)
        z_hat = np.asarray(ps["assignments"], dtype=int)
        return dict(
            benchmark=bench, trial=tr + 1, seed=inf_seed, K_true=K_true,
            E_K_plus=float(ps["E_K_plus"]), MAE=float(abs(ps["E_K_plus"] - K_true)),
            exact=int(ps["K_plus_mode"] == K_true),
            ARI=float(adjusted_rand_score(z_true, z_hat)), ARI_held=float("nan"),
            AMI=float(adjusted_mutual_info_score(z_true, z_hat)),
            Stern_MAE=float("nan"), PLL=float("nan"),
            E_alpha=float(ps["E_alpha"]), time_s=float(dt),
        )

    if bench == "Fear":
        _, Y_oh = load_fear_data(None)
        T, K_true = 20, 2
        t0 = time.perf_counter()
        m = DPMixtureCAVI_Categorical(
            Y_oh, T=T, s1=1.0, s2=0.3, cat_sizes=FEAR_CAT_SIZES, a_dir0=1.0, init="random", random_state=inf_seed
        ).fit(max_iter=500, tol=1e-6, n_restarts=3, verbose=False)
        dt = time.perf_counter() - t0
        ps = m.posterior_summaries(n_samples=10000, seed=inf_seed)
        pi_m, pi_s, eta_m = extract_active_categorical_profiles(m)
        _, _, _, stern_mae = match_profiles_to_stern(pi_m, pi_s, eta_m)
        return dict(
            benchmark=bench, trial=tr + 1, seed=inf_seed, K_true=K_true,
            E_K_plus=float(ps["E_K_plus"]), MAE=float(abs(ps["E_K_plus"] - K_true)),
            exact=int(ps["K_plus_mode"] == K_true),
            ARI=float("nan"), ARI_held=float("nan"), AMI=float("nan"),
            Stern_MAE=float(stern_mae), PLL=float("nan"),
            E_alpha=float(ps["E_alpha"]), time_s=float(dt),
        )

    if bench == "Soil":
        Y_fit, y_fit, Y_held, y_held = load_soil_split("std")
        G0 = build_indep_G0(Y_fit, 6.0)
        T, K_true = 20, 6
        t0 = time.perf_counter()
        m = DPMixtureCAVI_StudentTIndep(
            Y_fit, T=T, s1=1.0, s2=0.3, G0=G0, use_hyperprior=True, n_inner=1, df=6.0, init="random", random_state=inf_seed
        ).fit(max_iter=400, tol=1e-5, n_restarts=15, verbose=False)
        dt = time.perf_counter() - t0
        ps = m.posterior_summaries(n_samples=10000, seed=inf_seed)
        z_fit = np.asarray(ps["assignments"], dtype=int)
        z_held = assign_observations(m, Y_held)
        return dict(
            benchmark=bench, trial=tr + 1, seed=inf_seed, K_true=K_true,
            E_K_plus=float(ps["E_K_plus"]), MAE=float(abs(ps["E_K_plus"] - K_true)),
            exact=int(ps["K_plus_mode"] == K_true),
            ARI=float(adjusted_rand_score(y_fit, z_fit)),
            ARI_held=float(adjusted_rand_score(y_held, z_held)),
            AMI=float(adjusted_mutual_info_score(y_fit, z_fit)),
            Stern_MAE=float("nan"),
            PLL=float(m.predictive_log_lik(Y_held)),
            E_alpha=float(ps["E_alpha"]), time_s=float(dt),
        )
    raise ValueError(bench)


# ---------------------------------------------------------------------
# 2. SVI main DP rows
# ---------------------------------------------------------------------
def _svi_dp_worker(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    bench, seed = args_tuple

    if bench == "Pendigits":
        X_all, y_all = load_pendigits(None)
        rng = np.random.default_rng(seed)
        held_idx = np.concatenate([rng.permutation(np.where(y_all == c)[0])[:150] for c in range(10)])
        mask = np.ones(len(y_all), bool)
        mask[held_idx] = False
        Y_tr, Y_te, y_te = X_all[mask], X_all[held_idx], y_all[held_idx]
        mu = Y_tr.mean(axis=0)
        sd = np.where(Y_tr.std(axis=0) > 0, Y_tr.std(axis=0), 1.0)
        Y_tr = (Y_tr - mu) / sd
        Y_te = (Y_te - mu) / sd
        pca = PCA(n_components=10, random_state=seed)
        Y_tr = pca.fit_transform(Y_tr)
        Y_te = pca.transform(Y_te)
        G0 = _indep_G0(Y_tr, 20.0)
        T, K_true = 35, 10
        t0 = time.perf_counter()
        m = DPMixtureSVI_GaussianIndep(
            Y_tr, T=T, s1=1.0, s2=0.3, G0=G0, use_hyperprior=True, init="random", init_size=None, random_state=seed
        ).fit(n_iter=300, batch_size=256, tau0=2.0, kappa0=0.55, elbo_every=0, elbo_size=None, n_restarts=20, verbose=False)
        dt = time.perf_counter() - t0
        ekp, _ = kplus(m, "DP", Y_te)
        z = m.assign(Y_te)
        pll = float(m.predictive_log_lik(Y_te))
    elif bench == "PBMC-8":
        Y_tr, _, Y_te, y_te = prepare_zhengmix8eq_split(V=1000, seed=seed, count_mode="median_norm")
        T, K_true = 25, 8
        t0 = time.perf_counter()
        m = DPMixtureSVI_Multinomial(
            Y_tr, T=T, s1=1.0, s2=0.3, a_dir0=0.1, include_log_h=True, init="random",
            init_size=min(2000, Y_tr.shape[0]), random_state=seed
        ).fit(n_iter=200, batch_size=256, tau0=2.0, kappa0=0.55, elbo_every=0, elbo_size=None, n_restarts=20, verbose=False)
        dt = time.perf_counter() - t0
        ekp, _ = _eval_kplus(m, "DP", Y_te)
        z = m.assign(Y_te)
        pll = float(m.predictive_log_lik(Y_te))
    elif bench == "CIFAR-10":
        d = np.load(DATA_DIR / "cifar_dinov2" / "cifar10_dinov2_cls.npz", allow_pickle=False)
        X_tr, X_te, y_te = d["X_tr"], d["X_te"], d["y_te"]
        d.close()
        Y_tr, Y_te = _preprocess_cifar_vmf(X_tr, X_te, "center")
        T, K_true = 40, 10
        t0 = time.perf_counter()
        m = DPMixtureSVI_vMF(
            Y_tr, T=T, s1=1.0, s2=0.3, init="random", init_size=4000,
            kappa=12.0, learn_shared_kappa=False, normalize_input=True, random_state=seed
        ).fit(n_iter=150, batch_size=1024, tau0=2.0, kappa0=0.55, elbo_every=0, elbo_size=10000, n_restarts=20, verbose=False)
        dt = time.perf_counter() - t0
        ekp, _ = _eval_kplus(m, "DP", Y_te)
        z = m.assign(Y_te)
        pll = float(m.predictive_log_lik(Y_te))
    elif bench == "DBPedia-14":
        tr_p, te_p = _ensure_dbpedia14_centered_memmaps()
        db_tr = np.load(tr_p, mmap_mode="r")
        db_te = np.load(te_p, mmap_mode="r")
        y_te = np.load(DATA_DIR / "dbpedia14" / "y_test.npy")
        sub_idx = _stratified_subset(y_te, 10000, seed=42)
        db_te_10k = np.asarray(db_te[sub_idx], dtype=np.float32)
        T, K_true = 50, 14
        t0 = time.perf_counter()
        m = DPMixtureSVI_vMF(
            db_tr, T=T, s1=1.0, s2=0.3, init="random", init_size=5000,
            kappa=12.0, learn_shared_kappa=False, normalize_input=True, random_state=seed
        ).fit(n_iter=150, batch_size=1024, tau0=2.0, kappa0=0.55, elbo_every=0, elbo_size=15000, n_restarts=20, verbose=False)
        dt = time.perf_counter() - t0
        ekp, _ = _eval_kplus(m, "DP", db_te_10k)
        z = _chunked_assign(m, db_te, chunk_size=10000)
        pll = float(m.predictive_log_lik(db_te_10k))
    else:
        raise ValueError(bench)

    out = dict(
        benchmark=bench, seed=seed, K_true=K_true,
        E_K_plus=float(ekp), MAE=float(abs(ekp - K_true)),
        exact=int(round(ekp) == K_true),
        ARI=float(adjusted_rand_score(y_te, z)),
        AMI=float(adjusted_mutual_info_score(y_te, z)),
        PLL=float(pll),
        E_alpha=float(m.s1_hat / m.s2_hat),
        time_s=float(dt),
    )
    del m
    gc.collect()
    return out


# ---------------------------------------------------------------------
# 3. Prefix-sorting DP rows (Table tab:app_prefix_sorting)
# ---------------------------------------------------------------------
def _prefix_dp_worker(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    bench, idx = args_tuple
    rows = []

    if bench == "Hetero8":
        seed = 42 + idx
        Y, z_true, _, _, _ = generate_hetero8(N=500, p=4, spacing=5.5, seed=12345 + 100 * idx)
        G0 = build_indep_G0(Y, 20.0)
        K_true = 8
        for su in (0, 5, 25):
            t0 = time.perf_counter()
            m = DPMixtureCAVI_GaussianIndep(
                Y, T=25, s1=1.0, s2=0.3, G0=G0, use_hyperprior=True, n_inner=1, init="kmeans", random_state=seed
            ).fit(max_iter=500, tol=1e-6, n_restarts=5, sort_until=su, verbose=False)
            dt = time.perf_counter() - t0
            ps = m.posterior_summaries(n_samples=2000, seed=seed)
            z_hat = np.asarray(ps["assignments"], dtype=int)
            rows.append(dict(
                benchmark=bench, seed=seed, sort_until=su, K_true=K_true,
                E_K_plus=float(ps["E_K_plus"]), MAE=float(abs(ps["E_K_plus"] - K_true)),
                exact=int(ps["K_plus_mode"] == K_true),
                ARI=float(adjusted_rand_score(z_true, z_hat)),
                AMI=float(adjusted_mutual_info_score(z_true, z_hat)),
                ELBO=float(m.elbo()[0]), E_alpha=float(ps["E_alpha"]), time_s=float(dt),
            ))
    elif bench == "Pendigits":
        seed = idx
        X_all, y_all = load_pendigits(None)
        rng = np.random.default_rng(seed)
        held_idx = np.concatenate([rng.permutation(np.where(y_all == c)[0])[:150] for c in range(10)])
        mask = np.ones(len(y_all), bool)
        mask[held_idx] = False
        Xp, held, y_held = X_all[mask], X_all[held_idx], y_all[held_idx]
        mu = Xp.mean(axis=0)
        sd = np.where(Xp.std(axis=0) > 0, Xp.std(axis=0), 1.0)
        Xp = (Xp - mu) / sd
        held = (held - mu) / sd
        pca = PCA(n_components=10, random_state=seed)
        Xp = pca.fit_transform(Xp)
        held = pca.transform(held)
        G0 = _indep_G0(Xp, 20.0)
        K_true = 10
        for su in (0, 5, 25):
            t0 = time.perf_counter()
            m = DPMixtureSVI_GaussianIndep(
                Xp, T=35, s1=1.0, s2=0.3, G0=G0, use_hyperprior=True, init="random", init_size=None, random_state=seed
            ).fit(n_iter=300, batch_size=256, tau0=2.0, kappa0=0.55, elbo_every=0, elbo_size=None, n_restarts=20, sort_until=su, verbose=False)
            dt = time.perf_counter() - t0
            ekp, _ = kplus(m, "DP", held)
            z_hat = m.assign(held)
            rows.append(dict(
                benchmark=bench, seed=seed, sort_until=su, K_true=K_true,
                E_K_plus=float(ekp), MAE=float(abs(ekp - K_true)),
                exact=int(round(ekp) == K_true),
                ARI=float(adjusted_rand_score(y_held, z_hat)),
                AMI=float(adjusted_mutual_info_score(y_held, z_hat)),
                ELBO=float(m.elbo(None)[0]), E_alpha=float(m.s1_hat / m.s2_hat), time_s=float(dt),
            ))
    elif bench == "CIFAR-10":
        seed = 42 + idx
        d = np.load(DATA_DIR / "cifar_dinov2" / "cifar10_dinov2_cls.npz", allow_pickle=False)
        X_tr, X_te, y_te = d["X_tr"], d["X_te"], d["y_te"]
        d.close()
        X_tr, X_te = _preprocess_cifar_vmf(X_tr, X_te, "center")
        elbo_idx = np.random.default_rng(12345).choice(len(X_tr), size=10000, replace=False)
        K_true = 10
        for su in (0, 5, 25):
            t0 = time.perf_counter()
            m = DPMixtureSVI_vMF(
                X_tr, T=40, s1=1.0, s2=0.3, init="random", init_size=4000,
                kappa=12.0, learn_shared_kappa=False, normalize_input=True, random_state=seed
            ).fit(n_iter=150, batch_size=1024, tau0=2.0, kappa0=0.55, elbo_every=0, elbo_size=10000, n_restarts=20, sort_until=su, verbose=False)
            dt = time.perf_counter() - t0
            ekp, _ = _eval_kplus(m, "DP", X_te)
            z_hat = m.assign(X_te)
            rows.append(dict(
                benchmark=bench, seed=seed, sort_until=su, K_true=K_true,
                E_K_plus=float(ekp), MAE=float(abs(ekp - K_true)),
                exact=int(round(ekp) == K_true),
                ARI=float(adjusted_rand_score(y_te, z_hat)),
                AMI=float(adjusted_mutual_info_score(y_te, z_hat)),
                ELBO=float(m.elbo(elbo_idx)[0]), E_alpha=float(m.s1_hat / m.s2_hat), time_s=float(dt),
            ))
    return rows


# ---------------------------------------------------------------------
# 4. Truncation-T DP rows on Pendigits (Table tab:app_ablation_truncT)
# ---------------------------------------------------------------------
def _truncT_dp_worker(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    T, seed = args_tuple
    X_all, y_all = load_pendigits(None)
    rng = np.random.default_rng(seed)
    held_idx = np.concatenate([rng.permutation(np.where(y_all == c)[0])[:150] for c in range(10)])
    mask = np.ones(len(y_all), bool)
    mask[held_idx] = False
    Xp, held, y_held = X_all[mask], X_all[held_idx], y_all[held_idx]
    mu = Xp.mean(axis=0)
    sd = np.where(Xp.std(axis=0) > 0, Xp.std(axis=0), 1.0)
    Xp = (Xp - mu) / sd
    held = (held - mu) / sd
    pca = PCA(n_components=10, random_state=seed)
    Xp = pca.fit_transform(Xp)
    held = pca.transform(held)
    G0 = _indep_G0(Xp, 20.0)
    t0 = time.perf_counter()
    m = DPMixtureSVI_GaussianIndep(
        Xp, T=T, s1=1.0, s2=0.3, G0=G0, use_hyperprior=True, init="random", init_size=None, random_state=seed
    ).fit(n_iter=300, batch_size=256, tau0=2.0, kappa0=0.55, elbo_every=0, elbo_size=None, n_restarts=20, verbose=False)
    dt = time.perf_counter() - t0
    ekp, _ = kplus(m, "DP", held)
    z_hat = m.assign(held)
    return dict(
        T=int(T), seed=seed, K_true=10, E_K_plus=float(ekp), MAE=float(abs(ekp - 10.0)),
        ARI=float(adjusted_rand_score(y_held, z_hat)),
        AMI=float(adjusted_mutual_info_score(y_held, z_hat)),
        E_alpha=float(m.s1_hat / m.s2_hat), time_s=float(dt), ms_per_iter=1000.0 * dt / 6000.0,
    )


# ---------------------------------------------------------------------
# 5. Hetero8 N-scaling DP-SVI rows
# ---------------------------------------------------------------------
def _nscaling_dp_worker(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    N, tr = args_tuple
    inf_seed = 42 + tr
    Y, _, _, _, _ = generate_hetero8(N=N, p=4, spacing=5.5, seed=12345 + 100 * tr)
    Y_te, z_te, _, _, _ = generate_hetero8(N=2000, p=4, spacing=5.5, seed=912345 + tr)
    G0 = build_indep_G0(Y, 20.0)
    t0 = time.perf_counter()
    m = DPMixtureSVI_GaussianIndep(
        Y, T=25, s1=1.0, s2=0.3, G0=G0, use_hyperprior=True, n_inner=1,
        init="random", init_size=min(2000, N), random_state=inf_seed
    ).fit(n_iter=350, batch_size=min(512, N), tau0=2.0, kappa0=0.55, elbo_every=0, elbo_size=min(5000, N), n_restarts=10, verbose=False)
    dt = time.perf_counter() - t0
    ekp, _ = kplus(m, "DP", Y_te)
    z_pred = m.assign(Y_te)
    return dict(
        N=int(N), trial=tr + 1, seed=inf_seed, K_true=8,
        E_K_plus=float(ekp), MAE=float(abs(ekp - 8.0)), exact=int(round(ekp) == 8),
        ARI=float(adjusted_rand_score(z_te, z_pred)),
        AMI=float(adjusted_mutual_info_score(z_te, z_pred)),
        PLL=float(m.predictive_log_lik(Y_te)),
        E_alpha=float(m.s1_hat / m.s2_hat), time_s=float(dt),
    )


# ---------------------------------------------------------------------
# 6. vMF kappa-sweep DP rows (Tables tab:app_vmf_sweep & tab:app_vmf_per_method)
# ---------------------------------------------------------------------
def _vmf_dp_worker(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    dataset, kappa, seed = args_tuple

    if dataset == "CIFAR-10":
        d = np.load(DATA_DIR / "cifar_dinov2" / "cifar10_dinov2_cls.npz", allow_pickle=False)
        X_tr_raw, X_te_raw, y_te = d["X_tr"], d["X_te"], d["y_te"]
        d.close()
        X_tr, X_te = _preprocess_cifar_vmf(X_tr_raw, X_te_raw, "center")
        del X_tr_raw, X_te_raw
        diag_rng = np.random.default_rng(12345)
        tr_sub_idx = np.sort(diag_rng.choice(len(X_tr), size=3000, replace=False))
        X_tr_sub = np.asarray(X_tr[tr_sub_idx], dtype=np.float32)
        X_tr_u = np.asarray(X_tr_sub, dtype=np.float64)
        X_tr_u /= np.maximum(np.linalg.norm(X_tr_u, axis=1, keepdims=True), 1e-12)
        D_cos = np.clip(1.0 - X_tr_u @ X_tr_u.T, 0.0, 2.0)
        D_cos = 0.5 * (D_cos + D_cos.T)
        np.fill_diagonal(D_cos, 0.0)
        T, K_true, n_restarts, init_size, elbo_size = 40, 10, 8, 4000, 10000
        t0 = time.perf_counter()
        m = DPMixtureSVI_vMF(
            X_tr, T=T, s1=1.0, s2=0.3, init="random", init_size=init_size,
            kappa=float(kappa), learn_shared_kappa=False, normalize_input=True, random_state=seed
        ).fit(n_iter=120, batch_size=1024, tau0=2.0, kappa0=0.55, elbo_every=0, elbo_size=elbo_size, n_restarts=n_restarts, verbose=False)
        dt = time.perf_counter() - t0
        ekp, _ = _eval_kplus(m, "DP", X_te)
        z_te = m.assign(X_te)
        z_tr_sub = np.asarray(m.assign(X_tr_sub), dtype=np.int32)
        cos_sil = float(silhouette_score(D_cos, z_tr_sub, metric="precomputed")) if 2 <= len(np.unique(z_tr_sub)) < len(z_tr_sub) else float("nan")
        rec = dict(
            dataset=dataset, kappa=float(kappa), seed=seed, K_true=K_true,
            E_K_plus=float(ekp), MAE=float(abs(ekp - K_true)),
            ARI=float(adjusted_rand_score(y_te, z_te)),
            AMI=float(adjusted_mutual_info_score(y_te, z_te)),
            CosSil=cos_sil, E_alpha=float(m.s1_hat / m.s2_hat), time_s=float(dt),
        )
        return rec, z_tr_sub

    if dataset == "DBPedia-14":
        tr_p, te_p = _ensure_dbpedia14_centered_memmaps()
        db_tr = np.load(tr_p, mmap_mode="r")
        db_te = np.load(te_p, mmap_mode="r")
        y_te = np.load(DATA_DIR / "dbpedia14" / "y_test.npy")
        sub_idx = _stratified_subset(y_te, 10000, seed=42)
        db_te_10k = np.asarray(db_te[sub_idx], dtype=np.float32)
        diag_rng = np.random.default_rng(12345)
        tr_sub_idx = np.sort(diag_rng.choice(len(db_tr), size=5000, replace=False))
        X_tr_sub = np.asarray(db_tr[tr_sub_idx], dtype=np.float32)
        X_tr_u = np.asarray(X_tr_sub, dtype=np.float64)
        X_tr_u /= np.maximum(np.linalg.norm(X_tr_u, axis=1, keepdims=True), 1e-12)
        D_cos = np.clip(1.0 - X_tr_u @ X_tr_u.T, 0.0, 2.0)
        D_cos = 0.5 * (D_cos + D_cos.T)
        np.fill_diagonal(D_cos, 0.0)
        T, K_true, n_restarts, init_size, elbo_size = 50, 14, 10, 5000, 15000
        t0 = time.perf_counter()
        m = DPMixtureSVI_vMF(
            db_tr, T=T, s1=1.0, s2=0.3, init="random", init_size=init_size,
            kappa=float(kappa), learn_shared_kappa=False, normalize_input=True, random_state=seed
        ).fit(n_iter=120, batch_size=1024, tau0=2.0, kappa0=0.55, elbo_every=0, elbo_size=elbo_size, n_restarts=n_restarts, verbose=False)
        dt = time.perf_counter() - t0
        ekp, _ = _eval_kplus(m, "DP", db_te_10k)
        z_te = _chunked_assign(m, db_te, chunk_size=10000)
        z_tr_sub = np.asarray(m.assign(X_tr_sub), dtype=np.int32)
        cos_sil = float(silhouette_score(D_cos, z_tr_sub, metric="precomputed")) if 2 <= len(np.unique(z_tr_sub)) < len(z_tr_sub) else float("nan")
        rec = dict(
            dataset=dataset, kappa=float(kappa), seed=seed, K_true=K_true,
            E_K_plus=float(ekp), MAE=float(abs(ekp - K_true)),
            ARI=float(adjusted_rand_score(y_te, z_te)),
            AMI=float(adjusted_mutual_info_score(y_te, z_te)),
            CosSil=cos_sil, E_alpha=float(m.s1_hat / m.s2_hat), time_s=float(dt),
        )
        return rec, z_tr_sub

    raise ValueError(dataset)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--suites", nargs="+",
        choices=["cavi", "svi", "prefix", "truncT", "nscaling", "vmf_cifar", "vmf_dbpedia"],
        default=["cavi", "svi", "prefix", "truncT", "nscaling", "vmf_cifar", "vmf_dbpedia"],
    )
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    if "cavi" in args.suites:
        print("[DP-Fixed] Suite: CAVI (Hetero8, Thyroid, Fear, Soil; 10 trials)...", flush=True)
        tasks = [(b, tr) for b in ("Hetero8", "Thyroid", "Fear", "Soil") for tr in range(10)]
        rows = []
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as ex:
            for r in ex.map(_cavi_dp_worker, tasks):
                rows.append(r)
        df = pd.DataFrame(rows)
        df.to_csv(OUT_DIR / "cavi_raw.csv", index=False, float_format="%.6f")
        s = df.groupby("benchmark", sort=False).agg(
            E_K_plus=("E_K_plus", "mean"), E_K_plus_sd=("E_K_plus", lambda x: float(np.std(x))),
            MAE=("MAE", "mean"), exact_pct=("exact", lambda x: 100.0 * float(np.mean(x))),
            ARI=("ARI", "mean"), ARI_sd=("ARI", lambda x: float(np.std(x))),
            ARI_held=("ARI_held", "mean"), AMI=("AMI", "mean"),
            Stern_MAE=("Stern_MAE", "mean"), PLL=("PLL", "mean"),
            E_alpha=("E_alpha", "mean"), time_s=("time_s", "mean"),
        ).reset_index()
        s.to_csv(OUT_DIR / "cavi_summary.csv", index=False, float_format="%.6f")
        print(s.to_string(index=False), flush=True)

    if "svi" in args.suites:
        print("\n[DP-Fixed] Suite: SVI (Pendigits, PBMC-8, CIFAR-10, DBPedia-14; 10 seeds)...", flush=True)
        rows = []
        for bench, seeds, w in (
            ("Pendigits", list(range(10)), min(args.workers, 5)),
            ("PBMC-8", [42 + i for i in range(10)], min(args.workers, 5)),
            ("CIFAR-10", [42 + i for i in range(10)], min(args.workers, 4)),
            ("DBPedia-14", [42 + i for i in range(10)], min(args.workers, 3)),
        ):
            print(f"  Running {bench} ({len(seeds)} seeds, workers={w})...", flush=True)
            with ProcessPoolExecutor(max_workers=w) as ex:
                futs = [ex.submit(_svi_dp_worker, (bench, sd)) for sd in seeds]
                for done, fut in enumerate(as_completed(futs), 1):
                    r = fut.result()
                    rows.append(r)
                    print(f"    [{bench} {done:2d}/{len(seeds)}] K+={r['E_K_plus']:.2f} ARI={r['ARI']:.3f} PLL={r['PLL']:.2f} alpha={r['E_alpha']:.2f}", flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(OUT_DIR / "svi_raw.csv", index=False, float_format="%.6f")
        s = df.groupby("benchmark", sort=False).agg(
            E_K_plus=("E_K_plus", "mean"), E_K_plus_sd=("E_K_plus", lambda x: float(np.std(x))),
            MAE=("MAE", "mean"), exact_pct=("exact", lambda x: 100.0 * float(np.mean(x))),
            ARI=("ARI", "mean"), ARI_sd=("ARI", lambda x: float(np.std(x))),
            AMI=("AMI", "mean"), PLL=("PLL", "mean"), PLL_sd=("PLL", lambda x: float(np.std(x))),
            E_alpha=("E_alpha", "mean"), time_s=("time_s", "mean"), time_sd=("time_s", lambda x: float(np.std(x))),
        ).reset_index()
        s.to_csv(OUT_DIR / "svi_summary.csv", index=False, float_format="%.6f")
        print(s.to_string(index=False), flush=True)

    if "prefix" in args.suites:
        print("\n[DP-Fixed] Suite: Prefix-Sorting DP rows...", flush=True)
        tasks = [("Hetero8", i) for i in range(10)] + [("Pendigits", i) for i in range(5)] + [("CIFAR-10", i) for i in range(5)]
        rows = []
        with ProcessPoolExecutor(max_workers=min(args.workers, 4)) as ex:
            for res in ex.map(_prefix_dp_worker, tasks):
                rows.extend(res)
        df = pd.DataFrame(rows)
        df.to_csv(OUT_DIR / "prefix_raw.csv", index=False, float_format="%.6f")
        s = df.groupby(["benchmark", "sort_until"], sort=False).agg(
            E_K_plus=("E_K_plus", "mean"), E_K_plus_sd=("E_K_plus", lambda x: float(np.std(x))),
            MAE=("MAE", "mean"), ARI=("ARI", "mean"), ARI_sd=("ARI", lambda x: float(np.std(x))),
            AMI=("AMI", "mean"), ELBO=("ELBO", "mean"), E_alpha=("E_alpha", "mean"),
        ).reset_index()
        s.to_csv(OUT_DIR / "prefix_summary.csv", index=False, float_format="%.6f")
        print(s.to_string(index=False), flush=True)

    if "truncT" in args.suites:
        print("\n[DP-Fixed] Suite: Truncation-T DP rows on Pendigits...", flush=True)
        tasks = [(T, s) for T in (15, 25, 40, 60, 80) for s in range(5)]
        rows = []
        with ProcessPoolExecutor(max_workers=min(args.workers, 5)) as ex:
            for r in ex.map(_truncT_dp_worker, tasks):
                rows.append(r)
        df = pd.DataFrame(rows)
        df.to_csv(OUT_DIR / "truncT_raw.csv", index=False, float_format="%.6f")
        s = df.groupby("T", sort=True).agg(
            E_K_plus=("E_K_plus", "mean"), E_K_plus_sd=("E_K_plus", lambda x: float(np.std(x))),
            MAE=("MAE", "mean"), ARI=("ARI", "mean"), ARI_sd=("ARI", lambda x: float(np.std(x))),
            AMI=("AMI", "mean"), time_s=("time_s", "mean"), ms_per_iter=("ms_per_iter", "mean"),
        ).reset_index()
        s.to_csv(OUT_DIR / "truncT_summary.csv", index=False, float_format="%.6f")
        print(s.to_string(index=False), flush=True)

    if "nscaling" in args.suites:
        print("\n[DP-Fixed] Suite: Hetero8 N-scaling DP-SVI rows...", flush=True)
        tasks = [(N, tr) for N in (500, 1000, 2000, 10000, 50000) for tr in range(5)]
        rows = []
        with ProcessPoolExecutor(max_workers=min(args.workers, 5)) as ex:
            for r in ex.map(_nscaling_dp_worker, tasks):
                rows.append(r)
        df = pd.DataFrame(rows)
        df.to_csv(OUT_DIR / "nscaling_raw.csv", index=False, float_format="%.6f")
        s = df.groupby("N", sort=True).agg(
            E_K_plus=("E_K_plus", "mean"), E_K_plus_sd=("E_K_plus", lambda x: float(np.std(x))),
            MAE=("MAE", "mean"), exact_pct=("exact", lambda x: 100.0 * float(np.mean(x))),
            ARI=("ARI", "mean"), ARI_sd=("ARI", lambda x: float(np.std(x))),
            AMI=("AMI", "mean"), PLL=("PLL", "mean"), time_s=("time_s", "mean"),
        ).reset_index()
        s.to_csv(OUT_DIR / "nscaling_summary.csv", index=False, float_format="%.6f")
        print(s.to_string(index=False), flush=True)

    for sname, dset, w in (
        ("vmf_cifar", "CIFAR-10", min(args.workers, 4)),
        ("vmf_dbpedia", "DBPedia-14", min(args.workers, 3)),
    ):
        if sname not in args.suites:
            continue
        kappas = [8.0, 10.0, 12.0, 14.0, 16.0, 20.0, 30.0, 50.0, 100.0]
        seeds = [42, 43, 44]
        print(f"\n[DP-Fixed] Suite: {sname} ({len(kappas)} kappas x {len(seeds)} seeds, workers={w})...", flush=True)
        tasks = [(dset, k, sd) for k in kappas for sd in seeds]
        rows = []
        parts_by_k: dict[float, list[np.ndarray]] = {k: [] for k in kappas}
        with ProcessPoolExecutor(max_workers=w) as ex:
            futs = [ex.submit(_vmf_dp_worker, t) for t in tasks]
            for done, fut in enumerate(as_completed(futs), 1):
                rec, z_sub = fut.result()
                rows.append(rec)
                parts_by_k[rec["kappa"]].append(z_sub)
                if done % 3 == 0 or done == len(tasks):
                    print(f"    [{sname} {done:2d}/{len(tasks)}] k={rec['kappa']:.0f} K+={rec['E_K_plus']:.2f} ARI={rec['ARI']:.3f} Sil={rec['CosSil']:.3f}", flush=True)
        df = pd.DataFrame(rows).sort_values(["kappa", "seed"])
        df.to_csv(OUT_DIR / f"{sname}_raw.csv", index=False, float_format="%.6f")
        sum_rows = []
        for k in kappas:
            grp = df[df["kappa"] == k]
            sum_rows.append(dict(
                dataset=dset, kappa=float(k),
                E_K_plus=float(grp["E_K_plus"].mean()), E_K_plus_sd=float(grp["E_K_plus"].std(ddof=0)),
                MAE=float(grp["MAE"].mean()),
                ARI=float(grp["ARI"].mean()), ARI_sd=float(grp["ARI"].std(ddof=0)),
                AMI=float(grp["AMI"].mean()),
                CosSil=float(grp["CosSil"].mean()), CosSil_sd=float(grp["CosSil"].std(ddof=0)),
                StabARI=_mean_pairwise_ari(parts_by_k[k]),
                E_alpha=float(grp["E_alpha"].mean()),
            ))
        ds = pd.DataFrame(sum_rows)
        ds.to_csv(OUT_DIR / f"{sname}_summary.csv", index=False, float_format="%.6f")
        print(ds.to_string(index=False), flush=True)
        best = ds.loc[ds["CosSil"].idxmax()]
        print(f"  -> {dset} DP-SVI argmax CosSil: kappa*={best['kappa']:.0f} CosSil={best['CosSil']:.3f} K+={best['E_K_plus']:.2f} ARI={best['ARI']:.3f} AMI={best['AMI']:.3f}", flush=True)

    print(f"\n[DP-Fixed] Completed selected suites in {time.perf_counter() - t_start:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
