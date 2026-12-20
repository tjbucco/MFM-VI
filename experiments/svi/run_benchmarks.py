"""Unified SVI benchmark driver: MFM-SVI vs. DP-SVI, SFM-SVI, and FM-ELBO."""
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
import scipy.sparse as sp
from scipy.special import logsumexp
from scipy.stats import betanbinom
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

from dynmfm_vi.baselines import (
    DPMixtureSVI_GaussianIndep,
    DPMixtureSVI_Multinomial,
    DPMixtureSVI_vMF,
    FiniteMixtureSVI_GaussianIndep,
    FiniteMixtureSVI_Multinomial,
    FiniteMixtureSVI_vMF,
)
from dynmfm_vi.families.betabernoulli import sample_kplus
from dynmfm_vi.mfm import (
    SVI_MFM_GaussianIndep,
    SVI_MFM_Multinomial,
    SVI_MFM_vMF,
)
from dynmfm_vi.tied_mfm import (
    TiedMFM_GaussianIndep,
    TiedMFM_Multinomial,
    TiedMFM_vMF,
)
from experiments.common import (
    DATA_DIR,
    OUTPUTS_DIR,
    extract_elbo_history,
    kplus,
    load_pendigits,
    pad_pmf as _pad_pmf,
    write_dat_and_csv as _write_dat_and_csv,
)
from experiments.data_prep.prepare_zhengmix8eq import prepare_zhengmix8eq_split
from experiments.svi.export_latex import ALL_BENCHMARKS, METHODS, SUITES, export_all_artifacts

# =====================================================================
# Helpers
# =====================================================================
def _indep_G0(Y, sF):
    D = Y.shape[1]
    R0 = np.maximum(np.ptp(Y, axis=0), 1e-6)
    c0_val = 2.5 + 0.5 * (D - 1.0)
    g0_val = 0.5 + 0.5 * (D - 1.0)
    return ((100.0 * g0_val / c0_val) * np.diag(1.0 / (R0 ** 2))) / float(sF)


def _bnb_log_prior(T_max: int) -> np.ndarray:
    lp = betanbinom.logpmf(np.arange(T_max, dtype=int), 1.0, 4.0, 3.0)
    return lp - logsumexp(lp)


def _stratified_subset(y, total_n, seed=42):
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    k = len(classes)
    base_n = total_n // k
    rem = total_n % k
    parts = []
    for ci, c in enumerate(sorted(classes)):
        idx_c = np.where(y == c)[0]
        take = min(len(idx_c), base_n + (1 if ci < rem else 0))
        parts.append(rng.choice(idx_c, size=take, replace=False))
    return np.sort(np.concatenate(parts))


def _eval_kplus(model, kind: str, H):
    if kind == "MFM":
        E = model._expected_log_lik(H)
        o = model._local(E, want_kplus=True)
        kp = float(o["E_K_plus"])
        km = int(model.kappas[np.argmax(model.pi)])
        return kp, km
    lr = model._log_rho(H)
    r = np.exp(lr - logsumexp(lr, axis=1, keepdims=True))
    log_empty = np.sum(np.log1p(-np.minimum(r, 1.0 - 1e-16)), axis=0)
    kp = float(np.sum(-np.expm1(log_empty)))
    return kp, int(round(kp))


def _eval_mfm_kplus_pmf(model, H, n_mc_samples: int = 1000, seed: int = 42) -> tuple[float, int, list[float]]:
    """Compute E[K_+], MAP K, and MC posterior PMF q(K_+) marginalized over q(K) on H."""
    E = model._expected_log_lik(H)
    o = model._local(E, want_kplus=True)
    kp = float(o["E_K_plus"])
    km = int(model.kappas[np.argmax(model.pi)])
    has_prefix = "s" in o and "L" in o
    if has_prefix:
        s, L = o["s"], o["L"]
    rng = np.random.default_rng(seed)
    p = np.where(model.active, model.pi, 0.0)
    p_sum = float(p.sum())
    p = p / p_sum if p_sum > 0 else np.full(model.T, 1.0 / model.T)
    draws = rng.choice(model.kappas, size=n_mc_samples, p=p)
    Kplus = np.empty(n_mc_samples, dtype=int)
    for kappa in np.unique(draws):
        sel = draws == kappa
        rk = model._resp_for(s, L, int(kappa)) if has_prefix else model._resp_for(E, int(kappa))
        Kplus[sel] = sample_kplus(rk, int(sel.sum()), rng, chunk=32)
    pmf = np.bincount(Kplus, minlength=model.T + 1)[1:model.T + 1] / max(n_mc_samples, 1)
    return kp, km, pmf.tolist()


def _build_svi_models(cfg: dict, Y_tr, T: int, a0: float, b0: float, common: dict,
                      dp_cls, sfm_cls, tied_cls, untied_cls) -> dict:
    builders = {}
    if cfg.get("run_baselines", True):
        builders["DP"] = ("DP", lambda: dp_cls(Y_tr, T=T, s1=a0, s2=b0, **common))
        builders["SFM01"] = ("SFM", lambda: sfm_cls(Y_tr, T=T, alpha0=0.01 * T, **common))
        builders["SFM1"] = ("SFM", lambda: sfm_cls(Y_tr, T=T, alpha0=1.0 * T, **common))
    mfm_mode = cfg.get("mfm_mode", "tied")
    if mfm_mode == "both":
        builders["MFM_tied"] = ("MFM", lambda: tied_cls(Y_tr, T=T, a0=a0, b0=b0, sort_atoms=True, **common))
        builders["MFM_untied"] = ("MFM", lambda: untied_cls(Y_tr, T=T, a0=a0, b0=b0, sort_atoms=True, **common))
    elif mfm_mode == "untied":
        builders["MFM"] = ("MFM", lambda: untied_cls(Y_tr, T=T, a0=a0, b0=b0, sort_atoms=True, **common))
    else:
        builders["MFM"] = ("MFM", lambda: tied_cls(Y_tr, T=T, a0=a0, b0=b0, sort_atoms=True, **common))
    return builders


def _fit_svi_model(fn, kind: str, fit_kw: dict, cfg: dict):
    kw = (
        dict(fit_kw, qk_warmup=int(cfg["qk_warmup"]))
        if (kind == "MFM" and cfg.get("qk_warmup") is not None)
        else fit_kw
    )
    return fn().fit(**kw)


def _kplus_pmf_from_resp(r: np.ndarray, T_full: int, n_mc_samples: int = 1000, seed: int = 42) -> list[float]:
    draws = sample_kplus(r, n_mc_samples, np.random.default_rng(seed), chunk=32)
    pmf = np.bincount(draws, minlength=T_full + 1)[1:T_full + 1] / max(n_mc_samples, 1)
    return pmf.tolist()


def _chunked_assign(model, X_te, chunk_size=10000):
    n = X_te.shape[0]
    if n <= chunk_size:
        return model.assign(X_te)
    preds = np.empty(n, dtype=np.int32)
    for lo in range(0, n, chunk_size):
        hi = min(n, lo + chunk_size)
        preds[lo:hi] = model.assign(X_te[lo:hi])
    return preds


def _empty_fmelbo_fields(out: dict):
    out["FMELBO_Kplus"] = float("nan")
    out["FMELBO_mode"] = -1
    out["FMELBO_exact"] = float("nan")
    out["FMELBO_ARI"] = float("nan")
    out["FMELBO_AMI"] = float("nan")
    out["FMELBO_NMI"] = float("nan")
    out["FMELBO_PLL"] = float("nan")
    out["FMELBO_time"] = float("nan")


# =====================================================================
# Single-seed workers (legacy PCA-Gaussian)
# =====================================================================
def _cifar10_one_seed(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "6"
    idx, seed, cfg = args_tuple
    t0 = time.perf_counter()

    d = np.load(DATA_DIR / "cifar_dinov2" / "cifar10_dinov2_pca16.npz", allow_pickle=False)
    Y_tr = np.asarray(d["X_tr"], dtype=np.float64)
    Y_te = np.asarray(d["X_te"], dtype=np.float64)
    y_te = np.asarray(d["y_te"], dtype=np.int32)
    d.close()

    G0 = _indep_G0(Y_tr, cfg["sF"])
    T = cfg["T"]
    a0, b0 = cfg["a0"], cfg["b0"]
    K_true = cfg["K_true"]
    elbo_every = int(cfg.get("elbo_every", 0))
    common = dict(G0=G0, use_hyperprior=True, init=cfg["init"], init_size=cfg["init_size"], random_state=seed)
    fit_kw = dict(
        n_iter=cfg["n_iter"], batch_size=cfg["batch_size"],
        tau0=cfg["tau0"], kappa0=cfg["kappa0"],
        elbo_every=elbo_every, elbo_size=cfg["elbo_size"], n_restarts=cfg["restarts"], verbose=False,
    )

    builders = _build_svi_models(
        cfg, Y_tr, T, a0, b0, common,
        DPMixtureSVI_GaussianIndep, FiniteMixtureSVI_GaussianIndep,
        TiedMFM_GaussianIndep, SVI_MFM_GaussianIndep,
    )

    out = dict(seed_idx=idx + 1, seed=seed, K_true=K_true)
    qks = {}
    elbo_histories = {}
    for key, (kind, fn) in builders.items():
        mt0 = time.perf_counter()
        m = _fit_svi_model(fn, kind, fit_kw, cfg)
        dt = time.perf_counter() - mt0
        if elbo_every > 0:
            eh = extract_elbo_history(m)
            if eh:
                elbo_histories[key] = eh
        if kind == "MFM":
            kp, km, qkp = _eval_mfm_kplus_pmf(m, Y_te, seed=seed)
            qks[key] = np.asarray(m.pi, dtype=float).tolist()
            qks[f"{key}_qKp"] = qkp
        else:
            kp, km = kplus(m, kind, Y_te)
        z = m.assign(Y_te)
        out[f"{key}_Kplus"] = float(kp)
        out[f"{key}_mode"] = int(km) if kind == "MFM" else int(round(kp))
        out[f"{key}_exact"] = int(int(round(kp)) == K_true)
        out[f"{key}_ARI"] = float(adjusted_rand_score(y_te, z))
        out[f"{key}_AMI"] = float(adjusted_mutual_info_score(y_te, z))
        out[f"{key}_NMI"] = float(normalized_mutual_info_score(y_te, z))
        out[f"{key}_time"] = float(dt)
        del m
        gc.collect()

    if cfg.get("run_baselines", True) and cfg.get("run_fmelbo", True):
        fm_fit_kw = dict(fit_kw, elbo_every=0)
        bnb_lp = _bnb_log_prior(T)
        elbos = np.empty(T, dtype=float)
        best_lp, best_entry, best_r, t_fm = -np.inf, None, None, 0.0
        for k in range(1, T + 1):
            mt0 = time.perf_counter()
            mk = FiniteMixtureSVI_GaussianIndep(
                Y_tr, T=k, alpha0=1.0 * k, G0=G0, use_hyperprior=True,
                init=cfg["init"], init_size=min(cfg["init_size"], len(Y_tr)), random_state=seed,
            ).fit(**fm_fit_kw)
            t_fm += time.perf_counter() - mt0
            L_k, _ = mk.elbo(None)
            elbos[k - 1] = float(L_k)
            lp_k = float(bnb_lp[k - 1] + L_k)
            if lp_k > best_lp:
                best_lp = lp_k
                kp_e, _ = kplus(mk, "FMELBO", Y_te)
                z_e = mk.assign(Y_te)
                lr_e = mk._log_rho(Y_te)
                best_r = np.exp(lr_e - logsumexp(lr_e, axis=1, keepdims=True))
                best_entry = (int(k), float(kp_e), adjusted_rand_score(y_te, z_e),
                              adjusted_mutual_info_score(y_te, z_e), normalized_mutual_info_score(y_te, z_e))
            del mk
            gc.collect()

        log_post = bnb_lp + elbos
        qks["FMELBO"] = np.exp(log_post - logsumexp(log_post)).tolist()
        qks["FMELBO_qKp"] = _kplus_pmf_from_resp(best_r, T, seed=seed)
        k_hat, kp_e, ari_e, ami_e, nmi_e = best_entry
        out["FMELBO_Kplus"] = kp_e
        out["FMELBO_mode"] = k_hat
        out["FMELBO_exact"] = int(int(round(kp_e)) == K_true)
        out["FMELBO_ARI"] = float(ari_e)
        out["FMELBO_AMI"] = float(ami_e)
        out["FMELBO_NMI"] = float(nmi_e)
        out["FMELBO_time"] = float(t_fm)
    elif cfg.get("run_baselines", True):
        _empty_fmelbo_fields(out)

    out["time_s"] = time.perf_counter() - t0
    return out, qks, elbo_histories


def _pendigits_one_seed(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "6"
    idx, seed, cfg = args_tuple
    t0 = time.perf_counter()

    X_all, y_all = load_pendigits(None)
    rng = np.random.default_rng(seed)
    held_idx = np.concatenate([
        rng.permutation(np.where(y_all == c)[0])[:cfg["held"]] for c in range(10)
    ])
    mask = np.ones(len(y_all), bool)
    mask[held_idx] = False
    Xp, held, y_held = X_all[mask], X_all[held_idx], y_all[held_idx]

    # Fit standardization and PCA strictly on training split (zero leakage)
    mu = Xp.mean(axis=0)
    sd = np.where(Xp.std(axis=0) > 0, Xp.std(axis=0), 1.0)
    Xp = (Xp - mu) / sd
    held = (held - mu) / sd
    pca = PCA(n_components=cfg["pca"], random_state=seed)
    Xp = pca.fit_transform(Xp)
    held = pca.transform(held)

    G0 = _indep_G0(Xp, cfg["sF"])
    T = cfg["T"]
    a0, b0 = cfg["a0"], cfg["b0"]
    K_true = cfg["K_true"]
    elbo_every = int(cfg.get("elbo_every", 0))
    common = dict(G0=G0, use_hyperprior=True, init=cfg["init"], init_size=None, random_state=seed)
    fit_kw = dict(
        n_iter=cfg["n_iter"], batch_size=cfg["batch_size"],
        tau0=cfg["tau0"], kappa0=cfg["kappa0"],
        elbo_every=elbo_every, elbo_size=cfg.get("elbo_size", None), n_restarts=cfg["restarts"], verbose=False,
    )

    builders = _build_svi_models(
        cfg, Xp, T, a0, b0, common,
        DPMixtureSVI_GaussianIndep, FiniteMixtureSVI_GaussianIndep,
        TiedMFM_GaussianIndep, SVI_MFM_GaussianIndep,
    )

    out = dict(seed_idx=idx + 1, seed=seed, K_true=K_true)
    qks = {}
    elbo_histories = {}
    for key, (kind, fn) in builders.items():
        mt0 = time.perf_counter()
        m = _fit_svi_model(fn, kind, fit_kw, cfg)
        dt = time.perf_counter() - mt0
        if elbo_every > 0:
            eh = extract_elbo_history(m)
            if eh:
                elbo_histories[key] = eh
        if kind == "MFM":
            kp, km, qkp = _eval_mfm_kplus_pmf(m, held, seed=seed)
            qks[key] = np.asarray(m.pi, dtype=float).tolist()
            qks[f"{key}_qKp"] = qkp
        else:
            kp, km = kplus(m, kind, held)
        z = m.assign(held)
        out[f"{key}_Kplus"] = float(kp)
        out[f"{key}_mode"] = int(km) if kind == "MFM" else int(round(kp))
        out[f"{key}_exact"] = int(int(round(kp)) == K_true)
        out[f"{key}_ARI"] = float(adjusted_rand_score(y_held, z))
        out[f"{key}_AMI"] = float(adjusted_mutual_info_score(y_held, z))
        out[f"{key}_NMI"] = float(normalized_mutual_info_score(y_held, z))
        out[f"{key}_time"] = float(dt)
        del m
        gc.collect()

    if cfg.get("run_baselines", True) and cfg.get("run_fmelbo", True):
        fm_fit_kw = dict(fit_kw, elbo_every=0)
        bnb_lp = _bnb_log_prior(T)
        elbos = np.empty(T, dtype=float)
        best_lp, best_entry, best_r, t_fm = -np.inf, None, None, 0.0
        for k in range(1, T + 1):
            mt0 = time.perf_counter()
            mk = FiniteMixtureSVI_GaussianIndep(
                Xp, T=k, alpha0=1.0 * k, G0=G0, use_hyperprior=True,
                init=cfg["init"], init_size=None, random_state=seed,
            ).fit(**fm_fit_kw)
            t_fm += time.perf_counter() - mt0
            L_k, _ = mk.elbo(None)
            elbos[k - 1] = float(L_k)
            lp_k = float(bnb_lp[k - 1] + L_k)
            if lp_k > best_lp:
                best_lp = lp_k
                kp_e, _ = kplus(mk, "FMELBO", held)
                z_e = mk.assign(held)
                lr_e = mk._log_rho(held)
                best_r = np.exp(lr_e - logsumexp(lr_e, axis=1, keepdims=True))
                best_entry = (int(k), float(kp_e), adjusted_rand_score(y_held, z_e),
                              adjusted_mutual_info_score(y_held, z_e), normalized_mutual_info_score(y_held, z_e))
            del mk
            gc.collect()

        log_post = bnb_lp + elbos
        qks["FMELBO"] = np.exp(log_post - logsumexp(log_post)).tolist()
        qks["FMELBO_qKp"] = _kplus_pmf_from_resp(best_r, T, seed=seed)
        k_hat, kp_e, ari_e, ami_e, nmi_e = best_entry
        out["FMELBO_Kplus"] = kp_e
        out["FMELBO_mode"] = k_hat
        out["FMELBO_exact"] = int(int(round(kp_e)) == K_true)
        out["FMELBO_ARI"] = float(ari_e)
        out["FMELBO_AMI"] = float(ami_e)
        out["FMELBO_NMI"] = float(nmi_e)
        out["FMELBO_time"] = float(t_fm)
    elif cfg.get("run_baselines", True):
        _empty_fmelbo_fields(out)

    out["time_s"] = time.perf_counter() - t0
    return out, qks, elbo_histories


def _dbpedia14_one_seed(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "3"
    idx, seed, cfg = args_tuple
    t0 = time.perf_counter()

    d = np.load(DATA_DIR / "dbpedia14" / "dbpedia14_bge_pca20.npz", allow_pickle=False)
    Y_tr = np.asarray(d["X_tr"], dtype=np.float64)
    y_tr = np.asarray(d["y_tr"], dtype=np.int32)
    Y_te = np.asarray(d["X_te"], dtype=np.float64)
    y_te = np.asarray(d["y_te"], dtype=np.int32)
    d.close()

    te10k_idx = _stratified_subset(y_te, 10000, seed=42)
    Y_te_10k = Y_te[te10k_idx]
    elbo_idx_50k = _stratified_subset(y_tr, 50000, seed=42)

    G0 = _indep_G0(Y_tr, cfg["sF"])
    T = cfg["T"]
    a0, b0 = cfg["a0"], cfg["b0"]
    K_true = cfg["K_true"]
    elbo_every = int(cfg.get("elbo_every", 0))
    common = dict(G0=G0, use_hyperprior=True, init=cfg["init"], init_size=cfg["init_size"], random_state=seed)
    fit_kw = dict(
        n_iter=cfg["n_iter"], batch_size=cfg["batch_size"],
        tau0=cfg["tau0"], kappa0=cfg["kappa0"],
        elbo_every=elbo_every, elbo_size=cfg["elbo_size"], n_restarts=cfg["restarts"], verbose=False,
    )

    builders = _build_svi_models(
        cfg, Y_tr, T, a0, b0, common,
        DPMixtureSVI_GaussianIndep, FiniteMixtureSVI_GaussianIndep,
        TiedMFM_GaussianIndep, SVI_MFM_GaussianIndep,
    )

    out = dict(seed_idx=idx + 1, seed=seed, K_true=K_true)
    qks = {}
    elbo_histories = {}
    for key, (kind, fn) in builders.items():
        mt0 = time.perf_counter()
        m = _fit_svi_model(fn, kind, fit_kw, cfg)
        dt = time.perf_counter() - mt0
        if elbo_every > 0:
            eh = extract_elbo_history(m)
            if eh:
                elbo_histories[key] = eh
        if kind == "MFM":
            kp, km, qkp = _eval_mfm_kplus_pmf(m, Y_te_10k, seed=seed)
            qks[key] = np.asarray(m.pi, dtype=float).tolist()
            qks[f"{key}_qKp"] = qkp
        else:
            kp, km = kplus(m, kind, Y_te_10k)
        z = _chunked_assign(m, Y_te, chunk_size=10000)
        out[f"{key}_Kplus"] = float(kp)
        out[f"{key}_mode"] = int(km) if kind == "MFM" else int(round(kp))
        out[f"{key}_exact"] = int(int(round(kp)) == K_true)
        out[f"{key}_ARI"] = float(adjusted_rand_score(y_te, z))
        out[f"{key}_AMI"] = float(adjusted_mutual_info_score(y_te, z))
        out[f"{key}_NMI"] = float(normalized_mutual_info_score(y_te, z))
        out[f"{key}_time"] = float(dt)
        del m
        gc.collect()

    if cfg.get("run_baselines", True) and cfg.get("run_fmelbo", True):
        fm_fit_kw = dict(fit_kw, elbo_every=0)
        bnb_lp = _bnb_log_prior(T)
        elbos = np.empty(T, dtype=float)
        best_lp, best_entry, best_r, t_fm = -np.inf, None, None, 0.0
        for k in range(1, T + 1):
            mt0 = time.perf_counter()
            mk = FiniteMixtureSVI_GaussianIndep(
                Y_tr, T=k, alpha0=1.0 * k, G0=G0, use_hyperprior=True,
                init=cfg["init"], init_size=min(cfg["init_size"], len(Y_tr)), random_state=seed,
            ).fit(**fm_fit_kw)
            t_fm += time.perf_counter() - mt0
            L_k, _ = mk.elbo(elbo_idx_50k)
            elbos[k - 1] = float(L_k)
            lp_k = float(bnb_lp[k - 1] + L_k)
            if lp_k > best_lp:
                best_lp = lp_k
                kp_e, _ = kplus(mk, "FMELBO", Y_te_10k)
                z_e = _chunked_assign(mk, Y_te, chunk_size=10000)
                lr_e = mk._log_rho(Y_te_10k)
                best_r = np.exp(lr_e - logsumexp(lr_e, axis=1, keepdims=True))
                best_entry = (int(k), float(kp_e), adjusted_rand_score(y_te, z_e),
                              adjusted_mutual_info_score(y_te, z_e), normalized_mutual_info_score(y_te, z_e))
            del mk
            gc.collect()

        log_post = bnb_lp + elbos
        qks["FMELBO"] = np.exp(log_post - logsumexp(log_post)).tolist()
        qks["FMELBO_qKp"] = _kplus_pmf_from_resp(best_r, T, seed=seed)
        k_hat, kp_e, ari_e, ami_e, nmi_e = best_entry
        out["FMELBO_Kplus"] = kp_e
        out["FMELBO_mode"] = k_hat
        out["FMELBO_exact"] = int(int(round(kp_e)) == K_true)
        out["FMELBO_ARI"] = float(ari_e)
        out["FMELBO_AMI"] = float(ami_e)
        out["FMELBO_NMI"] = float(nmi_e)
        out["FMELBO_time"] = float(t_fm)
    elif cfg.get("run_baselines", True):
        _empty_fmelbo_fields(out)

    out["time_s"] = time.perf_counter() - t0
    return out, qks, elbo_histories


# =====================================================================
# Single-seed workers (new exponential-family benchmarks)
# =====================================================================
def _ng20_one_seed(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "6"
    idx, seed, cfg = args_tuple
    t0 = time.perf_counter()

    data_path = DATA_DIR / "newsgroups20" / f"ng20_v{cfg['vocab']}.npz"
    d = np.load(data_path, allow_pickle=False)
    Y_tr = sp.csr_matrix(np.asarray(d["X_tr"], dtype=np.float64))
    y_tr = np.asarray(d["y_tr"], dtype=np.int32)
    Y_te = sp.csr_matrix(np.asarray(d["X_te"], dtype=np.float64))
    y_te = np.asarray(d["y_te"], dtype=np.int32)
    d.close()

    T = cfg["T"]
    K_true = int(len(np.unique(y_tr)))
    a0, b0 = cfg["a0"], cfg["b0"]
    elbo_every = int(cfg.get("elbo_every", 0))
    common = dict(
        a_dir0=cfg["a_dir0"],
        include_log_h=True,
        init=cfg["init"],
        init_size=cfg["init_size"],
        random_state=seed,
    )
    fit_kw = dict(
        n_iter=cfg["n_iter"],
        batch_size=cfg["batch_size"],
        tau0=cfg["tau0"],
        kappa0=cfg["kappa0"],
        elbo_every=elbo_every,
        elbo_size=cfg["elbo_size"],
        n_restarts=cfg["restarts"],
        verbose=False,
    )

    builders = _build_svi_models(
        cfg, Y_tr, T, a0, b0, common,
        DPMixtureSVI_Multinomial, FiniteMixtureSVI_Multinomial,
        TiedMFM_Multinomial, SVI_MFM_Multinomial,
    )

    out = dict(seed_idx=idx + 1, seed=seed, K_true=K_true)
    qks = {}
    elbo_histories = {}
    for key, (kind, fn) in builders.items():
        mt0 = time.perf_counter()
        m = _fit_svi_model(fn, kind, fit_kw, cfg)
        dt = time.perf_counter() - mt0
        if elbo_every > 0:
            eh = extract_elbo_history(m)
            if eh:
                elbo_histories[key] = eh
        if kind == "MFM":
            kp, km, qkp = _eval_mfm_kplus_pmf(m, Y_te, seed=seed)
            qks[key] = np.asarray(m.pi, dtype=float).tolist()
            qks[f"{key}_qKp"] = qkp
        else:
            kp, km = _eval_kplus(m, kind, Y_te)
        z = m.assign(Y_te)
        out[f"{key}_Kplus"] = float(kp)
        out[f"{key}_mode"] = int(km)
        out[f"{key}_exact"] = int(int(round(kp)) == K_true)
        out[f"{key}_ARI"] = float(adjusted_rand_score(y_te, z))
        out[f"{key}_AMI"] = float(adjusted_mutual_info_score(y_te, z))
        out[f"{key}_NMI"] = float(normalized_mutual_info_score(y_te, z))
        out[f"{key}_PLL"] = float(m.predictive_log_lik(Y_te))
        out[f"{key}_time"] = float(dt)
        del m
        gc.collect()

    if cfg.get("run_baselines", True) and cfg.get("run_fmelbo", False):
        fm_fit_kw = dict(fit_kw, elbo_every=0)
        bnb_lp = _bnb_log_prior(T)
        elbos = np.empty(T, dtype=float)
        best_lp, best_entry, best_r, t_fm = -np.inf, None, None, 0.0
        elbo_idx = (
            None
            if cfg["elbo_size"] is None or cfg["elbo_size"] >= Y_tr.shape[0]
            else np.random.default_rng(seed).choice(Y_tr.shape[0], size=cfg["elbo_size"], replace=False)
        )
        for k in range(1, T + 1):
            mt0 = time.perf_counter()
            mk = FiniteMixtureSVI_Multinomial(Y_tr, T=k, alpha0=1.0 * k, **common).fit(**fm_fit_kw)
            t_fm += time.perf_counter() - mt0
            L_k, _ = mk.elbo(elbo_idx)
            elbos[k - 1] = float(L_k)
            lp_k = float(bnb_lp[k - 1] + L_k)
            if lp_k > best_lp:
                best_lp = lp_k
                kp_e, _ = _eval_kplus(mk, "FMELBO", Y_te)
                z_e = mk.assign(Y_te)
                lr_e = mk._log_rho(Y_te)
                best_r = np.exp(lr_e - logsumexp(lr_e, axis=1, keepdims=True))
                best_entry = (
                    int(k),
                    float(kp_e),
                    adjusted_rand_score(y_te, z_e),
                    adjusted_mutual_info_score(y_te, z_e),
                    normalized_mutual_info_score(y_te, z_e),
                )
            del mk
            gc.collect()
        log_post = bnb_lp + elbos
        qks["FMELBO"] = np.exp(log_post - logsumexp(log_post)).tolist()
        qks["FMELBO_qKp"] = _kplus_pmf_from_resp(best_r, T, seed=seed)
        k_hat, kp_e, ari_e, ami_e, nmi_e = best_entry
        out["FMELBO_Kplus"] = kp_e
        out["FMELBO_mode"] = k_hat
        out["FMELBO_exact"] = int(int(round(kp_e)) == K_true)
        out["FMELBO_ARI"] = float(ari_e)
        out["FMELBO_AMI"] = float(ami_e)
        out["FMELBO_NMI"] = float(nmi_e)
        out["FMELBO_time"] = float(t_fm)
    elif cfg.get("run_baselines", True):
        _empty_fmelbo_fields(out)

    out["time_s"] = time.perf_counter() - t0
    return out, qks, elbo_histories


def _zhengmix8eq_one_seed(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "6"
    idx, seed, cfg = args_tuple
    t0 = time.perf_counter()

    Y_tr, y_tr, Y_te, y_te = prepare_zhengmix8eq_split(
        V=int(cfg["V"]),
        seed=int(seed),
        count_mode=cfg["count_mode"],
    )

    T = cfg["T"]
    K_true = int(len(np.unique(y_tr)))
    a0, b0 = cfg["a0"], cfg["b0"]
    elbo_every = int(cfg.get("elbo_every", 0))
    common = dict(
        a_dir0=float(cfg["a_dir0"]),
        include_log_h=True,
        init=cfg["init"],
        init_size=min(int(cfg["init_size"]), Y_tr.shape[0]),
        random_state=seed,
    )
    fit_kw = dict(
        n_iter=cfg["n_iter"],
        batch_size=cfg["batch_size"],
        tau0=cfg["tau0"],
        kappa0=cfg["kappa0"],
        elbo_every=elbo_every,
        elbo_size=cfg["elbo_size"],
        n_restarts=cfg["restarts"],
        verbose=False,
    )

    builders = _build_svi_models(
        cfg, Y_tr, T, a0, b0, common,
        DPMixtureSVI_Multinomial, FiniteMixtureSVI_Multinomial,
        TiedMFM_Multinomial, SVI_MFM_Multinomial,
    )

    out = dict(seed_idx=idx + 1, seed=seed, K_true=K_true)
    qks = {}
    elbo_histories = {}
    for key, (kind, fn) in builders.items():
        mt0 = time.perf_counter()
        m = _fit_svi_model(fn, kind, fit_kw, cfg)
        dt = time.perf_counter() - mt0
        if elbo_every > 0:
            eh = extract_elbo_history(m)
            if eh:
                elbo_histories[key] = eh
        if kind == "MFM":
            kp, km, qkp = _eval_mfm_kplus_pmf(m, Y_te, seed=seed)
            qks[key] = np.asarray(m.pi, dtype=float).tolist()
            qks[f"{key}_qKp"] = qkp
        else:
            kp, km = _eval_kplus(m, kind, Y_te)
        z = m.assign(Y_te)
        out[f"{key}_Kplus"] = float(kp)
        out[f"{key}_mode"] = int(km)
        out[f"{key}_exact"] = int(int(round(kp)) == K_true)
        out[f"{key}_ARI"] = float(adjusted_rand_score(y_te, z))
        out[f"{key}_AMI"] = float(adjusted_mutual_info_score(y_te, z))
        out[f"{key}_NMI"] = float(normalized_mutual_info_score(y_te, z))
        out[f"{key}_PLL"] = float(m.predictive_log_lik(Y_te))
        out[f"{key}_time"] = float(dt)
        del m
        gc.collect()

    if cfg.get("run_baselines", True) and cfg.get("run_fmelbo", True):
        fm_fit_kw = dict(fit_kw, elbo_every=0)
        bnb_lp = _bnb_log_prior(T)
        elbos = np.empty(T, dtype=float)
        best_lp, best_entry, best_r, t_fm = -np.inf, None, None, 0.0
        elbo_idx = (
            None
            if cfg["elbo_size"] is None or cfg["elbo_size"] >= Y_tr.shape[0]
            else np.random.default_rng(seed).choice(Y_tr.shape[0], size=cfg["elbo_size"], replace=False)
        )
        for k in range(1, T + 1):
            mt0 = time.perf_counter()
            mk = FiniteMixtureSVI_Multinomial(Y_tr, T=k, alpha0=1.0 * k, **common).fit(**fm_fit_kw)
            t_fm += time.perf_counter() - mt0
            L_k, _ = mk.elbo(elbo_idx)
            elbos[k - 1] = float(L_k)
            lp_k = float(bnb_lp[k - 1] + L_k)
            if lp_k > best_lp:
                best_lp = lp_k
                kp_e, _ = _eval_kplus(mk, "FMELBO", Y_te)
                z_e = mk.assign(Y_te)
                pll_e = float(mk.predictive_log_lik(Y_te))
                lr_e = mk._log_rho(Y_te)
                best_r = np.exp(lr_e - logsumexp(lr_e, axis=1, keepdims=True))
                best_entry = (
                    int(k),
                    float(kp_e),
                    adjusted_rand_score(y_te, z_e),
                    adjusted_mutual_info_score(y_te, z_e),
                    normalized_mutual_info_score(y_te, z_e),
                    pll_e,
                )
            del mk
            gc.collect()
        log_post = bnb_lp + elbos
        qks["FMELBO"] = np.exp(log_post - logsumexp(log_post)).tolist()
        qks["FMELBO_qKp"] = _kplus_pmf_from_resp(best_r, T, seed=seed)
        k_hat, kp_e, ari_e, ami_e, nmi_e, pll_e = best_entry
        out["FMELBO_Kplus"] = kp_e
        out["FMELBO_mode"] = k_hat
        out["FMELBO_exact"] = int(int(round(kp_e)) == K_true)
        out["FMELBO_ARI"] = float(ari_e)
        out["FMELBO_AMI"] = float(ami_e)
        out["FMELBO_NMI"] = float(nmi_e)
        out["FMELBO_PLL"] = float(pll_e)
        out["FMELBO_time"] = float(t_fm)
    elif cfg.get("run_baselines", True):
        _empty_fmelbo_fields(out)

    out["time_s"] = time.perf_counter() - t0
    return out, qks, elbo_histories


def _preprocess_cifar_vmf(X_tr: np.ndarray, X_te: np.ndarray, preprocess: str) -> tuple[np.ndarray, np.ndarray]:
    """Apply zero-leakage preprocessing ('raw' or 'center') followed by L2 normalization."""
    if preprocess == "raw":
        return X_tr, X_te
    if preprocess == "center":
        tr64 = np.asarray(X_tr, dtype=np.float64)
        te64 = np.asarray(X_te, dtype=np.float64)
        mu_tr = tr64.mean(axis=0)
        tr64 = tr64 - mu_tr[None, :]
        te64 = te64 - mu_tr[None, :]
        tr64 /= np.maximum(np.linalg.norm(tr64, axis=1, keepdims=True), 1e-12)
        te64 /= np.maximum(np.linalg.norm(te64, axis=1, keepdims=True), 1e-12)
        return tr64.astype(np.float32), te64.astype(np.float32)
    raise ValueError(f"Unknown vMF preprocess mode {preprocess!r}; expected 'center' or 'raw'.")


def _ensure_dbpedia14_centered_memmaps(chunk_rows: int = 20000) -> tuple[Path, Path]:
    """Compute/load zero-leakage training-mean-centered L2-normalized DBPedia-14 float16 memmaps."""
    base = DATA_DIR / "dbpedia14"
    raw_tr = base / "bge_base_train_cls_f16.npy"
    raw_te = base / "bge_base_test_cls_f16.npy"
    prep_dir = base / "preprocessed"
    tr_p = prep_dir / "bge_train_center_f16.npy"
    te_p = prep_dir / "bge_test_center_f16.npy"
    if tr_p.exists() and te_p.exists():
        return tr_p, te_p

    prep_dir.mkdir(parents=True, exist_ok=True)
    X_tr = np.load(raw_tr, mmap_mode="r")
    n_tr, dim = X_tr.shape
    sum_vec = np.zeros(dim, dtype=np.float64)
    for lo in range(0, n_tr, chunk_rows):
        hi = min(n_tr, lo + chunk_rows)
        sum_vec += np.asarray(X_tr[lo:hi], dtype=np.float64).sum(axis=0)
    mu_tr = sum_vec / float(n_tr)
    del X_tr

    for src_path, dst_path in ((raw_tr, tr_p), (raw_te, te_p)):
        src = np.load(src_path, mmap_mode="r")
        n, d_dim = src.shape
        tmp_path = dst_path.with_suffix(".tmp.npy")
        dst = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.float16, shape=(n, d_dim))
        for lo in range(0, n, chunk_rows):
            hi = min(n, lo + chunk_rows)
            xc = np.asarray(src[lo:hi], dtype=np.float64) - mu_tr[None, :]
            xc /= np.maximum(np.linalg.norm(xc, axis=1, keepdims=True), 1e-12)
            dst[lo:hi] = xc.astype(np.float16)
        dst.flush()
        del dst, src
        gc.collect()
        os.replace(tmp_path, dst_path)
    return tr_p, te_p


def _cifar10_vmf_one_seed(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "6"
    idx, seed, cfg = args_tuple
    t0 = time.perf_counter()

    d = np.load(DATA_DIR / "cifar_dinov2" / "cifar10_dinov2_cls.npz", allow_pickle=False)
    X_tr, X_te, y_te = d["X_tr"], d["X_te"], d["y_te"]
    d.close()
    X_tr, X_te = _preprocess_cifar_vmf(X_tr, X_te, str(cfg.get("preprocess", "center")))

    T = cfg["T"]
    K_true = cfg["K_true"]
    a0, b0 = cfg["a0"], cfg["b0"]
    elbo_every = int(cfg.get("elbo_every", 0))
    common = dict(
        init=cfg["init"],
        init_size=cfg["init_size"],
        kappa=float(cfg["kappa"]),
        learn_shared_kappa=bool(cfg.get("learn_shared_kappa", False)),
        normalize_input=True,
        random_state=seed,
    )
    fit_kw = dict(
        n_iter=cfg["n_iter"],
        batch_size=cfg["batch_size"],
        tau0=cfg["tau0"],
        kappa0=cfg["kappa0"],
        elbo_every=elbo_every,
        elbo_size=cfg["elbo_size"],
        n_restarts=cfg["restarts"],
        verbose=False,
    )

    builders = _build_svi_models(
        cfg, X_tr, T, a0, b0, common,
        DPMixtureSVI_vMF, FiniteMixtureSVI_vMF,
        TiedMFM_vMF, SVI_MFM_vMF,
    )

    out = dict(seed_idx=idx + 1, seed=seed, K_true=K_true)
    qks = {}
    elbo_histories = {}
    for key, (kind, fn) in builders.items():
        mt0 = time.perf_counter()
        m = _fit_svi_model(fn, kind, fit_kw, cfg)
        dt = time.perf_counter() - mt0
        if elbo_every > 0:
            eh = extract_elbo_history(m)
            if eh:
                elbo_histories[key] = eh
        if kind == "MFM":
            kp, km, qkp = _eval_mfm_kplus_pmf(m, X_te, seed=seed)
            qks[key] = np.asarray(m.pi, dtype=float).tolist()
            qks[f"{key}_qKp"] = qkp
        else:
            kp, km = _eval_kplus(m, kind, X_te)
        z = m.assign(X_te)
        out[f"{key}_Kplus"] = float(kp)
        out[f"{key}_mode"] = int(km)
        out[f"{key}_exact"] = int(int(round(kp)) == K_true)
        out[f"{key}_ARI"] = float(adjusted_rand_score(y_te, z))
        out[f"{key}_AMI"] = float(adjusted_mutual_info_score(y_te, z))
        out[f"{key}_NMI"] = float(normalized_mutual_info_score(y_te, z))
        out[f"{key}_PLL"] = float(m.predictive_log_lik(X_te))
        out[f"{key}_time"] = float(dt)
        if cfg.get("learn_shared_kappa", False):
            out[f"{key}_kappa_hat"] = float(m.kappa_hat[0])
        del m
        gc.collect()

    if cfg.get("run_baselines", True) and cfg.get("run_fmelbo", False):
        fm_fit_kw = dict(fit_kw, elbo_every=0)
        bnb_lp = _bnb_log_prior(T)
        elbos = np.empty(T, dtype=float)
        best_lp, best_entry, best_r, t_fm = -np.inf, None, None, 0.0
        elbo_idx = np.random.default_rng(seed).choice(len(X_tr), size=min(cfg["elbo_size"], len(X_tr)), replace=False)
        for k in range(1, T + 1):
            mt0 = time.perf_counter()
            mk = FiniteMixtureSVI_vMF(
                X_tr, T=k, alpha0=1.0 * k,
                init=cfg["init"], init_size=min(cfg["init_size"], len(X_tr)),
                kappa=float(cfg["kappa"]),
                learn_shared_kappa=bool(cfg.get("learn_shared_kappa", False)),
                normalize_input=True, random_state=seed,
            ).fit(**fm_fit_kw)
            t_fm += time.perf_counter() - mt0
            L_k, _ = mk.elbo(elbo_idx)
            elbos[k - 1] = float(L_k)
            lp_k = float(bnb_lp[k - 1] + L_k)
            if lp_k > best_lp:
                best_lp = lp_k
                kp_e, _ = _eval_kplus(mk, "FMELBO", X_te)
                z_e = mk.assign(X_te)
                pll_e = float(mk.predictive_log_lik(X_te))
                lr_e = mk._log_rho(X_te)
                best_r = np.exp(lr_e - logsumexp(lr_e, axis=1, keepdims=True))
                best_entry = (
                    int(k),
                    float(kp_e),
                    adjusted_rand_score(y_te, z_e),
                    adjusted_mutual_info_score(y_te, z_e),
                    normalized_mutual_info_score(y_te, z_e),
                    pll_e,
                )
            del mk
            gc.collect()
        log_post = bnb_lp + elbos
        qks["FMELBO"] = np.exp(log_post - logsumexp(log_post)).tolist()
        qks["FMELBO_qKp"] = _kplus_pmf_from_resp(best_r, T, seed=seed)
        k_hat, kp_e, ari_e, ami_e, nmi_e, pll_e = best_entry
        out["FMELBO_Kplus"] = kp_e
        out["FMELBO_mode"] = k_hat
        out["FMELBO_exact"] = int(int(round(kp_e)) == K_true)
        out["FMELBO_ARI"] = float(ari_e)
        out["FMELBO_AMI"] = float(ami_e)
        out["FMELBO_NMI"] = float(nmi_e)
        out["FMELBO_PLL"] = float(pll_e)
        out["FMELBO_time"] = float(t_fm)
    elif cfg.get("run_baselines", True):
        _empty_fmelbo_fields(out)

    out["time_s"] = time.perf_counter() - t0
    return out, qks, elbo_histories


def _dbpedia14_vmf_one_seed(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "4"
    idx, seed, cfg = args_tuple
    t0 = time.perf_counter()

    preprocess = str(cfg.get("preprocess", "center"))
    if preprocess == "center":
        tr_path, te_path = _ensure_dbpedia14_centered_memmaps()
    elif preprocess == "raw":
        tr_path = DATA_DIR / "dbpedia14" / "bge_base_train_cls_f16.npy"
        te_path = DATA_DIR / "dbpedia14" / "bge_base_test_cls_f16.npy"
    else:
        raise ValueError(f"Unknown vMF preprocess mode {preprocess!r}; expected 'center' or 'raw'.")

    db_tr = np.load(tr_path, mmap_mode="r")
    db_te = np.load(te_path, mmap_mode="r")
    y_db = np.load(DATA_DIR / "dbpedia14" / "y_test.npy")
    sub_idx = _stratified_subset(y_db, 10000, seed=42)
    db_te_10k = np.asarray(db_te[sub_idx], dtype=np.float32)

    T = cfg["T"]
    K_true = cfg["K_true"]
    a0, b0 = cfg["a0"], cfg["b0"]
    elbo_every = int(cfg.get("elbo_every", 0))
    common = dict(
        init=cfg["init"],
        init_size=cfg["init_size"],
        kappa=float(cfg["kappa"]),
        learn_shared_kappa=bool(cfg.get("learn_shared_kappa", False)),
        normalize_input=True,
        random_state=seed,
    )
    fit_kw = dict(
        n_iter=cfg["n_iter"],
        batch_size=cfg["batch_size"],
        tau0=cfg["tau0"],
        kappa0=cfg["kappa0"],
        elbo_every=elbo_every,
        elbo_size=cfg["elbo_size"],
        n_restarts=cfg["restarts"],
        verbose=False,
    )

    builders = _build_svi_models(
        cfg, db_tr, T, a0, b0, common,
        DPMixtureSVI_vMF, FiniteMixtureSVI_vMF,
        TiedMFM_vMF, SVI_MFM_vMF,
    )

    out = dict(seed_idx=idx + 1, seed=seed, K_true=K_true)
    qks = {}
    elbo_histories = {}
    for key, (kind, fn) in builders.items():
        mt0 = time.perf_counter()
        m = _fit_svi_model(fn, kind, fit_kw, cfg)
        dt = time.perf_counter() - mt0
        if elbo_every > 0:
            eh = extract_elbo_history(m)
            if eh:
                elbo_histories[key] = eh
        if kind == "MFM":
            kp, km, qkp = _eval_mfm_kplus_pmf(m, db_te_10k, seed=seed)
            qks[key] = np.asarray(m.pi, dtype=float).tolist()
            qks[f"{key}_qKp"] = qkp
        else:
            kp, km = _eval_kplus(m, kind, db_te_10k)
        z = _chunked_assign(m, db_te, chunk_size=10000)
        out[f"{key}_Kplus"] = float(kp)
        out[f"{key}_mode"] = int(km)
        out[f"{key}_exact"] = int(int(round(kp)) == K_true)
        out[f"{key}_ARI"] = float(adjusted_rand_score(y_db, z))
        out[f"{key}_AMI"] = float(adjusted_mutual_info_score(y_db, z))
        out[f"{key}_NMI"] = float(normalized_mutual_info_score(y_db, z))
        out[f"{key}_PLL"] = float(m.predictive_log_lik(db_te_10k))
        out[f"{key}_time"] = float(dt)
        if cfg.get("learn_shared_kappa", False):
            out[f"{key}_kappa_hat"] = float(m.kappa_hat[0])
        del m
        gc.collect()

    if cfg.get("run_baselines", True) and cfg.get("run_fmelbo", False):
        fm_fit_kw = dict(fit_kw, elbo_every=0)
        bnb_lp = _bnb_log_prior(T)
        elbos = np.empty(T, dtype=float)
        best_lp, best_entry, best_r, t_fm = -np.inf, None, None, 0.0
        elbo_idx = np.random.default_rng(seed).choice(len(db_tr), size=min(50000, len(db_tr)), replace=False)
        for k in range(1, T + 1):
            mt0 = time.perf_counter()
            mk = FiniteMixtureSVI_vMF(
                db_tr, T=k, alpha0=1.0 * k,
                init=cfg["init"], init_size=min(cfg["init_size"], len(db_tr)),
                kappa=float(cfg["kappa"]),
                learn_shared_kappa=bool(cfg.get("learn_shared_kappa", False)),
                normalize_input=True, random_state=seed,
            ).fit(**fm_fit_kw)
            t_fm += time.perf_counter() - mt0
            L_k, _ = mk.elbo(elbo_idx)
            elbos[k - 1] = float(L_k)
            lp_k = float(bnb_lp[k - 1] + L_k)
            if lp_k > best_lp:
                best_lp = lp_k
                kp_e, _ = _eval_kplus(mk, "FMELBO", db_te_10k)
                z_e = _chunked_assign(mk, db_te, chunk_size=10000)
                pll_e = float(mk.predictive_log_lik(db_te_10k))
                lr_e = mk._log_rho(db_te_10k)
                best_r = np.exp(lr_e - logsumexp(lr_e, axis=1, keepdims=True))
                best_entry = (
                    int(k),
                    float(kp_e),
                    adjusted_rand_score(y_db, z_e),
                    adjusted_mutual_info_score(y_db, z_e),
                    normalized_mutual_info_score(y_db, z_e),
                    pll_e,
                )
            del mk
            gc.collect()
        log_post = bnb_lp + elbos
        qks["FMELBO"] = np.exp(log_post - logsumexp(log_post)).tolist()
        qks["FMELBO_qKp"] = _kplus_pmf_from_resp(best_r, T, seed=seed)
        k_hat, kp_e, ari_e, ami_e, nmi_e, pll_e = best_entry
        out["FMELBO_Kplus"] = kp_e
        out["FMELBO_mode"] = k_hat
        out["FMELBO_exact"] = int(int(round(kp_e)) == K_true)
        out["FMELBO_ARI"] = float(ari_e)
        out["FMELBO_AMI"] = float(ami_e)
        out["FMELBO_NMI"] = float(nmi_e)
        out["FMELBO_PLL"] = float(pll_e)
        out["FMELBO_time"] = float(t_fm)
    elif cfg.get("run_baselines", True):
        _empty_fmelbo_fields(out)

    out["time_s"] = time.perf_counter() - t0
    return out, qks, elbo_histories


# =====================================================================
# Benchmark runners
# =====================================================================
def _aggregate_qK(qk_list, T_val):
    mean_qK = {}
    if not qk_list:
        return mean_qK
    for k in ("MFM", "MFM_tied", "MFM_untied", "FMELBO"):
        if all(k in q and q[k] is not None for q in qk_list):
            arr = np.array([q[k][:T_val] for q in qk_list], dtype=float)
            mean_qK[k] = arr.mean(axis=0).tolist()
    return mean_qK


def _aggregate_qKp(qk_list, T_val):
    mean_qKp = {}
    if not qk_list:
        return mean_qKp
    for src_k, dst_k in (
        ("MFM_qKp", "MFM"),
        ("MFM_tied_qKp", "MFM_tied"),
        ("MFM_untied_qKp", "MFM_untied"),
        ("FMELBO_qKp", "FMELBO"),
    ):
        if all(src_k in q and q[src_k] is not None for q in qk_list):
            arr = np.array([_pad_pmf(q[src_k], T_val) for q in qk_list], dtype=float)
            mean_qKp[dst_k] = arr.mean(axis=0).tolist()
    return mean_qKp


def _apply_overrides(cfg: dict, cfg_overrides: dict | None) -> dict:
    if not cfg_overrides:
        return cfg
    for k, v in cfg_overrides.items():
        if v is not None:
            cfg[k] = v
    return cfg


def _format_fmelbo_line(row: dict) -> str:
    if "FMELBO_Kplus" not in row:
        return ""
    kp = row.get("FMELBO_Kplus", float("nan"))
    if pd.isna(kp):
        return " | FMELBO omitted"
    return f" | FMELBO K+={kp:.2f} ARI={row['FMELBO_ARI']:.3f}"


def _format_svi_seed_line(row: dict, show_ami: bool = False, show_khat: bool = False) -> str:
    parts = []
    for m in ("MFM", "MFM_tied", "MFM_untied", "DP", "SFM01"):
        kp_k = f"{m}_Kplus"
        if kp_k not in row or pd.isna(row[kp_k]):
            continue
        seg = f"{m} K+={row[kp_k]:.2f} ARI={row[f'{m}_ARI']:.3f}"
        if show_ami and m in ("MFM", "MFM_tied", "MFM_untied") and f"{m}_AMI" in row:
            seg += f" AMI={row[f'{m}_AMI']:.3f}"
        if show_khat and f"{m}_kappa_hat" in row:
            seg += f" khat={row[f'{m}_kappa_hat']:.1f}"
        parts.append(seg)
    return " | ".join(parts) + _format_fmelbo_line(row)


def _mfm_mode_tag(cfg: dict) -> str:
    mode = cfg.get("mfm_mode", "tied")
    tag = "tied+untied" if mode == "both" else mode
    if not cfg.get("run_baselines", True):
        tag += ", MFM ablation"
    return tag


def _pack_svi_benchmark(cfg: dict, rows: list, qk_list: list, elbo_items: list) -> dict:
    rows.sort(key=lambda r: r["seed_idx"])
    res = dict(
        config=cfg,
        rows=rows,
        mean_qK=_aggregate_qK(qk_list, cfg["T"]),
        mean_qKp=_aggregate_qKp(qk_list, cfg["T"]),
    )
    if any(eh for _, eh in elbo_items):
        elbo_items.sort(key=lambda item: item[0])
        res["elbo_histories"] = [eh for _, eh in elbo_items]
    return res


def run_cifar10_benchmark(n_seeds, workers, cfg_overrides=None):
    cfg = _apply_overrides(
        dict(
            p=16, K_true=10, sF=48.0, T=40, a0=1.0, b0=0.3,
            init="random", init_size=4000, restarts=20,
            n_iter=250, batch_size=1024, elbo_every=0, elbo_size=10000, tau0=2.0, kappa0=0.55,
            run_fmelbo=True,
        ),
        cfg_overrides,
    )
    seeds = list(range(42, 42 + n_seeds))
    tasks = [(i, s, cfg) for i, s in enumerate(seeds)]
    rows, qk_list, elbo_items = [], [], []
    print(f"\n[PCA16] CIFAR-10-DINOv2 (50k/10k, p=16, K_true=10, {_mfm_mode_tag(cfg)}, {n_seeds} seeds, workers={workers}) ...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_cifar10_one_seed, t) for t in tasks]):
            row, qks, ehs = fut.result()
            rows.append(row)
            qk_list.append(qks)
            elbo_items.append((int(row["seed_idx"]), ehs))
            print(f"  seed {row['seed_idx']:2d}/{n_seeds} ({row['time_s']:.0f}s): "
                  f"{_format_svi_seed_line(row)}", flush=True)
    return _pack_svi_benchmark(cfg, rows, qk_list, elbo_items)


def run_pendigits_benchmark(n_seeds, workers, cfg_overrides=None):
    cfg = _apply_overrides(
        dict(
            pca=10, K_true=10, sF=20.0, T=35, held=150, a0=1.0, b0=0.3,
            init="random", restarts=20, n_iter=300, batch_size=256,
            elbo_every=0, elbo_size=None, tau0=2.0, kappa0=0.55,
            run_fmelbo=True,
        ),
        cfg_overrides,
    )
    tasks = [(i, i, cfg) for i in range(n_seeds)]
    rows, qk_list, elbo_items = [], [], []
    print(f"\n[PCA10] UCI Pendigits (PCA=10, K_true=10, {_mfm_mode_tag(cfg)}, {n_seeds} seeds, workers={workers}) ...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_pendigits_one_seed, t) for t in tasks]):
            row, qks, ehs = fut.result()
            rows.append(row)
            qk_list.append(qks)
            elbo_items.append((int(row["seed_idx"]), ehs))
            print(f"  seed {row['seed_idx']:2d}/{n_seeds} ({row['time_s']:.0f}s): "
                  f"{_format_svi_seed_line(row)}", flush=True)
    return _pack_svi_benchmark(cfg, rows, qk_list, elbo_items)


def run_dbpedia14_benchmark(n_seeds, workers, cfg_overrides=None):
    cfg = _apply_overrides(
        dict(
            p=20, K_true=14, sF=72.0, T=50, a0=1.0, b0=0.3,
            init="random", init_size=5000, restarts=20,
            n_iter=250, batch_size=1024, elbo_every=0, elbo_size=15000, tau0=2.0, kappa0=0.55,
            run_fmelbo=True,
        ),
        cfg_overrides,
    )
    eff_workers = min(int(workers), 5)
    seeds = list(range(42, 42 + n_seeds))
    tasks = [(i, s, cfg) for i, s in enumerate(seeds)]
    rows, qk_list, elbo_items = [], [], []
    print(f"\n[PCA20] DBPedia-14-BGE (560k/70k, p=20, K_true=14, {_mfm_mode_tag(cfg)}, {n_seeds} seeds, workers={eff_workers}) ...", flush=True)
    with ProcessPoolExecutor(max_workers=eff_workers) as ex:
        for fut in as_completed([ex.submit(_dbpedia14_one_seed, t) for t in tasks]):
            row, qks, ehs = fut.result()
            rows.append(row)
            qk_list.append(qks)
            elbo_items.append((int(row["seed_idx"]), ehs))
            print(f"  seed {row['seed_idx']:2d}/{n_seeds} ({row['time_s']:.0f}s): "
                  f"{_format_svi_seed_line(row)}", flush=True)
    return _pack_svi_benchmark(cfg, rows, qk_list, elbo_items)


def run_ng20_benchmark(n_seeds, workers, cfg_overrides=None):
    cfg = _apply_overrides(
        dict(
            vocab=2000, K_true=20, T=60, a0=1.0, b0=0.3, a_dir0=1.0,
            init="random", init_size=4000, restarts=20,
            n_iter=400, batch_size=512, elbo_every=0, elbo_size=None, tau0=2.0, kappa0=0.55,
            run_fmelbo=False,
        ),
        cfg_overrides,
    )
    seeds = list(range(42, 42 + n_seeds))
    tasks = [(i, s, cfg) for i, s in enumerate(seeds)]
    rows, qk_list, elbo_items = [], [], []
    print(f"\n[Dir-Mult] 20 Newsgroups (CSR V={cfg['vocab']}, K_true=20, {_mfm_mode_tag(cfg)}, {n_seeds} seeds, workers={workers}) ...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_ng20_one_seed, t) for t in tasks]):
            row, qks, ehs = fut.result()
            rows.append(row)
            qk_list.append(qks)
            elbo_items.append((int(row["seed_idx"]), ehs))
            print(f"  seed {row['seed_idx']:2d}/{n_seeds} ({row['time_s']:.0f}s): "
                  f"{_format_svi_seed_line(row, show_ami=True)}", flush=True)
    return _pack_svi_benchmark(cfg, rows, qk_list, elbo_items)


def run_zhengmix8eq_benchmark(n_seeds, workers, cfg_overrides=None):
    cfg = _apply_overrides(
        dict(
            V=1000, count_mode="median_norm", a_dir0=0.1, K_true=8, T=25, a0=1.0, b0=0.3,
            init="random", init_size=2000, restarts=20,
            n_iter=200, batch_size=256, elbo_every=0, elbo_size=None, tau0=2.0, kappa0=0.55,
            run_fmelbo=True,
        ),
        cfg_overrides,
    )
    seeds = list(range(42, 42 + n_seeds))
    tasks = [(i, s, cfg) for i, s in enumerate(seeds)]
    rows, qk_list, elbo_items = [], [], []
    print(
        f"\n[Dir-Mult] Zhengmix8eq (CSR V={cfg['V']}, mode={cfg['count_mode']}, "
        f"a_dir0={cfg['a_dir0']:g}, K_true=8, {_mfm_mode_tag(cfg)}, {n_seeds} seeds, workers={workers}) ...",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_zhengmix8eq_one_seed, t) for t in tasks]):
            row, qks, ehs = fut.result()
            rows.append(row)
            qk_list.append(qks)
            elbo_items.append((int(row["seed_idx"]), ehs))
            print(f"  seed {row['seed_idx']:2d}/{n_seeds} ({row['time_s']:.0f}s): "
                  f"{_format_svi_seed_line(row, show_ami=True)}", flush=True)
    return _pack_svi_benchmark(cfg, rows, qk_list, elbo_items)


def run_cifar10_vmf_benchmark(n_seeds, workers, kappa=12.0, preprocess="center", cfg_overrides=None):
    cfg = _apply_overrides(
        dict(
            p=768, K_true=10, kappa=float(kappa), learn_shared_kappa=False, preprocess=str(preprocess), T=40, a0=1.0, b0=0.3,
            init="random", init_size=4000, restarts=20,
            n_iter=150, batch_size=1024, elbo_every=0, elbo_size=10000, tau0=2.0, kappa0=0.55,
            run_fmelbo=False,
        ),
        cfg_overrides,
    )
    seeds = list(range(42, 42 + n_seeds))
    tasks = [(i, s, cfg) for i, s in enumerate(seeds)]
    rows, qk_list, elbo_items = [], [], []
    print(
        f"\n[vMF-768] CIFAR-10-DINOv2 (50k/10k, p=768, preprocess={cfg['preprocess']}, "
        f"kappa={cfg['kappa']:g}, learn_shared_kappa={cfg['learn_shared_kappa']}, "
        f"K_true=10, {_mfm_mode_tag(cfg)}, {n_seeds} seeds, workers={workers}) ...",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(_cifar10_vmf_one_seed, t) for t in tasks]):
            row, qks, ehs = fut.result()
            rows.append(row)
            qk_list.append(qks)
            elbo_items.append((int(row["seed_idx"]), ehs))
            print(f"  seed {row['seed_idx']:2d}/{n_seeds} ({row['time_s']:.0f}s): "
                  f"{_format_svi_seed_line(row, show_ami=True, show_khat=True)}", flush=True)
    return _pack_svi_benchmark(cfg, rows, qk_list, elbo_items)


def run_dbpedia14_vmf_benchmark(n_seeds, workers, kappa=12.0, preprocess="center", cfg_overrides=None):
    cfg = _apply_overrides(
        dict(
            p=768, K_true=14, kappa=float(kappa), learn_shared_kappa=False, preprocess=str(preprocess), T=50, a0=1.0, b0=0.3,
            init="random", init_size=5000, restarts=20,
            n_iter=150, batch_size=1024, elbo_every=0, elbo_size=15000, tau0=2.0, kappa0=0.55,
            run_fmelbo=False,
        ),
        cfg_overrides,
    )
    if cfg["preprocess"] == "center":
        _ensure_dbpedia14_centered_memmaps()
    eff_workers = min(int(workers), 5)
    seeds = list(range(42, 42 + n_seeds))
    tasks = [(i, s, cfg) for i, s in enumerate(seeds)]
    rows, qk_list, elbo_items = [], [], []
    print(
        f"\n[vMF-768] DBPedia-14-BGE (560k/70k, p=768, preprocess={cfg['preprocess']}, "
        f"kappa={cfg['kappa']:g}, learn_shared_kappa={cfg['learn_shared_kappa']}, "
        f"K_true=14, {_mfm_mode_tag(cfg)}, {n_seeds} seeds, workers={eff_workers}) ...",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=eff_workers) as ex:
        for fut in as_completed([ex.submit(_dbpedia14_vmf_one_seed, t) for t in tasks]):
            row, qks, ehs = fut.result()
            rows.append(row)
            qk_list.append(qks)
            elbo_items.append((int(row["seed_idx"]), ehs))
            print(f"  seed {row['seed_idx']:2d}/{n_seeds} ({row['time_s']:.0f}s): "
                  f"{_format_svi_seed_line(row, show_ami=True, show_khat=True)}", flush=True)
    return _pack_svi_benchmark(cfg, rows, qk_list, elbo_items)


# =====================================================================
# Cached 10-seed archive importer
# =====================================================================
def _pivot_vmf_seed_payloads(seed_dir: Path, p_dim: int, default_cfg: dict) -> dict | None:
    files = sorted(seed_dir.glob("seed_*.json"))
    if not files:
        return None
    payloads = [json.loads(fp.read_text(encoding="utf-8")) for fp in files]
    payloads.sort(key=lambda d: int(d["seed"]))
    wide_rows = []
    qks = []
    qkps = []
    for idx, p in enumerate(payloads):
        row = dict(seed_idx=idx + 1, seed=int(p["seed"]), K_true=int(p["rows"][0]["K_true"]))
        total_t = 0.0
        for rec in p["rows"]:
            m = rec["method"]
            row[f"{m}_Kplus"] = float(rec["E_K_plus"])
            row[f"{m}_mode"] = int(rec["mode"])
            row[f"{m}_exact"] = int(rec["exact"])
            row[f"{m}_ARI"] = float(rec["ARI"])
            row[f"{m}_AMI"] = float(rec["AMI"])
            row[f"{m}_NMI"] = float(rec["NMI"])
            row[f"{m}_PLL"] = float(rec["PLL"])
            row[f"{m}_time"] = float(rec["time_s"])
            total_t += float(rec["time_s"])
        _empty_fmelbo_fields(row)
        row["time_s"] = total_t
        wide_rows.append(row)
        if p.get("qK_mfm") is not None:
            qks.append(p["qK_mfm"])
        if p.get("qKp_mfm") is not None:
            qkps.append(p["qKp_mfm"])
    cfg = dict(default_cfg)
    cfg["p"] = p_dim
    cfg["kappa"] = float(payloads[0]["kappa"])
    mean_qK = {"MFM": np.mean(np.asarray(qks, dtype=float), axis=0).tolist()} if qks else {}
    mean_qKp = {"MFM": np.mean(np.asarray(qkps, dtype=float), axis=0).tolist()} if qkps else {}
    return dict(config=cfg, rows=wide_rows, mean_qK=mean_qK, mean_qKp=mean_qKp)


def import_cached_benchmarks(archive: dict, out_dir: Path, cifar_kappa: float, dbpedia_kappa: float) -> list[str]:
    imported = []

    ng_path = OUTPUTS_DIR / "newsgroups20" / "ng20_V2000_a1p0_results.json"
    if ng_path.exists():
        ng = json.loads(ng_path.read_text(encoding="utf-8"))
        norm_rows = []
        for r in ng["rows"]:
            rc = dict(r)
            for m in ("MFM", "DP", "SFM01", "SFM1"):
                if f"{m}_pll" in rc and f"{m}_PLL" not in rc:
                    rc[f"{m}_PLL"] = rc.pop(f"{m}_pll")
            if "FMELBO_Kplus" not in rc:
                _empty_fmelbo_fields(rc)
            norm_rows.append(rc)
        mean_qK = {}
        mean_qKp = {}
        if "mean_pmfs" in ng and "MFM_qK" in ng["mean_pmfs"]:
            mean_qK["MFM"] = list(ng["mean_pmfs"]["MFM_qK"])
        if "mean_pmfs" in ng and "MFM" in ng["mean_pmfs"]:
            mean_qKp["MFM"] = list(ng["mean_pmfs"]["MFM"])
        ng_cfg = dict(ng.get("config", {}))
        ng_cfg.setdefault("K_true", 20)
        ng_cfg["run_fmelbo"] = not ng_cfg.get("skip_fmelbo", True)
        archive["ng20"] = dict(config=ng_cfg, rows=norm_rows, mean_qK=mean_qK, mean_qKp=mean_qKp)
        imported.append(f"ng20 ({len(norm_rows)} seeds from {ng_path.name})")

    c_dir = out_dir / f"cifar10_vmf768_k{cifar_kappa:g}"
    c_entry = _pivot_vmf_seed_payloads(
        c_dir,
        768,
        dict(
            K_true=10, T=40, a0=1.0, b0=0.3,
            init="random", init_size=4000, restarts=20,
            n_iter=250, batch_size=1024, elbo_size=10000, tau0=2.0, kappa0=0.55,
            run_fmelbo=False,
        ),
    )
    if c_entry is not None:
        archive["cifar10_vmf"] = c_entry
        imported.append(f"cifar10_vmf ({len(c_entry['rows'])} seeds from {c_dir.name})")

    d_dir = out_dir / f"dbpedia14_vmf768_k{dbpedia_kappa:g}"
    d_entry = _pivot_vmf_seed_payloads(
        d_dir,
        768,
        dict(
            K_true=14, T=50, a0=1.0, b0=0.3,
            init="random", init_size=5000, restarts=20,
            n_iter=250, batch_size=1024, elbo_size=15000, tau0=2.0, kappa0=0.55,
            run_fmelbo=False,
        ),
    )
    if d_entry is not None:
        archive["dbpedia14_vmf"] = d_entry
        imported.append(f"dbpedia14_vmf ({len(d_entry['rows'])} seeds from {d_dir.name})")

    return imported


# =====================================================================
# CLI
# =====================================================================
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=list(SUITES.keys()), default="new",
                    help="benchmark preset (default: new = cifar10_vmf pendigits dbpedia14_vmf zhengmix8eq; "
                         "use 'old' for cifar10 pendigits dbpedia14, 'all' for all 7)")
    ap.add_argument("--benchmarks", nargs="+", choices=list(ALL_BENCHMARKS), default=None,
                    help="explicit list of benchmarks to run/export (overrides --suite)")
    ap.add_argument("--seeds", type=int, default=10,
                    help="number of seeds per benchmark (default: 10)")
    ap.add_argument("--workers", type=int, default=5,
                    help="parallel worker processes across seeds (default: 6)")
    ap.add_argument("--cifar-kappa", type=float, default=12.0,
                    help="vMF concentration kappa for cifar10_vmf (default: 12.0)")
    ap.add_argument("--dbpedia-kappa", type=float, default=12.0,
                    help="vMF concentration kappa for dbpedia14_vmf (default: 12.0)")
    ap.add_argument("--vmf-preprocess", choices=["center", "raw"], default="center",
                    help="preprocessing for cifar10_vmf and dbpedia14_vmf (default: center)")
    ap.add_argument("--learn_kappa", action="store_true",
                    help="enable shared vMF concentration learning (learn_shared_kappa=True) on vMF benchmarks")
    ap.add_argument("--skip-fmelbo", action="store_true",
                    help="skip FM-ELBO sweep on legacy PCA-Gaussian benchmarks")
    ap.add_argument("--with-new-fmelbo", action="store_true",
                    help="also run FM-ELBO sweep on ng20 / cifar10_vmf / dbpedia14_vmf")
    ap.add_argument("--mfm-variant", choices=["tied", "untied"], default="tied",
                    help="MFM Dirichlet variant when running a single variant (default: tied)")
    ap.add_argument("--both-mfm-variants", action="store_true",
                    help="run both tied (shared-Dirichlet) and untied (separate-Dirichlet) MFM variants alongside all methods")
    ap.add_argument("--mfm-ablation", action="store_true",
                    help="run ONLY tied and untied MFM variants as an ablation and save output to the ablation directory")
    ap.add_argument("--import-cached", action="store_true",
                    help="import existing 10-seed ng20, cifar10_vmf, and dbpedia14_vmf JSONs into all_results.json")
    ap.add_argument("--out-dir", default=None,
                    help="output directory for Data/*.dat, Data/*.csv, and *.tex figures "
                         "(default: outputs/svi_benchmarks, or outputs/ablations/svi_tied_vs_untied with --mfm-ablation)")
    ap.add_argument("--regen-latex", action="store_true",
                    help="regenerate .dat/.csv/.tex from existing all_results.json without refitting")
    ap.add_argument("--n-iter-override", type=int, default=None,
                    help="override n_iter across selected benchmarks (useful for smoke tests)")
    ap.add_argument("--restarts-override", type=int, default=None,
                    help="override n_restarts across selected benchmarks (useful for smoke tests)")
    ap.add_argument("--qk-warmup", type=int, default=None,
                    help="optional q(K) warmup iterations for tied and untied MFM-SVI (default: model default 3)")
    ap.add_argument("--track-elbo", action="store_true",
                    help="enable per-iteration ELBO trace tracking (defaults to every 10 iterations unless --elbo-every is set)")
    ap.add_argument("--elbo-every", type=int, default=None,
                    help="evaluate and save SVI ELBO trace every N iterations (implies tracking when > 0; 0 disables)")
    ap.add_argument("--elbo-size", type=int, default=None,
                    help="optional subsample size for SVI ELBO evaluation (default: per-benchmark setting)")
    return ap.parse_args()


def main():
    args = parse_args()
    selected = list(args.benchmarks) if args.benchmarks is not None else list(SUITES[args.suite])
    if args.out_dir is None:
        out_dir = (
            OUTPUTS_DIR / "ablations" / "svi_tied_vs_untied"
            if args.mfm_ablation
            else OUTPUTS_DIR / "svi_benchmarks"
        )
    else:
        out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "all_results.json"

    archive = {}
    if json_path.exists():
        archive = json.loads(json_path.read_text(encoding="utf-8"))

    if args.import_cached:
        imported = import_cached_benchmarks(archive, out_dir, args.cifar_kappa, args.dbpedia_kappa)
        if imported:
            json_path.write_text(json.dumps(archive, indent=2), encoding="utf-8")
            print(f"Imported cached benchmarks into {json_path}: {', '.join(imported)}", flush=True)
        else:
            print("No matching cached benchmark files found to import.", flush=True)

    if not args.regen_latex:
        t_start = time.perf_counter()
        mfm_mode = "both" if (args.both_mfm_variants or args.mfm_ablation) else args.mfm_variant
        run_baselines = not bool(args.mfm_ablation)
        if args.elbo_every is not None:
            elbo_every = max(0, int(args.elbo_every))
        elif args.track_elbo:
            elbo_every = 10
        else:
            elbo_every = 0
        legacy_ov = dict(
            n_iter=args.n_iter_override,
            restarts=args.restarts_override,
            qk_warmup=args.qk_warmup,
            elbo_every=elbo_every,
            elbo_size=args.elbo_size,
            run_fmelbo=(False if (args.skip_fmelbo or args.mfm_ablation) else None),
            mfm_mode=mfm_mode,
            run_baselines=run_baselines,
        )
        new_ov = dict(
            n_iter=args.n_iter_override,
            restarts=args.restarts_override,
            qk_warmup=args.qk_warmup,
            elbo_every=elbo_every,
            elbo_size=args.elbo_size,
            run_fmelbo=(False if args.mfm_ablation else (True if args.with_new_fmelbo else None)),
            mfm_mode=mfm_mode,
            run_baselines=run_baselines,
        )
        vmf_ov = dict(new_ov, learn_shared_kappa=bool(args.learn_kappa))
        if "cifar10" in selected:
            archive["cifar10"] = run_cifar10_benchmark(args.seeds, args.workers, legacy_ov)
        if "pendigits" in selected:
            archive["pendigits"] = run_pendigits_benchmark(args.seeds, args.workers, legacy_ov)
        if "dbpedia14" in selected:
            archive["dbpedia14"] = run_dbpedia14_benchmark(args.seeds, args.workers, legacy_ov)
        if "ng20" in selected:
            archive["ng20"] = run_ng20_benchmark(args.seeds, args.workers, new_ov)
        if "cifar10_vmf" in selected:
            archive["cifar10_vmf"] = run_cifar10_vmf_benchmark(
                args.seeds, args.workers, kappa=args.cifar_kappa, preprocess=args.vmf_preprocess, cfg_overrides=vmf_ov
            )
        if "dbpedia14_vmf" in selected:
            archive["dbpedia14_vmf"] = run_dbpedia14_vmf_benchmark(
                args.seeds, args.workers, kappa=args.dbpedia_kappa, preprocess=args.vmf_preprocess, cfg_overrides=vmf_ov
            )
        if "zhengmix8eq" in selected:
            sc_ov = dict(
                n_iter=args.n_iter_override,
                restarts=args.restarts_override,
                qk_warmup=args.qk_warmup,
                elbo_every=elbo_every,
                elbo_size=args.elbo_size,
                run_fmelbo=(
                    False
                    if (args.skip_fmelbo or args.mfm_ablation)
                    else (True if args.with_new_fmelbo else None)
                ),
                mfm_mode=mfm_mode,
                run_baselines=run_baselines,
            )
            archive["zhengmix8eq"] = run_zhengmix8eq_benchmark(args.seeds, args.workers, sc_ov)
        json_path.write_text(json.dumps(archive, indent=2), encoding="utf-8")
        print(f"\nSaved raw archive to {json_path} (total {time.perf_counter() - t_start:.1f}s)", flush=True)

    export_all_artifacts(archive, out_dir, selected_benchmarks=selected)

    print("\n" + "=" * 95)
    print(f"EXPORTED DATA & LATEX ARTIFACTS ({', '.join(selected)})")
    print("=" * 95)
    sum_csv = out_dir / "Data" / "svi_summary.csv"
    if sum_csv.exists():
        df_sum = pd.read_csv(sum_csv)
        for _, r in df_sum.iterrows():
            parts = [f"{r['benchmark']:<18} (K={int(r['K_true']):2d})"]
            for m in ("MFM", "MFM_tied", "MFM_untied", "DP", "SFM01", "SFM1", "FMELBO"):
                kp_col = f"{m}_Kplus"
                if kp_col in r and pd.notna(r[kp_col]):
                    if m in ("MFM", "MFM_tied", "MFM_untied"):
                        parts.append(
                            f"{m} {r[kp_col]:5.2f}±{r[f'{m}_Kplus_sd']:.2f} ARI={r[f'{m}_ARI']:.3f} ({r[f'{m}_time']:.1f}s)"
                        )
                    elif m == "FMELBO":
                        parts.append(f"FM-ELBO {r[kp_col]:5.2f} ARI={r['FMELBO_ARI']:.3f} ({r['FMELBO_time']:.1f}s)")
                    else:
                        parts.append(f"{m} {r[kp_col]:5.2f} ARI={r[f'{m}_ARI']:.3f}")
            print("  " + " | ".join(parts))
    print(f"\nData files : {(out_dir / 'Data').resolve()}")
    print(f"TeX figures: {out_dir.resolve()}")


if __name__ == "__main__":
    main()

