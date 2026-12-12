#!/usr/bin/env python
"""
Generate MFM q(K) bar-graph figure, 2xN clustering scatter-plot grid, and
Fear 2-class profile figure for the CAVI vs. Telescoping Sampler benchmarks
(LaTeX pgfplots standalone figures + Data/*.dat and Data/*.csv files).

Analogous to `experiments/svi/make_figures.py`.

Outputs under outputs/cavi_benchmarks/:
  Data/mfm_qK_sim4.dat (.csv)
  Data/mfm_qK_thyroid.dat (.csv)
  Data/mfm_qK_fear.dat (.csv)
  Data/scatter_sim4.dat (.csv)
  Data/scatter_thyroid.dat (.csv)
  Data/fear_profiles.dat (.csv)
  fig_mfm_qK_bars.tex
  fig_clustering_scatter_grid.tex
  fig_fear_profiles.tex
  realization_stats.json
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "6")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from dynmfm_vi.baselines import (
    DPMixtureCAVI_GaussianIndep,
    DPMixtureCAVI_StudentTIndep,
    FiniteMixtureCAVI_GaussianIndep,
    FiniteMixtureCAVI_StudentTIndep,
)
from dynmfm_vi.families.categorical import encode_categorical_onehot
from dynmfm_vi.mfm import CAVI_MFM_Categorical
from dynmfm_vi.samplers.r_bridge import find_rscript, run_r_gaussian_ts, run_r_lca_ts, run_r_ts_once
from dynmfm_vi.tied_mfm import (
    CAVI_TiedMFM_Categorical,
    CAVI_TiedMFM_GaussianIndep,
    CAVI_TiedMFM_StudentTIndep,
)
import experiments.cavi.run_benchmarks as racb
from experiments.cavi.export_latex import LATEX_PREAMBLE
from experiments.cavi.run_zoo import _run_zoo_r_ts
from experiments.common import (
    DATA_DIR,
    FEAR_CAT_LABELS,
    OUTPUTS_DIR,
    PI_STERN,
    align_labels,
    build_experiment_config,
    build_indep_G0,
    build_thyroid_cavi_config,
    generate_hetero8,
    generate_sim4_data,
    load_fear_data,
    load_soil_split,
    load_thyroid_data,
    match_profiles_to_stern,
    pad_pmf as _pad_pmf,
    run_categorical_cavi_methods,
    run_gaussian_cavi_methods,
    run_mfm_cavi_once,
    stratified_indices,
    write_dat_and_csv as _write_dat_and_csv,
)


# =====================================================================
# Single-realization runners
# =====================================================================
def run_sim4_realization(N=500, seed=42, n_pts=500, cfg=None, rscript_exe=None, out_dir=None):
    cfg = cfg or {}
    dataset = cfg.get("dataset", "hetero8")
    p = int(cfg.get("p", 4 if dataset == "hetero8" else 2))
    sep_scale = float(cfg.get("sep_scale", 1.0))
    spacing = float(cfg.get("spacing", 5.5))
    T = int(cfg.get("T", 25 if dataset == "hetero8" else 10))
    atom_class = cfg.get("atom_class", "indep" if dataset == "hetero8" else "niw")
    sF = cfg.get("sF", 20.0 if dataset == "hetero8" else None)
    mfm_variant = cfg.get("mfm_variant", "tied" if dataset == "hetero8" else "untied")
    sort_atoms = bool(cfg.get("sort_atoms", True))
    restarts = int(cfg.get("restarts", 5))
    init = cfg.get("init", "kmeans" if dataset == "hetero8" else "kmeans_mixgen_example")
    max_iter = int(cfg.get("max_iter", 500))
    tol = float(cfg.get("tol", 1e-6))
    n_mc = int(cfg.get("n_mc_samples", 10000))

    print(f"[Sim] Fitting realization ({dataset}, N={N}, p={p}, sF={sF}, seed={seed}) ...", flush=True)
    if dataset == "hetero8":
        Y, z_true, _, _, _ = generate_hetero8(N=N, p=p, spacing=spacing, seed=12345)
        mcfg = build_experiment_config(Y, dataset="simulated_4", T=T, prior_mode="default")
    else:
        Y, z_true, _, _, _ = generate_sim4_data(dataset=dataset, N=N, p=p, seed=12345, sep_scale=sep_scale)
        mcfg = build_experiment_config(Y, dataset=dataset, T=T, prior_mode="default")

    stats = {}
    assigns = {}

    if atom_class in ("indep", "indep_fixed"):
        mfm_out = next(iter(run_gaussian_cavi_methods(
            Y, mcfg, n_restarts=restarts, max_iter=max_iter, tol=tol,
            n_mc_samples=n_mc, seed=seed, atom_classes=[atom_class],
            cavi_algos=["mfm_sorted"] if sort_atoms else ["mfm"],
            cavi_init=init, mfm_variants=[mfm_variant], sF=sF,
        ).values()))
    else:
        mfm_out = run_mfm_cavi_once(
            Y, mcfg, atom_class=atom_class, n_restarts=restarts, sort_atoms=sort_atoms,
            max_iter=max_iter, tol=tol, n_mc_samples=n_mc, seed=seed, init=init,
            mfm_variant=mfm_variant,
        )
    z_mfm = np.asarray(mfm_out["assignments"], dtype=int).ravel()
    assigns["MFM"] = z_mfm
    stats["MFM"] = dict(
        Kplus=float(mfm_out["E_K_plus"]),
        Kocc=int(len(np.unique(z_mfm))),
        ARI=float(adjusted_rand_score(z_true, z_mfm)),
    )
    qK_single = np.asarray(mfm_out["p_K"], dtype=float)

    for key, bkind, alpha0 in (("DP", "DP", 0.0), ("SFM01", "SFM", 0.01 * T), ("SFM1", "SFM", 1.0 * T)):
        bout = racb._fit_baseline_gaussian(
            bkind, Y, mcfg, alpha0=alpha0, atom_class=atom_class, init=init,
            n_restarts=restarts, max_iter=max_iter, tol=tol, n_mc_samples=n_mc, seed=seed,
            s2=0.3, sF=sF,
        )
        z_b = np.asarray(bout["assignments"], dtype=int).ravel()
        assigns[key] = z_b
        stats[key] = dict(
            Kplus=float(bout["E_K_plus"]),
            Kocc=int(len(np.unique(z_b))),
            ARI=float(adjusted_rand_score(z_true, z_b)),
        )

    ts_pK_single = None
    if rscript_exe is not None:
        if dataset == "hetero8":
            ts_out = run_r_gaussian_ts(
                Y_tr=Y, Y_te=None, rscript_exe=rscript_exe, work_dir=out_dir / "r_work",
                tag="realization_hetero8", n_sim=int(cfg.get("ts_nsim", 15000)),
                burnin_frac=float(cfg.get("burnin_frac", 0.2)),
                ts_trunc=int(cfg.get("ts_trunc", 100)), k0=15, seed=seed, keep_files=False,
                sF=float(sF) if sF is not None else 100.0, init_kmeans_means=True,
            )
        else:
            Y_te = generate_sim4_data(dataset=dataset, N=1000, p=p, seed=912345, sep_scale=sep_scale)[0]
            ts_out = run_r_ts_once(
                Y=Y, Y_te=Y_te, rscript_exe=rscript_exe, work_dir=out_dir / "r_work",
                tag="realization_sim4", n_sim=int(cfg.get("ts_nsim", 15000)),
                burnin_frac=float(cfg.get("burnin_frac", 0.2)),
                ts_trunc=int(cfg.get("ts_trunc", 100)), k0=15, seed=seed, keep_files=False,
            )
        z_ts = np.asarray(ts_out["assignments"], dtype=int).ravel()
        assigns["TS"] = z_ts
        stats["TS"] = dict(
            Kplus=float(ts_out["E_K_plus"]),
            Kocc=int(len(np.unique(z_ts))),
            ARI=float(adjusted_rand_score(z_true, z_ts)),
        )
        ts_pK_single = _pad_pmf(ts_out["p_K"], T)

    print(f"  Sim stats: {stats}", flush=True)

    # Use raw informative 2D/3D coordinates for hetero8 and 2D datasets, else 2D/3D PCA
    if dataset == "hetero8":
        emb2 = Y[:, :2]
        emb3 = Y[:, :3] if Y.shape[1] >= 3 else np.column_stack([Y[:, :2], np.zeros(len(Y))])
    elif Y.shape[1] == 2:
        emb2 = Y[:, :2]
        emb3 = np.column_stack([Y[:, :2], np.zeros(len(Y))])
    else:
        Y_std = StandardScaler().fit_transform(Y)
        emb3 = PCA(n_components=min(3, Y.shape[1]), random_state=42).fit_transform(Y_std)
        if emb3.shape[1] < 3:
            emb3 = np.column_stack([emb3, np.zeros((len(Y), 3 - emb3.shape[1]))])
        emb2 = emb3[:, :2]
    y_int, _ = align_labels(z_true, z_true)
    sub = stratified_indices(y_int, n_pts, seed=42)
    df = pd.DataFrame({
        "x": emb2[sub, 0],
        "y": emb2[sub, 1],
        "x3": emb3[sub, 0],
        "y3": emb3[sub, 1],
        "z3": emb3[sub, 2],
        "GT": y_int[sub] % 20,
    })
    for k in assigns:
        _, z_al = align_labels(z_true, assigns[k])
        df[k] = z_al[sub] % 20
    return df, stats, qK_single, ts_pK_single


def run_thyroid_realization(seed=42, n_pts=400, cfg=None, rscript_exe=None, out_dir=None):
    cfg = cfg or {}
    T = int(cfg.get("T", 20))
    atom_class = cfg.get("atom_class", "indep")
    sF = cfg.get("sF", 12.0)
    mfm_variant = cfg.get("mfm_variant", "untied")
    sort_atoms = bool(cfg.get("sort_atoms", True))
    restarts = int(cfg.get("restarts", 10))
    init = cfg.get("init", "kmeans")
    max_iter = int(cfg.get("max_iter", 500))
    tol = float(cfg.get("tol", 1e-6))
    n_mc = int(cfg.get("n_mc_samples", 10000))
    thyroid_prior = cfg.get("thyroid_prior", "empirical")

    print(f"[Thyroid] Fitting realization (atom={atom_class}, sF={sF}, T={T}, init={init}, seed={seed}) ...", flush=True)
    Y, z_true, _, _ = load_thyroid_data(rscript_exe, out_dir / "raw_data")

    class _NS:
        pass
    ns = _NS()
    ns.thyroid_prior = thyroid_prior
    ns.nu0 = None
    ns.B0_scale = None
    ns.a0 = None
    ns.b0 = None
    ns.beta0 = None
    mcfg = build_thyroid_cavi_config(Y, T, ns)

    stats = {}
    assigns = {}

    mfm_out = next(iter(run_gaussian_cavi_methods(
        Y, mcfg, n_restarts=restarts, max_iter=max_iter, tol=tol,
        n_mc_samples=n_mc, seed=seed, atom_classes=[atom_class],
        cavi_algos=["mfm_sorted"] if sort_atoms else ["mfm"],
        cavi_init=init, mfm_variants=[mfm_variant], sF=sF,
    ).values()))
    z_mfm = np.asarray(mfm_out["assignments"], dtype=int).ravel()
    assigns["MFM"] = z_mfm
    stats["MFM"] = dict(
        Kplus=float(mfm_out["E_K_plus"]),
        Kocc=int(len(np.unique(z_mfm))),
        ARI=float(adjusted_rand_score(z_true, z_mfm)),
    )
    qK_single = _pad_pmf(mfm_out["p_K"], T)

    for key, bkind, alpha0 in (("DP", "DP", 0.0), ("SFM01", "SFM", 0.01 * T), ("SFM1", "SFM", 1.0 * T)):
        bout = racb._fit_baseline_gaussian(
            bkind, Y, mcfg, alpha0=alpha0, atom_class=atom_class, init=init,
            n_restarts=restarts, max_iter=max_iter, tol=tol, n_mc_samples=n_mc, seed=seed,
            s2=0.3, sF=sF,
        )
        z_b = np.asarray(bout["assignments"], dtype=int).ravel()
        assigns[key] = z_b
        stats[key] = dict(
            Kplus=float(bout["E_K_plus"]),
            Kocc=int(len(np.unique(z_b))),
            ARI=float(adjusted_rand_score(z_true, z_b)),
        )

    ts_pK_single = None
    if rscript_exe is not None:
        ts_out = run_r_gaussian_ts(
            Y_tr=Y, Y_te=None, rscript_exe=rscript_exe, work_dir=out_dir / "r_work",
            tag="realization_thyroid", n_sim=int(cfg.get("ts_nsim", 15000)),
            burnin_frac=float(cfg.get("burnin_frac", 0.2)),
            ts_trunc=int(cfg.get("ts_trunc", 100)), k0=15, seed=seed, keep_files=False,
            sF=float(sF) if sF is not None else 100.0,
        )
        z_ts = np.asarray(ts_out["assignments"], dtype=int).ravel()
        assigns["TS"] = z_ts
        stats["TS"] = dict(
            Kplus=float(ts_out["E_K_plus"]),
            Kocc=int(len(np.unique(z_ts))),
            ARI=float(adjusted_rand_score(z_true, z_ts)),
        )
        ts_pK_single = _pad_pmf(ts_out["p_K"], T)

    print(f"  Thyroid stats: {stats}", flush=True)

    # Standardize and project to 2D/3D via PCA (matching plot_thyroid_pca)
    emb3 = PCA(n_components=3, random_state=42).fit_transform(StandardScaler().fit_transform(Y))
    y_int, _ = align_labels(z_true, z_true)
    sub = stratified_indices(y_int, n_pts, seed=42)
    df = pd.DataFrame({
        "x": emb3[sub, 0],
        "y": emb3[sub, 1],
        "x3": emb3[sub, 0],
        "y3": emb3[sub, 1],
        "z3": emb3[sub, 2],
        "GT": y_int[sub] % 20,
    })
    for k in assigns:
        _, z_al = align_labels(z_true, assigns[k])
        df[k] = z_al[sub] % 20
    return df, stats, qK_single, ts_pK_single


def run_soil_realization(seed=50, n_pts=600, cfg=None):
    cfg = cfg or {}
    T = int(cfg.get("T", 20))
    atom_class = cfg.get("atom_class", "studentt_indep")
    df_val = float(cfg.get("df", 6.0))
    sF = float(cfg.get("sF", 6.0))
    transform = cfg.get("transform", "std")
    mfm_variant = cfg.get("mfm_variant", "tied")
    sort_atoms = bool(cfg.get("sort_atoms", True))
    restarts = int(cfg.get("restarts", 15))
    init = cfg.get("init", "multiscale_random")
    max_iter = int(cfg.get("max_iter", 400))
    tol = float(cfg.get("tol", 1e-5))
    n_mc = int(cfg.get("n_mc_samples", 10000))

    print(f"[Soil] Fitting realization ({transform}, atom={atom_class}, df={df_val:g}, sF={sF:g}, T={T}, seed={seed}) ...", flush=True)
    Y_fit, y_fit, _, _ = load_soil_split(transform)
    G0 = build_indep_G0(Y_fit, sF)

    if atom_class == "studentt_indep":
        cls_mfm = CAVI_TiedMFM_StudentTIndep if mfm_variant == "tied" else None
        cls_dp = DPMixtureCAVI_StudentTIndep
        cls_sfm = FiniteMixtureCAVI_StudentTIndep
        fam_kw = dict(df=df_val)
    else:
        cls_mfm = CAVI_TiedMFM_GaussianIndep if mfm_variant == "tied" else None
        cls_dp = DPMixtureCAVI_GaussianIndep
        cls_sfm = FiniteMixtureCAVI_GaussianIndep
        fam_kw = {}

    if cls_mfm is None:
        from dynmfm_vi.mfm import CAVI_MFM_GaussianIndep, CAVI_MFM_StudentTIndep
        cls_mfm = CAVI_MFM_StudentTIndep if atom_class == "studentt_indep" else CAVI_MFM_GaussianIndep

    common = dict(T=T, G0=G0, use_hyperprior=True, n_inner=1, init=init, random_state=seed, **fam_kw)
    mfm_prior = dict(a0=1.0, b0=0.3, alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0)

    stats = {}
    assigns = {}
    qK_single = None
    for key, cls, extra in (
        ("MFM", cls_mfm, dict(**mfm_prior, sort_atoms=sort_atoms)),
        ("DP", cls_dp, dict(s1=1.0, s2=0.3)),
        ("SFM01", cls_sfm, dict(alpha0=0.01 * T)),
        ("SFM1", cls_sfm, dict(alpha0=1.0 * T)),
    ):
        m = cls(Y_fit, **common, **extra).fit(max_iter=max_iter, tol=tol, n_restarts=restarts, verbose=False)
        ps = m.posterior_summaries(n_samples=n_mc, seed=seed)
        z = np.asarray(ps["assignments"], dtype=int).ravel()
        assigns[key] = z
        stats[key] = dict(
            Kplus=float(ps["E_K_plus"]),
            Kocc=int(len(np.unique(z))),
            ARI=float(adjusted_rand_score(y_fit, z)),
        )
        if key == "MFM" and "q_K" in ps:
            qK_single = _pad_pmf(ps["q_K"], T)

    print(f"  Soil stats: {stats}", flush=True)

    emb3 = PCA(n_components=3, random_state=42).fit_transform(Y_fit)
    y_int, _ = align_labels(y_fit, y_fit)
    sub = stratified_indices(y_int, n_pts, seed=42)
    df = pd.DataFrame({
        "x": emb3[sub, 0],
        "y": emb3[sub, 1],
        "x3": emb3[sub, 0],
        "y3": emb3[sub, 1],
        "z3": emb3[sub, 2],
        "GT": y_int[sub] % 20,
    })
    for k in assigns:
        _, z_al = align_labels(y_fit, assigns[k])
        df[k] = z_al[sub] % 20
    return df, stats, qK_single


def run_zoo_realization(seed=42, n_pts=500, cfg=None, rscript_exe=None, out_dir=None):
    cfg = cfg or {}
    T = int(cfg.get("T", 20))
    a_dir0 = float(cfg.get("a_dir0", 1.0))
    init = cfg.get("init", "kmeans")
    restarts = int(cfg.get("restarts", 10))
    max_iter = int(cfg.get("max_iter", 500))
    tol = float(cfg.get("tol", 1e-6))
    n_mc = int(cfg.get("n_mc_samples", 10000))
    mfm_variant = cfg.get("mfm_variant", "untied")
    sort_atoms = bool(cfg.get("sort_atoms", True))

    print(f"[Zoo] Fitting realization (T={T}, a_dir0={a_dir0}, init={init}, seed={seed}) ...", flush=True)
    d = np.load(DATA_DIR / "zoo" / "zoo_clean.npz", allow_pickle=False)
    Y_int = np.asarray(d["Y_int"], dtype=int)
    y_true = np.asarray(d["y_true"], dtype=int)
    cat_sizes = tuple(int(c) for c in d["cat_sizes"])
    d.close()
    Y_oh, _ = encode_categorical_onehot(Y_int, cat_sizes=cat_sizes)

    from dynmfm_vi.baselines import DPMixtureCAVI_Categorical, FiniteMixtureCAVI_Categorical
    kw = dict(T=T, cat_sizes=cat_sizes, a_dir0=a_dir0, init=init, random_state=seed)
    mfm_kw = dict(a0=1.0, b0=0.3, alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0, sort_atoms=sort_atoms, **kw)
    mfm_cls = CAVI_TiedMFM_Categorical if mfm_variant == "tied" else CAVI_MFM_Categorical
    mfm_extra = mfm_kw if mfm_variant == "tied" else dict(keep_r_tol=0.0, **mfm_kw)

    stats = {}
    assigns = {}
    qK_single = None
    for key, cls, extra in (
        ("MFM", mfm_cls, mfm_extra),
        ("DP", DPMixtureCAVI_Categorical, dict(s1=1.0, s2=0.3, **kw)),
        ("SFM01", FiniteMixtureCAVI_Categorical, dict(alpha0=0.01 * T, **kw)),
        ("SFM1", FiniteMixtureCAVI_Categorical, dict(alpha0=1.0 * T, **kw)),
    ):
        m = cls(Y_oh, **extra).fit(max_iter=max_iter, tol=tol, n_restarts=restarts)
        ps = m.posterior_summaries(n_samples=n_mc, seed=seed)
        z = np.asarray(ps["assignments"], dtype=int).ravel()
        assigns[key] = z
        stats[key] = dict(
            Kplus=float(ps["E_K_plus"]),
            Kocc=int(len(np.unique(z))),
            ARI=float(adjusted_rand_score(y_true, z)),
        )
        if key == "MFM" and "q_K" in ps:
            qK_single = _pad_pmf(ps["q_K"], T)

    ts_pK_single = None
    if rscript_exe is not None and out_dir is not None:
        ts_out = _run_zoo_r_ts(
            Y_int, cat_sizes, rscript_exe, out_dir / "r_work",
            tag="realization_zoo", seed=seed, n_sim=int(cfg.get("ts_nsim", 15000)),
            burnin_frac=float(cfg.get("burnin_frac", 0.2)), thin=int(cfg.get("lca_thin", 5)),
            trunc=int(cfg.get("ts_trunc", 100)), k0=10,
        )
        z_ts = np.asarray(ts_out["S_mode"], dtype=int).ravel()
        assigns["TS"] = z_ts
        stats["TS"] = dict(
            Kplus=float(ts_out["E_K_plus"]),
            Kocc=int(len(np.unique(z_ts))),
            ARI=float(adjusted_rand_score(y_true, z_ts)),
        )
        ts_pK_single = _pad_pmf(ts_out["p_K"], T)

    print(f"  Zoo stats: {stats}", flush=True)

    emb3 = PCA(n_components=3, random_state=42).fit_transform(StandardScaler().fit_transform(Y_oh))
    y_int, _ = align_labels(y_true, y_true)
    sub = stratified_indices(y_int, n_pts, seed=42)
    df = pd.DataFrame({
        "x": emb3[sub, 0],
        "y": emb3[sub, 1],
        "x3": emb3[sub, 0],
        "y3": emb3[sub, 1],
        "z3": emb3[sub, 2],
        "GT": y_int[sub] % 20,
    })
    for k in assigns:
        _, z_al = align_labels(y_true, assigns[k])
        df[k] = z_al[sub] % 20
    return df, stats, qK_single, ts_pK_single


def run_fear_realization(seed=42, cfg=None, rscript_exe=None, out_dir=None):
    cfg = cfg or {}
    T = int(cfg.get("T", 20))
    a_dir0 = float(cfg.get("a_dir0", 1.0))
    sort_atoms = bool(cfg.get("sort_atoms", True))
    restarts = int(cfg.get("restarts", 3))
    init = cfg.get("init", "random")
    max_iter = int(cfg.get("max_iter", 500))
    tol = float(cfg.get("tol", 1e-6))
    n_mc = int(cfg.get("n_mc_samples", 10000))

    print(f"[Fear] Fitting realization (T={T}, a_dir0={a_dir0}, init={init}, restarts={restarts}, seed={seed}) ...", flush=True)
    Y_int, Y_oh = load_fear_data(out_dir / "raw_data")

    stats = {}
    profiles = {}

    mfm_out = next(iter(run_categorical_cavi_methods(
        Y_oh, T=T, a0=1.0, b0=0.30, a_dir0=a_dir0, n_restarts=restarts,
        max_iter=max_iter, tol=tol, n_mc_samples=n_mc, seed=seed,
        cavi_algos=["mfm_sorted"] if sort_atoms else ["mfm"], cavi_init=init,
    ).values()))
    m_pi, _, _, mae = match_profiles_to_stern(mfm_out["pi_mean"], mfm_out["pi_sd"], mfm_out["eta_mean"])
    stats["MFM"] = dict(Kplus=float(mfm_out["E_K_plus"]), Kocc=int(len(np.unique(mfm_out["assignments"]))), SternMAE=float(mae))
    profiles["MFM"] = m_pi
    qK_single = _pad_pmf(mfm_out["p_K"], T)

    for key, bkind, alpha0 in (("DP", "DP", 0.0), ("SFM01", "SFM", 0.01 * T), ("SFM1", "SFM", 1.0 * T)):
        bout = racb._fit_baseline_categorical(
            bkind, Y_oh, T=T, alpha0=alpha0, init=init, n_restarts=restarts,
            max_iter=max_iter, tol=tol, n_mc_samples=n_mc, seed=seed,
            s2=0.3, a_dir0=a_dir0,
        )
        m_pi_b, _, _, mae_b = match_profiles_to_stern(bout["pi_mean"], bout["pi_sd"], bout["eta_mean"])
        stats[key] = dict(Kplus=float(bout["E_K_plus"]), Kocc=int(len(np.unique(bout["assignments"]))), SternMAE=float(mae_b))
        profiles[key] = m_pi_b

    ts_pK_single = None
    if rscript_exe is not None:
        ts_out = run_r_lca_ts(
            Y_int_tr=Y_int, Y_int_te=None, rscript_exe=rscript_exe, work_dir=out_dir / "r_work",
            tag="realization_fear", n_sim=int(cfg.get("ts_nsim", 15000)),
            burnin_frac=float(cfg.get("burnin_frac", 0.2)), thin=int(cfg.get("lca_thin", 5)),
            ts_trunc=int(cfg.get("ts_trunc", 100)), k0=10, seed=seed, keep_files=False,
        )
        m_pi_t, _, _, mae_t = match_profiles_to_stern(ts_out["pi_mean"], ts_out["pi_sd"], ts_out["eta_mean"])
        stats["TS"] = dict(Kplus=float(ts_out["E_K_plus"]), Kocc=int(len(np.unique(ts_out["assignments"]))), SternMAE=float(mae_t))
        profiles["TS"] = m_pi_t
        ts_pK_single = _pad_pmf(ts_out["p_K"], T)

    print(f"  Fear stats: {stats}", flush=True)
    return stats, profiles, qK_single, ts_pK_single


# =====================================================================
# LaTeX pgfplots figure writers
# =====================================================================
def _groupplot_preamble():
    return LATEX_PREAMBLE.replace(
        r"\documentclass[varwidth]{standalone}",
        r"\documentclass[varwidth=28cm,border=2pt]{standalone}",
    ).replace(
        r"\pgfplotsset{compat=1.18}",
        r"\pgfplotsset{compat=1.18}" + "\n" + r"\usepgfplotslibrary{groupplots}",
    )


def write_qK_bar_tex(out_dir: Path, has_ts: bool, summary_N: int, sim_label: str = "Hetero8", K_sim: int = 8):
    bar_w = "4.0pt" if has_ts else "5.5pt"
    ts_plot = lambda dat: (
        f"\n\t\t\t\\addplot [draw=orange!90!black, fill=orange!45, line width=0.6pt] "
        f"table [x=k, y expr=\\thisrow{{TS_pK_mean}}] {{{dat}}};"
    ) if has_ts else ""
    leg_cmd = (
        r"\legend{\footnotesize MFM-CAVI $q(K)$, \footnotesize TS (R) $p(K)$};"
        if has_ts else r"\legend{\footnotesize MFM-CAVI $q(K)$};"
    )
    xmax_sim = 14.5 if K_sim >= 6 else 10.5
    xtick_sim = "2, 4, 6, 8, 10, 12, 14" if K_sim >= 6 else "2, 4, 6, 8, 10"
    leg_pos_sim = "at={(0.03,0.97)}, anchor=north west" if K_sim >= 6 else "at={(0.97,0.97)}, anchor=north east"

    body = rf"""\scalebox{{1}}{{
\begin{{tikzpicture}}
	\begin{{groupplot}}[
		group style={{
			group size=3 by 1,
			horizontal sep=1.15cm,
		}},
		ybar,
		/pgf/bar width={bar_w},
		height=5.2cm,
		width=5.6cm,
		ymin=0,
		ylabel style={{yshift=-0.20cm}},
		tick label style={{font=\footnotesize}},
		title style={{font=\normalsize, yshift=-0.1cm}},
		xlabel style={{font=\normalsize}},
		ylabel style={{font=\normalsize}},
		legend style={{at={{(0.97,0.97)}}, anchor=north east, align=left, font=\scriptsize}},
		]
		% Panel (a): Simulated
		\nextgroupplot[
			title={{(a) {sim_label} ($N={summary_N}$, $K_{{\mathrm{{true}}}}={K_sim}$)}},
			xmin=0.5, xmax={xmax_sim:.1f},
			ymax=1.08,
			xtick={{{xtick_sim}}},
			xlabel={{$K$}},
			ylabel={{Mean posterior $q(K)$}},
			legend style={{{leg_pos_sim}, align=left, font=\scriptsize}},
			]
			\addplot [draw=red, fill=red!65, line width=0.7pt] table [x=k, y expr=\thisrow{{qK_mean}}] {{Data/mfm_qK_sim4.dat}};{ts_plot("Data/mfm_qK_sim4.dat")}
			\draw [dotted, black, line width=0.9pt] (axis cs:{K_sim}, 0) -- (axis cs:{K_sim}, 1.08);
			\node[anchor=north west, font=\scriptsize] at (axis cs:{K_sim + 0.2:.1f}, 1.04) {{$K_{{\mathrm{{true}}}}={K_sim}$}};
			{leg_cmd}

		% Panel (b): Thyroid
		\nextgroupplot[
			title={{(b) Thyroid ($K_{{\mathrm{{true}}}}=3$)}},
			xmin=0.5, xmax=10.5,
			ymax=1.08,
			xtick={{2, 4, 6, 8, 10}},
			xlabel={{$K$}},
			]
			\addplot [draw=red, fill=red!65, line width=0.7pt] table [x=k, y expr=\thisrow{{qK_mean}}] {{Data/mfm_qK_thyroid.dat}};{ts_plot("Data/mfm_qK_thyroid.dat")}
			\draw [dotted, black, line width=0.9pt] (axis cs:3, 0) -- (axis cs:3, 1.08);
			\node[anchor=north west, font=\scriptsize] at (axis cs:3.2, 1.04) {{$K_{{\mathrm{{true}}}}=3$}};

		% Panel (c): Fear LCA
		\nextgroupplot[
			title={{(c) Fear LCA ($K_{{\mathrm{{true}}}}=2$)}},
			xmin=0.5, xmax=10.5,
			ymax=1.08,
			xtick={{2, 4, 6, 8, 10}},
			xlabel={{$K$}},
			]
			\addplot [draw=red, fill=red!65, line width=0.7pt] table [x=k, y expr=\thisrow{{qK_mean}}] {{Data/mfm_qK_fear.dat}};{ts_plot("Data/mfm_qK_fear.dat")}
			\draw [dotted, black, line width=0.9pt] (axis cs:2, 0) -- (axis cs:2, 1.08);
			\node[anchor=north west, font=\scriptsize] at (axis cs:2.2, 1.04) {{$K_{{\mathrm{{true}}}}=2$}};
	\end{{groupplot}}
\end{{tikzpicture}}
}}"""
    (out_dir / "fig_mfm_qK_bars.tex").write_text(_groupplot_preamble() + body + "\n\\end{document}\n", encoding="utf-8")


_TAB20_CM = r"""\pgfplotsset{
	colormap={tab20}{
		rgb255=(31,119,180)
		rgb255=(255,127,14)
		rgb255=(44,160,44)
		rgb255=(214,39,40)
		rgb255=(148,103,189)
		rgb255=(140,86,75)
		rgb255=(227,119,194)
		rgb255=(127,127,127)
		rgb255=(188,189,34)
		rgb255=(23,190,207)
		rgb255=(174,199,232)
		rgb255=(255,187,120)
		rgb255=(152,223,138)
		rgb255=(255,152,150)
		rgb255=(197,176,213)
		rgb255=(196,156,148)
		rgb255=(247,182,210)
		rgb255=(199,199,199)
		rgb255=(219,219,141)
		rgb255=(158,218,229)
	}
}"""


def _build_cavi_scatter_tex(rows_spec: list[dict], dim: int) -> str:
    def _lbl(st):
        return rf"$K_+{{=}}{st['Kplus']:.1f}$, ARI${{=}}{st['ARI']:.2f}$"

    cols = [
        ("GT", r"\textbf{Ground Truth}"),
        ("MFM", r"\textcolor{red}{\textbf{MFM-CAVI}}"),
        ("DP", r"\textbf{DP-CAVI}"),
        ("SFM01", r"\textbf{SFM ($e_0{=}0.01$)}"),
        ("SFM1", r"\textbf{SFM ($e_0{=}1.0$)}"),
    ]
    if any("TS" in r["stats"] for r in rows_spec):
        cols.append(("TS", r"\textbf{TS (R)}"))

    row_blocks = []
    row_nodes = []
    for row_idx, rspec in enumerate(rows_spec):
        row_label = rspec["label"]
        k_true = rspec["k_true"]
        stats_d = rspec["stats"]
        dat_rel = rspec["dat_rel"]
        ms = rspec.get("mark_size", 0.85)
        out_p = [f"\t\t% ==================== ROW {row_idx + 1}: {rspec['key'].upper()} ===================="]
        for col_key, col_hdr in cols:
            if col_key != "GT" and col_key not in stats_d:
                out_p.append("\t\t\\nextgroupplot[group/empty plot]")
                continue
            if col_key == "GT":
                t_line = (
                    f"{col_hdr}\\\\$K_{{\\mathrm{{true}}}}={k_true}$"
                    if row_idx == 0 else f"$K_{{\\mathrm{{true}}}}={k_true}$"
                )
                yl_line = f"\n\t\t\tylabel={{\\textbf{{{row_label}}}}}," if dim == 2 else ""
            else:
                met_line = _lbl(stats_d[col_key])
                t_line = f"{col_hdr}\\\\{met_line}" if row_idx == 0 else met_line
                yl_line = ""
            if dim == 2:
                plot_cmd = (
                    f"\\addplot [scatter, only marks, mark=*, mark size={ms}pt, scatter src=explicit] "
                    f"table [x=x, y=y, meta={col_key}] {{{dat_rel}}};"
                )
            else:
                plot_cmd = (
                    f"\\addplot3 [scatter, only marks, mark=*, mark size={ms}pt, scatter src=explicit, z buffer=sort] "
                    f"table [x=x3, y=y3, z=z3, meta={col_key}] {{{dat_rel}}};"
                )
            out_p.append(rf"""		\nextgroupplot[
			title={{{t_line}}},{yl_line}
			]
			{plot_cmd}""")
        row_blocks.append("\n\n".join(out_p))
        if dim == 3:
            row_nodes.append(
                f"\t\\node[rotate=90, anchor=south, font=\\footnotesize] "
                f"at ([xshift=-0.22cm]gp c1r{row_idx + 1}.west) {{\\textbf{{{row_label}}}}};"
            )

    if dim == 2:
        axis_opts = """		width=3.85cm,
		height=3.45cm,
		ticks=none,"""
        nodes_str = ""
    else:
        axis_opts = """		width=4.05cm,
		height=3.65cm,
		view={35}{25},
		ticks=none,
		axis lines=box,
		axis line style={draw=black!35, line width=0.4pt},
		enlargelimits=0.05,"""
        nodes_str = "\n" + "\n".join(row_nodes)

    body = rf"""{_TAB20_CM}
\scalebox{{1}}{{
\begin{{tikzpicture}}
	\begin{{groupplot}}[
		group style={{
			group name=gp,
			group size={len(cols)} by {len(rows_spec)},
			horizontal sep=0.40cm,
			vertical sep=1.25cm,
		}},
{axis_opts}
		colormap name=tab20,
		point meta min=0,
		point meta max=19,
		title style={{font=\scriptsize, align=center, yshift=-0.10cm}},
		ylabel style={{font=\footnotesize, yshift=-0.1cm}},
		]
{chr(10).join(row_blocks)}
	\end{{groupplot}}{nodes_str}
\end{{tikzpicture}}
}}"""
    return _groupplot_preamble() + body + "\n\\end{document}\n"


def write_scatter_grid_tex(out_dir: Path, all_stats: dict, has_ts: bool, summary_N: int,
                           sim_label: str = "Hetero8", K_sim: int = 8):
    rows_all = []
    if "sim4" in all_stats:
        rows_all.append(dict(key="sim4", label=f"{sim_label} ($N={summary_N}$)", k_true=K_sim,
                             stats=all_stats["sim4"], dat_rel="Data/scatter_sim4.dat", mark_size=0.85))
    if "thyroid" in all_stats:
        rows_all.append(dict(key="thyroid", label="Thyroid", k_true=3,
                             stats=all_stats["thyroid"], dat_rel="Data/scatter_thyroid.dat", mark_size=0.85))
    if "soil" in all_stats:
        rows_all.append(dict(key="soil", label="Soil", k_true=6,
                             stats=all_stats["soil"], dat_rel="Data/scatter_soil.dat", mark_size=0.75))
    if "zoo" in all_stats:
        rows_all.append(dict(key="zoo", label="Zoo", k_true=7,
                             stats=all_stats["zoo"], dat_rel="Data/scatter_zoo.dat", mark_size=1.05))

    rows_paper = [r for r in rows_all if r["key"] in ("sim4", "thyroid")]
    if rows_paper:
        (out_dir / "fig_clustering_scatter_grid.tex").write_text(
            _build_cavi_scatter_tex(rows_paper, dim=2), encoding="utf-8"
        )
    if rows_all:
        (out_dir / "fig_clustering_scatter_grid_2d.tex").write_text(
            _build_cavi_scatter_tex(rows_all, dim=2), encoding="utf-8"
        )
        (out_dir / "fig_clustering_scatter_grid_3d.tex").write_text(
            _build_cavi_scatter_tex(rows_all, dim=3), encoding="utf-8"
        )
        for r in rows_all:
            (out_dir / f"fig_scatter_2d_{r['key']}.tex").write_text(
                _build_cavi_scatter_tex([r], dim=2), encoding="utf-8"
            )
            (out_dir / f"fig_scatter_3d_{r['key']}.tex").write_text(
                _build_cavi_scatter_tex([r], dim=3), encoding="utf-8"
            )


def write_fear_profiles_tex(out_dir: Path, has_ts: bool):
    methods = [
        ("Stern", r"Stern et al. (1994)", "draw=black!80, fill=black!35"),
        ("DP", r"DP-CAVI", "draw=blue, fill=blue!45"),
        ("SFM01", r"SFM-CAVI ($e_0=0.01$)", "draw=olive, fill=olive!45"),
        ("SFM1", r"SFM-CAVI ($e_0=1.0$)", "draw=black!65, fill=black!20"),
    ]
    if has_ts:
        methods.append(("TS", r"TS-LCA (R)", "draw=orange!90!black, fill=orange!45"))
    methods.append(("MFM", r"\textcolor{red}{\textbf{MFM-CAVI (proposed)}}", "draw=red, fill=red!65, line width=0.7pt"))

    plots_c1 = "\n".join(
        f"\t\t\t\\addplot [{style}] table [x=idx, y expr=\\thisrow{{{k}_c1}}] {{Data/fear_profiles.dat}};"
        for k, _, style in methods
    )
    plots_c2 = "\n".join(
        f"\t\t\t\\addplot [{style}] table [x=idx, y expr=\\thisrow{{{k}_c2}}] {{Data/fear_profiles.dat}};"
        for k, _, style in methods
    )
    leg_items = "\n".join(f"\t\t\t\t\\footnotesize {lbl}," for _, lbl, _ in methods)
    bw = "3.4pt" if has_ts else "4.2pt"

    body = rf"""\scalebox{{1}}{{
\begin{{tikzpicture}}
	\begin{{groupplot}}[
		group style={{
			group size=1 by 2,
			vertical sep=1.1cm,
		}},
		ybar,
		/pgf/bar width={bw},
		width=14.5cm,
		height=4.4cm,
		xmin=0.4, xmax=10.6,
		ymin=0.0, ymax=1.0,
		xtick={{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}},
		xticklabels={{F1, F2, F3, C1, C2, C3, M1, M2, M3, M4}},
		ylabel={{Category probability}},
		ylabel style={{font=\small, yshift=-0.1cm}},
		title style={{font=\normalsize, yshift=-0.1cm}},
		tick label style={{font=\footnotesize}},
		]
		\nextgroupplot[
			title={{Fear Data --- Class 1 (Low Reactivity Profile)}},
			legend style={{at={{(0.99,0.97)}}, anchor=north east, legend columns=3, align=left}},
			legend cell align={{left}},
			]
{plots_c1}
			\draw [dashed, black!55, line width=0.7pt] (axis cs:3.5, 0) -- (axis cs:3.5, 1.0);
			\draw [dashed, black!55, line width=0.7pt] (axis cs:6.5, 0) -- (axis cs:6.5, 1.0);
			\legend{{
{leg_items}
			}};

		\nextgroupplot[
			title={{Fear Data --- Class 2 (High Reactivity Profile)}},
			xlabel={{\normalsize Category (F: Fear 1--3 $|$ C: Cry 1--3 $|$ M: Motor 1--4)}},
			]
{plots_c2}
			\draw [dashed, black!55, line width=0.7pt] (axis cs:3.5, 0) -- (axis cs:3.5, 1.0);
			\draw [dashed, black!55, line width=0.7pt] (axis cs:6.5, 0) -- (axis cs:6.5, 1.0);
	\end{{groupplot}}
\end{{tikzpicture}}
}}"""
    (out_dir / "fig_fear_profiles.tex").write_text(_groupplot_preamble() + body + "\n\\end{document}\n", encoding="utf-8")


# =====================================================================
# CLI & main
# =====================================================================
def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--out-dir", default=str(OUTPUTS_DIR / "cavi_benchmarks"))
    ap.add_argument("--benchmarks", nargs="+", choices=["sim4", "thyroid", "fear", "soil", "zoo"],
                    default=["sim4", "thyroid", "fear", "soil", "zoo"],
                    help="Which CAVI benchmarks to generate realization figures for")
    ap.add_argument("--skip-ts", action="store_true", help="Skip R Telescoping Sampler realizations")
    ap.add_argument("--tex-only", action="store_true", help="Regenerate .tex files from existing realization_stats.json without refitting")
    ap.add_argument("--rscript", type=str, default=None)
    ap.add_argument("--sim4-N", type=int, default=None, help="Override Sim4 realization N (default from archive or 400)")
    ap.add_argument("--sim4-seed", type=int, default=42)
    ap.add_argument("--thyroid-seed", type=int, default=42)
    ap.add_argument("--fear-seed", type=int, default=42)
    ap.add_argument("--soil-seed", type=int, default=50)
    ap.add_argument("--zoo-seed", type=int, default=42)
    ap.add_argument("--n-pts", type=int, default=500, help="Max scatter points per dataset")
    return ap.parse_args()


def main():
    t0 = time.perf_counter()
    args = parse_args()
    out_dir = Path(args.out_dir)
    data_dir = out_dir / "Data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "raw_data").mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "all_cavi_results.json"
    archive = json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else {}

    s4_cfg = archive.get("sim4", {}).get("config", {})
    th_cfg = archive.get("thyroid", {}).get("config", {})
    fr_cfg = archive.get("fear", {}).get("config", {})
    sl_cfg = archive.get("soil", {}).get("config", {})
    zoo_cfg = archive.get("zoo", {}).get("config", {})

    sim_dataset = s4_cfg.get("dataset", "hetero8")
    sim_label = "Hetero8" if sim_dataset == "hetero8" else "Sim4"
    K_sim = 8 if sim_dataset == "hetero8" else 4
    summary_N = int(args.sim4_N if args.sim4_N is not None else s4_cfg.get("summary_N", 500 if sim_dataset == "hetero8" else 400))

    stats_path = out_dir / "realization_stats.json"
    if args.tex_only:
        all_stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
        has_ts_s4_th = "TS" in all_stats.get("sim4", {}) and "TS" in all_stats.get("thyroid", {})
        write_scatter_grid_tex(out_dir, all_stats, has_ts=has_ts_s4_th,
                               summary_N=summary_N, sim_label=sim_label, K_sim=K_sim)
        print(f"Regenerated CAVI scatter .tex files in {time.perf_counter() - t0:.1f}s", flush=True)
        return

    archive_has_ts = any(archive.get(k, {}).get("has_ts", False) for k in ("sim4", "thyroid", "fear", "zoo"))
    run_ts = (not args.skip_ts) and (archive_has_ts or not archive)
    rscript_exe = find_rscript(args.rscript) if run_ts else None

    all_stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    selected = set(args.benchmarks)

    # 1. Fit one representative realization of each selected benchmark
    qK_s4_1 = ts_pK_s4_1 = None
    if "sim4" in selected:
        df_s4, st_s4, qK_s4_1, ts_pK_s4_1 = run_sim4_realization(
            N=summary_N, seed=args.sim4_seed, n_pts=args.n_pts, cfg=s4_cfg,
            rscript_exe=rscript_exe, out_dir=out_dir,
        )
        _write_dat_and_csv(df_s4, data_dir, "scatter_sim4")
        all_stats["sim4"] = st_s4

    qK_th_1 = ts_pK_th_1 = None
    if "thyroid" in selected:
        df_th, st_th, qK_th_1, ts_pK_th_1 = run_thyroid_realization(
            seed=args.thyroid_seed, n_pts=args.n_pts, cfg=th_cfg,
            rscript_exe=rscript_exe, out_dir=out_dir,
        )
        _write_dat_and_csv(df_th, data_dir, "scatter_thyroid")
        all_stats["thyroid"] = st_th

    qK_fr_1 = ts_pK_fr_1 = None
    prof_fr_1 = {}
    if "fear" in selected:
        st_fr, prof_fr_1, qK_fr_1, ts_pK_fr_1 = run_fear_realization(
            seed=args.fear_seed, cfg=fr_cfg,
            rscript_exe=rscript_exe, out_dir=out_dir,
        )
        all_stats["fear"] = st_fr

    if "soil" in selected:
        df_sl, st_sl, _ = run_soil_realization(
            seed=args.soil_seed, n_pts=args.n_pts, cfg=sl_cfg,
        )
        _write_dat_and_csv(df_sl, data_dir, "scatter_soil")
        all_stats["soil"] = st_sl

    if "zoo" in selected:
        df_zoo, st_zoo, _, _ = run_zoo_realization(
            seed=args.zoo_seed, n_pts=args.n_pts, cfg=zoo_cfg,
            rscript_exe=rscript_exe, out_dir=out_dir,
        )
        _write_dat_and_csv(df_zoo, data_dir, "scatter_zoo")
        all_stats["zoo"] = st_zoo

    # 2. Export q(K) .dat/.csv files (both multi-trial mean if archived and single realization)
    def _export_qK(stem: str, qK_single: np.ndarray, ts_single: np.ndarray | None,
                   mean_pmf_dict: dict | None, K_max: int):
        q_mean = np.asarray(mean_pmf_dict["MFM_qK"], dtype=float) if (mean_pmf_dict and "MFM_qK" in mean_pmf_dict) else qK_single
        df_q = pd.DataFrame({
            "k": np.arange(1, K_max + 1),
            "qK_mean": _pad_pmf(q_mean, K_max),
            "qK_single": _pad_pmf(qK_single, K_max),
        })
        ts_mean = (
            np.asarray(mean_pmf_dict["TS_pK"], dtype=float)
            if (mean_pmf_dict and "TS_pK" in mean_pmf_dict)
            else ts_single
        )
        if ts_mean is not None:
            df_q["TS_pK_mean"] = _pad_pmf(ts_mean, K_max)
        if ts_single is not None:
            df_q["TS_pK_single"] = _pad_pmf(ts_single, K_max)
        _write_dat_and_csv(df_q, data_dir, stem)
        return ts_mean is not None

    s4_pmf_mean = archive.get("sim4", {}).get("mean_pmfs", {}).get(str(summary_N))
    th_pmf_mean = archive.get("thyroid", {}).get("mean_pmf")
    fr_pmf_mean = archive.get("fear", {}).get("mean_pmf")

    if qK_s4_1 is not None and qK_th_1 is not None and qK_fr_1 is not None:
        has_ts_qK = all([
            _export_qK("mfm_qK_sim4", qK_s4_1, ts_pK_s4_1, s4_pmf_mean, 14 if K_sim >= 6 else 10),
            _export_qK("mfm_qK_thyroid", qK_th_1, ts_pK_th_1, th_pmf_mean, 10),
            _export_qK("mfm_qK_fear", qK_fr_1, ts_pK_fr_1, fr_pmf_mean, 10),
        ])
        write_qK_bar_tex(out_dir, has_ts=has_ts_qK, summary_N=summary_N, sim_label=sim_label, K_sim=K_sim)

    # 3. Export Fear 2-class profiles .dat/.csv
    if "fear" in selected:
        mean_profs = archive.get("fear", {}).get("mean_profiles", {})
        df_prof = pd.DataFrame({
            "idx": np.arange(1, len(FEAR_CAT_LABELS) + 1),
            "cat": FEAR_CAT_LABELS,
            "Stern_c1": PI_STERN[0],
            "Stern_c2": PI_STERN[1],
        })
        has_ts_prof = "TS" in mean_profs or "TS" in prof_fr_1
        for mkey in ("MFM", "DP", "SFM01", "SFM1", "TS"):
            if mkey in mean_profs:
                pi_mat = np.asarray(mean_profs[mkey]["pi"], dtype=float)
            elif mkey in prof_fr_1:
                pi_mat = prof_fr_1[mkey]
            else:
                continue
            df_prof[f"{mkey}_c1"] = pi_mat[0]
            df_prof[f"{mkey}_c2"] = pi_mat[1]
        _write_dat_and_csv(df_prof, data_dir, "fear_profiles")
        write_fear_profiles_tex(out_dir, has_ts=has_ts_prof)

    # 4. Write standalone pgfplots LaTeX scatter figures (2D + 3D)
    stats_path.write_text(json.dumps(all_stats, indent=2), encoding="utf-8")
    has_ts_s4_th = "TS" in all_stats.get("sim4", {}) and "TS" in all_stats.get("thyroid", {})
    write_scatter_grid_tex(out_dir, all_stats, has_ts=has_ts_s4_th,
                           summary_N=summary_N, sim_label=sim_label, K_sim=K_sim)

    print(
        f"\nALL DONE in {time.perf_counter() - t0:.1f}s -> "
        f"fig_clustering_scatter_grid[_2d,_3d].tex & fig_scatter_{{2d,3d}}_*.tex",
        flush=True,
    )


if __name__ == "__main__":
    main()
