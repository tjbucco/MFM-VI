#!/usr/bin/env python
"""
Generate MFM q(K) bar-graph figure and clustering scatter-plot grid
(LaTeX pgfplots standalone figures + Data/*.dat and Data/*.csv files).

Outputs under outputs/svi_benchmarks/:
  Data/mfm_qK_cifar10.dat (.csv)
  Data/mfm_qK_pendigits.dat (.csv)
  Data/mfm_qK_dbpedia14.dat (.csv)
  Data/scatter_cifar10.dat (.csv)
  Data/scatter_pendigits.dat (.csv)
  Data/scatter_dbpedia14.dat (.csv)
  fig_mfm_qK_bars.tex
  fig_clustering_scatter_grid.tex
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score

from dynmfm_vi.baselines import (
    DPMixtureSVI_GaussianIndep,
    DPMixtureSVI_Multinomial,
    DPMixtureSVI_vMF,
    FiniteMixtureSVI_GaussianIndep,
    FiniteMixtureSVI_Multinomial,
    FiniteMixtureSVI_vMF,
)
from dynmfm_vi.tied_mfm import (
    TiedMFM_GaussianIndep,
    TiedMFM_Multinomial,
    TiedMFM_vMF,
)
from experiments.common import (
    DATA_DIR,
    OUTPUTS_DIR,
    align_labels,
    kplus,
    load_pendigits,
    stratified_indices,
    write_dat_and_csv as _write_dat_and_csv,
)
from experiments.data_prep.prepare_zhengmix8eq import prepare_zhengmix8eq_split
from experiments.svi.export_latex import ALL_BENCHMARKS, LATEX_PREAMBLE, SUITES
from experiments.svi.run_benchmarks import (
    _chunked_assign,
    _ensure_dbpedia14_centered_memmaps,
    _eval_kplus,
    _indep_G0,
    _preprocess_cifar_vmf,
    _stratified_subset,
)


def run_cifar10_realization(seed=42, n_pts=800):
    print(f"Running CIFAR-10-DINOv2 scatter realization (seed={seed})...", flush=True)
    d = np.load(DATA_DIR / "cifar_dinov2" / "cifar10_dinov2_pca16.npz", allow_pickle=False)
    Y_tr = np.asarray(d["X_tr"], dtype=np.float64)
    Y_te = np.asarray(d["X_te"], dtype=np.float64)
    y_te = np.asarray(d["y_te"], dtype=np.int32)
    vis_idx = np.asarray(d["vis_idx"], dtype=np.int64)
    tsne_xy = np.asarray(d["tsne_xy"], dtype=np.float64)
    d.close()

    sub = stratified_indices(y_te[vis_idx], n_pts, seed=42)
    vis_idx = vis_idx[sub]
    tsne_xy = tsne_xy[sub]

    T, sF, a0, b0 = 40, 48.0, 1.0, 0.3
    G0 = _indep_G0(Y_tr, sF)
    common = dict(T=T, G0=G0, use_hyperprior=True, init="multiscale_random", init_size=4000, random_state=seed)
    fit_kw = dict(n_iter=250, batch_size=1024, tau0=2.0, kappa0=0.55, elbo_every=0, elbo_size=10000, n_restarts=8, verbose=False)

    builders = {
        "MFM": ("MFM", lambda: TiedMFM_GaussianIndep(Y_tr, a0=a0, b0=b0, sort_atoms=True, **common)),
        "DP": ("DP", lambda: DPMixtureSVI_GaussianIndep(Y_tr, s1=a0, s2=b0, **common)),
        "SFM01": ("SFM", lambda: FiniteMixtureSVI_GaussianIndep(Y_tr, alpha0=0.01 * T, **common)),
        "SFM1": ("SFM", lambda: FiniteMixtureSVI_GaussianIndep(Y_tr, alpha0=1.0 * T, **common)),
    }

    y_vis = y_te[vis_idx]
    tsne_3d = TSNE(n_components=3, perplexity=30, random_state=42).fit_transform(Y_te[vis_idx])
    df = pd.DataFrame({
        "x": tsne_xy[:, 0],
        "y": tsne_xy[:, 1],
        "x3": tsne_3d[:, 0],
        "y3": tsne_3d[:, 1],
        "z3": tsne_3d[:, 2],
        "GT": y_vis.astype(int) % 20,
    })
    stats = {}
    for key, (kind, fn) in builders.items():
        m = fn().fit(**fit_kw)
        kp, _ = kplus(m, kind, Y_te)
        z_all = m.assign(Y_te)
        ari = float(adjusted_rand_score(y_te, z_all))
        _, z_vis_al = align_labels(y_vis, z_all[vis_idx])
        df[key] = z_vis_al % 20
        stats[key] = (kp, ari)
        del m
        gc.collect()
    return df, stats


def run_pendigits_realization(seed=5, n_pts=800):
    print(f"Running UCI Pendigits scatter realization (seed={seed})...", flush=True)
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

    T, sF, a0, b0 = 35, 20.0, 1.0, 0.3
    G0 = _indep_G0(Xp, sF)
    common = dict(T=T, G0=G0, use_hyperprior=True, init="random", init_size=None, random_state=seed)
    fit_kw = dict(n_iter=500, batch_size=256, tau0=2.0, kappa0=0.55, elbo_every=0, elbo_size=None, n_restarts=8, verbose=False)

    builders = {
        "MFM": ("MFM", lambda: TiedMFM_GaussianIndep(Xp, a0=a0, b0=b0, sort_atoms=True, **common)),
        "DP": ("DP", lambda: DPMixtureSVI_GaussianIndep(Xp, s1=a0, s2=b0, **common)),
        "SFM01": ("SFM", lambda: FiniteMixtureSVI_GaussianIndep(Xp, alpha0=0.01 * T, **common)),
        "SFM1": ("SFM", lambda: FiniteMixtureSVI_GaussianIndep(Xp, alpha0=1.0 * T, **common)),
    }

    vis = stratified_indices(y_held, n_pts, seed=42)
    xy = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(held[vis])
    xyz = TSNE(n_components=3, perplexity=30, random_state=42).fit_transform(held[vis])
    df = pd.DataFrame({
        "x": xy[:, 0],
        "y": xy[:, 1],
        "x3": xyz[:, 0],
        "y3": xyz[:, 1],
        "z3": xyz[:, 2],
        "GT": y_held[vis].astype(int) % 20,
    })
    stats = {}
    for key, (kind, fn) in builders.items():
        m = fn().fit(**fit_kw)
        kp, _ = kplus(m, kind, held)
        z = m.assign(held)
        ari = float(adjusted_rand_score(y_held, z))
        _, z_al = align_labels(y_held[vis], z[vis])
        df[key] = z_al % 20
        stats[key] = (kp, ari)
        del m
        gc.collect()
    return df, stats


def run_dbpedia14_realization(seed=43, n_pts=800):
    print(f"Running DBPedia-14 scatter realization (seed={seed}, n_pts={n_pts})...", flush=True)
    d = np.load(DATA_DIR / "dbpedia14" / "dbpedia14_bge_pca20.npz", allow_pickle=False)
    Y_tr = np.asarray(d["X_tr"], dtype=np.float64)
    Y_te = np.asarray(d["X_te"], dtype=np.float64)
    y_te = np.asarray(d["y_te"], dtype=np.int32)
    d.close()

    te10k_idx = _stratified_subset(y_te, 10000, seed=42)
    Y_te_10k = Y_te[te10k_idx]
    vis_idx = stratified_indices(y_te, n_pts, seed=42)
    y_vis = y_te[vis_idx]

    T, sF, a0, b0 = 50, 72.0, 1.0, 0.3
    G0 = _indep_G0(Y_tr, sF)
    common = dict(T=T, G0=G0, use_hyperprior=True, init="multiscale_random", init_size=5000, random_state=seed)
    fit_kw = dict(n_iter=250, batch_size=1024, tau0=2.0, kappa0=0.55, elbo_every=0, elbo_size=15000, n_restarts=10, verbose=False)

    builders = {
        "MFM": ("MFM", lambda: TiedMFM_GaussianIndep(Y_tr, a0=a0, b0=b0, sort_atoms=True, **common)),
        "DP": ("DP", lambda: DPMixtureSVI_GaussianIndep(Y_tr, s1=a0, s2=b0, **common)),
        "SFM01": ("SFM", lambda: FiniteMixtureSVI_GaussianIndep(Y_tr, alpha0=0.01 * T, **common)),
        "SFM1": ("SFM", lambda: FiniteMixtureSVI_GaussianIndep(Y_tr, alpha0=1.0 * T, **common)),
    }

    xy = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(Y_te[vis_idx])
    xyz = TSNE(n_components=3, perplexity=30, random_state=42).fit_transform(Y_te[vis_idx])
    df = pd.DataFrame({
        "x": xy[:, 0],
        "y": xy[:, 1],
        "x3": xyz[:, 0],
        "y3": xyz[:, 1],
        "z3": xyz[:, 2],
        "GT": y_vis.astype(int) % 20,
    })
    stats = {}
    for key, (kind, fn) in builders.items():
        m = fn().fit(**fit_kw)
        kp, _ = kplus(m, kind, Y_te_10k)
        z_all = _chunked_assign(m, Y_te, chunk_size=10000)
        ari = float(adjusted_rand_score(y_te, z_all))
        _, z_vis_al = align_labels(y_vis, z_all[vis_idx])
        df[key] = z_vis_al % 20
        stats[key] = (kp, ari)
        del m
        gc.collect()
    return df, stats


def run_cifar10_vmf_realization(seed=42, n_pts=800, kappa=20.0, preprocess="center"):
    print(f"Running CIFAR-10-vMF768 scatter realization (kappa={kappa:g}, seed={seed})...", flush=True)
    d = np.load(DATA_DIR / "cifar_dinov2" / "cifar10_dinov2_cls.npz", allow_pickle=False)
    X_tr, X_te, y_te = d["X_tr"], d["X_te"], np.asarray(d["y_te"], dtype=np.int32)
    d.close()
    X_tr, X_te = _preprocess_cifar_vmf(X_tr, X_te, preprocess)

    vis_idx = stratified_indices(y_te, n_pts, seed=42)
    y_vis = y_te[vis_idx]
    vis_pca = PCA(n_components=50, random_state=42).fit_transform(np.asarray(X_te[vis_idx], dtype=np.float64))
    xy = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(vis_pca)
    xyz = TSNE(n_components=3, perplexity=30, random_state=42).fit_transform(vis_pca)

    T, a0, b0 = 40, 1.0, 0.3
    common = dict(init="multiscale_random", init_size=4000, kappa=float(kappa),
                  learn_shared_kappa=False, normalize_input=True, random_state=seed)
    fit_kw = dict(n_iter=250, batch_size=1024, tau0=2.0, kappa0=0.55,
                  elbo_every=0, elbo_size=10000, n_restarts=8, verbose=False)

    builders = {
        "MFM": ("MFM", lambda: TiedMFM_vMF(X_tr, T=T, a0=a0, b0=b0, sort_atoms=True, **common)),
        "DP": ("DP", lambda: DPMixtureSVI_vMF(X_tr, T=T, s1=a0, s2=b0, **common)),
        "SFM01": ("SFM", lambda: FiniteMixtureSVI_vMF(X_tr, T=T, alpha0=0.01 * T, **common)),
        "SFM1": ("SFM", lambda: FiniteMixtureSVI_vMF(X_tr, T=T, alpha0=1.0 * T, **common)),
    }

    df = pd.DataFrame({
        "x": xy[:, 0], "y": xy[:, 1],
        "x3": xyz[:, 0], "y3": xyz[:, 1], "z3": xyz[:, 2],
        "GT": y_vis.astype(int) % 20,
    })
    stats = {}
    for key, (kind, fn) in builders.items():
        m = fn().fit(**fit_kw)
        kp, _ = _eval_kplus(m, kind, X_te)
        z_all = m.assign(X_te)
        ari = float(adjusted_rand_score(y_te, z_all))
        _, z_vis_al = align_labels(y_vis, z_all[vis_idx])
        df[key] = z_vis_al % 20
        stats[key] = (kp, ari)
        del m
        gc.collect()
    return df, stats


def run_dbpedia14_vmf_realization(seed=42, n_pts=800, kappa=37.0, preprocess="center"):
    print(f"Running DBPedia-14-vMF768 scatter realization (kappa={kappa:g}, seed={seed})...", flush=True)
    if preprocess == "center":
        tr_path, te_path = _ensure_dbpedia14_centered_memmaps()
    else:
        tr_path = DATA_DIR / "dbpedia14" / "bge_base_train_cls_f16.npy"
        te_path = DATA_DIR / "dbpedia14" / "bge_base_test_cls_f16.npy"
    db_tr = np.load(tr_path, mmap_mode="r")
    db_te = np.load(te_path, mmap_mode="r")
    y_db = np.asarray(np.load(DATA_DIR / "dbpedia14" / "y_test.npy"), dtype=np.int32)

    sub_idx = _stratified_subset(y_db, 10000, seed=42)
    db_te_10k = np.asarray(db_te[sub_idx], dtype=np.float32)
    vis_idx = stratified_indices(y_db, n_pts, seed=42)
    y_vis = y_db[vis_idx]
    vis_pca = PCA(n_components=50, random_state=42).fit_transform(np.asarray(db_te[vis_idx], dtype=np.float64))
    xy = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(vis_pca)
    xyz = TSNE(n_components=3, perplexity=30, random_state=42).fit_transform(vis_pca)

    T, a0, b0 = 50, 1.0, 0.3
    common = dict(init="multiscale_random", init_size=5000, kappa=float(kappa),
                  learn_shared_kappa=False, normalize_input=True, random_state=seed)
    fit_kw = dict(n_iter=250, batch_size=1024, tau0=2.0, kappa0=0.55,
                  elbo_every=0, elbo_size=15000, n_restarts=10, verbose=False)

    builders = {
        "MFM": ("MFM", lambda: TiedMFM_vMF(db_tr, T=T, a0=a0, b0=b0, sort_atoms=True, **common)),
        "DP": ("DP", lambda: DPMixtureSVI_vMF(db_tr, T=T, s1=a0, s2=b0, **common)),
        "SFM01": ("SFM", lambda: FiniteMixtureSVI_vMF(db_tr, T=T, alpha0=0.01 * T, **common)),
        "SFM1": ("SFM", lambda: FiniteMixtureSVI_vMF(db_tr, T=T, alpha0=1.0 * T, **common)),
    }

    df = pd.DataFrame({
        "x": xy[:, 0], "y": xy[:, 1],
        "x3": xyz[:, 0], "y3": xyz[:, 1], "z3": xyz[:, 2],
        "GT": y_vis.astype(int) % 20,
    })
    stats = {}
    for key, (kind, fn) in builders.items():
        m = fn().fit(**fit_kw)
        kp, _ = _eval_kplus(m, kind, db_te_10k)
        z_all = _chunked_assign(m, db_te, chunk_size=10000)
        ari = float(adjusted_rand_score(y_db, z_all))
        _, z_vis_al = align_labels(y_vis, z_all[vis_idx])
        df[key] = z_vis_al % 20
        stats[key] = (kp, ari)
        del m
        gc.collect()
    return df, stats


def run_zhengmix8eq_realization(seed=42, n_pts=800):
    print(f"Running PBMC-8 (Zhengmix8eq) scatter realization (seed={seed})...", flush=True)
    Y_tr, y_tr, Y_te, y_te = prepare_zhengmix8eq_split(V=1000, seed=seed, count_mode="median_norm")
    vis_idx = stratified_indices(y_te, n_pts, seed=42)
    y_vis = y_te[vis_idx]
    X_vis = np.log1p(Y_te[vis_idx].toarray() if sp.issparse(Y_te) else np.asarray(Y_te[vis_idx], dtype=np.float64))
    vis_pca = PCA(n_components=min(50, X_vis.shape[1]), random_state=42).fit_transform(X_vis)
    xy = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(vis_pca)
    xyz = TSNE(n_components=3, perplexity=30, random_state=42).fit_transform(vis_pca)

    T, a0, b0 = 25, 1.0, 0.3
    common = dict(a_dir0=0.1, include_log_h=True, init="multiscale_random",
                  init_size=min(2000, Y_tr.shape[0]), random_state=seed)
    fit_kw = dict(n_iter=400, batch_size=256, tau0=2.0, kappa0=0.55,
                  elbo_every=0, elbo_size=None, n_restarts=8, verbose=False)

    builders = {
        "MFM": ("MFM", lambda: TiedMFM_Multinomial(Y_tr, T=T, a0=a0, b0=b0, sort_atoms=True, **common)),
        "DP": ("DP", lambda: DPMixtureSVI_Multinomial(Y_tr, T=T, s1=a0, s2=b0, **common)),
        "SFM01": ("SFM", lambda: FiniteMixtureSVI_Multinomial(Y_tr, T=T, alpha0=0.01 * T, **common)),
        "SFM1": ("SFM", lambda: FiniteMixtureSVI_Multinomial(Y_tr, T=T, alpha0=1.0 * T, **common)),
    }

    df = pd.DataFrame({
        "x": xy[:, 0], "y": xy[:, 1],
        "x3": xyz[:, 0], "y3": xyz[:, 1], "z3": xyz[:, 2],
        "GT": y_vis.astype(int) % 20,
    })
    stats = {}
    for key, (kind, fn) in builders.items():
        m = fn().fit(**fit_kw)
        kp, _ = _eval_kplus(m, kind, Y_te)
        z_all = m.assign(Y_te)
        ari = float(adjusted_rand_score(y_te, z_all))
        _, z_vis_al = align_labels(y_vis, z_all[vis_idx])
        df[key] = z_vis_al % 20
        stats[key] = (kp, ari)
        del m
        gc.collect()
    return df, stats


def run_ng20_realization(seed=42, n_pts=800):
    print(f"Running 20 Newsgroups scatter realization (seed={seed})...", flush=True)
    d = np.load(DATA_DIR / "newsgroups20" / "ng20_v2000.npz", allow_pickle=False)
    Y_tr = sp.csr_matrix(np.asarray(d["X_tr"], dtype=np.float64))
    Y_te = sp.csr_matrix(np.asarray(d["X_te"], dtype=np.float64))
    y_te = np.asarray(d["y_te"], dtype=np.int32)
    d.close()

    vis_idx = stratified_indices(y_te, n_pts, seed=42)
    y_vis = y_te[vis_idx]
    X_vis_tfidf = TfidfTransformer().fit_transform(Y_te[vis_idx])
    vis_svd = TruncatedSVD(n_components=50, random_state=42).fit_transform(X_vis_tfidf)
    xy = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(vis_svd)
    xyz = TSNE(n_components=3, perplexity=30, random_state=42).fit_transform(vis_svd)

    T, a0, b0 = 60, 1.0, 0.3
    common = dict(a_dir0=1.0, include_log_h=True, init="multiscale_random",
                  init_size=4000, random_state=seed)
    fit_kw = dict(n_iter=400, batch_size=512, tau0=2.0, kappa0=0.55,
                  elbo_every=0, elbo_size=None, n_restarts=8, verbose=False)

    builders = {
        "MFM": ("MFM", lambda: TiedMFM_Multinomial(Y_tr, T=T, a0=a0, b0=b0, sort_atoms=True, **common)),
        "DP": ("DP", lambda: DPMixtureSVI_Multinomial(Y_tr, T=T, s1=a0, s2=b0, **common)),
        "SFM01": ("SFM", lambda: FiniteMixtureSVI_Multinomial(Y_tr, T=T, alpha0=0.01 * T, **common)),
        "SFM1": ("SFM", lambda: FiniteMixtureSVI_Multinomial(Y_tr, T=T, alpha0=1.0 * T, **common)),
    }

    df = pd.DataFrame({
        "x": xy[:, 0], "y": xy[:, 1],
        "x3": xyz[:, 0], "y3": xyz[:, 1], "z3": xyz[:, 2],
        "GT": y_vis.astype(int) % 20,
    })
    stats = {}
    for key, (kind, fn) in builders.items():
        m = fn().fit(**fit_kw)
        kp, _ = _eval_kplus(m, kind, Y_te)
        z_all = m.assign(Y_te)
        ari = float(adjusted_rand_score(y_te, z_all))
        _, z_vis_al = align_labels(y_vis, z_all[vis_idx])
        df[key] = z_vis_al % 20
        stats[key] = (kp, ari)
        del m
        gc.collect()
    return df, stats


def write_qK_bar_tex(out_dir: Path):
    """Preserve user's edited 3-by-1 MFM-SVI posterior q(K) bar chart style."""
    tex = LATEX_PREAMBLE.replace(
        r"\documentclass[varwidth]{standalone}",
        r"\documentclass[varwidth=22cm,border=2pt]{standalone}",
    ).replace(
        r"\usepackage{pgfplots}" + "\n" + r"\pgfplotsset{compat=1.18}",
        r"\usepackage{pgfplots}" + "\n" + r"\pgfplotsset{compat=1.18}" + "\n" + r"\usepgfplotslibrary{groupplots}",
    ) + r"""\scalebox{1}{
\begin{tikzpicture}
	\begin{groupplot}[
		group style={
			group size=3 by 1,
			horizontal sep=1.15cm,
		},
		ybar,
		/pgf/bar width=5.5pt,
		height=5.2cm,
		width=5.6cm,
		ymin=0,
		ylabel style={yshift=-0.20cm},
		tick label style={font=\footnotesize},
		title style={font=\normalsize, yshift=-0.1cm},
		xlabel style={font=\normalsize},
		ylabel style={font=\normalsize},
		]
		% Panel (a): CIFAR-10-DINOv2
		\nextgroupplot[
			title={(a) CIFAR-10 ($K_{\mathrm{true}}=10$)},
			xmin=6.5, xmax=18.5,
			ymax=0.48,
			xtick={8, 10, 12, 14, 16, 18},
			xlabel={$K$},
			ylabel={Mean posterior $q(K)$},
			]
			\addplot [draw=red, fill=red!65, line width=0.7pt] table [x=k, y expr=\thisrow{qK_mean}] {Data/mfm_qK_cifar10.dat};
			\draw [dotted, black, line width=0.9pt] (axis cs:10, 0) -- (axis cs:10, 0.48);
			\node[anchor=north west, font=\scriptsize] at (axis cs:10.2, 0.46) {$K_{\mathrm{true}}=10$};

		% Panel (b): UCI Pendigits
		\nextgroupplot[
			title={(b) UCI Pendigits ($K_{\mathrm{true}}=10$)},
			xmin=7.5, xmax=20.5,
			ymax=0.28,
			xtick={8, 10, 12, 14, 16, 18, 20},
			xlabel={$K$},
			]
			\addplot [draw=red, fill=red!65, line width=0.7pt] table [x=k, y expr=\thisrow{qK_mean}] {Data/mfm_qK_pendigits.dat};
			\draw [dotted, black, line width=0.9pt] (axis cs:10, 0) -- (axis cs:10, 0.28);
			\node[anchor=north west, font=\scriptsize] at (axis cs:10.2, 0.265) {$K_{\mathrm{true}}=10$};

		% Panel (c): DBPedia-14-BGE
		\nextgroupplot[
			title={(c) DBPedia-14 ($K_{\mathrm{true}}=14$)},
			/pgf/bar width=3.6pt,
			xmin=11.5, xmax=35.5,
			ymax=0.26,
			xtick={14, 18, 22, 26, 30, 34},
			xlabel={$K$},
			]
			\addplot [draw=red, fill=red!65, line width=0.7pt] table [x=k, y expr=\thisrow{qK_mean}] {Data/mfm_qK_dbpedia14.dat};
			\draw [dotted, black, line width=0.9pt] (axis cs:14, 0) -- (axis cs:14, 0.26);
			\node[anchor=north west, font=\scriptsize] at (axis cs:14.3, 0.25) {$K_{\mathrm{true}}=14$};
	\end{groupplot}
\end{tikzpicture}
}
\end{document}
"""
    (out_dir / "fig_mfm_qK_bars.tex").write_text(tex, encoding="utf-8")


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

_SVI_ROW_META = {
    "cifar10": ("CIFAR-10", 10, "Data/scatter_cifar10.dat", 0.85),
    "cifar10_vmf": ("CIFAR-10 (vMF768)", 10, "Data/scatter_cifar10_vmf.dat", 0.85),
    "pendigits": ("UCI Pendigits", 10, "Data/scatter_pendigits.dat", 0.75),
    "dbpedia14": ("DBPedia-14", 14, "Data/scatter_dbpedia14.dat", 0.65),
    "dbpedia14_vmf": ("DBPedia-14 (vMF768)", 14, "Data/scatter_dbpedia14_vmf.dat", 0.65),
    "zhengmix8eq": ("PBMC-8", 8, "Data/scatter_zhengmix8eq.dat", 0.75),
    "ng20": ("20 Newsgroups", 20, "Data/scatter_ng20.dat", 0.65),
}


def _svi_groupplot_preamble() -> str:
    return LATEX_PREAMBLE.replace(
        r"\documentclass[border=2pt]{standalone}",
        r"\documentclass[varwidth=22cm,border=2pt]{standalone}",
    ).replace(
        r"\usepackage{pgfplots}" + "\n" + r"\pgfplotsset{compat=1.18}",
        r"\usepackage{pgfplots}" + "\n" + r"\pgfplotsset{compat=1.18}" + "\n" + r"\usepgfplotslibrary{groupplots}",
    )


def _build_svi_scatter_tex(keys: list[str], all_stats: dict, dim: int) -> str:
    cols = [
        ("GT", r"\textbf{Ground Truth}"),
        ("MFM", r"\textcolor{red}{\textbf{MFM-SVI (prop.)}}"),
        ("DP", r"\textbf{DP-SVI}"),
        ("SFM01", r"\textbf{SFM-SVI ($e_0=0.01$)}"),
        ("SFM1", r"\textbf{SFM-SVI ($e_0=1.0$)}"),
    ]

    row_blocks = []
    row_nodes = []
    for row_idx, key in enumerate(keys):
        row_label, k_true, dat_rel, ms = _SVI_ROW_META[key]
        st_d = all_stats[key]
        out_p = [f"\t\t% ==================== ROW {row_idx + 1}: {row_label.upper()} ===================="]
        for col_key, col_hdr in cols:
            if col_key == "GT":
                t_line = (
                    f"{col_hdr}\\\\$K_{{\\mathrm{{true}}}}={k_true}$"
                    if row_idx == 0 else f"$K_{{\\mathrm{{true}}}}={k_true}$"
                )
                yl_line = f"\n\t\t\tylabel={{\\textbf{{{row_label}}}}}," if dim == 2 else ""
            else:
                kp_v, ari_v = st_d[col_key]
                met_line = f"$K_+={kp_v:.1f}$, ARI$={ari_v:.2f}$"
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
        axis_opts = """		width=4.05cm,
		height=3.45cm,
		ticks=none,"""
        vsep = "0.65cm" if len(keys) == 1 else "1.15cm"
        nodes_str = ""
    else:
        axis_opts = """		width=4.15cm,
		height=3.70cm,
		view={35}{25},
		ticks=none,
		axis lines=box,
		axis line style={draw=black!35, line width=0.4pt},
		enlargelimits=0.05,"""
        vsep = "0.90cm" if len(keys) == 1 else "1.25cm"
        nodes_str = "\n" + "\n".join(row_nodes)

    body = rf"""{_TAB20_CM}
\scalebox{{1}}{{
\begin{{tikzpicture}}
	\begin{{groupplot}}[
		group style={{
			group name=gp,
			group size={len(cols)} by {len(keys)},
			horizontal sep=0.38cm,
			vertical sep={vsep},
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
}}
\end{{document}}
"""
    return _svi_groupplot_preamble() + body


def write_scatter_grid_tex(out_dir: Path, all_stats: dict):
    """Write legacy 5-by-1 grid plus complete 2D & 3D scatter grids and per-dataset .tex files."""
    if all(k in all_stats for k in ("cifar10", "pendigits", "dbpedia14")):
        c10 = all_stats["cifar10"]
        pdg = all_stats["pendigits"]
        dbp = all_stats["dbpedia14"]
        legacy_tex = _svi_groupplot_preamble() + rf"""{_TAB20_CM}
\scalebox{{1}}{{
\begin{{tikzpicture}}
	\begin{{groupplot}}[
		group style={{
			group size=5 by 1,
			horizontal sep=0.38cm,
			vertical sep=0.65cm,
		}},
		width=4.05cm,
		height=3.45cm,
		ticks=none,
		colormap name=tab20,
		point meta min=0,
		point meta max=19,
		title style={{font=\scriptsize, align=center, yshift=-0.10cm}},
		ylabel style={{font=\footnotesize, yshift=-0.1cm}},
		]
		% ==================== ROW 1: CIFAR-10-DINOv2 ====================
		\nextgroupplot[
			title={{\textbf{{Ground Truth}}\\$K_{{\mathrm{{true}}}}=10$}},
			ylabel={{\textbf{{CIFAR-10}}}},
			]
			\addplot [scatter, only marks, mark=*, mark size=0.85pt, scatter src=explicit] table [x=x, y=y, meta=GT] {{Data/scatter_cifar10.dat}};

		\nextgroupplot[
			title={{\textcolor{{red}}{{\textbf{{MFM-SVI (prop.)}}}}\\$K_+={c10['MFM'][0]:.1f}$, ARI$={c10['MFM'][1]:.2f}$}},
			]
			\addplot [scatter, only marks, mark=*, mark size=0.85pt, scatter src=explicit] table [x=x, y=y, meta=MFM] {{Data/scatter_cifar10.dat}};

		\nextgroupplot[
			title={{\textbf{{DP-SVI}}\\$K_+={c10['DP'][0]:.1f}$, ARI$={c10['DP'][1]:.2f}$}},
			]
			\addplot [scatter, only marks, mark=*, mark size=0.85pt, scatter src=explicit] table [x=x, y=y, meta=DP] {{Data/scatter_cifar10.dat}};

		\nextgroupplot[
			title={{\textbf{{SFM-SVI ($e_0=0.01$)}}\\$K_+={c10['SFM01'][0]:.1f}$, ARI$={c10['SFM01'][1]:.2f}$}},
			]
			\addplot [scatter, only marks, mark=*, mark size=0.85pt, scatter src=explicit] table [x=x, y=y, meta=SFM01] {{Data/scatter_cifar10.dat}};

		\nextgroupplot[
			title={{\textbf{{SFM-SVI ($e_0=1.0$)}}\\$K_+={c10['SFM1'][0]:.1f}$, ARI$={c10['SFM1'][1]:.2f}$}},
			]
			\addplot [scatter, only marks, mark=*, mark size=0.85pt, scatter src=explicit] table [x=x, y=y, meta=SFM1] {{Data/scatter_cifar10.dat}};

		% ==================== ROW 2: UCI PENDIGITS ====================
%		\nextgroupplot[
%			title={{\textbf{{Ground Truth}}\\$K_{{\mathrm{{true}}}}=10$}},
%			ylabel={{\textbf{{UCI Pendigits}}}},
%			]
%			\addplot [scatter, only marks, mark=*, mark size=0.75pt, scatter src=explicit] table [x=x, y=y, meta=GT] {{Data/scatter_pendigits.dat}};
%
%		\nextgroupplot[
%			title={{\textcolor{{red}}{{\textbf{{MFM-SVI}}}}\\$K_+={pdg['MFM'][0]:.1f}$, ARI$={pdg['MFM'][1]:.2f}$}},
%			]
%			\addplot [scatter, only marks, mark=*, mark size=0.75pt, scatter src=explicit] table [x=x, y=y, meta=MFM] {{Data/scatter_pendigits.dat}};
%
%		\nextgroupplot[
%			title={{\textbf{{DP-SVI}}\\$K_+={pdg['DP'][0]:.1f}$, ARI$={pdg['DP'][1]:.2f}$}},
%			]
%			\addplot [scatter, only marks, mark=*, mark size=0.75pt, scatter src=explicit] table [x=x, y=y, meta=DP] {{Data/scatter_pendigits.dat}};
%
%		\nextgroupplot[
%			title={{\textbf{{SFM ($e_0=0.01$)}}\\$K_+={pdg['SFM01'][0]:.1f}$, ARI$={pdg['SFM01'][1]:.2f}$}},
%			]
%			\addplot [scatter, only marks, mark=*, mark size=0.75pt, scatter src=explicit] table [x=x, y=y, meta=SFM01] {{Data/scatter_pendigits.dat}};
%
%		\nextgroupplot[
%			title={{\textbf{{SFM ($e_0=1.0$)}}\\$K_+={pdg['SFM1'][0]:.1f}$, ARI$={pdg['SFM1'][1]:.2f}$}},
%			]
%			\addplot [scatter, only marks, mark=*, mark size=0.75pt, scatter src=explicit] table [x=x, y=y, meta=SFM1] {{Data/scatter_pendigits.dat}};
%
%		% ==================== ROW 3: DBPEDIA-14 ====================
%		\nextgroupplot[
%			title={{\textbf{{Ground Truth}}\\$K_{{\mathrm{{true}}}}=14$}},
%			ylabel={{\textbf{{DBPedia-14}}}},
%			]
%			\addplot [scatter, only marks, mark=*, mark size=0.65pt, scatter src=explicit] table [x=x, y=y, meta=GT] {{Data/scatter_dbpedia14.dat}};
%
%		\nextgroupplot[
%			title={{\textcolor{{red}}{{\textbf{{MFM-SVI}}}}\\$K_+={dbp['MFM'][0]:.1f}$, ARI$={dbp['MFM'][1]:.2f}$}},
%			]
%			\addplot [scatter, only marks, mark=*, mark size=0.65pt, scatter src=explicit] table [x=x, y=y, meta=MFM] {{Data/scatter_dbpedia14.dat}};
%
%		\nextgroupplot[
%			title={{\textbf{{DP-SVI}}\\$K_+={dbp['DP'][0]:.1f}$, ARI$={dbp['DP'][1]:.2f}$}},
%			]
%			\addplot [scatter, only marks, mark=*, mark size=0.65pt, scatter src=explicit] table [x=x, y=y, meta=DP] {{Data/scatter_dbpedia14.dat}};
%
%		\nextgroupplot[
%			title={{\textbf{{SFM ($e_0=0.01$)}}\\$K_+={dbp['SFM01'][0]:.1f}$, ARI$={dbp['SFM01'][1]:.2f}$}},
%			]
%			\addplot [scatter, only marks, mark=*, mark size=0.65pt, scatter src=explicit] table [x=x, y=y, meta=SFM01] {{Data/scatter_dbpedia14.dat}};
%
%		\nextgroupplot[
%			title={{\textbf{{SFM ($e_0=1.0$)}}\\$K_+={dbp['SFM1'][0]:.1f}$, ARI$={dbp['SFM1'][1]:.2f}$}},
%			]
%			\addplot [scatter, only marks, mark=*, mark size=0.65pt, scatter src=explicit] table [x=x, y=y, meta=SFM1] {{Data/scatter_dbpedia14.dat}};
	\end{{groupplot}}
\end{{tikzpicture}}
}}
\end{{document}}
"""
        (out_dir / "fig_clustering_scatter_grid.tex").write_text(legacy_tex, encoding="utf-8")

    avail_keys = [k for k in ALL_BENCHMARKS if k in all_stats]
    if avail_keys:
        (out_dir / "fig_clustering_scatter_grid_2d.tex").write_text(
            _build_svi_scatter_tex(avail_keys, all_stats, dim=2), encoding="utf-8"
        )
        (out_dir / "fig_clustering_scatter_grid_3d.tex").write_text(
            _build_svi_scatter_tex(avail_keys, all_stats, dim=3), encoding="utf-8"
        )
        for k in avail_keys:
            (out_dir / f"fig_scatter_2d_{k}.tex").write_text(
                _build_svi_scatter_tex([k], all_stats, dim=2), encoding="utf-8"
            )
            (out_dir / f"fig_scatter_3d_{k}.tex").write_text(
                _build_svi_scatter_tex([k], all_stats, dim=3), encoding="utf-8"
            )


def main():
    ap = argparse.ArgumentParser(description="Generate SVI q(K) bar-graph and 2D/3D scatter-grid pgfplots figures.")
    ap.add_argument("--out-dir", default=str(OUTPUTS_DIR / "svi_benchmarks"))
    ap.add_argument("--suite", choices=list(SUITES.keys()), default="all")
    ap.add_argument("--benchmarks", nargs="+", choices=list(ALL_BENCHMARKS), default=None)
    ap.add_argument("--n-pts", type=int, default=800)
    ap.add_argument("--cifar-kappa", type=float, default=20.0)
    ap.add_argument("--dbpedia-kappa", type=float, default=37.0)
    ap.add_argument("--vmf-preprocess", choices=["center", "raw"], default="center")
    ap.add_argument("--tex-only", action="store_true", help="Regenerate .tex files from existing realization_stats.json without refitting")
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    data_dir = out_dir / "Data"
    data_dir.mkdir(parents=True, exist_ok=True)

    stats_path = out_dir / "realization_stats.json"
    if args.tex_only:
        all_stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
        write_scatter_grid_tex(out_dir, all_stats)
        print(f"Regenerated SVI scatter .tex files in {time.perf_counter()-t0:.1f}s", flush=True)
        return

    archive_path = out_dir / "all_results.json"
    archive = json.loads(archive_path.read_text(encoding="utf-8")) if archive_path.exists() else {}

    for bk in ("cifar10", "pendigits", "dbpedia14"):
        if bk in archive and "mean_qK" in archive[bk] and "MFM" in archive[bk]["mean_qK"]:
            qk = np.asarray(archive[bk]["mean_qK"]["MFM"], dtype=float)
            qe = np.asarray(archive[bk]["mean_qK"].get("FMELBO", [0.0] * len(qk)), dtype=float)
            df_q = pd.DataFrame({
                "k": np.arange(1, len(qk) + 1),
                "qK_mean": qk,
                "FMELBO_qK": qe,
            })
            _write_dat_and_csv(df_q, data_dir, f"mfm_qK_{bk}")
            print(f"Wrote Data/mfm_qK_{bk}.dat from archive (E[K]={np.sum(np.arange(1, len(qk)+1)*qk):.2f})", flush=True)

    selected = list(args.benchmarks) if args.benchmarks is not None else list(SUITES[args.suite])
    all_stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}

    runners = {
        "cifar10": lambda: run_cifar10_realization(seed=42, n_pts=args.n_pts),
        "cifar10_vmf": lambda: run_cifar10_vmf_realization(seed=42, n_pts=args.n_pts, kappa=args.cifar_kappa, preprocess=args.vmf_preprocess),
        "pendigits": lambda: run_pendigits_realization(seed=5, n_pts=args.n_pts),
        "dbpedia14": lambda: run_dbpedia14_realization(seed=43, n_pts=args.n_pts),
        "dbpedia14_vmf": lambda: run_dbpedia14_vmf_realization(seed=42, n_pts=args.n_pts, kappa=args.dbpedia_kappa, preprocess=args.vmf_preprocess),
        "zhengmix8eq": lambda: run_zhengmix8eq_realization(seed=42, n_pts=args.n_pts),
        "ng20": lambda: run_ng20_realization(seed=42, n_pts=args.n_pts),
    }

    for bk in selected:
        if bk not in runners:
            continue
        df_b, st_b = runners[bk]()
        _write_dat_and_csv(df_b, data_dir, f"scatter_{bk}")
        all_stats[bk] = {m: [float(v[0]), float(v[1])] for m, v in st_b.items()}

    stats_path.write_text(json.dumps(all_stats, indent=2), encoding="utf-8")
    if all(bk in archive for bk in ("cifar10", "pendigits", "dbpedia14")):
        write_qK_bar_tex(out_dir)
    write_scatter_grid_tex(out_dir, all_stats)
    print(f"\nGenerated qK + 2D/3D scatter .dat and .tex files in {time.perf_counter()-t0:.1f}s")
    for k in selected:
        if k in all_stats:
            st = all_stats[k]
            print(f"  {k:14s}: " + " | ".join(f"{m} K+={v[0]:.1f}, ARI={v[1]:.3f}" for m, v in st.items()))


if __name__ == "__main__":
    main()
