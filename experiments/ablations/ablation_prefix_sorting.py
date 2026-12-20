#!/usr/bin/env python
"""Task 1.1: DP-VI fairness & prefix-ordering (sort_until) ablation.

Evaluates:
  - DP-CAVI / DP-SVI without stick sorting (sort_until=0) vs. weight-descending
    stick sorting (sort_until=5 and sort_until=25).
  - MFM-CAVI / sMFM-CAVI / MFM-SVI / sMFM-SVI with sort_until=0 (sort_atoms=False)
    vs. default sort_until (5 for separate-Dirichlet, 25 for shared-Dirichlet).

Benchmarks (matching Table tab:app_hparams):
  A. CAVI -- Hetero8 (N=500, p=4, K=8, T=25, s_G=20, kmeans, 5 restarts, 10 trials)
  B. SVI  -- Pendigits (N=9492/1500, p=10 PCA, K=10, T=35, s_G=5, random, 20 restarts, 5 seeds)
  C. SVI  -- CIFAR-10 centered DINOv2 vMF (N=50000/10000, p=768, kappa=12, K=10, T=40,
             random, 20 restarts, 5 seeds)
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
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from dynmfm_vi.baselines import (
    DPMixtureCAVI_GaussianIndep,
    DPMixtureSVI_GaussianIndep,
    DPMixtureSVI_vMF,
)
from dynmfm_vi.mfm import CAVI_MFM_GaussianIndep, SVI_MFM_GaussianIndep
from dynmfm_vi.tied_mfm import (
    CAVI_TiedMFM_GaussianIndep,
    TiedMFM_GaussianIndep,
    TiedMFM_vMF,
)
from experiments.common import (
    DATA_DIR,
    OUTPUTS_DIR,
    assign_observations,
    build_indep_G0,
    generate_hetero8,
    kplus,
    load_pendigits,
)
from experiments.svi.run_benchmarks import _eval_kplus, _indep_G0, _preprocess_cifar_vmf

MFM_PRIOR = dict(a0=1.0, b0=0.3, alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0)


def _hetero8_one_trial(args_tuple) -> list[dict]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    tr = int(args_tuple)
    K_true = 8
    T = 25
    data_seed = 12345 + 100 * tr
    inf_seed = 42 + tr

    Y, z_true, _, _, _ = generate_hetero8(N=500, p=4, spacing=5.5, seed=data_seed)
    G0 = build_indep_G0(Y, 20.0)
    common = dict(T=T, G0=G0, use_hyperprior=True, n_inner=1, init="kmeans", random_state=inf_seed)
    fit_kw = dict(max_iter=500, tol=1e-6, n_restarts=5, verbose=False)

    specs = [
        ("DP-CAVI", 0, "DP", lambda: DPMixtureCAVI_GaussianIndep(Y, s1=1.0, s2=0.3, **common), dict(sort_until=0)),
        ("DP-CAVI", 5, "DP", lambda: DPMixtureCAVI_GaussianIndep(Y, s1=1.0, s2=0.3, **common), dict(sort_until=5)),
        ("DP-CAVI", 25, "DP", lambda: DPMixtureCAVI_GaussianIndep(Y, s1=1.0, s2=0.3, **common), dict(sort_until=25)),
        ("MFM-CAVI", 0, "MFM", lambda: CAVI_MFM_GaussianIndep(Y, keep_r_tol=0.0, sort_atoms=False, **MFM_PRIOR, **common), dict(qk_warmup=0, sort_until=0, tol_mode="abs")),
        ("MFM-CAVI", 5, "MFM", lambda: CAVI_MFM_GaussianIndep(Y, keep_r_tol=0.0, sort_atoms=True, **MFM_PRIOR, **common), dict(qk_warmup=0, sort_until=5, tol_mode="abs")),
        ("sMFM-CAVI", 0, "MFM", lambda: CAVI_TiedMFM_GaussianIndep(Y, sort_atoms=False, **MFM_PRIOR, **common), dict(qk_warmup=0, sort_until=0, tol_mode="abs")),
        ("sMFM-CAVI", 25, "MFM", lambda: CAVI_TiedMFM_GaussianIndep(Y, sort_atoms=True, **MFM_PRIOR, **common), dict(qk_warmup=0, sort_until=25, tol_mode="abs")),
    ]

    rows = []
    for method, su, kind, fn, fextra in specs:
        t0 = time.perf_counter()
        m = fn().fit(**fit_kw, **fextra)
        dt = time.perf_counter() - t0
        ps = m.posterior_summaries(n_samples=2000, seed=inf_seed)
        ekp = float(ps["E_K_plus"])
        mode = int(ps["K_plus_mode"])
        z_hat = np.asarray(ps["assignments"], dtype=int)
        elbo_val = float(m.compute_elbo()[0])
        rows.append(
            dict(
                benchmark="Hetero8",
                trial=tr + 1,
                seed=inf_seed,
                method=method,
                sort_until=int(su),
                K_true=K_true,
                E_K_plus=ekp,
                MAE=float(abs(ekp - K_true)),
                exact=int(mode == K_true),
                ARI=float(adjusted_rand_score(z_true, z_hat)),
                AMI=float(adjusted_mutual_info_score(z_true, z_hat)),
                ELBO=elbo_val,
                time_s=float(dt),
            )
        )
        del m
        gc.collect()
    return rows


def _pendigits_one_seed(args_tuple) -> list[dict]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    seed = int(args_tuple)
    K_true = 10
    T = 35
    X_all, y_all = load_pendigits(None)
    rng = np.random.default_rng(seed)
    held_idx = np.concatenate([
        rng.permutation(np.where(y_all == c)[0])[:150] for c in range(10)
    ])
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
    common = dict(T=T, G0=G0, use_hyperprior=True, init="random", init_size=None, random_state=seed)
    fit_kw = dict(n_iter=300, batch_size=256, tau0=2.0, kappa0=0.55, elbo_every=0, elbo_size=None, n_restarts=20, verbose=False)

    specs = [
        ("DP-SVI", 0, "DP", lambda: DPMixtureSVI_GaussianIndep(Xp, s1=1.0, s2=0.3, **common), dict(sort_until=0)),
        ("DP-SVI", 5, "DP", lambda: DPMixtureSVI_GaussianIndep(Xp, s1=1.0, s2=0.3, **common), dict(sort_until=5)),
        ("DP-SVI", 25, "DP", lambda: DPMixtureSVI_GaussianIndep(Xp, s1=1.0, s2=0.3, **common), dict(sort_until=25)),
        ("sMFM-SVI", 0, "MFM", lambda: TiedMFM_GaussianIndep(Xp, sort_atoms=False, **MFM_PRIOR, **common), dict(qk_warmup=3, sort_until=0)),
        ("sMFM-SVI", 25, "MFM", lambda: TiedMFM_GaussianIndep(Xp, sort_atoms=True, **MFM_PRIOR, **common), dict(qk_warmup=3, sort_until=25)),
        ("MFM-SVI", 0, "MFM", lambda: SVI_MFM_GaussianIndep(Xp, keep_r_tol=1e-4, sort_atoms=False, **MFM_PRIOR, **common), dict(qk_warmup=3, sort_until=0)),
        ("MFM-SVI", 5, "MFM", lambda: SVI_MFM_GaussianIndep(Xp, keep_r_tol=1e-4, sort_atoms=True, **MFM_PRIOR, **common), dict(qk_warmup=3, sort_until=5)),
    ]

    rows = []
    for method, su, kind, fn, fextra in specs:
        t0 = time.perf_counter()
        m = fn().fit(**fit_kw, **fextra)
        dt = time.perf_counter() - t0
        ekp, km = kplus(m, kind, held)
        z_hat = m.assign(held)
        elbo_val = float(m.compute_elbo(None)[0] if kind == "MFM" else m.elbo(None)[0])
        rows.append(
            dict(
                benchmark="Pendigits",
                trial=seed + 1,
                seed=seed,
                method=method,
                sort_until=int(su),
                K_true=K_true,
                E_K_plus=float(ekp),
                MAE=float(abs(ekp - K_true)),
                exact=int(round(ekp) == K_true),
                ARI=float(adjusted_rand_score(y_held, z_hat)),
                AMI=float(adjusted_mutual_info_score(y_held, z_hat)),
                ELBO=elbo_val,
                time_s=float(dt),
            )
        )
        del m
        gc.collect()
    return rows


def _cifar10_one_seed(args_tuple) -> list[dict]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    seed = int(args_tuple)
    K_true = 10
    T = 40

    d = np.load(DATA_DIR / "cifar_dinov2" / "cifar10_dinov2_cls.npz", allow_pickle=False)
    X_tr, X_te, y_te = d["X_tr"], d["X_te"], d["y_te"]
    d.close()
    X_tr, X_te = _preprocess_cifar_vmf(X_tr, X_te, "center")

    elbo_idx = np.random.default_rng(12345).choice(len(X_tr), size=10000, replace=False)

    common = dict(
        T=T,
        init="random",
        init_size=4000,
        kappa=12.0,
        learn_shared_kappa=False,
        normalize_input=True,
        random_state=seed,
    )
    fit_kw = dict(
        n_iter=150,
        batch_size=1024,
        tau0=2.0,
        kappa0=0.55,
        elbo_every=0,
        elbo_size=10000,
        n_restarts=20,
        verbose=False,
    )

    specs = [
        ("DP-SVI", 0, "DP", lambda: DPMixtureSVI_vMF(X_tr, s1=1.0, s2=0.3, **common), dict(sort_until=0)),
        ("DP-SVI", 5, "DP", lambda: DPMixtureSVI_vMF(X_tr, s1=1.0, s2=0.3, **common), dict(sort_until=5)),
        ("DP-SVI", 25, "DP", lambda: DPMixtureSVI_vMF(X_tr, s1=1.0, s2=0.3, **common), dict(sort_until=25)),
        ("sMFM-SVI", 0, "MFM", lambda: TiedMFM_vMF(X_tr, sort_atoms=False, **MFM_PRIOR, **common), dict(qk_warmup=3, sort_until=0)),
        ("sMFM-SVI", 25, "MFM", lambda: TiedMFM_vMF(X_tr, sort_atoms=True, **MFM_PRIOR, **common), dict(qk_warmup=3, sort_until=25)),
    ]

    rows = []
    for method, su, kind, fn, fextra in specs:
        t0 = time.perf_counter()
        m = fn().fit(**fit_kw, **fextra)
        dt = time.perf_counter() - t0
        ekp, km = _eval_kplus(m, kind, X_te)
        z_hat = m.assign(X_te)
        elbo_val = float(m.compute_elbo(elbo_idx)[0] if kind == "MFM" else m.elbo(elbo_idx)[0])
        rows.append(
            dict(
                benchmark="CIFAR-10",
                trial=seed - 41,
                seed=seed,
                method=method,
                sort_until=int(su),
                K_true=K_true,
                E_K_plus=float(ekp),
                MAE=float(abs(ekp - K_true)),
                exact=int(round(ekp) == K_true),
                ARI=float(adjusted_rand_score(y_te, z_hat)),
                AMI=float(adjusted_mutual_info_score(y_te, z_hat)),
                ELBO=elbo_val,
                time_s=float(dt),
            )
        )
        del m
        gc.collect()
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmarks", nargs="+", choices=["hetero8", "pendigits", "cifar10"], default=["hetero8", "pendigits", "cifar10"])
    ap.add_argument("--hetero8-trials", type=int, default=10)
    ap.add_argument("--pendigits-seeds", type=int, default=5)
    ap.add_argument("--cifar10-seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out-dir", default=str(OUTPUTS_DIR / "ablations" / "prefix_sorting"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    all_rows: list[dict] = []

    if "hetero8" in args.benchmarks:
        print(f"[Prefix-Sorting] Running Hetero8 CAVI ({args.hetero8_trials} trials, workers={args.workers})...", flush=True)
        with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
            futs = [ex.submit(_hetero8_one_trial, tr) for tr in range(int(args.hetero8_trials))]
            for i, fut in enumerate(as_completed(futs), 1):
                res = fut.result()
                all_rows.extend(res)
                msg = " | ".join(f"{r['method']}(su={r['sort_until']}) K+={r['E_K_plus']:.2f} ARI={r['ARI']:.3f}" for r in res)
                print(f"  [H8 {i:2d}/{args.hetero8_trials}] {msg}", flush=True)

    if "pendigits" in args.benchmarks:
        print(f"[Prefix-Sorting] Running Pendigits SVI ({args.pendigits_seeds} seeds, workers={args.workers})...", flush=True)
        with ProcessPoolExecutor(max_workers=min(int(args.workers), int(args.pendigits_seeds))) as ex:
            futs = [ex.submit(_pendigits_one_seed, s) for s in range(int(args.pendigits_seeds))]
            for i, fut in enumerate(as_completed(futs), 1):
                res = fut.result()
                all_rows.extend(res)
                msg = " | ".join(f"{r['method']}(su={r['sort_until']}) K+={r['E_K_plus']:.2f} ARI={r['ARI']:.3f}" for r in res)
                print(f"  [PD {i:2d}/{args.pendigits_seeds}] {msg}", flush=True)

    if "cifar10" in args.benchmarks:
        print(f"[Prefix-Sorting] Running CIFAR-10 vMF SVI ({args.cifar10_seeds} seeds, workers={args.workers})...", flush=True)
        with ProcessPoolExecutor(max_workers=min(int(args.workers), int(args.cifar10_seeds))) as ex:
            futs = [ex.submit(_cifar10_one_seed, 42 + s) for s in range(int(args.cifar10_seeds))]
            for i, fut in enumerate(as_completed(futs), 1):
                res = fut.result()
                all_rows.extend(res)
                msg = " | ".join(f"{r['method']}(su={r['sort_until']}) K+={r['E_K_plus']:.2f} ARI={r['ARI']:.3f}" for r in res)
                print(f"  [CF {i:2d}/{args.cifar10_seeds}] {msg}", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(out_dir / "raw_rows.csv", index=False, float_format="%.6f")

    sum_rows = []
    for (bname, method, su), grp in df.groupby(["benchmark", "method", "sort_until"], sort=False):
        rec = dict(
            benchmark=bname,
            method=method,
            sort_until=int(su),
            n_runs=int(len(grp)),
            K_true=int(grp["K_true"].iloc[0]),
            E_K_plus=float(grp["E_K_plus"].mean()),
            E_K_plus_sd=float(grp["E_K_plus"].std(ddof=0)),
            MAE=float(grp["MAE"].mean()),
            exact_pct=100.0 * float(grp["exact"].mean()),
            ARI=float(grp["ARI"].mean()),
            ARI_sd=float(grp["ARI"].std(ddof=0)),
            AMI=float(grp["AMI"].mean()),
            ELBO=float(grp["ELBO"].mean()),
            ELBO_sd=float(grp["ELBO"].std(ddof=0)),
            time_s=float(grp["time_s"].mean()),
        )
        sum_rows.append(rec)

    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(out_dir / "summary.csv", index=False, float_format="%.6f")
    (out_dir / "results.json").write_text(
        json.dumps(dict(summary=sum_rows, rows=all_rows, total_wall_s=time.perf_counter() - t_start), indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 120)
    print("PREFIX-ORDERING & DP-VI STICK-SORTING ABLATION SUMMARY")
    print("=" * 120)
    for _, r in df_sum.iterrows():
        print(
            f"{r['benchmark']:<10} | {r['method']:<10} | su={int(r['sort_until']):2d} | "
            f"K+={r['E_K_plus']:5.2f}±{r['E_K_plus_sd']:.2f} (MAE={r['MAE']:4.2f}, ex={r['exact_pct']:3.0f}%) | "
            f"ARI={r['ARI']:.3f}±{r['ARI_sd']:.3f} AMI={r['AMI']:.3f} | "
            f"ELBO={r['ELBO']:11.2f}±{r['ELBO_sd']:7.2f} | t={r['time_s']:5.1f}s"
        )
    print(f"\nSaved to {out_dir.resolve()} (total {time.perf_counter() - t_start:.1f}s)")


if __name__ == "__main__":
    main()
