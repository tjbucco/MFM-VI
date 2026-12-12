#!/usr/bin/env python
"""Paired 10-trial separate-Dirichlet vs. shared-Dirichlet MFM-CAVI ablation on Hetero8, Thyroid, Fear."""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "6")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

from dynmfm_vi.mfm import CAVI_MFM_Categorical, CAVI_MFM_GaussianIndep
from dynmfm_vi.tied_mfm import CAVI_TiedMFM_Categorical, CAVI_TiedMFM_GaussianIndep
from experiments.common import (
    DATA_DIR,
    FEAR_CAT_SIZES,
    OUTPUTS_DIR,
    generate_hetero8,
    load_fear_data,
    load_thyroid_data,
    pad_pmf as _pad_pmf,
    write_dat_and_csv as _write_dat_and_csv,
)


def indep_G0_from_sG(Y: np.ndarray, s_G: float) -> np.ndarray:
    p = Y.shape[1]
    R0 = np.maximum(np.ptp(Y, axis=0), 1e-6)
    c0 = 2.5 + 0.5 * (p - 1.0)
    g0 = 0.5 + 0.5 * (p - 1.0)
    return (float(s_G) * g0 / c0) * np.diag(1.0 / (R0 ** 2))


def _tv(p: np.ndarray, q: np.ndarray) -> float:
    return 0.5 * float(np.sum(np.abs(np.asarray(p, float) - np.asarray(q, float))))


def _one_trial(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "6"

    dataset, tr, cfg = args_tuple
    seed = cfg["seed"] + tr

    if dataset == "hetero8":
        Y, z_true, _, _, _ = generate_hetero8(
            N=500, p=4, spacing=5.5, seed=12345 + 100 * tr
        )
        T, K_true = 25, 8
        G0 = indep_G0_from_sG(Y, 20.0)
        kw = dict(
            T=T, a0=1.0, b0=0.3, alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0,
            G0=G0, use_hyperprior=True, n_inner=1, init="kmeans", sort_atoms=True, random_state=seed,
        )
        fit_kw = dict(max_iter=500, tol=1e-6, tol_mode="abs", n_restarts=5, verbose=False)
        cls_sep, cls_sh = CAVI_MFM_GaussianIndep, CAVI_TiedMFM_GaussianIndep
    elif dataset == "thyroid":
        Y, z_true, _, _ = load_thyroid_data(None, Path(cfg["data_cache_dir"]) / "thyroid")
        T, K_true = 20, 3
        G0 = indep_G0_from_sG(Y, 12.0)
        kw = dict(
            T=T, a0=1.0, b0=0.3, alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0,
            G0=G0, use_hyperprior=True, n_inner=1, init="kmeans", sort_atoms=True, random_state=seed,
        )
        fit_kw = dict(max_iter=500, tol=1e-6, tol_mode="abs", n_restarts=10, verbose=False)
        cls_sep, cls_sh = CAVI_MFM_GaussianIndep, CAVI_TiedMFM_GaussianIndep
    elif dataset == "fear":
        _, Y = load_fear_data(Path(cfg["data_cache_dir"]) / "fear")
        z_true = None
        T, K_true = 20, 2
        kw = dict(
            T=T, a0=1.0, b0=0.3, alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0,
            cat_sizes=FEAR_CAT_SIZES, a_dir0=1.0, init="random", sort_atoms=True, random_state=seed,
        )
        fit_kw = dict(max_iter=500, tol=1e-6, tol_mode="abs", n_restarts=3, verbose=False)
        cls_sep, cls_sh = CAVI_MFM_Categorical, CAVI_TiedMFM_Categorical
    else:
        raise ValueError(dataset)

    results = {}
    for vname, cls, extra in (("sep", cls_sep, dict(keep_r_tol=0.0)), ("shared", cls_sh, dict())):
        t0 = time.perf_counter()
        m = cls(Y, **extra, **kw).fit(**fit_kw)
        dt = time.perf_counter() - t0
        ps = m.posterior_summaries(n_samples=10000, seed=seed)
        elbo = float(m.compute_elbo()[0])
        res = dict(
            E_K_plus=float(ps["E_K_plus"]),
            MAE=float(abs(ps["E_K_plus"] - K_true)),
            mode=int(ps["K_plus_mode"]),
            exact=int(ps["K_plus_mode"] == K_true),
            K_map=int(ps["K_map"]),
            E_K=float(ps["E_K"]),
            E_alpha=float(ps["E_alpha"]),
            elbo=elbo,
            time=float(dt),
            qK=_pad_pmf(ps["q_K"], T),
            qKp=_pad_pmf(ps["K_plus_pmf"], T),
            assign=np.asarray(ps["assignments"], dtype=int),
        )
        if z_true is not None:
            res["ARI"] = float(adjusted_rand_score(z_true, res["assign"]))
            res["AMI"] = float(adjusted_mutual_info_score(z_true, res["assign"]))
            res["NMI"] = float(normalized_mutual_info_score(z_true, res["assign"]))
        else:
            pi_m, pi_s, eta_m = ctf._extract_active_categorical_profiles(m)
            _, _, _, mae_stern = ctf.match_profiles_to_stern(pi_m, pi_s, eta_m)
            res["stern_mae"] = float(mae_stern)
            res["ARI"] = float("nan")
            res["AMI"] = float("nan")
            res["NMI"] = float("nan")
        results[vname] = res

    row = dict(dataset=dataset, trial=tr + 1, seed=seed, K_true=K_true)
    for vname in ("sep", "shared"):
        r = results[vname]
        for k in ("E_K_plus", "MAE", "mode", "exact", "K_map", "E_K", "E_alpha", "ARI", "AMI", "NMI", "elbo", "time"):
            row[f"{vname}_{k}"] = r[k]
        if "stern_mae" in r:
            row[f"{vname}_stern_mae"] = r["stern_mae"]

    row["speedup"] = float(results["sep"]["time"] / max(results["shared"]["time"], 1e-9))
    row["TV_qK"] = _tv(results["sep"]["qK"], results["shared"]["qK"])
    row["TV_qKp"] = _tv(results["sep"]["qKp"], results["shared"]["qKp"])
    row["ARI_sep_vs_shared"] = float(adjusted_rand_score(results["sep"]["assign"], results["shared"]["assign"]))
    pmfs = dict(
        sep_qK=results["sep"]["qK"].tolist(),
        shared_qK=results["shared"]["qK"].tolist(),
        sep_qKp=results["sep"]["qKp"].tolist(),
        shared_qKp=results["shared"]["qKp"].tolist(),
    )
    return row, pmfs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out-dir", default=str(OUTPUTS_DIR / "sep_vs_shared"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = out_dir / "Data"
    cfg = dict(seed=42, data_cache_dir=str(DATA_DIR))

    # Pre-populate thyroid/fear cache before worker pool starts
    load_thyroid_data(None, Path(cfg["data_cache_dir"]) / "thyroid")
    load_fear_data(Path(cfg["data_cache_dir"]) / "fear")

    all_rows = []
    mean_pmfs = {}
    summary_rows = []

    for ds in ("hetero8", "thyroid", "fear"):
        print(f"\n[Sep vs Shared] {ds} ({args.trials} trials) ...", flush=True)
        tasks = [(ds, tr, cfg) for tr in range(args.trials)]
        rows, pmf_list = [], []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for fut in as_completed([ex.submit(_one_trial, t) for t in tasks]):
                row, pmfs = fut.result()
                rows.append(row)
                pmf_list.append(pmfs)
        rows.sort(key=lambda r: r["trial"])
        all_rows.extend(rows)

        df = pd.DataFrame(rows)
        mean_pmfs[ds] = {k: np.mean([p[k] for p in pmf_list], axis=0).tolist() for k in pmf_list[0]}
        for v in ("sep", "shared"):
            summary_rows.append(
                dict(
                    dataset=ds,
                    variant=v,
                    K_true=int(df["K_true"].iloc[0]),
                    E_K_plus=float(df[f"{v}_E_K_plus"].mean()),
                    E_K_plus_sd=float(df[f"{v}_E_K_plus"].std(ddof=0)),
                    MAE=float(df[f"{v}_MAE"].mean()),
                    exact_pct=100.0 * float(df[f"{v}_exact"].mean()),
                    ARI=float(df[f"{v}_ARI"].mean()) if df[f"{v}_ARI"].notna().any() else float("nan"),
                    AMI=float(df[f"{v}_AMI"].mean()) if df[f"{v}_AMI"].notna().any() else float("nan"),
                    NMI=float(df[f"{v}_NMI"].mean()) if df[f"{v}_NMI"].notna().any() else float("nan"),
                    ELBO=float(df[f"{v}_elbo"].mean()),
                    time_s=float(df[f"{v}_time"].mean()),
                    time_sd=float(df[f"{v}_time"].std(ddof=0)),
                    speedup_vs_sep=float(df["speedup"].mean()) if v == "shared" else 1.0,
                    TV_qK=float(df["TV_qK"].mean()),
                    TV_qKp=float(df["TV_qKp"].mean()),
                    ARI_sep_vs_shared=float(df["ARI_sep_vs_shared"].mean()),
                )
            )

    df_all = pd.DataFrame(all_rows)
    df_sum = pd.DataFrame(summary_rows)
    _write_dat_and_csv(df_all, data_dir, "sep_vs_shared_trials")
    _write_dat_and_csv(df_sum, data_dir, "sep_vs_shared_summary")

    json_path = out_dir / "sep_vs_shared_results.json"
    json_path.write_text(
        json.dumps(dict(rows=all_rows, summary=summary_rows, mean_pmfs=mean_pmfs), indent=2),
        encoding="utf-8",
    )
    print("\nSummary:")
    print(df_sum.to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)


if __name__ == "__main__":
    main()
