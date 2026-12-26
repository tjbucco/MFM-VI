#!/usr/bin/env python
"""Phase 3.1 (Weakness 3): Dynamic-prior exhaustive baseline (FM-ELBO-Dyn).

Sets p_T(K) = I{K = k_0} inside _CAVIMFMCore so each fixed-k_0 model is a genuine
k_0-component finite mixture with dynamic prior Dir_{k_0}(alpha_eta / k_0) and
learned alpha_eta ~ Gamma(a0=1.0, b0=0.3). Scores k_0 = 1..T by log p_T(k_0) + L~_{k_0}
under truncated BNB(1, 4, 3).

Runs built-in self-tests:
  1. k_0 = 1: no NaN/Inf, _gamma_kl() == 0 (since hat_a = a0, hat_b = b0, xi_1 = 0).
  2. k_0 = 4: strict surrogate-ELBO monotonicity.
  3. Exact numerical parity with CAVI_MFM_GaussianIndep when log_pT_K is manually set
     to a point mass at k_0 = 4.

Evaluates 10 trials matching Table tab:app_hparams on:
  - Hetero8 (N=500, p=4, T=25, sF=20, kmeans, 5 restarts)
  - Thyroid (N=215, p=5, T=20, sF=12, kmeans, 10 restarts)
  - Fear    (N=93, cat=(3,3,4), T=20, a_dir0=1.0, random, 3 restarts)
  - Soil    (N=2000/4435, Student-t df=6, T=20, sF=6.0, random, 15 restarts)
  - Imbal6  (N=600, p=2, T=20, sF=12.0, kmeans, 10 restarts)

Outputs saved to experiments/diagnostics/fmelbo_dyn/.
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
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
from scipy.stats import betanbinom
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from dynmfm_vi.mfm import (
    CAVI_MFM_GaussianIndep,
    FixedDynCAVI_Categorical,
    FixedDynCAVI_GaussianIndep,
    FixedDynCAVI_StudentTIndep,
    _FixedK0DynMixin,
)
from experiments.ablations.ablation_dynamic_vs_static_alpha import generate_imbalanced6
from experiments.common import (
    FEAR_CAT_SIZES,
    build_indep_G0,
    extract_active_categorical_profiles,
    fit_fmelbo_dyn_cavi,
    generate_hetero8,
    load_fear_data,
    load_soil_split,
    load_thyroid_data,
    match_profiles_to_stern,
)

OUT_DIR = Path(__file__).resolve().parent / "fmelbo_dyn"
MFM_PRIOR = dict(a0=1.0, b0=0.3, alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0)


def _bnb_log_prior(T: int) -> np.ndarray:
    lp = betanbinom.logpmf(np.arange(T, dtype=int), 1.0, 4.0, 3.0)
    return lp - logsumexp(lp)


def _balanced_accuracy_hungarian(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    classes = np.unique(y_true)
    preds = np.unique(y_pred)
    n_c, n_p = len(classes), len(preds)
    cm = np.zeros((n_c, n_p), dtype=float)
    for i, c in enumerate(classes):
        m = y_true == c
        for j, p in enumerate(preds):
            cm[i, j] = float(np.sum(y_pred[m] == p))
    r_ind, c_ind = linear_sum_assignment(-cm)
    row_totals = np.maximum(cm.sum(axis=1), 1.0)
    recalls = np.zeros(n_c, dtype=float)
    for r, c in zip(r_ind, c_ind):
        recalls[r] = cm[r, c] / row_totals[r]
    return float(np.mean(recalls))


def _fit_fmelbo_dyn(cls, Y, T_max: int, common_kw: dict, fit_kw: dict, seed: int):
    best_model, best_k, best_score, t_total, elbos, _ = fit_fmelbo_dyn_cavi(
        cls, Y, T_max, common_kw, fit_kw, **MFM_PRIOR
    )
    return best_model, best_k, best_score, t_total, elbos


def run_self_tests() -> None:
    Y, _, _, _, _ = generate_hetero8(N=150, p=4, spacing=5.5, seed=77)
    G0 = build_indep_G0(Y, 20.0)
    kw = dict(G0=G0, use_hyperprior=True, n_inner=1, init="kmeans", random_state=42)

    # 1. k_0 = 1 check
    m1 = FixedDynCAVI_GaussianIndep(Y, T=1, sort_atoms=False, keep_r_tol=0.0, **MFM_PRIOR, **kw)
    m1.fit(max_iter=20, tol=1e-6, n_restarts=1, qk_warmup=0, sort_until=0, elbo_every=1)
    L1, kp1 = m1.compute_elbo()
    gkl1 = float(m1._gamma_kl())
    assert np.isfinite(L1) and np.isfinite(kp1) and abs(gkl1) < 1e-12, f"k0=1 failed: L={L1}, kp={kp1}, gkl={gkl1}"
    print(f"  [Self-test] k0=1 OK: ELBO={L1:.4f}, E[K+]={kp1:.3f}, gamma_KL={gkl1:.3e}")

    # 2. k_0 = 4 monotonicity check
    m4 = FixedDynCAVI_GaussianIndep(Y, T=4, sort_atoms=False, keep_r_tol=0.0, **MFM_PRIOR, **kw)
    m4.fit(max_iter=30, tol=None, n_restarts=1, qk_warmup=0, sort_until=0, elbo_every=1)
    hist = np.array([x[1] for x in m4.elbo_history], dtype=float)
    min_diff = float(np.min(np.diff(hist)))
    assert min_diff >= -1e-7, f"k0=4 decreased: min_diff={min_diff:.3e}"
    print(f"  [Self-test] k0=4 monotonicity OK: min_dELBO={min_diff:+.3e}, final={hist[-1]:.4f}")

    # 3. Exact parity with CAVI_MFM_GaussianIndep with point-mass log_pT_K at k_0 = 4
    m_ref = CAVI_MFM_GaussianIndep(Y, T=4, sort_atoms=False, keep_r_tol=0.0, **MFM_PRIOR, **kw)
    m_ref.log_pT_K = np.full(4, -np.inf, dtype=float)
    m_ref.log_pT_K[-1] = 0.0
    m_ref.active = np.array([False, False, False, True])
    m_ref.log_pi = np.full(4, -np.inf, dtype=float)
    m_ref.log_pi[-1] = 0.0
    m_ref.pi = np.array([0.0, 0.0, 0.0, 1.0])
    m_ref.a_eta_hat, m_ref.b_eta_hat = m_ref.a0, m_ref.b0
    m_ref.alpha_bar = m_ref.a_eta_hat / m_ref.b_eta_hat
    m_ref._update_q_alpha_eta()
    m_ref._cavi_cache = None
    m_ref.fit(max_iter=30, tol=None, n_restarts=1, qk_warmup=0, sort_until=0, elbo_every=1)
    L_ref = float(m_ref.compute_elbo()[0])
    L_fix = float(m4.compute_elbo()[0])
    assert abs(L_ref - L_fix) < 1e-10, f"Parity mismatch: {abs(L_ref - L_fix):.3e}"
    print(f"  [Self-test] FixedDyn vs CAVI_MFM(point-mass k=4) diff={abs(L_ref - L_fix):.3e}")


def _one_trial(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    bname, tr = args_tuple
    inf_seed = 42 + tr

    if bname == "Hetero8":
        Y, z_true, _, _, _ = generate_hetero8(N=500, p=4, spacing=5.5, seed=12345 + 100 * tr)
        Y_te, _, _, _, _ = generate_hetero8(N=1000, p=4, spacing=5.5, seed=912345 + tr)
        G0 = build_indep_G0(Y, 20.0)
        T, K_true = 25, 8
        cls = FixedDynCAVI_GaussianIndep
        common_kw = dict(G0=G0, use_hyperprior=True, n_inner=1, init="kmeans", random_state=inf_seed)
        fit_kw = dict(max_iter=500, tol=1e-6, n_restarts=5)
        m, k_sel, score, dt, _ = _fit_fmelbo_dyn(cls, Y, T, common_kw, fit_kw, inf_seed)
        ps = m.posterior_summaries(n_samples=10000, seed=inf_seed)
        z_hat = np.asarray(ps["assignments"], dtype=int)
        return dict(
            benchmark=bname, trial=tr + 1, seed=inf_seed, K_true=K_true, K_sel=k_sel,
            E_K_plus=float(ps["E_K_plus"]), K_plus_mode=int(ps["K_plus_mode"]),
            MAE=float(abs(ps["E_K_plus"] - K_true)), exact=int(ps["K_plus_mode"] == K_true),
            ARI=float(adjusted_rand_score(z_true, z_hat)),
            ARI_held=float("nan"),
            AMI=float(adjusted_mutual_info_score(z_true, z_hat)),
            BalAcc=float("nan"),
            Stern_MAE=float("nan"),
            PLL=float(m.predictive_log_lik(Y_te)),
            hat_alpha=float(ps["E_alpha"]),
            time_s=float(dt),
        )

    if bname == "Thyroid":
        Y, z_true, _, _ = load_thyroid_data(None, None)
        G0 = build_indep_G0(Y, 12.0)
        T, K_true = 20, 3
        cls = FixedDynCAVI_GaussianIndep
        common_kw = dict(G0=G0, use_hyperprior=True, n_inner=1, init="kmeans", random_state=inf_seed)
        fit_kw = dict(max_iter=500, tol=1e-6, n_restarts=10)
        m, k_sel, score, dt, _ = _fit_fmelbo_dyn(cls, Y, T, common_kw, fit_kw, inf_seed)
        ps = m.posterior_summaries(n_samples=10000, seed=inf_seed)
        z_hat = np.asarray(ps["assignments"], dtype=int)
        return dict(
            benchmark=bname, trial=tr + 1, seed=inf_seed, K_true=K_true, K_sel=k_sel,
            E_K_plus=float(ps["E_K_plus"]), K_plus_mode=int(ps["K_plus_mode"]),
            MAE=float(abs(ps["E_K_plus"] - K_true)), exact=int(ps["K_plus_mode"] == K_true),
            ARI=float(adjusted_rand_score(z_true, z_hat)),
            ARI_held=float("nan"),
            AMI=float(adjusted_mutual_info_score(z_true, z_hat)),
            BalAcc=float("nan"),
            Stern_MAE=float("nan"),
            PLL=float("nan"),
            hat_alpha=float(ps["E_alpha"]),
            time_s=float(dt),
        )

    if bname == "Fear":
        _, Y_oh = load_fear_data(None)
        T, K_true = 20, 2
        cls = FixedDynCAVI_Categorical
        common_kw = dict(cat_sizes=FEAR_CAT_SIZES, a_dir0=1.0, init="random", random_state=inf_seed)
        fit_kw = dict(max_iter=500, tol=1e-6, n_restarts=3)
        m, k_sel, score, dt, _ = _fit_fmelbo_dyn(cls, Y_oh, T, common_kw, fit_kw, inf_seed)
        ps = m.posterior_summaries(n_samples=10000, seed=inf_seed)
        pi_m, pi_s, eta_m = extract_active_categorical_profiles(m)
        _, _, _, stern_mae = match_profiles_to_stern(pi_m, pi_s, eta_m)
        return dict(
            benchmark=bname, trial=tr + 1, seed=inf_seed, K_true=K_true, K_sel=k_sel,
            E_K_plus=float(ps["E_K_plus"]), K_plus_mode=int(ps["K_plus_mode"]),
            MAE=float(abs(ps["E_K_plus"] - K_true)), exact=int(ps["K_plus_mode"] == K_true),
            ARI=float("nan"),
            ARI_held=float("nan"),
            AMI=float("nan"),
            BalAcc=float("nan"),
            Stern_MAE=float(stern_mae),
            PLL=float("nan"),
            hat_alpha=float(ps["E_alpha"]),
            time_s=float(dt),
        )

    if bname == "Soil":
        Y_fit, y_fit, Y_held, y_held = load_soil_split("std")
        G0 = build_indep_G0(Y_fit, 6.0)
        T, K_true = 20, 6
        cls = FixedDynCAVI_StudentTIndep
        common_kw = dict(G0=G0, use_hyperprior=True, n_inner=1, df=6.0, init="random", random_state=inf_seed)
        fit_kw = dict(max_iter=400, tol=1e-5, n_restarts=15)
        m, k_sel, score, dt, _ = _fit_fmelbo_dyn(cls, Y_fit, T, common_kw, fit_kw, inf_seed)
        ps = m.posterior_summaries(n_samples=10000, seed=inf_seed)
        z_fit = np.asarray(ps["assignments"], dtype=int)
        z_held = m.assign(Y_held)
        return dict(
            benchmark=bname, trial=tr + 1, seed=inf_seed, K_true=K_true, K_sel=k_sel,
            E_K_plus=float(ps["E_K_plus"]), K_plus_mode=int(ps["K_plus_mode"]),
            MAE=float(abs(ps["E_K_plus"] - K_true)), exact=int(ps["K_plus_mode"] == K_true),
            ARI=float(adjusted_rand_score(y_fit, z_fit)),
            ARI_held=float(adjusted_rand_score(y_held, z_held)),
            AMI=float(adjusted_mutual_info_score(y_fit, z_fit)),
            BalAcc=float("nan"),
            Stern_MAE=float("nan"),
            PLL=float(m.predictive_log_lik(Y_held)),
            hat_alpha=float(ps["E_alpha"]),
            time_s=float(dt),
        )

    if bname == "Imbal6":
        Y, z_true, _, _, _ = generate_imbalanced6(N=600, seed=12345 + 100 * tr)
        G0 = build_indep_G0(Y, 12.0)
        T, K_true = 20, 6
        cls = FixedDynCAVI_GaussianIndep
        common_kw = dict(G0=G0, use_hyperprior=True, n_inner=1, init="kmeans", random_state=inf_seed)
        fit_kw = dict(max_iter=500, tol=1e-6, n_restarts=10)
        m, k_sel, score, dt, _ = _fit_fmelbo_dyn(cls, Y, T, common_kw, fit_kw, inf_seed)
        ps = m.posterior_summaries(n_samples=10000, seed=inf_seed)
        z_hat = np.asarray(ps["assignments"], dtype=int)
        return dict(
            benchmark=bname, trial=tr + 1, seed=inf_seed, K_true=K_true, K_sel=k_sel,
            E_K_plus=float(ps["E_K_plus"]), K_plus_mode=int(ps["K_plus_mode"]),
            MAE=float(abs(ps["E_K_plus"] - K_true)), exact=int(ps["K_plus_mode"] == K_true),
            ARI=float(adjusted_rand_score(z_true, z_hat)),
            ARI_held=float("nan"),
            AMI=float(adjusted_mutual_info_score(z_true, z_hat)),
            BalAcc=_balanced_accuracy_hungarian(z_true, z_hat),
            Stern_MAE=float("nan"),
            PLL=float("nan"),
            hat_alpha=float(ps["E_alpha"]),
            time_s=float(dt),
        )

    raise ValueError(bname)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmarks", nargs="+", choices=["Hetero8", "Thyroid", "Fear", "Soil", "Imbal6"],
                    default=["Hetero8", "Thyroid", "Fear", "Soil", "Imbal6"])
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--skip-selftest", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    if not args.skip_selftest:
        print("[FM-ELBO-Dyn] Running built-in self-tests...", flush=True)
        run_self_tests()
        print("[FM-ELBO-Dyn] All self-tests PASSED.\n", flush=True)

    tasks = [(b, tr) for b in args.benchmarks for tr in range(args.trials)]
    print(f"[FM-ELBO-Dyn] Running {len(tasks)} tasks (workers={args.workers})...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as ex:
        futs = [ex.submit(_one_trial, t) for t in tasks]
        for done, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            rows.append(r)
            if done % 5 == 0 or done == len(tasks) or r["benchmark"] == "Soil":
                print(
                    f"  [{done:2d}/{len(tasks)}] {r['benchmark']:<7} t{r['trial']:2d}: "
                    f"K+={r['E_K_plus']:.2f} (sel={r['K_sel']}) ARI={r['ARI']:.3f} alpha={r['hat_alpha']:.2f} t={r['time_s']:.1f}s",
                    flush=True,
                )

    df = pd.DataFrame(rows).sort_values(["benchmark", "trial"])
    df.to_csv(OUT_DIR / "raw_rows.csv", index=False, float_format="%.6f")

    sum_rows = []
    for bname, grp in df.groupby("benchmark", sort=False):
        sum_rows.append(
            dict(
                benchmark=bname,
                n_trials=int(len(grp)),
                K_true=int(grp["K_true"].iloc[0]),
                E_K_plus=float(grp["E_K_plus"].mean()),
                E_K_plus_sd=float(grp["E_K_plus"].std(ddof=0)),
                MAE=float(grp["MAE"].mean()),
                exact_pct=100.0 * float(grp["exact"].mean()),
                ARI=float(grp["ARI"].mean()),
                ARI_sd=float(grp["ARI"].std(ddof=0)),
                ARI_held=float(grp["ARI_held"].mean()),
                ARI_held_sd=float(grp["ARI_held"].std(ddof=0)),
                AMI=float(grp["AMI"].mean()),
                BalAcc=float(grp["BalAcc"].mean()),
                Stern_MAE=float(grp["Stern_MAE"].mean()),
                Stern_MAE_sd=float(grp["Stern_MAE"].std(ddof=0)),
                PLL=float(grp["PLL"].mean()),
                PLL_sd=float(grp["PLL"].std(ddof=0)),
                hat_alpha=float(grp["hat_alpha"].mean()),
                time_s=float(grp["time_s"].mean()),
                time_sd=float(grp["time_s"].std(ddof=0)),
            )
        )
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(OUT_DIR / "summary.csv", index=False, float_format="%.6f")
    (OUT_DIR / "results.json").write_text(
        json.dumps(dict(summary=sum_rows, rows=rows, total_wall_s=time.perf_counter() - t_start), indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 115)
    print("FM-ELBO-DYN SUMMARY (10 trials)")
    print("=" * 115)
    print(df_sum.to_string(index=False))
    print(f"\nSaved to {OUT_DIR} (total {time.perf_counter() - t_start:.1f}s)")


if __name__ == "__main__":
    main()
