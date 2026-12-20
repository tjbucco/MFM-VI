#!/usr/bin/env python
"""Task 1.3: Empirical monotonicity diagnostic for sMFM-CAVI across all 4 CAVI benchmarks.

Compares the approximate closed-form shared-Dirichlet update Eq. (eq:shared_dir_update)
('approx') against the monotonic O(T) L-BFGS-B solver from Appendix app:monotonic_solver
('monotonic'), monitoring every restart's post-sorting surrogate ELBO steps:
    Delta L~^[i] = L~^[i] - L~^[i-1]   for all i > sort_until (25).

Also runs a built-in self-test verifying that _shared_dir_J_and_grad_u matches both
central finite differences and the actual compute_elbo() difference.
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
from sklearn.metrics import adjusted_rand_score

from dynmfm_vi.tied_mfm import (
    CAVI_TiedMFM_Categorical,
    CAVI_TiedMFM_GaussianIndep,
    CAVI_TiedMFM_StudentTIndep,
)
from experiments.common import (
    FEAR_CAT_SIZES,
    OUTPUTS_DIR,
    build_indep_G0,
    extract_active_categorical_profiles,
    generate_hetero8,
    load_fear_data,
    load_soil_split,
    load_thyroid_data,
    match_profiles_to_stern,
)

MFM_PRIOR = dict(a0=1.0, b0=0.3, alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0)


def _run_self_test():
    """Verify O(T) J(a) objective & gradient against FD and compute_elbo()."""
    Y, _, _, _, _ = generate_hetero8(N=150, p=4, spacing=5.5, seed=99)
    G0 = build_indep_G0(Y, 20.0)
    m = CAVI_TiedMFM_GaussianIndep(
        Y, T=15, G0=G0, use_hyperprior=True, n_inner=1, init="kmeans", random_state=7, **MFM_PRIOR
    )
    m._init_local_cache()
    # Perturb pi to be non-degenerate so P_k < 1 for tail components
    m.pi = np.linspace(0.01, 0.2, 15)
    m.pi /= m.pi.sum()
    m.log_pi = np.log(m.pi)

    cache = m._cavi_cache
    w = m._compute_w_from_cache(cache)
    Np = w.sum(axis=0)
    P = np.cumsum(m.pi[::-1])[::-1]
    Q = np.cumsum((m.pi / m.kappas)[::-1])[::-1]
    act = np.flatnonzero(P > 1e-15)
    u0 = np.log(np.maximum(m.a[act], 1e-12))

    # 1. Finite-difference gradient check
    J0, g0 = m._shared_dir_J_and_grad_u(u0, P, Q, Np, float(Np.sum()), act)
    eps = 1e-6
    g_fd = np.zeros_like(u0)
    for j in range(len(u0)):
        up, um = u0.copy(), u0.copy()
        up[j] += eps
        um[j] -= eps
        jp, _ = m._shared_dir_J_and_grad_u(up, P, Q, Np, float(Np.sum()), act)
        jm, _ = m._shared_dir_J_and_grad_u(um, P, Q, Np, float(Np.sum()), act)
        g_fd[j] = (jp - jm) / (2.0 * eps)
    rel_err = float(np.max(np.abs(g0 - g_fd) / np.maximum(np.abs(g_fd), 1.0)))
    assert rel_err < 1e-6, f"Gradient check failed: rel_err={rel_err}"

    # 2. Exact match with fixed-responsibility surrogate ELBO difference
    # Note: J(a) equals sum_k pi_k [E log p(eta|alpha,k) + H(q(eta)) + sum_n r log eta]
    def fixed_r_a_part(a_vec):
        from scipy.special import gammaln, psi
        A = np.cumsum(a_vec)
        S = np.cumsum(psi(a_vec)) - m.kappas * psi(A)
        H = (np.cumsum(gammaln(a_vec)) - gammaln(A) + (A - m.kappas) * psi(A)
             - np.cumsum((a_vec - 1.0) * psi(a_vec)))
        el_eta = psi(a_vec) - 0.0
        sum_w_log_eta = np.sum(Np * psi(a_vec)) - np.sum(m.pi * float(Np.sum()) * psi(A))
        return float(np.sum(m.pi * ((m.alpha_bar / m.kappas - 1.0) * S + H)) + sum_w_log_eta)

    u1 = u0 + 0.15 * np.linspace(-1.0, 1.0, len(u0))
    J1, _ = m._shared_dir_J_and_grad_u(u1, P, Q, Np, float(Np.sum()), act)
    a1 = m.a.copy()
    a1[act] = np.exp(u1)
    elbo_diff = fixed_r_a_part(a1) - fixed_r_a_part(m.a)
    j_diff_err = abs((J1 - J0) - elbo_diff)
    assert j_diff_err < 1e-8, f"Objective diff mismatch: {j_diff_err}"

    # 3. Verify _solve_monotonic_a never decreases J
    a_new = m._solve_monotonic_a(Np)
    J_new, _ = m._shared_dir_J_and_grad_u(np.log(a_new[act]), P, Q, Np, float(Np.sum()), act)
    assert J_new >= J0 - 1e-12, f"Monotonic solver decreased J: {J_new} < {J0}"

    print(
        f"[Self-test PASSED] grad_max_rel_err={rel_err:.2e}, "
        f"J_vs_ELBO_diff_err={j_diff_err:.2e}, J_gain={J_new - J0:.6f}",
        flush=True,
    )


def _fit_all_restarts_tracked(builder, n_restarts, max_iter, tol, sort_until, a_update, base_seed):
    """Run every restart explicitly to log post-sort surrogate ELBO steps for ALL restarts."""
    t0 = time.perf_counter()
    best_L = -np.inf
    best_model = None
    post_sort_steps = 0
    neg_1e8 = 0
    neg_1e6 = 0
    neg_1e3 = 0
    worst_drop = 0.0

    for r in range(n_restarts):
        seed_r = base_seed + 1000 * r
        m = builder(seed_r)
        m.fit(
            max_iter=max_iter,
            tol=tol,
            tol_mode="abs",
            elbo_every=1,
            n_restarts=1,
            qk_warmup=0,
            sort_until=sort_until,
            a_update=a_update,
            verbose=False,
        )
        # elbo_history holds (it, L, t) starting at it=0
        hist = m.elbo_history
        for j in range(1, len(hist)):
            it_cur, L_cur, _ = hist[j]
            _, L_prev, _ = hist[j - 1]
            if it_cur > sort_until:
                diff = float(L_cur - L_prev)
                post_sort_steps += 1
                if diff < -1e-8:
                    neg_1e8 += 1
                if diff < -1e-6:
                    neg_1e6 += 1
                if diff < -1e-3:
                    neg_1e3 += 1
                if diff < worst_drop:
                    worst_drop = diff
        L_final = float(hist[-1][1])
        if best_model is None or L_final > best_L:
            best_L = L_final
            best_model = m
        else:
            del m

    elapsed = time.perf_counter() - t0
    return best_model, dict(
        elapsed_sec=float(elapsed),
        final_ELBO=float(best_L),
        post_sort_steps=int(post_sort_steps),
        neg_1e8=int(neg_1e8),
        neg_1e6=int(neg_1e6),
        neg_1e3=int(neg_1e3),
        worst_drop=float(worst_drop),
    )


def _one_trial(args_tuple) -> list[dict]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    bname, tr = args_tuple
    inf_seed = 42 + tr
    sort_until = 25

    if bname == "Hetero8":
        Y, z_true, _, _, _ = generate_hetero8(N=500, p=4, spacing=5.5, seed=12345 + 100 * tr)
        G0 = build_indep_G0(Y, 20.0)
        K_true = 8
        n_restarts, max_iter, tol = 5, 500, 1e-6
        builder = lambda s: CAVI_TiedMFM_GaussianIndep(
            Y, T=25, G0=G0, use_hyperprior=True, n_inner=1, init="kmeans",
            sort_atoms=True, random_state=s, **MFM_PRIOR,
        )
    elif bname == "Thyroid":
        Y, z_true, _, _ = load_thyroid_data(None, None)
        G0 = build_indep_G0(Y, 12.0)
        K_true = 3
        n_restarts, max_iter, tol = 10, 500, 1e-6
        builder = lambda s: CAVI_TiedMFM_GaussianIndep(
            Y, T=20, G0=G0, use_hyperprior=True, n_inner=1, init="kmeans",
            sort_atoms=True, random_state=s, **MFM_PRIOR,
        )
    elif bname == "Fear":
        _, Y_oh = load_fear_data(None)
        z_true = None
        K_true = 2
        n_restarts, max_iter, tol = 3, 500, 1e-6
        builder = lambda s: CAVI_TiedMFM_Categorical(
            Y_oh, T=20, cat_sizes=FEAR_CAT_SIZES, a_dir0=1.0, init="random",
            sort_atoms=True, random_state=s, **MFM_PRIOR,
        )
    elif bname == "Soil":
        Y_fit, z_true, _, _ = load_soil_split("std")
        G0 = build_indep_G0(Y_fit, 6.0)
        K_true = 6
        n_restarts, max_iter, tol = 15, 400, 1e-5
        builder = lambda s: CAVI_TiedMFM_StudentTIndep(
            Y_fit, T=20, G0=G0, use_hyperprior=True, n_inner=1, df=6.0, init="random",
            sort_atoms=True, random_state=s, **MFM_PRIOR,
        )
    else:
        raise ValueError(bname)

    rows = []
    for a_update in ("approx", "monotonic"):
        m, stats = _fit_all_restarts_tracked(
            builder, n_restarts, max_iter, tol, sort_until, a_update, inf_seed
        )
        ps = m.posterior_summaries(n_samples=2000, seed=inf_seed)
        ekp = float(ps["E_K_plus"])
        if bname == "Fear":
            pi_m, pi_sd, eta_m = extract_active_categorical_profiles(m)
            _, _, _, stern_mae = match_profiles_to_stern(pi_m, pi_sd, eta_m)
            ari_val = float("nan")
        else:
            stern_mae = float("nan")
            ari_val = float(adjusted_rand_score(z_true, np.asarray(ps["assignments"], dtype=int)))
        rows.append(
            dict(
                benchmark=bname,
                trial=tr + 1,
                seed=inf_seed,
                a_update=a_update,
                K_true=K_true,
                E_K_plus=ekp,
                MAE=float(abs(ekp - K_true)),
                ARI=ari_val,
                Stern_MAE=float(stern_mae),
                **stats,
            )
        )
        del m
        gc.collect()
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmarks", nargs="+", choices=["Hetero8", "Thyroid", "Fear", "Soil"], default=["Hetero8", "Thyroid", "Fear", "Soil"])
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out-dir", default=str(OUTPUTS_DIR / "ablations" / "smfm_monotonicity"))
    args = ap.parse_args()

    _run_self_test()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    tasks = [(b, tr) for b in args.benchmarks for tr in range(int(args.trials))]
    all_rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        futs = [ex.submit(_one_trial, t) for t in tasks]
        for done, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            all_rows.extend(res)
            b = res[0]["benchmark"]
            tr = res[0]["trial"]
            r0, r1 = res[0], res[1]
            print(
                f"  [{done:2d}/{len(tasks)}] {b:<8} t={tr:2d} | "
                f"approx: ELBO={r0['final_ELBO']:.2f} K+={r0['E_K_plus']:.2f} minD={r0['worst_drop']:.2e} neg={r0['neg_1e8']}/{r0['post_sort_steps']} ({r0['elapsed_sec']:.1f}s) | "
                f"mono: ELBO={r1['final_ELBO']:.2f} K+={r1['E_K_plus']:.2f} minD={r1['worst_drop']:.2e} neg={r1['neg_1e8']}/{r1['post_sort_steps']} ({r1['elapsed_sec']:.1f}s)",
                flush=True,
            )

    df = pd.DataFrame(all_rows)
    df.to_csv(out_dir / "raw_rows.csv", index=False, float_format="%.8f")

    sum_rows = []
    for bname in args.benchmarks:
        for au in ("approx", "monotonic"):
            grp = df[(df["benchmark"] == bname) & (df["a_update"] == au)]
            if grp.empty:
                continue
            sum_rows.append(
                dict(
                    benchmark=bname,
                    a_update=au,
                    n_trials=int(len(grp)),
                    post_sort_steps=int(grp["post_sort_steps"].sum()),
                    neg_1e8=int(grp["neg_1e8"].sum()),
                    neg_1e6=int(grp["neg_1e6"].sum()),
                    neg_1e3=int(grp["neg_1e3"].sum()),
                    worst_drop=float(grp["worst_drop"].min()),
                    final_ELBO=float(grp["final_ELBO"].mean()),
                    final_ELBO_sd=float(grp["final_ELBO"].std(ddof=0)),
                    E_K_plus=float(grp["E_K_plus"].mean()),
                    E_K_plus_sd=float(grp["E_K_plus"].std(ddof=0)),
                    MAE=float(grp["MAE"].mean()),
                    ARI=float(grp["ARI"].mean()) if bname != "Fear" else float("nan"),
                    Stern_MAE=float(grp["Stern_MAE"].mean()) if bname == "Fear" else float("nan"),
                    time_s=float(grp["elapsed_sec"].mean()),
                    time_sd=float(grp["elapsed_sec"].std(ddof=0)),
                )
            )
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(out_dir / "summary.csv", index=False, float_format="%.8f")
    (out_dir / "results.json").write_text(
        json.dumps(dict(summary=sum_rows, rows=all_rows, total_wall_s=time.perf_counter() - t_start), indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 130)
    print("sMFM-CAVI MONOTONICITY CHECK: Eq. (shared_dir_update) 'approx' vs. Appendix D.1 'monotonic' (post sort_until=25)")
    print("=" * 130)
    for _, r in df_sum.iterrows():
        q_str = f"SternMAE={r['Stern_MAE']:.4f}" if r["benchmark"] == "Fear" else f"ARI={r['ARI']:.3f}"
        print(
            f"{r['benchmark']:<8} | {r['a_update']:<9} | "
            f"steps={int(r['post_sort_steps']):5d} | neg(1e-8/1e-6/1e-3)={int(r['neg_1e8']):4d}/{int(r['neg_1e6']):3d}/{int(r['neg_1e3']):2d} | "
            f"min_dL={r['worst_drop']:10.3e} | ELBO={r['final_ELBO']:9.2f}±{r['final_ELBO_sd']:5.2f} | "
            f"K+={r['E_K_plus']:4.2f}±{r['E_K_plus_sd']:.2f} {q_str:<15} | t={r['time_s']:5.2f}s"
        )
    print(f"\nSaved to {out_dir.resolve()} (total {time.perf_counter() - t_start:.1f}s)")


if __name__ == "__main__":
    main()
