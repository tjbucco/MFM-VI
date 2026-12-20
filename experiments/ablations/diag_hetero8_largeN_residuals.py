#!/usr/bin/env python
"""Task 1.4: Inspect large-N residual components on well-specified Hetero8 (N=10k, 50k).

Checks whether the extra 1-3 components reported at N=10,000 and N=50,000 in
Figure fig:app_hetero8_n_scaling are low-mass (<1%) finite-iteration vanilla-SVI
residuals, and whether increasing I_max (350 -> 1000) or using a slower forgetting
rate (kappa0: 0.55 -> 0.51) prunes them.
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

from dynmfm_vi.mfm import SVI_MFM_GaussianIndep
from dynmfm_vi.tied_mfm import TiedMFM_GaussianIndep
from experiments.common import OUTPUTS_DIR, build_indep_G0, generate_hetero8, kplus

MFM_PRIOR = dict(a0=1.0, b0=0.3, alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0)


def _one_job(args_tuple) -> dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    N, tr, method, sched_name, n_iter, kappa0 = args_tuple
    K_true = 8
    T = 25
    data_seed = 12345 + 100 * tr
    inf_seed = 42 + tr

    Y, _, _, _, _ = generate_hetero8(N=N, p=4, spacing=5.5, seed=data_seed)
    Y_te, z_te, _, _, _ = generate_hetero8(N=2000, p=4, spacing=5.5, seed=912345 + tr)
    G0 = build_indep_G0(Y, 20.0)

    common = dict(
        T=T,
        G0=G0,
        use_hyperprior=True,
        n_inner=1,
        init="random",
        init_size=min(2000, N),
        sort_atoms=True,
        random_state=inf_seed,
        **MFM_PRIOR,
    )
    if method == "MFM-SVI":
        m = SVI_MFM_GaussianIndep(Y, keep_r_tol=1e-4, **common)
    else:
        m = TiedMFM_GaussianIndep(Y, **common)

    t0 = time.perf_counter()
    m.fit(
        n_iter=int(n_iter),
        batch_size=512,
        tau0=2.0,
        kappa0=float(kappa0),
        elbo_every=0,
        elbo_size=5000,
        n_restarts=10,
        qk_warmup=10,
        qk_warmup_mode="full",
        sort_until=25,
        verbose=False,
    )
    dt = time.perf_counter() - t0

    ekp, k_map = kplus(m, "MFM", Y_te)
    z_pred = m.assign(Y_te)
    pll = float(m.predictive_log_lik(Y_te))
    ari = float(adjusted_rand_score(z_te, z_pred))

    # Effective cluster counts and residual mass
    _, counts_te = np.unique(z_pred, return_counts=True)
    fracs_te = np.sort(counts_te.astype(float) / len(z_te))[::-1]
    k_eff_1pct_test = int(np.sum(fracs_te >= 0.01))
    k_eff_2pct_test = int(np.sum(fracs_te >= 0.02))
    sum_extra_test_frac = float(np.sum(fracs_te[K_true:])) if len(fracs_te) > K_true else 0.0
    max_extra_test_frac = float(fracs_te[K_true]) if len(fracs_te) > K_true else 0.0

    w_mix = np.sort(np.asarray(m.mixture_weights(), dtype=float))[::-1]
    k_eff_1pct_w = int(np.sum(w_mix >= 0.01))
    k_eff_05pct_w = int(np.sum(w_mix >= 0.005))
    sum_extra_w = float(np.sum(w_mix[K_true:])) if len(w_mix) > K_true else 0.0
    max_extra_w = float(w_mix[K_true]) if len(w_mix) > K_true else 0.0

    # Active test clusters with < 1% occupancy
    n_small_lt1pct = int(np.sum((fracs_te > 0) & (fracs_te < 0.01)))
    extra_fracs_str = ",".join(f"{f*100:.2f}%" for f in fracs_te[K_true:]) if len(fracs_te) > K_true else "none"

    del m
    gc.collect()
    return dict(
        N=int(N),
        trial=tr + 1,
        method=method,
        schedule=sched_name,
        n_iter=int(n_iter),
        kappa0=float(kappa0),
        E_K_plus=float(ekp),
        K_map=int(k_map),
        K_eff_1pct_test=k_eff_1pct_test,
        K_eff_2pct_test=k_eff_2pct_test,
        K_eff_1pct_w=k_eff_1pct_w,
        K_eff_05pct_w=k_eff_05pct_w,
        n_small_lt1pct=n_small_lt1pct,
        max_extra_test_frac=max_extra_test_frac,
        sum_extra_test_frac=sum_extra_test_frac,
        max_extra_w=max_extra_w,
        sum_extra_w=sum_extra_w,
        extra_test_fracs=extra_fracs_str,
        ARI=ari,
        PLL=pll,
        time_s=float(dt),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--N-values", nargs="+", type=int, default=[10000, 50000])
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out-dir", default=str(OUTPUTS_DIR / "ablations" / "hetero8_largeN_residuals"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    schedules = [
        ("I350_k0.55", 350, 0.55),
        ("I1000_k0.55", 1000, 0.55),
        ("I1000_k0.51", 1000, 0.51),
    ]
    tasks = [
        (N, tr, method, sname, n_iter, k0)
        for N in args.N_values
        for method in ("MFM-SVI", "sMFM-SVI")
        for sname, n_iter, k0 in schedules
        for tr in range(int(args.trials))
    ]
    print(f"[Large-N Residuals] Running {len(tasks)} fits (workers={args.workers})...", flush=True)
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        futs = [ex.submit(_one_job, t) for t in tasks]
        for done, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            rows.append(r)
            if done % 5 == 0 or done == len(tasks):
                print(
                    f"  [{done:2d}/{len(tasks)}] N={r['N']:5d} {r['method']:<8} {r['schedule']:<11} t={r['trial']} | "
                    f"K+={r['E_K_plus']:.2f} K>=1%(te/w)={r['K_eff_1pct_test']}/{r['K_eff_1pct_w']} "
                    f"extra_w={r['sum_extra_w']*100:.2f}% ARI={r['ARI']:.3f}",
                    flush=True,
                )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "raw_rows.csv", index=False, float_format="%.6f")

    sum_rows = []
    for (N, method, sched), grp in df.groupby(["N", "method", "schedule"], sort=False):
        sum_rows.append(
            dict(
                N=int(N),
                method=method,
                schedule=sched,
                n_iter=int(grp["n_iter"].iloc[0]),
                kappa0=float(grp["kappa0"].iloc[0]),
                E_K_plus=float(grp["E_K_plus"].mean()),
                E_K_plus_sd=float(grp["E_K_plus"].std(ddof=0)),
                K_eff_1pct_test=float(grp["K_eff_1pct_test"].mean()),
                K_eff_1pct_test_sd=float(grp["K_eff_1pct_test"].std(ddof=0)),
                K_eff_1pct_w=float(grp["K_eff_1pct_w"].mean()),
                K_eff_1pct_w_sd=float(grp["K_eff_1pct_w"].std(ddof=0)),
                exact_1pct_test_pct=100.0 * float((grp["K_eff_1pct_test"] == 8).mean()),
                exact_1pct_w_pct=100.0 * float((grp["K_eff_1pct_w"] == 8).mean()),
                max_extra_w_pct=100.0 * float(grp["max_extra_w"].mean()),
                sum_extra_w_pct=100.0 * float(grp["sum_extra_w"].mean()),
                max_extra_te_pct=100.0 * float(grp["max_extra_test_frac"].mean()),
                sum_extra_te_pct=100.0 * float(grp["sum_extra_test_frac"].mean()),
                ARI=float(grp["ARI"].mean()),
                PLL=float(grp["PLL"].mean()),
                time_s=float(grp["time_s"].mean()),
            )
        )
    df_sum = pd.DataFrame(sum_rows).sort_values(["N", "method", "n_iter", "kappa0"], ascending=[True, True, True, False])
    df_sum.to_csv(out_dir / "summary.csv", index=False, float_format="%.6f")
    (out_dir / "results.json").write_text(
        json.dumps(dict(summary=sum_rows, rows=rows, total_wall_s=time.perf_counter() - t_start), indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 135)
    print("HETERO8 LARGE-N RESIDUAL COMPONENT DIAGNOSTIC (K_true = 8, 5 trials per cell)")
    print("=" * 135)
    for _, r in df_sum.iterrows():
        print(
            f"N={int(r['N']):5d} | {r['method']:<8} | {r['schedule']:<11} | "
            f"K+={r['E_K_plus']:5.2f}±{r['E_K_plus_sd']:.2f} | "
            f"K>=1%(te)={r['K_eff_1pct_test']:4.2f} (ex={r['exact_1pct_test_pct']:3.0f}%) | "
            f"K>=1%(w)={r['K_eff_1pct_w']:4.2f} (ex={r['exact_1pct_w_pct']:3.0f}%) | "
            f"extra_w={r['sum_extra_w_pct']:4.2f}% (max={r['max_extra_w_pct']:4.2f}%) | "
            f"extra_te={r['sum_extra_te_pct']:4.2f}% | ARI={r['ARI']:.3f} PLL={r['PLL']:.2f} t={r['time_s']:5.1f}s"
        )
    print(f"\nSaved to {out_dir.resolve()} (total {time.perf_counter() - t_start:.1f}s)")


if __name__ == "__main__":
    main()
