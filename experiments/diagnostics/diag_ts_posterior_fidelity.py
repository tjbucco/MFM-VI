#!/usr/bin/env python
"""Phase 3.2 (Weakness 3): Quantitative posterior-fidelity comparison against MCMC (TS).

Evaluates all MCMC-eligible benchmarks (Hetero8, Thyroid, Fear; 5 trials each)
comparing MFM-CAVI, sMFM-CAVI, and the R Telescoping Sampler (TS) on:
  - TV(q(K), p_TS(K))                 (VI zero-padded to K_max = 100)
  - TV(q(K_+), p_TS(K_+))             (10,000 MC draws from q(K_+))
  - E[alpha_eta] and SD[alpha_eta]    (VI vs TS) + 1D Wasserstein-1 distance
  - PSM discrepancy: MAE (1/N^2 ||.||_1) and normalized Frobenius (||.||_F / ||P_TS||_F)

Outputs saved to experiments/diagnostics/ts_posterior_fidelity/:
  - raw_rows.csv
  - summary.csv
  - table_ts_fidelity.tex
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "6")

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import wasserstein_distance

from dynmfm_vi.mfm import CAVI_MFM_Categorical, CAVI_MFM_GaussianIndep
from dynmfm_vi.samplers.r_bridge import find_rscript, run_r_gaussian_ts, run_r_lca_ts
from dynmfm_vi.tied_mfm import CAVI_TiedMFM_Categorical, CAVI_TiedMFM_GaussianIndep
from experiments.common import (
    FEAR_CAT_SIZES,
    build_indep_G0,
    generate_hetero8,
    load_fear_data,
    load_thyroid_data,
)

OUT_DIR = Path(__file__).resolve().parent / "ts_posterior_fidelity"
MFM_PRIOR = dict(a0=1.0, b0=0.3, alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0)


def _pad(p: np.ndarray, K_max: int) -> np.ndarray:
    arr = np.asarray(p, dtype=float).ravel()
    out = np.zeros(K_max, dtype=float)
    m = min(arr.size, K_max)
    out[:m] = arr[:m]
    return out


def _tv(p: np.ndarray, q: np.ndarray, K_max: int) -> float:
    return float(0.5 * np.sum(np.abs(_pad(p, K_max) - _pad(q, K_max))))


def _psm_untied(model) -> np.ndarray:
    N = model.N
    P = np.zeros((N, N), dtype=float)
    E = model._expected_log_lik(model.Y)
    for kappa in model.kappas[model.active]:
        pk = float(model.pi[kappa - 1])
        if pk <= 1e-12:
            continue
        rk = model._resp_for(E, int(kappa))
        P += pk * (rk @ rk.T)
    P = 0.5 * (P + P.T)
    np.fill_diagonal(P, 1.0)
    return P


def _psm_tied(model) -> np.ndarray:
    N = model.N
    P = np.zeros((N, N), dtype=float)
    out = model._local(model._expected_log_lik(model.Y), want_w=False, want_kplus=False)
    s, L = out["s"], out["L"]
    for kappa in model.kappas[model.active]:
        pk = float(model.pi[kappa - 1])
        if pk <= 1e-12:
            continue
        rk = model._resp_for(s, L, int(kappa))
        P += pk * (rk @ rk.T)
    P = 0.5 * (P + P.T)
    np.fill_diagonal(P, 1.0)
    return P


def _check_psm(P: np.ndarray, name: str) -> None:
    assert P.ndim == 2 and P.shape[0] == P.shape[1], f"{name}: bad shape {P.shape}"
    assert np.allclose(P, P.T, atol=1e-6), f"{name}: not symmetric"
    assert np.allclose(np.diag(P), 1.0, atol=1e-6), f"{name}: diag not 1"
    assert np.all(np.isfinite(P)) and P.min() >= -1e-6 and P.max() <= 1.0 + 1e-6, f"{name}: out of [0,1]"


def _one_trial(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    bname, tr, rscript_str = args_tuple
    rscript_exe = Path(rscript_str)
    inf_seed = 42 + tr
    ts_trunc = 100
    n_mc = 10000
    r_work = OUT_DIR / "r_work"

    if bname == "Hetero8":
        Y, _, _, _, _ = generate_hetero8(N=500, p=4, spacing=5.5, seed=12345 + 100 * tr)
        G0 = build_indep_G0(Y, 20.0)
        T, K_true = 25, 8
        m_sep = CAVI_MFM_GaussianIndep(
            Y, T=T, G0=G0, use_hyperprior=True, n_inner=1, init="kmeans",
            keep_r_tol=0.0, sort_atoms=True, random_state=inf_seed, **MFM_PRIOR
        ).fit(max_iter=500, tol=1e-6, tol_mode="abs", n_restarts=5, qk_warmup=0, sort_until=5)
        m_tie = CAVI_TiedMFM_GaussianIndep(
            Y, T=T, G0=G0, use_hyperprior=True, n_inner=1, init="kmeans",
            sort_atoms=True, random_state=inf_seed, **MFM_PRIOR
        ).fit(max_iter=500, tol=1e-6, tol_mode="abs", n_restarts=5, qk_warmup=0, sort_until=25)
        ts = run_r_gaussian_ts(
            Y_tr=Y, Y_te=None, rscript_exe=rscript_exe, work_dir=r_work,
            tag=f"fid_hetero8_t{tr+1}", n_sim=15000, burnin_frac=0.2,
            ts_trunc=ts_trunc, k0=15, seed=inf_seed, keep_files=False,
            sF=20.0, init_kmeans_means=True, return_posterior_draws=True,
        )
    elif bname == "Thyroid":
        Y, _, _, _ = load_thyroid_data(rscript_exe, None)
        G0 = build_indep_G0(Y, 12.0)
        T, K_true = 20, 3
        m_sep = CAVI_MFM_GaussianIndep(
            Y, T=T, G0=G0, use_hyperprior=True, n_inner=1, init="kmeans",
            keep_r_tol=0.0, sort_atoms=True, random_state=inf_seed, **MFM_PRIOR
        ).fit(max_iter=500, tol=1e-6, tol_mode="abs", n_restarts=10, qk_warmup=0, sort_until=5)
        m_tie = CAVI_TiedMFM_GaussianIndep(
            Y, T=T, G0=G0, use_hyperprior=True, n_inner=1, init="kmeans",
            sort_atoms=True, random_state=inf_seed, **MFM_PRIOR
        ).fit(max_iter=500, tol=1e-6, tol_mode="abs", n_restarts=10, qk_warmup=0, sort_until=25)
        ts = run_r_gaussian_ts(
            Y_tr=Y, Y_te=None, rscript_exe=rscript_exe, work_dir=r_work,
            tag=f"fid_thyroid_t{tr+1}", n_sim=15000, burnin_frac=0.2,
            ts_trunc=ts_trunc, k0=15, seed=inf_seed, keep_files=False,
            sF=12.0, init_kmeans_means=False, return_posterior_draws=True,
        )
    elif bname == "Fear":
        Y_int, Y_oh = load_fear_data(None)
        T, K_true = 20, 2
        m_sep = CAVI_MFM_Categorical(
            Y_oh, T=T, cat_sizes=FEAR_CAT_SIZES, a_dir0=1.0, init="random",
            keep_r_tol=0.0, sort_atoms=True, random_state=inf_seed, **MFM_PRIOR
        ).fit(max_iter=500, tol=1e-6, tol_mode="abs", n_restarts=3, qk_warmup=0, sort_until=5)
        m_tie = CAVI_TiedMFM_Categorical(
            Y_oh, T=T, cat_sizes=FEAR_CAT_SIZES, a_dir0=1.0, init="random",
            sort_atoms=True, random_state=inf_seed, **MFM_PRIOR
        ).fit(max_iter=500, tol=1e-6, tol_mode="abs", n_restarts=3, qk_warmup=0, sort_until=25)
        ts = run_r_lca_ts(
            Y_int_tr=Y_int, Y_int_te=None, rscript_exe=rscript_exe, work_dir=r_work,
            tag=f"fid_fear_t{tr+1}", n_sim=15000, burnin_frac=0.2, thin=5,
            ts_trunc=ts_trunc, k0=10, seed=inf_seed, keep_files=False,
            return_posterior_draws=True,
        )
    else:
        raise ValueError(bname)

    psm_ts = np.asarray(ts["psm"], dtype=float)
    _check_psm(psm_ts, f"{bname}_TS_t{tr+1}")
    psm_ts_frob = float(np.linalg.norm(psm_ts, ord="fro"))
    alpha_ts_draws = np.asarray(ts["alpha_draws"], dtype=float).ravel()

    rng = np.random.default_rng(inf_seed + 999)
    rows = []
    for label, model, is_tied in (("MFM-CAVI", m_sep, False), ("sMFM-CAVI", m_tie, True)):
        ps = model.posterior_summaries(n_samples=n_mc, seed=inf_seed)
        psm_vi = _psm_tied(model) if is_tied else _psm_untied(model)
        _check_psm(psm_vi, f"{bname}_{label}_t{tr+1}")
        diff = psm_vi - psm_ts
        psm_mae = float(np.mean(np.abs(diff)))
        psm_rel_frob = float(np.linalg.norm(diff, ord="fro") / max(psm_ts_frob, 1e-12))

        a_hat = float(model.a_eta_hat)
        b_hat = float(model.b_eta_hat)
        vi_alpha_draws = rng.gamma(shape=a_hat, scale=1.0 / b_hat, size=10000)
        w1_alpha = float(wasserstein_distance(vi_alpha_draws, alpha_ts_draws))

        rows.append(
            dict(
                benchmark=bname,
                trial=tr + 1,
                seed=inf_seed,
                K_true=K_true,
                method=label,
                TV_K=_tv(ps["q_K"], ts["p_K"], ts_trunc),
                TV_Kplus=_tv(ps["K_plus_pmf"], ts["p_Kplus"], ts_trunc),
                VI_E_alpha=float(ps["E_alpha"]),
                VI_sd_alpha=float(ps["sd_alpha"]),
                TS_E_alpha=float(ts["E_alpha"]),
                TS_sd_alpha=float(ts["sd_alpha"]),
                W1_alpha=w1_alpha,
                PSM_MAE=psm_mae,
                PSM_RelFrob=psm_rel_frob,
                TS_ess_K=float(ts["ess_K"]),
                TS_ess_Kplus=float(ts["ess_K_plus"]),
                TS_time_s=float(ts["elapsed_sec"]),
            )
        )
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmarks", nargs="+", choices=["Hetero8", "Thyroid", "Fear"],
                    default=["Hetero8", "Thyroid", "Fear"])
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--rscript", type=str, default=None)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rscript_exe = find_rscript(args.rscript)
    print(f"[TS-Fidelity] Using Rscript: {rscript_exe}", flush=True)

    t0 = time.perf_counter()
    tasks = [(b, tr, str(rscript_exe)) for b in args.benchmarks for tr in range(args.trials)]
    all_rows = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as ex:
        futs = [ex.submit(_one_trial, t) for t in tasks]
        for done, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            all_rows.extend(res)
            msg = " | ".join(
                f"{r['method']}: TV_K={r['TV_K']:.3f} TV_Kp={r['TV_Kplus']:.3f} "
                f"PSM_MAE={r['PSM_MAE']:.4f} PSM_RF={r['PSM_RelFrob']:.4f}"
                for r in res
            )
            print(f"  [{done:2d}/{len(tasks)}] {res[0]['benchmark']:<7} t{res[0]['trial']}: {msg}", flush=True)

    df = pd.DataFrame(all_rows).sort_values(["benchmark", "trial", "method"])
    df.to_csv(OUT_DIR / "raw_rows.csv", index=False, float_format="%.6f")

    sum_rows = []
    for (bname, method), grp in df.groupby(["benchmark", "method"], sort=False):
        sum_rows.append(
            dict(
                benchmark=bname,
                method=method,
                n_trials=int(len(grp)),
                TV_K=float(grp["TV_K"].mean()),
                TV_K_sd=float(grp["TV_K"].std(ddof=0)),
                TV_Kplus=float(grp["TV_Kplus"].mean()),
                TV_Kplus_sd=float(grp["TV_Kplus"].std(ddof=0)),
                VI_E_alpha=float(grp["VI_E_alpha"].mean()),
                VI_sd_alpha=float(grp["VI_sd_alpha"].mean()),
                TS_E_alpha=float(grp["TS_E_alpha"].mean()),
                TS_sd_alpha=float(grp["TS_sd_alpha"].mean()),
                W1_alpha=float(grp["W1_alpha"].mean()),
                PSM_MAE=float(grp["PSM_MAE"].mean()),
                PSM_MAE_sd=float(grp["PSM_MAE"].std(ddof=0)),
                PSM_RelFrob=float(grp["PSM_RelFrob"].mean()),
                PSM_RelFrob_sd=float(grp["PSM_RelFrob"].std(ddof=0)),
            )
        )
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(OUT_DIR / "summary.csv", index=False, float_format="%.6f")

    # Compact LaTeX table
    lines = [
        r"\begin{table}[h!]",
        r"\centering",
        r"\caption{Quantitative posterior fidelity of \textsc{MFM-CAVI} and \textsc{sMFM-CAVI} relative to the reference R telescoping sampler (\textsc{TS}) across 5 trials ($15{,}000$ sweeps, $20\%$ burn-in, $K_{\max}=100$).}",
        r"\label{tab:app_ts_fidelity}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Benchmark & Method & $\mathrm{TV}(K)$ & $\mathrm{TV}(K_+)$ & $\alpha_\eta$ (VI mean $\pm$ SD) & $\alpha_\eta$ (TS mean $\pm$ SD) & $W_1(\alpha_\eta)$ & PSM MAE & PSM Rel.\ Frob. \\",
        r"\midrule",
    ]
    prev_b = None
    for _, r in df_sum.iterrows():
        if prev_b is not None and r["benchmark"] != prev_b:
            lines.append(r"\midrule")
        bcol = rf"\textsc{{{r['benchmark']}}}" if r["benchmark"] != prev_b else ""
        prev_b = r["benchmark"]
        mcol = r["method"]
        lines.append(
            f"{bcol} & {mcol} & ${r['TV_K']:.3f} \\pm {r['TV_K_sd']:.3f}$ & "
            f"${r['TV_Kplus']:.3f} \\pm {r['TV_Kplus_sd']:.3f}$ & "
            f"${r['VI_E_alpha']:.2f} \\pm {r['VI_sd_alpha']:.2f}$ & "
            f"${r['TS_E_alpha']:.2f} \\pm {r['TS_sd_alpha']:.2f}$ & "
            f"${r['W1_alpha']:.2f}$ & "
            f"${r['PSM_MAE']:.4f}$ & ${r['PSM_RelFrob']:.4f}$ \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"]
    (OUT_DIR / "table_ts_fidelity.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    (OUT_DIR / "results.json").write_text(
        json.dumps(dict(summary=sum_rows, rows=all_rows, total_wall_s=time.perf_counter() - t0), indent=2),
        encoding="utf-8",
    )
    print("\n" + "=" * 125)
    print("TS POSTERIOR-FIDELITY SUMMARY (5 trials)")
    print("=" * 125)
    print(df_sum.to_string(index=False))
    print(f"\nSaved to {OUT_DIR} (total {time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
