#!/usr/bin/env python
"""Numerical verification of the surrogate-ELBO linearization gap (Proposition~\ref{prop:surrogate}).

Evaluates the exact gap
    Delta_exact = sum_{kappa=1}^T pi_kappa * E_{q(alpha_eta)}[R_kappa(alpha_eta; alpha_bar)]
via 1D adaptive Gauss-Kronrod quadrature (scipy.integrate.quad) against the
closed-form curvature upper bound
    Delta_bound = 0.5 * psi'(1) * (1 - E_q[1/K]) * Var_q(alpha_eta),
across both separate-Dirichlet (MFM-CAVI / MFM-SVI) and shared-Dirichlet
(sMFM-CAVI / sMFM-SVI) fits under exact Table tab:app_hparams settings.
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
from scipy.integrate import quad
from scipy.special import gammaln, psi
from scipy.stats import gamma as sp_gamma
from sklearn.decomposition import PCA

from dynmfm_vi.mfm import (
    CAVI_MFM_Categorical,
    CAVI_MFM_GaussianIndep,
    CAVI_MFM_StudentTIndep,
    SVI_MFM_GaussianIndep,
    SVI_MFM_Multinomial,
)
from dynmfm_vi.tied_mfm import (
    CAVI_TiedMFM_Categorical,
    CAVI_TiedMFM_GaussianIndep,
    CAVI_TiedMFM_StudentTIndep,
    TiedMFM_GaussianIndep,
    TiedMFM_Multinomial,
)
from experiments.common import (
    DATA_DIR,
    FEAR_CAT_SIZES,
    OUTPUTS_DIR,
    build_indep_G0,
    generate_hetero8,
    load_fear_data,
    load_pendigits,
    load_soil_split,
    load_thyroid_data,
)
from experiments.data_prep.prepare_zhengmix8eq import prepare_zhengmix8eq_split

PSI1_AT_1 = float(np.pi ** 2 / 6.0)
ALL_BENCHMARKS = ("hetero8", "thyroid", "fear", "soil", "pendigits", "zhengmix8eq")


def _svi_indep_G0(Y: np.ndarray, s_F: float) -> np.ndarray:
    p = Y.shape[1]
    R0 = np.maximum(np.ptp(Y, axis=0), 1e-6)
    c0 = 2.5 + 0.5 * (p - 1.0)
    g0 = 0.5 + 0.5 * (p - 1.0)
    return ((100.0 * g0 / c0) * np.diag(1.0 / (R0 ** 2))) / float(s_F)


def _h_val(alpha: float | np.ndarray, kappa: int) -> float | np.ndarray:
    return gammaln(alpha + 1.0) - kappa * gammaln(alpha / float(kappa) + 1.0)


def _h_prime(alpha: float, kappa: int) -> float:
    return float(psi(alpha + 1.0) - psi(alpha / float(kappa) + 1.0))


def _R_kappa(alpha: float | np.ndarray, ab: float, kappa: int) -> float | np.ndarray:
    return _h_val(alpha, kappa) - _h_val(ab, kappa) - _h_prime(ab, kappa) * (alpha - ab)


def compute_linearization_gap(a_hat: float, b_hat: float, pi: np.ndarray) -> dict:
    """Compute exact Proposition~\ref{prop:surrogate} gap and upper bound."""
    a_hat = float(a_hat)
    b_hat = float(b_hat)
    pi = np.asarray(pi, dtype=float)
    ab = a_hat / b_hat
    var_a = a_hat / (b_hat ** 2)
    sd_a = float(np.sqrt(var_a))
    scale = 1.0 / b_hat
    kappas = np.arange(1, len(pi) + 1, dtype=int)

    # Breakpoints around the Gamma mode/mean to ensure accurate adaptive quadrature
    pts = sorted({max(1e-12, ab - 6.0 * sd_a), ab, ab + 6.0 * sd_a})
    lo_bp = max(0.0, ab - 15.0 * sd_a)
    hi_bp = ab + 15.0 * sd_a
    # Restrict integration if density is extremely concentrated relative to (0, inf)
    delta_exact = 0.0
    max_quad_err = 0.0
    for k, pk in zip(kappas, pi):
        if pk <= 1e-15 or k <= 1:
            continue
        k_int = int(k)
        h_ab = float(_h_val(ab, k_int))
        hp_ab = _h_prime(ab, k_int)

        def integrand(alpha: float) -> float:
            pdf = float(sp_gamma.pdf(alpha, a=a_hat, scale=scale))
            if pdf == 0.0:
                return 0.0
            rk = float(gammaln(alpha + 1.0) - k_int * gammaln(alpha / k_int + 1.0)) - h_ab - hp_ab * (alpha - ab)
            return pdf * rk

        # Split into finite core (with breakpoints) + infinite tail (no breakpoints allowed by quadpack)
        val_core, err_core = quad(
            integrand,
            0.0,
            hi_bp,
            points=[p for p in [lo_bp, *pts] if 0.0 < p < hi_bp],
            epsabs=1e-13,
            epsrel=1e-11,
            limit=200,
        )
        val_tail, err_tail = quad(
            integrand,
            hi_bp,
            np.inf,
            epsabs=1e-13,
            epsrel=1e-11,
            limit=200,
        )
        val = val_core + val_tail
        err = err_core + err_tail
        delta_exact += float(pk) * float(val)
        max_quad_err = max(max_quad_err, float(pk) * float(err))

    e_inv_k = float(np.sum(pi / kappas))
    delta_bound = 0.5 * PSI1_AT_1 * (1.0 - e_inv_k) * var_a
    ratio = delta_exact / delta_bound if delta_bound > 0.0 else 0.0
    return dict(
        alpha_bar=ab,
        var_alpha=var_a,
        E_inv_K=e_inv_k,
        delta_exact=delta_exact,
        delta_bound=delta_bound,
        gap_over_bound=ratio,
        quad_err=max_quad_err,
    )


def run_self_test():
    """Verify quad integrator against 2e5-sample Monte Carlo across representative (a, b, kappa)."""
    print("[Self-Test] Verifying quad vs. 2e5-sample Monte Carlo...", flush=True)
    rng = np.random.default_rng(12345)
    n_mc = 200_000
    cases = [
        (2.0, 0.3, 3),
        (8.0, 0.68, 8),
        (12.0, 1.4, 20),
        (30.0, 1.8, 35),
        (1.5, 0.5, 2),
    ]
    for a_h, b_h, k in cases:
        pi = np.zeros(k, dtype=float)
        pi[k - 1] = 1.0
        res = compute_linearization_gap(a_h, b_h, pi)
        samples = rng.gamma(shape=a_h, scale=1.0 / b_h, size=n_mc)
        ab = a_h / b_h
        rk = _R_kappa(samples, ab, k)
        mc_mean = float(np.mean(rk))
        mc_se = float(np.std(rk, ddof=1) / np.sqrt(n_mc))
        diff = abs(res["delta_exact"] - mc_mean)
        assert 0.0 <= res["delta_exact"] <= res["delta_bound"] + 1e-12, (
            f"Bound violated for ({a_h}, {b_h}, {k}): {res}"
        )
        assert diff <= max(5.0 * mc_se, 1e-4), (
            f"MC mismatch for ({a_h}, {b_h}, {k}): quad={res['delta_exact']:.6f}, "
            f"mc={mc_mean:.6f} +/- {mc_se:.6f}"
        )
        print(
            f"  [OK] (a={a_h:4.1f}, b={b_h:4.2f}, K={k:2d}) | "
            f"quad={res['delta_exact']:.6f}, MC={mc_mean:.6f}±{mc_se:.6f}, "
            f"bound={res['delta_bound']:.6f}, ratio={res['gap_over_bound']:.4f}"
        )
    print("[Self-Test] All checks passed.\n", flush=True)


def _run_one_job(args_tuple) -> dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "6"

    benchmark, tr, variant = args_tuple
    assert variant in ("separate", "shared")

    mfm_prior = dict(a0=1.0, b0=0.3, alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0)
    is_svi = benchmark in ("pendigits", "zhengmix8eq")

    if benchmark == "hetero8":
        seed = 42 + int(tr)
        Y, _, _, _, _ = generate_hetero8(N=500, p=4, spacing=5.5, seed=12345 + 100 * int(tr))
        N, T, K_true = Y.shape[0], 25, 8
        G0 = build_indep_G0(Y, 20.0)
        cls = CAVI_MFM_GaussianIndep if variant == "separate" else CAVI_TiedMFM_GaussianIndep
        extra = dict(keep_r_tol=0.0) if variant == "separate" else {}
        m = cls(Y, T=T, G0=G0, use_hyperprior=True, n_inner=1, init="kmeans",
                sort_atoms=True, random_state=seed, **mfm_prior, **extra)
        fit_kw = dict(max_iter=500, tol=1e-6, tol_mode="abs", n_restarts=5, qk_warmup=0, verbose=False)
        regime = "CAVI"
    elif benchmark == "thyroid":
        seed = 42 + int(tr)
        Y, _, _, _ = load_thyroid_data(None, DATA_DIR / "thyroid")
        N, T, K_true = Y.shape[0], 20, 3
        G0 = build_indep_G0(Y, 12.0)
        cls = CAVI_MFM_GaussianIndep if variant == "separate" else CAVI_TiedMFM_GaussianIndep
        extra = dict(keep_r_tol=0.0) if variant == "separate" else {}
        m = cls(Y, T=T, G0=G0, use_hyperprior=True, n_inner=1, init="kmeans",
                sort_atoms=True, random_state=seed, **mfm_prior, **extra)
        fit_kw = dict(max_iter=500, tol=1e-6, tol_mode="abs", n_restarts=10, qk_warmup=0, verbose=False)
        regime = "CAVI"
    elif benchmark == "fear":
        seed = 42 + int(tr)
        _, Y_oh = load_fear_data(DATA_DIR / "fear")
        N, T, K_true = Y_oh.shape[0], 20, 2
        cls = CAVI_MFM_Categorical if variant == "separate" else CAVI_TiedMFM_Categorical
        extra = dict(keep_r_tol=0.0) if variant == "separate" else {}
        m = cls(Y_oh, T=T, cat_sizes=FEAR_CAT_SIZES, a_dir0=1.0, init="random",
                sort_atoms=True, random_state=seed, **mfm_prior, **extra)
        fit_kw = dict(max_iter=500, tol=1e-6, tol_mode="abs", n_restarts=3, qk_warmup=0, verbose=False)
        regime = "CAVI"
    elif benchmark == "soil":
        seed = 42 + int(tr)
        Y, _, _, _ = load_soil_split("std")
        N, T, K_true = Y.shape[0], 20, 6
        G0 = build_indep_G0(Y, 6.0)
        cls = CAVI_MFM_StudentTIndep if variant == "separate" else CAVI_TiedMFM_StudentTIndep
        extra = dict(keep_r_tol=0.0) if variant == "separate" else {}
        m = cls(Y, T=T, df=6.0, G0=G0, use_hyperprior=True, n_inner=1, init="random",
                sort_atoms=True, random_state=seed, **mfm_prior, **extra)
        fit_kw = dict(max_iter=400, tol=1e-5, tol_mode="abs", n_restarts=15, qk_warmup=0, verbose=False)
        regime = "CAVI"
    elif benchmark == "pendigits":
        seed = int(tr)
        X_all, y_all = load_pendigits(None)
        rng = np.random.default_rng(seed)
        held_idx = np.concatenate(
            [rng.permutation(np.where(y_all == c)[0])[:150] for c in range(10)]
        )
        mask = np.ones(len(y_all), dtype=bool)
        mask[held_idx] = False
        Xp = X_all[mask]
        mu = Xp.mean(axis=0)
        sd = np.where(Xp.std(axis=0) > 0, Xp.std(axis=0), 1.0)
        Xp = PCA(n_components=10, random_state=seed).fit_transform((Xp - mu) / sd)
        N, T, K_true = Xp.shape[0], 35, 10
        G0 = _svi_indep_G0(Xp, s_F=20.0)
        cls = SVI_MFM_GaussianIndep if variant == "separate" else TiedMFM_GaussianIndep
        m = cls(Xp, T=T, G0=G0, use_hyperprior=True, init="random", init_size=None,
                sort_atoms=True, random_state=seed, **mfm_prior)
        fit_kw = dict(n_iter=300, batch_size=256, tau0=2.0, kappa0=0.55,
                      elbo_every=0, elbo_size=None, n_restarts=20, verbose=False)
        regime = "SVI"
    elif benchmark == "zhengmix8eq":
        seed = 42 + int(tr)
        Y_tr, _, _, _ = prepare_zhengmix8eq_split(V=1000, seed=seed, count_mode="median_norm")
        N, T, K_true = Y_tr.shape[0], 25, 8
        cls = SVI_MFM_Multinomial if variant == "separate" else TiedMFM_Multinomial
        m = cls(Y_tr, T=T, a_dir0=0.1, include_log_h=True, init="random", init_size=2000,
                sort_atoms=True, random_state=seed, **mfm_prior)
        fit_kw = dict(n_iter=200, batch_size=256, tau0=2.0, kappa0=0.55,
                      elbo_every=0, elbo_size=None, n_restarts=20, verbose=False)
        regime = "SVI"
    else:
        raise ValueError(f"Unknown benchmark: {benchmark!r}")

    t0 = time.perf_counter()
    m.fit(**fit_kw)
    dt = time.perf_counter() - t0

    elbo_tilde = float(m.compute_elbo(None)[0]) if is_svi else float(m.compute_elbo()[0])
    a_hat = float(m.a_eta_hat)
    b_hat = float(m.b_eta_hat)
    gap = compute_linearization_gap(a_hat, b_hat, m.pi)
    assert gap["delta_exact"] >= -1e-12, f"Negative gap on {benchmark}/{variant}/tr={tr}: {gap}"
    assert gap["delta_exact"] <= gap["delta_bound"] + 1e-10, (
        f"Gap exceeds bound on {benchmark}/{variant}/tr={tr}: {gap}"
    )

    method_label = (
        ("MFM-CAVI" if variant == "separate" else "sMFM-CAVI")
        if regime == "CAVI"
        else ("MFM-SVI" if variant == "separate" else "sMFM-SVI")
    )
    row = dict(
        benchmark=benchmark,
        regime=regime,
        variant=variant,
        method=method_label,
        trial=int(tr) + 1,
        seed=seed,
        N=int(N),
        T=int(T),
        K_true=int(K_true),
        elbo_tilde=elbo_tilde,
        a_hat=a_hat,
        b_hat=b_hat,
        alpha_bar=gap["alpha_bar"],
        var_alpha=gap["var_alpha"],
        E_K=float(np.sum(np.arange(1, T + 1) * np.asarray(m.pi, dtype=float))),
        E_inv_K=gap["E_inv_K"],
        delta_exact=gap["delta_exact"],
        delta_bound=gap["delta_bound"],
        gap_over_bound=gap["gap_over_bound"],
        gap_per_obs=gap["delta_exact"] / float(N),
        rel_gap=gap["delta_exact"] / max(1.0, abs(elbo_tilde)),
        quad_err=gap["quad_err"],
        time_s=float(dt),
    )
    del m
    gc.collect()
    return row


def _write_latex_table(path: Path, df_sum: pd.DataFrame):
    bench_titles = {
        "hetero8": r"\textsc{Hetero8}",
        "thyroid": r"\textsc{Thyroid}",
        "fear": r"\textsc{Fear}",
        "soil": r"\textsc{Soil}",
        "pendigits": r"\textsc{Pendigits}",
        "zhengmix8eq": r"\textsc{PBMC-8}",
    }
    lines = [
        "% Auto-generated by ablation_linearization_gap.py",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        r"Benchmark ($N$) & Method & $\tilde{\mathcal{L}}$ & $\bar{\alpha}_\eta$ & $\mathrm{Var}_q(\alpha_\eta)$ & $\Delta_{\mathrm{exact}}$ & $\Delta_{\mathrm{bound}}$ & $\Delta_{\mathrm{exact}}/\Delta_{\mathrm{bound}}$ & $\Delta_{\mathrm{exact}}/N$ & $\Delta_{\mathrm{exact}}/|\tilde{\mathcal{L}}|$ \\",
        r"\midrule",
    ]
    prev_b = None
    for _, r in df_sum.iterrows():
        b = r["benchmark"]
        if prev_b is not None and b != prev_b:
            lines.append(r"\midrule")
        b_col = f"{bench_titles.get(b, b)} (${int(r['N']):,}$)" if b != prev_b else ""
        prev_b = b
        lines.append(
            f"{b_col} & {r['method']} & "
            f"${r['elbo_tilde']:,.1f}$ & "
            f"${r['alpha_bar']:.2f}$ & "
            f"${r['var_alpha']:.2f}$ & "
            f"${r['delta_exact']:.4f}$ & "
            f"${r['delta_bound']:.2f}$ & "
            f"${100.0 * r['gap_over_bound']:.2f}\\%$ & "
            f"${r['gap_per_obs']:.2e}$ & "
            f"${r['rel_gap']:.2e}$ \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmarks", nargs="+", choices=list(ALL_BENCHMARKS), default=list(ALL_BENCHMARKS))
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--skip-self-test", action="store_true")
    ap.add_argument("--out-dir", default=str(OUTPUTS_DIR / "ablations" / "linearization_gap"))
    args = ap.parse_args()

    if not args.skip_self_test:
        run_self_test()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pre-warm caches before spawning workers
    if "thyroid" in args.benchmarks:
        load_thyroid_data(None, DATA_DIR / "thyroid")
    if "fear" in args.benchmarks:
        load_fear_data(DATA_DIR / "fear")
    if "soil" in args.benchmarks:
        load_soil_split("std")
    if "pendigits" in args.benchmarks:
        load_pendigits(None)

    tasks = [
        (b, tr, v)
        for b in args.benchmarks
        for v in ("separate", "shared")
        for tr in range(int(args.trials))
    ]
    print(f"[Linearization Gap] Running {len(tasks)} fits across {args.benchmarks} (workers={args.workers}) ...", flush=True)
    t0 = time.perf_counter()
    all_rows = []
    with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        futs = [ex.submit(_run_one_job, t) for t in tasks]
        for done, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            all_rows.append(r)
            print(
                f"  [{done:2d}/{len(tasks)}] {r['benchmark']:<11} {r['method']:<9} tr={r['trial']} | "
                f"a_bar={r['alpha_bar']:5.2f} var={r['var_alpha']:5.2f} | "
                f"d_exact={r['delta_exact']:.5f} <= d_bound={r['delta_bound']:6.2f} "
                f"({100*r['gap_over_bound']:.3f}%) | rel={r['rel_gap']:.2e} ({r['time_s']:.1f}s)",
                flush=True,
            )

    b_rank = {b: i for i, b in enumerate(ALL_BENCHMARKS)}
    v_rank = {"separate": 0, "shared": 1}
    all_rows.sort(key=lambda r: (b_rank[r["benchmark"]], v_rank[r["variant"]], int(r["trial"])))
    df_all = pd.DataFrame(all_rows)

    sum_rows = []
    for b in [x for x in ALL_BENCHMARKS if x in args.benchmarks]:
        for v in ("separate", "shared"):
            sub = df_all[(df_all["benchmark"] == b) & (df_all["variant"] == v)]
            if sub.empty:
                continue
            rec = dict(
                benchmark=b,
                regime=str(sub["regime"].iloc[0]),
                variant=v,
                method=str(sub["method"].iloc[0]),
                N=int(sub["N"].iloc[0]),
                T=int(sub["T"].iloc[0]),
                K_true=int(sub["K_true"].iloc[0]),
                n_runs=int(len(sub)),
            )
            for col in (
                "elbo_tilde", "a_hat", "b_hat", "alpha_bar", "var_alpha", "E_K",
                "E_inv_K", "delta_exact", "delta_bound", "gap_over_bound",
                "gap_per_obs", "rel_gap", "quad_err", "time_s",
            ):
                vals = sub[col].to_numpy(float)
                rec[col] = float(np.mean(vals))
                rec[f"{col}_sd"] = float(np.std(vals, ddof=0))
            rec["delta_exact_max"] = float(np.max(sub["delta_exact"].to_numpy(float)))
            sum_rows.append(rec)

    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(out_dir / "summary.csv", index=False, float_format="%.10g")
    _write_latex_table(out_dir / "table_linearization_gap.tex", df_sum)
    (out_dir / "results.json").write_text(
        json.dumps(
            dict(
                config=dict(
                    benchmarks=list(args.benchmarks),
                    trials=int(args.trials),
                    workers=int(args.workers),
                    total_wall_s=float(time.perf_counter() - t0),
                ),
                summary=sum_rows,
                rows=all_rows,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved outputs to {out_dir.resolve()} (total {time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
