#!/usr/bin/env python
"""Hetero8 N-scaling & approximation-hierarchy bridge (TS -> Sep CAVI -> Shared CAVI -> SVI)."""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "6")

import argparse
import gc
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

from dynmfm_vi.baselines import (
    DPMixtureCAVI_GaussianIndep,
    DPMixtureSVI_GaussianIndep,
    FiniteMixtureCAVI_GaussianIndep,
    FiniteMixtureSVI_GaussianIndep,
)
from dynmfm_vi.families.betabernoulli import sample_kplus
from dynmfm_vi.mfm import CAVI_MFM_GaussianIndep
from dynmfm_vi.samplers.r_bridge import find_rscript, run_r_gaussian_ts
from dynmfm_vi.tied_mfm import CAVI_TiedMFM_GaussianIndep, TiedMFM_GaussianIndep
from experiments.common import (
    OUTPUTS_DIR,
    generate_hetero8,
    pad_pmf as _pad_pmf,
    write_dat_and_csv as _write_dat_and_csv,
)


def indep_G0_from_sG(Y: np.ndarray, s_G: float) -> np.ndarray:
    p = Y.shape[1]
    R0 = np.maximum(np.ptp(Y, axis=0), 1e-6)
    c0 = 2.5 + 0.5 * (p - 1.0)
    g0 = 0.5 + 0.5 * (p - 1.0)
    return (float(s_G) * g0 / c0) * np.diag(1.0 / (R0 ** 2))


def _svi_kplus_and_pmf(model, kind: str, Y_eval: np.ndarray, T_max: int, seed: int, n_samples: int = 500):
    E = model._expected_log_lik(Y_eval)
    if kind == "MFM":
        o = model._local(E, want_kplus=True)
        kmap = int(model.kappas[np.argmax(model.pi)])
        r = model._resp_for(o["s"], o["L"], kmap)
        kp = float(o["E_K_plus"])
    else:
        lr = model._log_rho(Y_eval)
        r = np.exp(lr - logsumexp(lr, axis=1, keepdims=True))
        log_empty = np.sum(np.log1p(-np.minimum(r, 1.0 - 1e-16)), axis=0)
        kp = float(np.sum(-np.expm1(log_empty)))
    rng = np.random.default_rng(seed)
    draws = sample_kplus(r, n_samples, rng)
    pmf = np.bincount(draws, minlength=T_max + 1)[1 : T_max + 1] / max(n_samples, 1)
    return kp, pmf


def _score_predictions(row: dict, key: str, z_true: np.ndarray, z_pred: np.ndarray,
                       kp: float, mode: int, K_true: int, dt: float, pll: float):
    row[f"{key}_Kplus"] = float(kp)
    row[f"{key}_MAE"] = float(abs(kp - K_true))
    row[f"{key}_mode"] = int(mode)
    row[f"{key}_exact"] = int(mode == K_true)
    row[f"{key}_ARI"] = float(adjusted_rand_score(z_true, z_pred))
    row[f"{key}_AMI"] = float(adjusted_mutual_info_score(z_true, z_pred))
    row[f"{key}_NMI"] = float(normalized_mutual_info_score(z_true, z_pred))
    row[f"{key}_pll"] = float(pll)
    row[f"{key}_time"] = float(dt)


def _one_trial(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "6"

    N, tr, run_ts, rscript_str, cfg = args_tuple
    t0 = time.perf_counter()

    data_seed = cfg["data_seed"] + 100 * tr
    inf_seed = cfg["seed"] + tr
    Y, z_true, _, _, _ = generate_hetero8(
        N=N, p=cfg["p"], spacing=cfg["spacing"], seed=data_seed
    )
    Y_te, z_te, _, _, _ = generate_hetero8(
        N=1000, p=cfg["p"], spacing=cfg["spacing"], seed=912345 + tr
    )
    K_true = 8
    T = cfg["T"]
    G0 = indep_G0_from_sG(Y, cfg["s_G"])

    row = dict(N=N, trial=tr + 1, seed=inf_seed, K_true=K_true)
    pmfs = {}
    n_mc_eff = 500 if N >= 5000 else 2000
    max_iter_eff = 200 if N >= 25000 else cfg["max_iter"]

    # Shared-Dirichlet MFM-CAVI runs at all N
    cavi_common = dict(
        T=T, G0=G0, use_hyperprior=True, n_inner=1, init=cfg["cavi_init"], random_state=inf_seed
    )
    mfm_cavi_kw = dict(
        a0=1.0, b0=0.3, alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0,
        sort_atoms=True, **cavi_common
    )

    mt0 = time.perf_counter()
    m_sh = CAVI_TiedMFM_GaussianIndep(Y, **mfm_cavi_kw).fit(
        max_iter=max_iter_eff, tol=cfg["tol"], tol_mode="abs", n_restarts=cfg["cavi_restarts"]
    )
    dt = time.perf_counter() - mt0
    ps = m_sh.posterior_summaries(n_samples=n_mc_eff, seed=inf_seed)
    _score_predictions(
        row, "MFM_CAVI_shared", z_true, ps["assignments"],
        ps["E_K_plus"], ps["K_plus_mode"], K_true, dt, m_sh.predictive_log_lik(Y_te)
    )
    pmfs["MFM_CAVI_shared_qK"] = _pad_pmf(ps["q_K"], T).tolist()
    pmfs["MFM_CAVI_shared_qKp"] = _pad_pmf(ps["K_plus_pmf"], T).tolist()
    del m_sh
    gc.collect()

    # MFM-SVI runs at all N
    svi_batch = min(cfg["batch_size"], max(64, N // 2))
    elbo_size = 5000 if N > 10000 else None
    svi_fit_kw = dict(
        n_iter=cfg["svi_n_iter"], batch_size=svi_batch, tau0=cfg["tau0"], kappa0=cfg["kappa0"],
        elbo_every=0, elbo_size=elbo_size, n_restarts=cfg["svi_restarts"], verbose=False
    )
    svi_common = dict(
        T=T, G0=G0, use_hyperprior=True, n_inner=1,
        init=cfg["svi_init"], init_size=min(2000, N), random_state=inf_seed
    )

    mt0 = time.perf_counter()
    m_svi = TiedMFM_GaussianIndep(
        Y, a0=1.0, b0=0.3, alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0,
        sort_atoms=True, **svi_common
    ).fit(**svi_fit_kw)
    dt = time.perf_counter() - mt0
    ps_svi = m_svi.posterior_summaries(n_samples=n_mc_eff, seed=inf_seed)
    kp_svi, pmf_svi = _svi_kplus_and_pmf(m_svi, "MFM", Y, T, inf_seed, n_samples=n_mc_eff)
    _score_predictions(
        row, "MFM_SVI", z_true, ps_svi["assignments"],
        kp_svi, int(round(kp_svi)), K_true, dt, m_svi.predictive_log_lik(Y_te)
    )
    pmfs["MFM_SVI_qK"] = _pad_pmf(ps_svi["q_K"], T).tolist()
    pmfs["MFM_SVI_qKp"] = _pad_pmf(pmf_svi, T).tolist()
    del m_svi
    gc.collect()

    if N <= 1000:
        # Separate-Dirichlet MFM-CAVI
        mt0 = time.perf_counter()
        m_sep = CAVI_MFM_GaussianIndep(Y, keep_r_tol=0.0, **mfm_cavi_kw).fit(
            max_iter=max_iter_eff, tol=cfg["tol"], tol_mode="abs", n_restarts=cfg["cavi_restarts"]
        )
        dt = time.perf_counter() - mt0
        ps_sep = m_sep.posterior_summaries(n_samples=n_mc_eff, seed=inf_seed)
        _score_predictions(
            row, "MFM_CAVI_sep", z_true, ps_sep["assignments"],
            ps_sep["E_K_plus"], ps_sep["K_plus_mode"], K_true, dt, m_sep.predictive_log_lik(Y_te)
        )
        pmfs["MFM_CAVI_sep_qK"] = _pad_pmf(ps_sep["q_K"], T).tolist()
        pmfs["MFM_CAVI_sep_qKp"] = _pad_pmf(ps_sep["K_plus_pmf"], T).tolist()
        del m_sep
        gc.collect()

        # DP-CAVI, SFM01-CAVI, SFM1-CAVI
        for key, cls, kw in (
            ("DP_CAVI", DPMixtureCAVI_GaussianIndep, dict(s1=1.0, s2=0.3)),
            ("SFM01_CAVI", FiniteMixtureCAVI_GaussianIndep, dict(alpha0=0.01 * T)),
            ("SFM1_CAVI", FiniteMixtureCAVI_GaussianIndep, dict(alpha0=1.0 * T)),
        ):
            mt0 = time.perf_counter()
            mb = cls(Y, **cavi_common, **kw).fit(
                max_iter=max_iter_eff, tol=cfg["tol"], n_restarts=cfg["cavi_restarts"]
            )
            dt = time.perf_counter() - mt0
            ps_b = mb.posterior_summaries(n_samples=n_mc_eff, seed=inf_seed)
            _score_predictions(
                row, key, z_true, ps_b["assignments"],
                ps_b["E_K_plus"], int(ps_b["K_plus_mode"]), K_true, dt, mb.predictive_log_lik(Y_te)
            )
            pmfs[f"{key}_qKp"] = _pad_pmf(ps_b["K_plus_pmf"], T).tolist()
            del mb
            gc.collect()

        # Optional R Telescoping Sampler
        if run_ts and rscript_str:
            ts_out = run_r_gaussian_ts(
                Y_tr=Y, Y_te=Y_te, rscript_exe=Path(rscript_str),
                work_dir=Path(cfg["r_work_dir"]), tag=f"h8_N{N}_t{tr + 1}",
                n_sim=cfg["ts_nsim"], burnin_frac=cfg["burnin_frac"],
                ts_trunc=cfg["ts_trunc"], k0=15, seed=inf_seed,
                keep_files=False, sF=float(cfg["s_G"]), init_kmeans_means=True,
            )
            _score_predictions(
                row, "TS", z_true, ts_out["assignments"],
                ts_out["E_K_plus"], int(ts_out["K_plus_mode"]), K_true,
                ts_out["elapsed_sec"], ts_out["pred_log_lik"]
            )
            pmfs["TS_pK"] = _pad_pmf(ts_out["p_K"], T).tolist()
            pmfs["TS_pKp"] = _pad_pmf(ts_out["p_Kplus"], T).tolist()
    else:
        # DP-SVI, SFM01-SVI, SFM1-SVI
        for key, cls, kw in (
            ("DP_SVI", DPMixtureSVI_GaussianIndep, dict(s1=1.0, s2=0.3)),
            ("SFM01_SVI", FiniteMixtureSVI_GaussianIndep, dict(alpha0=0.01 * T)),
            ("SFM1_SVI", FiniteMixtureSVI_GaussianIndep, dict(alpha0=1.0 * T)),
        ):
            mt0 = time.perf_counter()
            mb = cls(Y, **svi_common, **kw).fit(**svi_fit_kw)
            dt = time.perf_counter() - mt0
            ps_b = mb.posterior_summaries(n_samples=n_mc_eff, seed=inf_seed)
            kp_b, pmf_b = _svi_kplus_and_pmf(mb, "BASE", Y, T, inf_seed, n_samples=n_mc_eff)
            _score_predictions(
                row, key, z_true, ps_b["assignments"],
                kp_b, int(round(kp_b)), K_true, dt, mb.predictive_log_lik(Y_te)
            )
            pmfs[f"{key}_qKp"] = _pad_pmf(pmf_b, T).tolist()
            del mb
            gc.collect()

    row["wall_s"] = time.perf_counter() - t0
    return row, pmfs


def summarize_by_N(all_rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(all_rows)
    out_rows = []
    for N_val in sorted(df["N"].unique()):
        sub = df[df["N"] == N_val]
        K_true = int(sub["K_true"].iloc[0])
        methods = (
            ["TS", "MFM_CAVI_sep", "MFM_CAVI_shared", "MFM_SVI", "DP_CAVI", "SFM01_CAVI", "SFM1_CAVI"]
            if N_val <= 1000
            else ["MFM_CAVI_shared", "MFM_SVI", "DP_SVI", "SFM01_SVI", "SFM1_SVI"]
        )
        for m in methods:
            if f"{m}_Kplus" not in sub.columns or sub[f"{m}_Kplus"].dropna().empty:
                continue
            s = sub.dropna(subset=[f"{m}_Kplus"])
            out_rows.append(
                dict(
                    N=int(N_val),
                    method=m,
                    K_true=K_true,
                    n_trials=len(s),
                    E_K_plus=float(s[f"{m}_Kplus"].mean()),
                    E_K_plus_sd=float(s[f"{m}_Kplus"].std(ddof=0)),
                    MAE_K_plus=float(s[f"{m}_MAE"].mean()),
                    MAE_K_plus_sd=float(s[f"{m}_MAE"].std(ddof=0)),
                    exact_pct=100.0 * float(s[f"{m}_exact"].mean()),
                    ARI=float(s[f"{m}_ARI"].mean()),
                    ARI_sd=float(s[f"{m}_ARI"].std(ddof=0)),
                    AMI=float(s[f"{m}_AMI"].mean()),
                    NMI=float(s[f"{m}_NMI"].mean()),
                    PLL=float(s[f"{m}_pll"].mean()),
                    time_s=float(s[f"{m}_time"].mean()),
                    time_sd=float(s[f"{m}_time"].std(ddof=0)),
                )
            )
    return pd.DataFrame(out_rows)


def _one_ts_task(args_tuple):
    N_val, tr, rscript_str, cfg = args_tuple
    data_seed = cfg["data_seed"] + 100 * tr
    inf_seed = cfg["seed"] + tr
    Y, z_true, _, _, _ = generate_hetero8(N=N_val, p=cfg["p"], spacing=cfg["spacing"], seed=data_seed)
    Y_te, _, _, _, _ = generate_hetero8(N=1000, p=cfg["p"], spacing=cfg["spacing"], seed=912345 + tr)
    ts_out = run_r_gaussian_ts(
        Y_tr=Y, Y_te=Y_te, rscript_exe=Path(rscript_str),
        work_dir=Path(cfg["r_work_dir"]), tag=f"h8_N{N_val}_t{tr + 1}",
        n_sim=cfg["ts_nsim"], burnin_frac=cfg["burnin_frac"],
        ts_trunc=cfg["ts_trunc"], k0=15, seed=inf_seed,
        keep_files=False, sF=float(cfg["s_G"]), init_kmeans_means=True,
    )
    return N_val, tr, z_true, ts_out


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--N-grid", default="250,1000,5000,25000")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--ts-trials", type=int, default=5)
    ap.add_argument("--skip-ts", action="store_true")
    ap.add_argument("--ts-only", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out-dir", default=str(OUTPUTS_DIR / "hetero8_scaling"))
    ap.add_argument("--rscript", default=None)
    return ap.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = out_dir / "Data"
    r_work = out_dir / "_r_tmp"
    r_work.mkdir(parents=True, exist_ok=True)

    N_list = [int(x.strip()) for x in args.N_grid.split(",") if x.strip()]
    ts_needed = (args.ts_only or (not args.skip_ts)) and args.ts_trials > 0 and any(N <= 1000 for N in N_list)
    rscript_exe = find_rscript(args.rscript) if ts_needed else None
    if rscript_exe is not None:
        print(f"Using Rscript: {rscript_exe}", flush=True)

    cfg = dict(
        p=4,
        spacing=5.5,
        T=25,
        s_G=20.0,
        cavi_init="multiscale_kmeans",
        cavi_restarts=6,
        max_iter=500,
        tol=1e-6,
        n_mc_samples=2000,
        svi_init="multiscale_kmeans",
        svi_restarts=8,
        svi_n_iter=300,
        batch_size=512,
        tau0=2.0,
        kappa0=0.55,
        ts_nsim=15000,
        burnin_frac=0.2,
        ts_trunc=100,
        data_seed=12345,
        seed=42,
        r_work_dir=str(r_work),
    )

    all_rows = []
    pmfs_by_N = {}
    t_all = time.perf_counter()

    json_path = out_dir / "hetero8_scaling_results.json"
    if args.ts_only:
        if not json_path.exists():
            raise FileNotFoundError(f"Expected existing VI results at {json_path}")
        prev = json.loads(json_path.read_text(encoding="utf-8"))
        all_rows = prev["rows"]
        pmfs_by_N = prev["mean_pmfs"]
        row_map = {(int(r["N"]), int(r["trial"])): r for r in all_rows}
        ts_N_list = [N for N in N_list if N <= 1000]
        ts_tasks = [(N_val, tr, str(rscript_exe), cfg) for N_val in ts_N_list for tr in range(args.ts_trials)]
        ts_pmfs = {N_val: ([], []) for N_val in ts_N_list}
        with ProcessPoolExecutor(max_workers=min(args.workers, len(ts_tasks), 5)) as ex:
            for fut in as_completed([ex.submit(_one_ts_task, t) for t in ts_tasks]):
                N_val, tr, z_true, ts_out = fut.result()
                r_target = row_map[(N_val, tr + 1)]
                _score_predictions(
                    r_target, "TS", z_true, ts_out["assignments"],
                    ts_out["E_K_plus"], int(ts_out["K_plus_mode"]), 8,
                    ts_out["elapsed_sec"], ts_out["pred_log_lik"]
                )
                ts_pmfs[N_val][0].append(_pad_pmf(ts_out["p_K"], cfg["T"]))
                ts_pmfs[N_val][1].append(_pad_pmf(ts_out["p_Kplus"], cfg["T"]))
                print(f"  [TS] N={N_val} tr={tr+1}/{args.ts_trials}: K+={ts_out['E_K_plus']:.2f} ARI={r_target['TS_ARI']:.3f} t={ts_out['elapsed_sec']:.1f}s", flush=True)
        for N_val in ts_N_list:
            pmfs_by_N[str(N_val)]["TS_pK"] = np.mean(ts_pmfs[N_val][0], axis=0).tolist()
            pmfs_by_N[str(N_val)]["TS_pKp"] = np.mean(ts_pmfs[N_val][1], axis=0).tolist()
            df_pmf = pd.DataFrame({"k": np.arange(1, cfg["T"] + 1)})
            for k, v in pmfs_by_N[str(N_val)].items():
                df_pmf[k] = v
            _write_dat_and_csv(df_pmf, data_dir, f"hetero8_N{N_val}_pmfs")
    else:
        for N_val in N_list:
            tasks = [
                (
                    N_val,
                    tr,
                    (not args.skip_ts) and (N_val <= 1000) and (tr < args.ts_trials),
                    str(rscript_exe) if rscript_exe is not None else "",
                    cfg,
                )
                for tr in range(args.trials)
            ]
            print(f"\n[Hetero8 N={N_val}] running {args.trials} trials (workers={args.workers}) ...", flush=True)
            n_rows, n_pmfs = [], []
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for fut in as_completed([ex.submit(_one_trial, t) for t in tasks]):
                    row, pmfs = fut.result()
                    n_rows.append(row)
                    n_pmfs.append(pmfs)
                    ts_str = f" | TS K+={row['TS_Kplus']:.2f}" if "TS_Kplus" in row else ""
                    print(
                        f"  N={N_val} tr={row['trial']:2d}/{args.trials} ({row['wall_s']:.1f}s): "
                        f"shared K+={row['MFM_CAVI_shared_Kplus']:.2f} ARI={row['MFM_CAVI_shared_ARI']:.3f} | "
                        f"SVI K+={row['MFM_SVI_Kplus']:.2f} ARI={row['MFM_SVI_ARI']:.3f}{ts_str}",
                        flush=True,
                    )
            n_rows.sort(key=lambda r: r["trial"])
            all_rows.extend(n_rows)

            # Aggregate PMFs for this N
            all_pmf_keys = sorted({k for p in n_pmfs for k in p})
            pmfs_by_N[str(N_val)] = {
                k: np.mean([p[k] for p in n_pmfs if k in p], axis=0).tolist()
                for k in all_pmf_keys
            }
            df_pmf = pd.DataFrame({"k": np.arange(1, cfg["T"] + 1)})
            for k, v in pmfs_by_N[str(N_val)].items():
                df_pmf[k] = v
            _write_dat_and_csv(df_pmf, data_dir, f"hetero8_N{N_val}_pmfs")

    df_trials = pd.DataFrame(all_rows)
    df_sum = summarize_by_N(all_rows)
    _write_dat_and_csv(df_trials, data_dir, "hetero8_scaling_trials")
    _write_dat_and_csv(df_sum, data_dir, "hetero8_scaling_summary")

    payload = dict(
        config=cfg,
        rows=all_rows,
        summary=df_sum.to_dict(orient="records"),
        mean_pmfs=pmfs_by_N,
    )
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\nCompleted in {time.perf_counter() - t_all:.1f}s -> {json_path}", flush=True)
    print(df_sum.to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)


if __name__ == "__main__":
    main()
