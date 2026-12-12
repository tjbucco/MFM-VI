#!/usr/bin/env python
"""Full 10-trial CAVI + 5-trial R TS benchmark for UCI Zoo (Priority 1.3 winner)."""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "6")

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import betanbinom
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

from dynmfm_vi.baselines import DPMixtureCAVI_Categorical, FiniteMixtureCAVI_Categorical
from dynmfm_vi.families.categorical import encode_categorical_onehot
from dynmfm_vi.mfm import CAVI_MFM_Categorical
from dynmfm_vi.samplers.r_bridge import R_LCA_RUNNER, find_rscript
from dynmfm_vi.tied_mfm import CAVI_TiedMFM_Categorical
from experiments.common import DATA_DIR, OUTPUTS_DIR, pad_pmf as _pad_pmf, write_dat_and_csv as _write_dat_and_csv


def _score(row: dict, key: str, z_true: np.ndarray, z_pred: np.ndarray,
           kp: float, mode: int, K_true: int, dt: float):
    row[f"{key}_Kplus"] = float(kp)
    row[f"{key}_MAE"] = float(abs(kp - K_true))
    row[f"{key}_mode"] = int(mode)
    row[f"{key}_exact"] = int(mode == K_true)
    row[f"{key}_ARI"] = float(adjusted_rand_score(z_true, z_pred))
    row[f"{key}_AMI"] = float(adjusted_mutual_info_score(z_true, z_pred))
    row[f"{key}_NMI"] = float(normalized_mutual_info_score(z_true, z_pred))
    row[f"{key}_time"] = float(dt)


def _run_zoo_r_ts(Y_int: np.ndarray, cat_sizes: tuple[int, ...], rscript_exe: Path,
                  work_dir: Path, tag: str, seed: int, n_sim: int = 15000,
                  burnin_frac: float = 0.2, thin: int = 5, trunc: int = 100, k0: int = 10):
    work_dir.mkdir(parents=True, exist_ok=True)
    train_csv = work_dir / f"{tag}_train.csv"
    out_json = work_dir / f"{tag}_result.json"
    pd.DataFrame(Y_int, columns=[f"F{j+1}" for j in range(Y_int.shape[1])]).to_csv(train_csv, index=False)
    cmd = [
        str(rscript_exe),
        str(R_LCA_RUNNER),
        "--train", str(train_csv),
        "--out", str(out_json),
        "--cat-sizes", ",".join(str(c) for c in cat_sizes),
        "--nsim", str(int(n_sim)),
        "--burnin-frac", str(float(burnin_frac)),
        "--thin", str(int(thin)),
        "--trunc", str(int(trunc)),
        "--k0", str(int(k0)),
        "--seed", str(int(seed)),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"R LCA TS failed ({proc.returncode}):\n{proc.stderr}")
    res = json.loads(out_json.read_text(encoding="utf-8"))
    for fp in (train_csv, out_json):
        try:
            fp.unlink()
        except OSError:
            pass
    return res


def _one_zoo_vi_trial(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "6"

    tr, cfg = args_tuple
    seed = cfg["seed"] + tr
    d = np.load(DATA_DIR / "zoo" / "zoo_clean.npz", allow_pickle=False)
    Y_int = np.asarray(d["Y_int"], dtype=int)
    y_true = np.asarray(d["y_true"], dtype=int)
    cat_sizes = tuple(int(c) for c in d["cat_sizes"])
    d.close()

    Y_oh, _ = encode_categorical_onehot(Y_int, cat_sizes=cat_sizes)
    T = cfg["T"]
    K_true = 7
    row = dict(trial=tr + 1, seed=seed, K_true=K_true)
    pmfs = {}

    kw = dict(T=T, cat_sizes=cat_sizes, a_dir0=cfg["a_dir0"], init=cfg["init"], random_state=seed)
    mfm_kw = dict(a0=1.0, b0=0.3, alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0, sort_atoms=True, **kw)

    for key, cls, extra in (
        ("MFM_sep", CAVI_MFM_Categorical, dict(keep_r_tol=0.0, **mfm_kw)),
        ("MFM_shared", CAVI_TiedMFM_Categorical, mfm_kw),
        ("DP", DPMixtureCAVI_Categorical, dict(s1=1.0, s2=0.3, **kw)),
        ("SFM01", FiniteMixtureCAVI_Categorical, dict(alpha0=0.01 * T, **kw)),
        ("SFM1", FiniteMixtureCAVI_Categorical, dict(alpha0=1.0 * T, **kw)),
    ):
        t0 = time.perf_counter()
        m = cls(Y_oh, **extra).fit(max_iter=cfg["max_iter"], tol=cfg["tol"], n_restarts=cfg["restarts"])
        dt = time.perf_counter() - t0
        ps = m.posterior_summaries(n_samples=cfg["n_mc_samples"], seed=seed)
        _score(row, key, y_true, ps["assignments"], ps["E_K_plus"], int(ps["K_plus_mode"]), K_true, dt)
        pmfs[f"{key}_qKp"] = _pad_pmf(ps["K_plus_pmf"], T).tolist()
        if "q_K" in ps:
            pmfs[f"{key}_qK"] = _pad_pmf(ps["q_K"], T).tolist()

    # FM-ELBO across k=1..T
    elbos, cands, t_fm = np.empty(T), [], 0.0
    for k in range(1, T + 1):
        t1 = time.perf_counter()
        mk = FiniteMixtureCAVI_Categorical(
            Y_oh, T=k, alpha0=1.0 * k, cat_sizes=cat_sizes, a_dir0=cfg["a_dir0"],
            init=cfg["init"], random_state=seed
        ).fit(max_iter=cfg["max_iter"], tol=cfg["tol"], n_restarts=cfg["restarts"])
        t_fm += time.perf_counter() - t1
        elbos[k - 1] = float(mk.elbo()[0])
        cands.append(mk)
    lp = betanbinom.logpmf(np.arange(T), 1.0, 4.0, 3.0)
    lpost = (lp - logsumexp(lp)) + elbos
    best_m = cands[int(np.argmax(lpost))]
    ps_f = best_m.posterior_summaries(n_samples=cfg["n_mc_samples"], seed=seed)
    _score(row, "FMELBO", y_true, ps_f["assignments"], ps_f["E_K_plus"], int(ps_f["K_plus_mode"]), K_true, t_fm)
    pmfs["FMELBO_qK"] = np.exp(lpost - logsumexp(lpost)).tolist()
    pmfs["FMELBO_qKp"] = _pad_pmf(ps_f["K_plus_pmf"], T).tolist()

    return row, pmfs


def summarize_zoo(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    K_true = int(df["K_true"].iloc[0])
    out = []
    for m in ("MFM_sep", "MFM_shared", "TS", "DP", "SFM01", "SFM1", "FMELBO"):
        if f"{m}_Kplus" not in df.columns or df[f"{m}_Kplus"].dropna().empty:
            continue
        s = df.dropna(subset=[f"{m}_Kplus"])
        out.append(
            dict(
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
                time_s=float(s[f"{m}_time"].mean()),
                time_sd=float(s[f"{m}_time"].std(ddof=0)),
            )
        )
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--ts-trials", type=int, default=5)
    ap.add_argument("--skip-ts", action="store_true")
    ap.add_argument("--ts-only", action="store_true")
    ap.add_argument("--init", default="kmeans")
    ap.add_argument("--restarts", type=int, default=10)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out-dir", default=str(OUTPUTS_DIR / "zoo_cavi"))
    ap.add_argument("--rscript", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = out_dir / "Data"
    json_path = out_dir / "zoo_benchmark_results.json"

    cfg = dict(
        T=20, a_dir0=1.0, init=args.init, restarts=args.restarts,
        max_iter=500, tol=1e-6, n_mc_samples=10000, seed=42,
    )

    if args.ts_only:
        prev = json.loads(json_path.read_text(encoding="utf-8"))
        rows = prev["rows"]
        mean_pmfs = prev["mean_pmfs"]
        rscript_exe = find_rscript(args.rscript)
        d = np.load(DATA_DIR / "zoo" / "zoo_clean.npz", allow_pickle=False)
        Y_int = np.asarray(d["Y_int"], dtype=int)
        y_true = np.asarray(d["y_true"], dtype=int)
        cat_sizes = tuple(int(c) for c in d["cat_sizes"])
        d.close()
        ts_pK, ts_pKp = [], []
        for tr in range(args.ts_trials):
            res = _run_zoo_r_ts(
                Y_int, cat_sizes, rscript_exe, out_dir / "_r_tmp",
                tag=f"zoo_t{tr+1}", seed=cfg["seed"] + tr
            )
            z_ts = np.asarray(res["S_mode"], dtype=int)
            _score(rows[tr], "TS", y_true, z_ts, float(res["E_K_plus"]), int(res["K_plus_mode"]), 7, float(res["elapsed_sec"]))
            ts_pK.append(_pad_pmf(res["p_K"], cfg["T"]))
            ts_pKp.append(_pad_pmf(res["p_Kplus"], cfg["T"]))
            print(f"  [TS] tr={tr+1}/{args.ts_trials}: K+={res['E_K_plus']:.2f} ARI={rows[tr]['TS_ARI']:.3f} t={res['elapsed_sec']:.1f}s", flush=True)
        mean_pmfs["TS_pK"] = np.mean(ts_pK, axis=0).tolist()
        mean_pmfs["TS_pKp"] = np.mean(ts_pKp, axis=0).tolist()
    else:
        print(f"Running UCI Zoo CAVI benchmark (init={args.init}, restarts={args.restarts}, trials={args.trials}) ...", flush=True)
        tasks = [(tr, cfg) for tr in range(args.trials)]
        rows, pmf_list = [], []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for fut in as_completed([ex.submit(_one_zoo_vi_trial, t) for t in tasks]):
                row, pmfs = fut.result()
                rows.append(row)
                pmf_list.append(pmfs)
        rows.sort(key=lambda r: r["trial"])
        mean_pmfs = {k: np.mean([p[k] for p in pmf_list], axis=0).tolist() for k in pmf_list[0]}

        if not args.skip_ts and args.ts_trials > 0:
            rscript_exe = find_rscript(args.rscript)
            d = np.load(DATA_DIR / "zoo" / "zoo_clean.npz", allow_pickle=False)
            Y_int = np.asarray(d["Y_int"], dtype=int)
            y_true = np.asarray(d["y_true"], dtype=int)
            cat_sizes = tuple(int(c) for c in d["cat_sizes"])
            d.close()
            ts_pK, ts_pKp = [], []
            for tr in range(args.ts_trials):
                res = _run_zoo_r_ts(
                    Y_int, cat_sizes, rscript_exe, out_dir / "_r_tmp",
                    tag=f"zoo_t{tr+1}", seed=cfg["seed"] + tr
                )
                z_ts = np.asarray(res["S_mode"], dtype=int)
                _score(rows[tr], "TS", y_true, z_ts, float(res["E_K_plus"]), int(res["K_plus_mode"]), 7, float(res["elapsed_sec"]))
                ts_pK.append(_pad_pmf(res["p_K"], cfg["T"]))
                ts_pKp.append(_pad_pmf(res["p_Kplus"], cfg["T"]))
            mean_pmfs["TS_pK"] = np.mean(ts_pK, axis=0).tolist()
            mean_pmfs["TS_pKp"] = np.mean(ts_pKp, axis=0).tolist()

    df_trials = pd.DataFrame(rows)
    df_sum = summarize_zoo(rows)
    _write_dat_and_csv(df_trials, data_dir, "zoo_trials")
    _write_dat_and_csv(df_sum, data_dir, "zoo_summary")
    df_pmf = pd.DataFrame({"k": np.arange(1, cfg["T"] + 1)})
    for k, v in mean_pmfs.items():
        df_pmf[k] = v
    _write_dat_and_csv(df_pmf, data_dir, "zoo_pmfs")

    json_path.write_text(
        json.dumps(dict(config=cfg, rows=rows, summary=df_sum.to_dict(orient="records"), mean_pmfs=mean_pmfs), indent=2),
        encoding="utf-8",
    )
    print("\nUCI Zoo Summary:")
    print(df_sum.to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)


if __name__ == "__main__":
    main()
