#!/usr/bin/env python
"""2x2 Ablation A (Section 4.1): Separate vs. Shared Dirichlet x Atom Sorting ON vs. OFF."""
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

from dynmfm_vi.mfm import CAVI_MFM_GaussianIndep, SVI_MFM_GaussianIndep
from dynmfm_vi.tied_mfm import CAVI_TiedMFM_GaussianIndep, TiedMFM_GaussianIndep
from experiments.common import (
    DATA_DIR,
    OUTPUTS_DIR,
    generate_hetero8,
    kplus,
    load_pendigits,
    load_thyroid_data,
)


def _cavi_indep_G0(Y: np.ndarray, s_G: float) -> np.ndarray:
    p = Y.shape[1]
    R0 = np.maximum(np.ptp(Y, axis=0), 1e-6)
    c0 = 2.5 + 0.5 * (p - 1.0)
    g0 = 0.5 + 0.5 * (p - 1.0)
    return (float(s_G) * g0 / c0) * np.diag(1.0 / (R0 ** 2))


def _svi_indep_G0(Y: np.ndarray, s_F: float) -> np.ndarray:
    p = Y.shape[1]
    R0 = np.maximum(np.ptp(Y, axis=0), 1e-6)
    c0 = 2.5 + 0.5 * (p - 1.0)
    g0 = 0.5 + 0.5 * (p - 1.0)
    return ((100.0 * g0 / c0) * np.diag(1.0 / (R0 ** 2))) / float(s_F)


def _run_cavi_cell(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "6"

    benchmark, tr, dirichlet_type, sort_atoms, cfg = args_tuple
    seed = int(cfg["cavi_seed"]) + int(tr)

    if benchmark == "hetero8":
        Y, z_true, _, _, _ = generate_hetero8(
            N=500, p=4, spacing=5.5, seed=12345 + 100 * int(tr)
        )
        T, K_true = 25, 8
        G0 = _cavi_indep_G0(Y, 20.0)
        n_restarts = 5
    elif benchmark == "thyroid":
        Y, z_true, _, _ = load_thyroid_data(None, Path(cfg["data_dir"]) / "thyroid")
        T, K_true = 20, 3
        G0 = _cavi_indep_G0(Y, 12.0)
        n_restarts = 10
    else:
        raise ValueError(f"Unknown CAVI benchmark: {benchmark!r}")

    kw = dict(
        T=T,
        a0=1.0,
        b0=0.3,
        alpha_lambda_prior=1.0,
        alpha_pi_prior=4.0,
        beta_pi_prior=3.0,
        G0=G0,
        use_hyperprior=True,
        n_inner=1,
        init="kmeans",
        sort_atoms=bool(sort_atoms),
        random_state=seed,
    )
    if dirichlet_type == "separate":
        cls = CAVI_MFM_GaussianIndep
        kw["keep_r_tol"] = 0.0
    elif dirichlet_type == "shared":
        cls = CAVI_TiedMFM_GaussianIndep
    else:
        raise ValueError(f"Unknown dirichlet_type: {dirichlet_type!r}")

    t0 = time.perf_counter()
    m = cls(Y, **kw).fit(
        max_iter=500, tol=1e-6, tol_mode="abs", n_restarts=n_restarts, verbose=False
    )
    dt = time.perf_counter() - t0

    ps = m.posterior_summaries(n_samples=10000, seed=seed)
    elbo = float(m.compute_elbo()[0])
    ekp = float(ps["E_K_plus"])
    mode_qk = int(ps["K_map"])
    kp_mode = int(ps["K_plus_mode"])
    z_hat = np.asarray(ps["assignments"], dtype=int)

    row = dict(
        benchmark=benchmark,
        regime="CAVI",
        trial=int(tr) + 1,
        seed=seed,
        K_true=K_true,
        T=T,
        dirichlet_type=dirichlet_type,
        sort_atoms=bool(sort_atoms),
        ELBO=elbo,
        E_K_plus=ekp,
        mode_qK=mode_qk,
        K_plus_mode=kp_mode,
        MAE=float(abs(ekp - K_true)),
        exact=int(round(ekp) == K_true),
        exact_mode=int(kp_mode == K_true),
        ARI=float(adjusted_rand_score(z_true, z_hat)),
        AMI=float(adjusted_mutual_info_score(z_true, z_hat)),
        time_s=float(dt),
    )
    del m
    gc.collect()
    return row


def _run_pendigits_cell(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "6"

    seed, dirichlet_type, sort_atoms, _ = args_tuple
    seed = int(seed)
    T, K_true = 35, 10
    held_per_class = 150

    X_all, y_all = load_pendigits(None)
    rng = np.random.default_rng(seed)
    held_idx = np.concatenate(
        [rng.permutation(np.where(y_all == c)[0])[:held_per_class] for c in range(10)]
    )
    mask = np.ones(len(y_all), dtype=bool)
    mask[held_idx] = False
    Xp, held, y_held = X_all[mask], X_all[held_idx], y_all[held_idx]

    # Zero-leakage train-only standardization & PCA10
    mu = Xp.mean(axis=0)
    sd = np.where(Xp.std(axis=0) > 0, Xp.std(axis=0), 1.0)
    Xp = (Xp - mu) / sd
    held = (held - mu) / sd
    pca = PCA(n_components=10, random_state=seed)
    Xp = pca.fit_transform(Xp)
    held = pca.transform(held)

    G0 = _svi_indep_G0(Xp, s_F=20.0)
    kw = dict(
        T=T,
        a0=1.0,
        b0=0.3,
        alpha_lambda_prior=1.0,
        alpha_pi_prior=4.0,
        beta_pi_prior=3.0,
        G0=G0,
        use_hyperprior=True,
        init="random",
        init_size=None,
        sort_atoms=bool(sort_atoms),
        random_state=seed,
    )
    if dirichlet_type == "separate":
        cls = SVI_MFM_GaussianIndep
        kw["keep_r_tol"] = 1e-4
    elif dirichlet_type == "shared":
        cls = TiedMFM_GaussianIndep
    else:
        raise ValueError(f"Unknown dirichlet_type: {dirichlet_type!r}")

    t0 = time.perf_counter()
    m = cls(Xp, **kw).fit(
        n_iter=500,
        batch_size=256,
        tau0=2.0,
        kappa0=0.55,
        elbo_every=0,
        elbo_size=None,
        n_restarts=8,
        verbose=False,
    )
    dt = time.perf_counter() - t0

    elbo = float(m.compute_elbo(None)[0])
    ekp, mode_qk = kplus(m, "MFM", held)
    z_hat = m.assign(held)

    row = dict(
        benchmark="pendigits",
        regime="SVI",
        trial=seed + 1,
        seed=seed,
        K_true=K_true,
        T=T,
        dirichlet_type=dirichlet_type,
        sort_atoms=bool(sort_atoms),
        ELBO=elbo,
        E_K_plus=float(ekp),
        mode_qK=int(mode_qk),
        K_plus_mode=int(round(ekp)),
        MAE=float(abs(ekp - K_true)),
        exact=int(round(ekp) == K_true),
        exact_mode=int(mode_qk == K_true),
        ARI=float(adjusted_rand_score(y_held, z_hat)),
        AMI=float(adjusted_mutual_info_score(y_held, z_hat)),
        time_s=float(dt),
    )
    del m
    gc.collect()
    return row


def _write_latex_table(path: Path, df_sum: pd.DataFrame):
    bench_titles = {
        "hetero8": r"\textsc{Hetero8} (CAVI, $K_{\mathrm{true}}=8$, $T=25$, 10 trials)",
        "thyroid": r"\textsc{Thyroid} (CAVI, $K_{\mathrm{true}}=3$, $T=20$, 10 trials)",
        "pendigits": r"\textsc{Pendigits} (SVI, $K_{\mathrm{true}}=10$, $T=35$, 5 seeds)",
    }
    dir_labels = {"separate": "Separate", "shared": "Shared"}

    lines = [
        "% Auto-generated by ablation_shared_dirichlet_sorting.py",
        r"\begin{tabular}{lllcccccccc}",
        r"\toprule",
        r"Benchmark & Dirichlet & Sort & ELBO $\tilde{\mathcal{L}}$ & $\mathbb{E}[K_+]$ & $\mathrm{mode}(q(K))$ & $\mathrm{MAE}(K_+)$ & Exact (\%) & ARI & AMI & Time (s) \\",
        r"\midrule",
    ]

    b_order = [b for b in ("hetero8", "thyroid", "pendigits") if b in set(df_sum["benchmark"])]
    for b_idx, b in enumerate(b_order):
        sub = df_sum[df_sum["benchmark"] == b].copy()
        best_elbo = float(sub["ELBO"].max())
        best_mae = float(sub["MAE"].min())
        best_ari = float(sub["ARI"].max())
        best_ami = float(sub["AMI"].max())
        for r_i, (_, r) in enumerate(sub.iterrows()):
            b_col = bench_titles[b] if r_i == 0 else ""
            d_col = dir_labels[r["dirichlet_type"]]
            s_col = "ON" if bool(r["sort_atoms"]) else "OFF"
            elbo_s = f"${r['ELBO']:.1f} \\pm {r['ELBO_sd']:.1f}$"
            if abs(r["ELBO"] - best_elbo) < 1e-6:
                elbo_s = f"$\\mathbf{{{r['ELBO']:.1f}}} \\pm {r['ELBO_sd']:.1f}$"
            kp_s = f"${r['E_K_plus']:.2f} \\pm {r['E_K_plus_sd']:.2f}$"
            mk_s = f"${r['mode_qK']:.2f} \\pm {r['mode_qK_sd']:.2f}$"
            mae_s = f"${r['MAE']:.2f} \\pm {r['MAE_sd']:.2f}$"
            if abs(r["MAE"] - best_mae) < 1e-9:
                mae_s = f"$\\mathbf{{{r['MAE']:.2f}}}$"
            ex_s = f"{r['exact_pct']:.0f}\\%"
            ari_s = f"${r['ARI']:.3f} \\pm {r['ARI_sd']:.3f}$"
            if abs(r["ARI"] - best_ari) < 1e-9:
                ari_s = f"$\\mathbf{{{r['ARI']:.3f}}} \\pm {r['ARI_sd']:.3f}$"
            ami_s = f"${r['AMI']:.3f} \\pm {r['AMI_sd']:.3f}$"
            if abs(r["AMI"] - best_ami) < 1e-9:
                ami_s = f"$\\mathbf{{{r['AMI']:.3f}}}$"
            tm_s = f"${r['time_s']:.2f} \\pm {r['time_s_sd']:.2f}$"
            lines.append(
                f"{b_col} & {d_col} & {s_col} & {elbo_s} & {kp_s} & {mk_s} & {mae_s} & {ex_s} & {ari_s} & {ami_s} & {tm_s} \\\\"
            )
        if b_idx < len(b_order) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cavi-trials", type=int, default=10)
    ap.add_argument("--pendigits-seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument(
        "--out-dir",
        default=str(OUTPUTS_DIR / "ablations" / "shared_dirichlet_sorting"),
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pre-cache data before launching workers
    load_thyroid_data(None, DATA_DIR / "thyroid")
    load_pendigits(None)

    cfg = dict(cavi_seed=42, data_dir=str(DATA_DIR))
    grid = [
        ("separate", False),
        ("separate", True),
        ("shared", False),
        ("shared", True),
    ]

    all_rows = []
    t_all = time.perf_counter()

    # CAVI benchmarks: Hetero8 & Thyroid
    cavi_tasks = []
    for bench in ("hetero8", "thyroid"):
        for d_type, s_flag in grid:
            for tr in range(int(args.cavi_trials)):
                cavi_tasks.append((bench, tr, d_type, s_flag, cfg))

    print(f"[Ablation A] Running {len(cavi_tasks)} CAVI jobs (workers={args.workers}) ...", flush=True)
    with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        for fut in as_completed([ex.submit(_run_cavi_cell, t) for t in cavi_tasks]):
            all_rows.append(fut.result())

    # SVI benchmark: Pendigits
    svi_tasks = []
    for d_type, s_flag in grid:
        for seed in range(int(args.pendigits_seeds)):
            svi_tasks.append((seed, d_type, s_flag, cfg))

    print(f"[Ablation A] Running {len(svi_tasks)} Pendigits SVI jobs (workers={args.workers}) ...", flush=True)
    with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        for fut in as_completed([ex.submit(_run_pendigits_cell, t) for t in svi_tasks]):
            r = fut.result()
            all_rows.append(r)
            print(
                f"  pendigits seed={r['seed']} {r['dirichlet_type']:<8} sort={str(r['sort_atoms']):<5} | "
                f"ELBO={r['ELBO']:.1f} K+={r['E_K_plus']:.2f} mode={r['mode_qK']} "
                f"ARI={r['ARI']:.3f} ({r['time_s']:.1f}s)",
                flush=True,
            )

    bench_rank = {"hetero8": 0, "thyroid": 1, "pendigits": 2}
    dir_rank = {"separate": 0, "shared": 1}
    all_rows.sort(
        key=lambda r: (
            bench_rank[r["benchmark"]],
            dir_rank[r["dirichlet_type"]],
            int(r["sort_atoms"]),
            int(r["trial"]),
        )
    )
    df_all = pd.DataFrame(all_rows)

    summary_rows = []
    for bench in ("hetero8", "thyroid", "pendigits"):
        for d_type, s_flag in grid:
            sub = df_all[
                (df_all["benchmark"] == bench)
                & (df_all["dirichlet_type"] == d_type)
                & (df_all["sort_atoms"] == s_flag)
            ]
            if sub.empty:
                continue
            rec = dict(
                benchmark=bench,
                regime=str(sub["regime"].iloc[0]),
                K_true=int(sub["K_true"].iloc[0]),
                T=int(sub["T"].iloc[0]),
                n_runs=int(len(sub)),
                dirichlet_type=d_type,
                sort_atoms=bool(s_flag),
            )
            for col in ("ELBO", "E_K_plus", "mode_qK", "K_plus_mode", "MAE", "ARI", "AMI", "time_s"):
                vals = sub[col].to_numpy(float)
                rec[col] = float(np.mean(vals))
                rec[f"{col}_sd"] = float(np.std(vals, ddof=0))
            rec["exact_pct"] = 100.0 * float(sub["exact"].mean())
            rec["exact_mode_pct"] = 100.0 * float(sub["exact_mode"].mean())
            summary_rows.append(rec)

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(out_dir / "summary.csv", index=False, float_format="%.6f")
    _write_latex_table(out_dir / "table_ablation_shared_sorting.tex", df_sum)
    (out_dir / "results.json").write_text(
        json.dumps(
            dict(
                config=dict(
                    cavi_trials=int(args.cavi_trials),
                    pendigits_seeds=int(args.pendigits_seeds),
                    total_wall_s=float(time.perf_counter() - t_all),
                ),
                summary=summary_rows,
                rows=all_rows,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 110)
    print("ABLATION A SUMMARY (Separate vs Shared Dirichlet x Atom Sorting ON vs OFF)")
    print("=" * 110)
    for _, r in df_sum.iterrows():
        print(
            f"{r['benchmark']:<10} | {r['dirichlet_type']:<8} | sort={str(r['sort_atoms']):<5} | "
            f"ELBO={r['ELBO']:10.1f}±{r['ELBO_sd']:5.1f} | "
            f"K+={r['E_K_plus']:5.2f}±{r['E_K_plus_sd']:4.2f} (mode={r['mode_qK']:4.1f}, MAE={r['MAE']:4.2f}, ex={r['exact_pct']:3.0f}%) | "
            f"ARI={r['ARI']:.3f}±{r['ARI_sd']:.3f} AMI={r['AMI']:.3f} | {r['time_s']:5.2f}s"
        )
    print(f"\nSaved outputs to {out_dir.resolve()} (total {time.perf_counter() - t_all:.1f}s)")


if __name__ == "__main__":
    main()
