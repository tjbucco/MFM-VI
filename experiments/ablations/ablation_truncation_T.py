#!/usr/bin/env python
"""Ablation B: Truncation ceiling T scaling on Pendigits (MFM-SVI vs DP-SVI vs SFM01-SVI, with optional untied/separate-Dirichlet MFM-SVI and FM-ELBO-Dyn)."""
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
from scipy.special import logsumexp
from scipy.stats import betanbinom
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from dynmfm_vi.baselines import DPMixtureSVI_GaussianIndep, FiniteMixtureSVI_GaussianIndep
from dynmfm_vi.mfm import FixedDynSVI_GaussianIndep, SVI_MFM_GaussianIndep
from dynmfm_vi.tied_mfm import TiedMFM_GaussianIndep
from experiments.common import OUTPUTS_DIR, kplus, load_pendigits, write_dat_and_csv
from experiments.svi.export_latex import LATEX_PREAMBLE

BASE_METHODS = ("MFM", "DP", "SFM01")
METHODS = BASE_METHODS
ALL_METHODS = ("MFM", "MFM_untied", "DP", "SFM01", "FMELBO")

METHOD_PLOT_SPECS = {
    "MFM_untied": dict(
        style="solid, mark=*, mark size=1.6pt, red, line width=1.1pt, mark options={solid}",
        label="plot:mfm",
        legend=r"\textcolor{red}{\textbf{MFM-SVI}}",
    ),
    "MFM": dict(
        style="dashed, mark=pentagon*, mark size=1.6pt, teal!85!black, line width=1.0pt, mark options={solid}",
        label="plot:smfm",
        legend=r"\textcolor{teal!85!black}{\textbf{sMFM-SVI}}",
    ),
    "DP": dict(
        style="solid, mark=o, mark size=1.5pt, blue, line width=0.8pt, mark options={solid}",
        label="plot:dp",
        legend=r"DP-SVI",
    ),
    "SFM01": dict(
        style="solid, mark=square, mark size=1.5pt, olive, line width=0.8pt, mark options={solid}",
        label="plot:sfm",
        legend=r"SFM-SVI",
    ),
    "FMELBO": dict(
        style="solid, mark=diamond*, mark size=1.6pt, violet!85!black, line width=0.8pt, mark options={solid}",
        label="plot:fmelbo",
        legend=r"FM-ELBO-Dyn-SVI",
    ),
}


def _resolve_methods(include_untied: bool, include_fmelbo: bool) -> list[str]:
    methods = []
    if include_untied:
        methods.append("MFM_untied")
    methods.append("MFM")
    methods.extend(["DP", "SFM01"])
    if include_fmelbo:
        methods.append("FMELBO")
    return methods


def _svi_indep_G0(Y: np.ndarray, s_F: float) -> np.ndarray:
    p = Y.shape[1]
    R0 = np.maximum(np.ptp(Y, axis=0), 1e-6)
    c0 = 2.5 + 0.5 * (p - 1.0)
    g0 = 0.5 + 0.5 * (p - 1.0)
    return ((100.0 * g0 / c0) * np.diag(1.0 / (R0 ** 2))) / float(s_F)


def _one_seed_all_T(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "6"

    seed, T_values, cfg = args_tuple
    seed = int(seed)
    K_true = 10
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

    G0 = _svi_indep_G0(Xp, s_F=float(cfg["sF"]))
    a0, b0 = float(cfg["a0"]), float(cfg["b0"])
    common = dict(
        G0=G0,
        use_hyperprior=True,
        init=cfg["init"],
        init_size=None,
        random_state=seed,
    )
    fit_kw = dict(
        n_iter=int(cfg["n_iter"]),
        batch_size=int(cfg["batch_size"]),
        tau0=float(cfg["tau0"]),
        kappa0=float(cfg["kappa0"]),
        elbo_every=0,
        elbo_size=None,
        n_restarts=int(cfg["restarts"]),
        verbose=False,
    )
    total_iters = int(cfg["n_iter"]) * int(cfg["restarts"])
    include_untied = bool(cfg.get("include_untied", False))
    include_fmelbo = bool(cfg.get("include_fmelbo", False))
    keep_r_tol = float(cfg.get("keep_r_tol", 1e-4))

    fm_elbos = None
    fm_times = None
    fm_eval = None
    raw_bnb_lp = None
    if include_fmelbo:
        max_T = max(T_values)
        raw_bnb_lp = betanbinom.logpmf(np.arange(max_T, dtype=int), 1.0, 4.0, 3.0)
        fm_elbos = np.empty(max_T, dtype=float)
        fm_times = np.empty(max_T, dtype=float)
        fm_eval = []
        for k in range(1, max_T + 1):
            mt0 = time.perf_counter()
            mk = FixedDynSVI_GaussianIndep(
                Xp, T=k, a0=a0, b0=b0, **common
            ).fit(**fit_kw, qk_warmup=0, sort_until=0)
            L_k, _ = mk.compute_elbo(None)
            dt_k = time.perf_counter() - mt0
            fm_elbos[k - 1] = float(L_k)
            fm_times[k - 1] = float(dt_k)
            kp_k, _ = kplus(mk, "FMELBO", held)
            z_k = mk.assign(held)
            fm_eval.append(
                (
                    float(kp_k),
                    float(adjusted_rand_score(y_held, z_k)),
                    float(adjusted_mutual_info_score(y_held, z_k)),
                )
            )
            del mk
            gc.collect()

    rows = []
    for T in T_values:
        T = int(T)
        builders = {
            "MFM": ("MFM", lambda: TiedMFM_GaussianIndep(Xp, T=T, a0=a0, b0=b0, sort_atoms=True, **common)),
        }
        if include_untied:
            builders["MFM_untied"] = (
                "MFM",
                lambda: SVI_MFM_GaussianIndep(
                    Xp, T=T, a0=a0, b0=b0, sort_atoms=True, keep_r_tol=keep_r_tol, **common
                ),
            )
        builders["DP"] = ("DP", lambda: DPMixtureSVI_GaussianIndep(Xp, T=T, s1=a0, s2=b0, **common))
        builders["SFM01"] = ("SFM", lambda: FiniteMixtureSVI_GaussianIndep(Xp, T=T, alpha0=0.01 * T, **common))
        for m_name, (kind, fn) in builders.items():
            mt0 = time.perf_counter()
            m = fn().fit(**fit_kw)
            dt = time.perf_counter() - mt0
            kp, km = kplus(m, kind, held)
            z = m.assign(held)
            rows.append(
                dict(
                    T=T,
                    seed=seed,
                    method=m_name,
                    K_true=K_true,
                    E_K_plus=float(kp),
                    MAE=float(abs(kp - K_true)),
                    exact=int(round(kp) == K_true),
                    mode_qK=int(km) if kind == "MFM" else int(round(kp)),
                    ARI=float(adjusted_rand_score(y_held, z)),
                    AMI=float(adjusted_mutual_info_score(y_held, z)),
                    time_s=float(dt),
                    ms_per_iter=float(1000.0 * dt / total_iters),
                )
            )
            del m
            gc.collect()

        if include_fmelbo:
            bnb_lp_T = raw_bnb_lp[:T] - logsumexp(raw_bnb_lp[:T])
            scores = bnb_lp_T + fm_elbos[:T]
            best_idx = int(np.argmax(scores))
            k_hat = best_idx + 1
            kp_e, ari_e, ami_e = fm_eval[best_idx]
            dt_fm = float(np.sum(fm_times[:T]))
            rows.append(
                dict(
                    T=T,
                    seed=seed,
                    method="FMELBO",
                    K_true=K_true,
                    E_K_plus=float(kp_e),
                    MAE=float(abs(kp_e - K_true)),
                    exact=int(round(kp_e) == K_true),
                    mode_qK=int(k_hat),
                    ARI=float(ari_e),
                    AMI=float(ami_e),
                    time_s=float(dt_fm),
                    ms_per_iter=float(1000.0 * dt_fm / total_iters),
                )
            )
    return rows


def _write_truncation_figure(
    out_dir: Path,
    T_values: list[int],
    df_wide: pd.DataFrame,
    methods: list[str],
    log_time_axis: bool = False,
):
    xticks = ", ".join(str(t) for t in T_values)
    kp_max = max(
        float((df_wide[f"{m}_Kplus"] + df_wide[f"{m}_Kplus_sd"]).max()) for m in methods
    )
    ari_min = min(
        float((df_wide[f"{m}_ARI"] - df_wide[f"{m}_ARI_sd"]).min()) for m in methods
    )
    ari_max = max(
        float((df_wide[f"{m}_ARI"] + df_wide[f"{m}_ARI_sd"]).max()) for m in methods
    )
    t_max = max(
        float((df_wide[f"{m}_time"] + df_wide[f"{m}_time_sd"]).max()) for m in methods
    )
    kp_ymax = int(np.ceil(max(kp_max + 2.0, 20.0)))
    ari_ymin = max(0.0, float(np.floor((ari_min - 0.04) * 20.0) / 20.0))
    ari_ymax = min(1.0, float(np.ceil((ari_max + 0.04) * 20.0) / 20.0))
    t_min = min(T_values)
    t_max_x = max(T_values)

    kp_plots = "\n".join(
        f"                \\addplot [{METHOD_PLOT_SPECS[m]['style']}, error bars/.cd, y dir=both, y explicit] "
        f"table [x=T, y expr=\\thisrow{{{m}_Kplus}}, y error={m}_Kplus_sd] {{truncation_T.dat}}; "
        f"\\label{{{METHOD_PLOT_SPECS[m]['label']}}}"
        for m in methods
    )

    ari_plots = "\n".join(
        f"                \\addplot [{METHOD_PLOT_SPECS[m]['style']}, error bars/.cd, y dir=both, y explicit] "
        f"table [x=T, y expr=\\thisrow{{{m}_ARI}}, y error={m}_ARI_sd] {{truncation_T.dat}};"
        for m in methods
    )

    err_dir = "plus" if log_time_axis else "both"
    if log_time_axis:
        pos_times = [
            float(v)
            for m in methods
            for v in df_wide[f"{m}_time"].to_numpy(float)
            if np.isfinite(v) and v > 0
        ]
        t_min_pos = min(pos_times) if pos_times else 1.0
        t_ymin_val = max(t_min_pos * 0.6, 1e-3)
        t_ymax_val = max(t_max * 1.6, t_ymin_val * 10.0)
        time_ylim_opts = (
            f"                ymode=log,\n"
            f"                ymin={t_ymin_val:.4g},\n"
            f"                ymax={t_ymax_val:.4g},"
        )
    else:
        t_ymax = round(max(t_max * 1.15, 5.0), 1)
        time_ylim_opts = (
            f"                ymin=0,\n"
            f"                ymax={t_ymax},"
        )

    t_plots = "\n".join(
        f"                \\addplot [{METHOD_PLOT_SPECS[m]['style']}, error bars/.cd, y dir={err_dir}, y explicit] "
        f"table [x=T, y expr=\\thisrow{{{m}_time}}, y error={m}_time_sd] {{truncation_T.dat}};"
        for m in methods
    )

    legend_entries = [
        (METHOD_PLOT_SPECS[m]["label"], METHOD_PLOT_SPECS[m]["legend"])
        for m in methods
    ]
    legend_entries.append(("plot:truek", r"True $K=10$"))
    legend_lines = "\n".join(
        f"                    \\mbox{{\\ref{{{lbl}}}\\hspace{{3pt}}{txt}}}"
        + (r"\hfill%" if idx < len(legend_entries) - 1 else "%")
        for idx, (lbl, txt) in enumerate(legend_entries)
    )

    tex = LATEX_PREAMBLE + rf"""\scalebox{{1}}{{
        \begin{{tikzpicture}}
            \begin{{axis}}[
                name=kplus_panel,
                ymin=0,
                ymax={kp_ymax},
                xmin={t_min - 3},
                xmax={t_max_x + 3},
                xtick={{{xticks}}},
                height=5.6cm,
                width=7.4cm,
                xlabel={{\normalsize Truncation ceiling $T$}},
                ylabel={{\normalsize $\mathbb{{E}}[K_+]$}},
                ylabel style={{yshift=-0.15cm}},
                ]
{kp_plots}
                \addplot [dotted, black, line width=0.9pt] table [x=T, y expr=\thisrow{{K_true}}] {{truncation_T.dat}}; \label{{plot:truek}}
            \end{{axis}}
            \begin{{axis}}[
                name=ari_panel,
                at={{(kplus_panel.south east)}},
                xshift=1.8cm,
                anchor=south west,
                ymin={ari_ymin:.2f},
                ymax={ari_ymax:.2f},
                xmin={t_min - 3},
                xmax={t_max_x + 3},
                xtick={{{xticks}}},
                height=5.6cm,
                width=7.4cm,
                xlabel={{\normalsize Truncation ceiling $T$}},
                ylabel={{\normalsize ARI}},
                ylabel style={{yshift=-0.15cm}},
                ]
{ari_plots}
            \end{{axis}}
            \begin{{axis}}[
                name=time_panel,
                at={{(ari_panel.south east)}},
                xshift=1.8cm,
                anchor=south west,
{time_ylim_opts}
                xmin={t_min - 3},
                xmax={t_max_x + 3},
                xtick={{{xticks}}},
                height=5.6cm,
                width=7.4cm,
                xlabel={{\normalsize Truncation ceiling $T$}},
                ylabel={{\normalsize Wall-clock runtime (s)}},
                ylabel style={{yshift=-0.15cm}},
                ]
{t_plots}
            \end{{axis}}
            \path let \p1=(kplus_panel.north west), \p2=(time_panel.north east) in
            node[
            draw,
            fill=white,
            line width=0.4pt,
            anchor=south west,
            inner xsep=10pt,
            inner ysep=4pt,
            text width={{(\x2)-(\x1)-20.4pt}},
            font=\footnotesize,
            ] at ($(kplus_panel.north west)+(0,0.4cm)$) {{%
                \makebox[\linewidth][s]{{%
{legend_lines}
                }}%
            }};
        \end{{tikzpicture}}
    }}
\end{{document}}
"""
    (out_dir / "fig_truncation_T.tex").write_text(tex, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--T-values", nargs="+", type=int, default=[15, 25, 40, 60, 80])
    ap.add_argument("--n-iter", type=int, default=300, help="SVI iterations per restart")
    ap.add_argument("--restarts", type=int, default=20, help="number of SVI restarts")
    ap.add_argument(
        "--include-fmelbo",
        "--with-fmelbo",
        dest="include_fmelbo",
        action="store_true",
        help="include FM-ELBO-Dyn (k=1..T dynamic finite mixture sweep with BNB prior + ELBO selection)",
    )
    ap.add_argument(
        "--include-untied",
        "--with-untied",
        "--include-separate",
        dest="include_untied",
        action="store_true",
        help="include untied / separate-Dirichlet MFM-SVI (SVI_MFM_GaussianIndep)",
    )
    ap.add_argument(
        "--include-all",
        action="store_true",
        help="include both FM-ELBO-Dyn and untied/separate-Dirichlet MFM-SVI",
    )
    ap.add_argument(
        "--keep-r-tol",
        type=float,
        default=1e-4,
        help="responsibility retention threshold for untied MFM-SVI (default: 1e-4)",
    )
    ap.add_argument(
        "--log-time-axis",
        action="store_true",
        help="use a logarithmic y-axis on the runtime panel of fig_truncation_T.tex",
    )
    ap.add_argument(
        "--out-dir",
        default=str(OUTPUTS_DIR / "ablations" / "truncation_T"),
    )
    args = ap.parse_args()

    include_fmelbo = bool(args.include_fmelbo or args.include_all)
    include_untied = bool(args.include_untied or args.include_all)
    active_methods = _resolve_methods(include_untied=include_untied, include_fmelbo=include_fmelbo)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    load_pendigits(None)

    T_values = sorted(set(int(t) for t in args.T_values))
    if not T_values or any(t < 1 for t in T_values):
        raise ValueError(f"--T-values must be positive integers, got {T_values}")

    cfg = dict(
        sF=20.0,
        a0=1.0,
        b0=0.3,
        init="random",
        restarts=int(args.restarts),
        n_iter=int(args.n_iter),
        batch_size=256,
        tau0=2.0,
        kappa0=0.55,
        include_fmelbo=include_fmelbo,
        include_untied=include_untied,
        keep_r_tol=float(args.keep_r_tol),
        log_time_axis=bool(args.log_time_axis),
    )

    t0 = time.perf_counter()
    seeds = list(range(int(args.seeds)))
    eff_workers = min(int(args.workers), len(seeds))
    all_rows = []

    print(
        f"[Ablation B] Pendigits truncation sweep T={T_values}, methods={active_methods}, "
        f"seeds={seeds}, workers={eff_workers} ...",
        flush=True,
    )
    if eff_workers <= 1:
        for s in seeds:
            seed_rows = _one_seed_all_T((s, T_values, cfg))
            all_rows.extend(seed_rows)
            print(f"  completed seed {s} ({len(seed_rows)} entries)", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=eff_workers) as ex:
            futs = [ex.submit(_one_seed_all_T, (s, T_values, cfg)) for s in seeds]
            for fut in as_completed(futs):
                seed_rows = fut.result()
                all_rows.extend(seed_rows)
                s_done = seed_rows[0]["seed"]
                print(f"  completed seed {s_done} ({len(seed_rows)} entries)", flush=True)

    m_rank = {m: i for i, m in enumerate(active_methods)}
    all_rows.sort(key=lambda r: (int(r["T"]), m_rank[r["method"]], int(r["seed"])))
    df_all = pd.DataFrame(all_rows)

    summary_rows = []
    wide_rows = []
    for T in T_values:
        w = dict(T=int(T), K_true=10)
        for m in active_methods:
            sub = df_all[(df_all["T"] == T) & (df_all["method"] == m)]
            rec = dict(T=int(T), method=m, K_true=10, n_seeds=int(len(sub)))
            for col in ("E_K_plus", "MAE", "ARI", "AMI", "time_s", "ms_per_iter"):
                vals = sub[col].to_numpy(float)
                rec[col] = float(np.mean(vals))
                rec[f"{col}_sd"] = float(np.std(vals, ddof=0))
            rec["exact_pct"] = 100.0 * float(sub["exact"].mean())
            summary_rows.append(rec)

            w[f"{m}_Kplus"] = rec["E_K_plus"]
            w[f"{m}_Kplus_sd"] = rec["E_K_plus_sd"]
            w[f"{m}_MAE"] = rec["MAE"]
            w[f"{m}_ARI"] = rec["ARI"]
            w[f"{m}_ARI_sd"] = rec["ARI_sd"]
            w[f"{m}_AMI"] = rec["AMI"]
            w[f"{m}_time"] = rec["time_s"]
            w[f"{m}_time_sd"] = rec["time_s_sd"]
            w[f"{m}_ms_per_iter"] = rec["ms_per_iter"]
        wide_rows.append(w)

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(out_dir / "summary.csv", index=False, float_format="%.6f")
    df_wide = pd.DataFrame(wide_rows)
    # Write truncation_T.dat (and truncation_T.csv) directly in out_dir
    write_dat_and_csv(df_wide, out_dir, "truncation_T")
    _write_truncation_figure(
        out_dir, T_values, df_wide, active_methods, log_time_axis=bool(args.log_time_axis)
    )

    (out_dir / "results.json").write_text(
        json.dumps(
            dict(
                config=dict(
                    cfg,
                    methods=active_methods,
                    T_values=T_values,
                    seeds=seeds,
                    workers=eff_workers,
                ),
                total_wall_s=float(time.perf_counter() - t0),
                summary=summary_rows,
                wide=wide_rows,
                rows=all_rows,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 105)
    print(f"ABLATION B SUMMARY: Pendigits Truncation T Scaling (K_true = 10, {len(seeds)} seeds)")
    print("=" * 105)
    for _, r in df_sum.iterrows():
        print(
            f"T={int(r['T']):2d} | {r['method']:<10} | "
            f"K+={r['E_K_plus']:5.2f}±{r['E_K_plus_sd']:4.2f} (MAE={r['MAE']:4.2f}, ex={r['exact_pct']:3.0f}%) | "
            f"ARI={r['ARI']:.3f}±{r['ARI_sd']:.3f} AMI={r['AMI']:.3f} | "
            f"time={r['time_s']:5.2f}±{r['time_s_sd']:4.2f}s ({r['ms_per_iter']:.2f} ms/iter)"
        )
    print(f"\nSaved outputs to {out_dir.resolve()} (total {time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()