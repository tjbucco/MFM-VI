#!/usr/bin/env python
"""Hetero8 N-scaling consistency and CAVI-to-SVI runtime crossover experiment.

Evaluates the well-specified Hetero8 Gaussian mixture (K_true=8, p=4, spacing=5.5,
T=25, s_G=20.0) across N in {500, 1000, 2000, 10000, 50000} (5 trials per N):
  - SVI at all N:   MFM-SVI (separate), sMFM-SVI (shared), DP-SVI, SFM-SVI (e0=0.01)
  - CAVI at N<=2k:  MFM-CAVI (separate), sMFM-CAVI (shared)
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
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from dynmfm_vi.baselines import DPMixtureSVI_GaussianIndep, FiniteMixtureSVI_GaussianIndep
from dynmfm_vi.mfm import CAVI_MFM_GaussianIndep, SVI_MFM_GaussianIndep
from dynmfm_vi.tied_mfm import CAVI_TiedMFM_GaussianIndep, TiedMFM_GaussianIndep
from experiments.common import (
    OUTPUTS_DIR,
    assign_observations,
    build_indep_G0,
    generate_hetero8,
    kplus,
    write_dat_and_csv,
)
from experiments.svi.export_latex import LATEX_PREAMBLE

ALL_METHODS = ("MFM_SVI", "sMFM_SVI", "MFM_CAVI", "sMFM_CAVI", "DP_SVI", "SFM01_SVI")
CAVI_METHODS = ("MFM_CAVI", "sMFM_CAVI")
SVI_METHODS = ("MFM_SVI", "sMFM_SVI", "DP_SVI", "SFM01_SVI")

PLOT_SPECS = {
    "MFM_SVI": dict(
        style="solid, mark=*, mark size=1.6pt, red, line width=1.1pt, mark options={solid}",
        label="plot:h8_mfm_svi",
        legend=r"\textcolor{red}{\textbf{MFM-SVI}}",
    ),
    "sMFM_SVI": dict(
        style="dashed, mark=pentagon*, mark size=1.6pt, teal!85!black, line width=1.0pt, mark options={solid}",
        label="plot:h8_smfm_svi",
        legend=r"\textcolor{teal!85!black}{\textbf{sMFM-SVI}}",
    ),
    "MFM_CAVI": dict(
        style="densely dotted, mark=triangle*, mark size=1.9pt, red!80!black, line width=0.95pt, mark options={solid}",
        label="plot:h8_mfm_cavi",
        legend=r"\textcolor{red!80!black}{MFM-CAVI}",
    ),
    "sMFM_CAVI": dict(
        style="densely dotted, mark=diamond*, mark size=1.9pt, teal!75!black, line width=0.95pt, mark options={solid}",
        label="plot:h8_smfm_cavi",
        legend=r"\textcolor{teal!75!black}{sMFM-CAVI}",
    ),
    "DP_SVI": dict(
        style="solid, mark=o, mark size=1.5pt, blue, line width=0.8pt, mark options={solid}",
        label="plot:h8_dp_svi",
        legend=r"DP-SVI",
    ),
    "SFM01_SVI": dict(
        style="solid, mark=square, mark size=1.5pt, olive, line width=0.8pt, mark options={solid}",
        label="plot:h8_sfm_svi",
        legend=r"SFM-SVI",
    ),
}


def _one_trial(args_tuple) -> list[dict]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "6"

    N, tr, cfg = args_tuple
    N = int(N)
    tr = int(tr)
    K_true = 8
    T = int(cfg["T"])
    data_seed = 12345 + 100 * tr
    inf_seed = 42 + tr

    Y, _, _, _, _ = generate_hetero8(N=N, p=4, spacing=5.5, seed=data_seed)
    Y_te, z_te, _, _, _ = generate_hetero8(N=int(cfg["n_test"]), p=4, spacing=5.5, seed=912345 + tr)
    G0 = build_indep_G0(Y, float(cfg["s_G"]))
    mfm_prior = dict(a0=1.0, b0=0.3, alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0)

    rows = []

    # 1. SVI methods at all N
    svi_common = dict(
        T=T,
        G0=G0,
        use_hyperprior=True,
        n_inner=1,
        init="random",
        init_size=min(2000, N),
        random_state=inf_seed,
    )
    svi_fit_kw = dict(
        n_iter=int(cfg["svi_n_iter"]),
        batch_size=min(int(cfg["batch_size"]), N),
        tau0=float(cfg["tau0"]),
        kappa0=float(cfg["kappa0"]),
        elbo_every=0,
        elbo_size=min(5000, N),
        n_restarts=int(cfg["svi_restarts"]),
        verbose=False,
    )
    svi_builders = [
        ("MFM_SVI", "MFM", lambda: SVI_MFM_GaussianIndep(
            Y, keep_r_tol=1e-4, sort_atoms=True, **mfm_prior, **svi_common
        )),
        ("sMFM_SVI", "MFM", lambda: TiedMFM_GaussianIndep(
            Y, sort_atoms=True, **mfm_prior, **svi_common
        )),
        ("DP_SVI", "DP", lambda: DPMixtureSVI_GaussianIndep(
            Y, s1=1.0, s2=0.3, **svi_common
        )),
        ("SFM01_SVI", "SFM", lambda: FiniteMixtureSVI_GaussianIndep(
            Y, alpha0=0.01 * T, **svi_common
        )),
    ]
    for m_name, kind, builder in svi_builders:
        kw = dict(svi_fit_kw)
        if kind == "MFM":
            kw["qk_warmup"] = int(cfg["qk_warmup"])
            kw["qk_warmup_mode"] = str(cfg["qk_warmup_mode"])
            kw["sort_until"] = int(cfg["sort_until"])
        t0 = time.perf_counter()
        m = builder().fit(**kw)
        dt = time.perf_counter() - t0
        ekp, _ = kplus(m, kind, Y_te)
        z_pred = m.assign(Y_te)
        pll = float(m.predictive_log_lik(Y_te))
        rows.append(
            dict(
                N=N,
                trial=tr + 1,
                seed=inf_seed,
                method=m_name,
                K_true=K_true,
                E_K_plus=float(ekp),
                MAE=float(abs(ekp - K_true)),
                exact=int(round(ekp) == K_true),
                ARI=float(adjusted_rand_score(z_te, z_pred)),
                AMI=float(adjusted_mutual_info_score(z_te, z_pred)),
                PLL=pll,
                time_s=float(dt),
            )
        )
        del m
        gc.collect()

    # 2. CAVI bridge at N <= 2000
    if N <= int(cfg["cavi_max_N"]):
        cavi_common = dict(
            T=T,
            G0=G0,
            use_hyperprior=True,
            n_inner=1,
            init="kmeans",
            sort_atoms=True,
            random_state=inf_seed,
            **mfm_prior,
        )
        cavi_fit_kw = dict(
            max_iter=int(cfg["cavi_max_iter"]),
            tol=float(cfg["cavi_tol"]),
            tol_mode="abs",
            n_restarts=int(cfg["cavi_restarts"]),
            qk_warmup=0,
            verbose=False,
        )
        cavi_builders = [
            ("MFM_CAVI", lambda: CAVI_MFM_GaussianIndep(Y, keep_r_tol=0.0, **cavi_common)),
            ("sMFM_CAVI", lambda: CAVI_TiedMFM_GaussianIndep(Y, **cavi_common)),
        ]
        for m_name, builder in cavi_builders:
            t0 = time.perf_counter()
            m = builder().fit(**cavi_fit_kw)
            dt = time.perf_counter() - t0
            ekp, _ = kplus(m, "MFM", Y_te)
            z_pred = assign_observations(m, Y_te)
            pll = float(m.predictive_log_lik(Y_te))
            rows.append(
                dict(
                    N=N,
                    trial=tr + 1,
                    seed=inf_seed,
                    method=m_name,
                    K_true=K_true,
                    E_K_plus=float(ekp),
                    MAE=float(abs(ekp - K_true)),
                    exact=int(round(ekp) == K_true),
                    ARI=float(adjusted_rand_score(z_te, z_pred)),
                    AMI=float(adjusted_mutual_info_score(z_te, z_pred)),
                    PLL=pll,
                    time_s=float(dt),
                )
            )
            del m
            gc.collect()

    return rows


def _write_figure(out_dir: Path, N_values: list[int], df_wide: pd.DataFrame):
    xticks = ", ".join(str(n) for n in N_values)
    xticklabels_map = {
        250: "$250$",
        500: "$500$",
        1000: "$1\\text{k}$",
        2000: "$2\\text{k}$",
        10000: "$10\\text{k}$",
        50000: "$50\\text{k}$",
    }
    xtick_labels = ", ".join(xticklabels_map.get(n, f"${n}$") for n in N_values)

    kp_vals = []
    ari_vals = []
    t_vals = []
    for m in ALL_METHODS:
        if f"{m}_Kplus" in df_wide.columns:
            mu = df_wide[f"{m}_Kplus"].to_numpy(float)
            sd = df_wide[f"{m}_Kplus_sd"].to_numpy(float)
            ok = np.isfinite(mu)
            kp_vals.extend((mu[ok] + sd[ok]).tolist())
            kp_vals.extend((mu[ok] - sd[ok]).tolist())
        if f"{m}_ARI" in df_wide.columns:
            am = df_wide[f"{m}_ARI"].to_numpy(float)
            asd = df_wide[f"{m}_ARI_sd"].to_numpy(float)
            ok = np.isfinite(am)
            ari_vals.extend((am[ok] - asd[ok]).tolist())
        if f"{m}_time" in df_wide.columns:
            tm = df_wide[f"{m}_time"].to_numpy(float)
            ts = df_wide[f"{m}_time_sd"].to_numpy(float)
            ok = np.isfinite(tm) & (tm > 0)
            t_vals.extend((tm[ok] + ts[ok]).tolist())
            t_vals.extend(tm[ok].tolist())

    kp_ymin = max(0.0, float(np.floor(min(kp_vals + [6.0]) - 0.5)))
    kp_ymax = float(np.ceil(max(kp_vals + [12.0]) + 0.8))
    ari_ymin = max(0.0, float(np.floor((min(ari_vals + [0.3]) - 0.05) * 10.0) / 10.0))
    t_ymin = max(0.1, float(min(t_vals)) * 0.65)
    t_ymax = float(max(t_vals)) * 1.6

    kp_plots = []
    ari_plots = []
    t_plots = []
    for m in ALL_METHODS:
        st = PLOT_SPECS[m]["style"]
        lbl = PLOT_SPECS[m]["label"]
        kp_plots.append(
            f"                \\addplot [{st}, unbounded coords=discard, error bars/.cd, y dir=both, y explicit] "
            f"table [x=N, y expr=\\thisrow{{{m}_Kplus}}, y error={m}_Kplus_sd] {{hetero8_n_scaling.dat}}; "
            f"\\label{{{lbl}}}"
        )
        ari_plots.append(
            f"                \\addplot [{st}, unbounded coords=discard, error bars/.cd, y dir=both, y explicit] "
            f"table [x=N, y expr=\\thisrow{{{m}_ARI}}, y error={m}_ARI_sd] {{hetero8_n_scaling.dat}};"
        )
        t_plots.append(
            f"                \\addplot [{st}, unbounded coords=discard, error bars/.cd, y dir=plus, y explicit] "
            f"table [x=N, y expr=\\thisrow{{{m}_time}}, y error={m}_time_sd] {{hetero8_n_scaling.dat}};"
        )

    legend_entries = [(PLOT_SPECS[m]["label"], PLOT_SPECS[m]["legend"]) for m in ALL_METHODS]
    legend_entries.append(("plot:h8_truek", r"True $K=8$"))
    row1 = legend_entries

    leg_row1 = "\n".join(
        f"                    \\mbox{{\\ref{{{lbl}}}\\hspace{{2pt}}{txt}}}" + (r"\hfill%" if i < len(row1) - 1 else "%")
        for i, (lbl, txt) in enumerate(row1)
    )

    xmin = min(N_values) * 0.8
    xmax = max(N_values) * 1.25

    tex = LATEX_PREAMBLE + rf"""\scalebox{{1}}{{
        \begin{{tikzpicture}}
            \begin{{axis}}[
                name=kplus_panel,
                xmode=log,
                xmin={xmin:.1f},
                xmax={xmax:.1f},
                ymin={kp_ymin:.1f},
                ymax={kp_ymax:.1f},
                xtick={{{xticks}}},
                xticklabels={{{xtick_labels}}},
                height=5.0cm,
                width=5.8cm,
                xlabel={{\normalsize Sample size $N$}},
                ylabel={{\normalsize Held-out $\mathbb{{E}}[K_+]$}},
                ylabel style={{yshift=-0.12cm}},
                ]
{chr(10).join(kp_plots)}
                \addplot [dotted, black, line width=0.9pt] table [x=N, y expr=\thisrow{{K_true}}] {{hetero8_n_scaling.dat}}; \label{{plot:h8_truek}}
            \end{{axis}}
            \begin{{axis}}[
                name=ari_panel,
                at={{(kplus_panel.south east)}},
                xshift=1.55cm,
                anchor=south west,
                xmode=log,
                xmin={xmin:.1f},
                xmax={xmax:.1f},
                ymin={ari_ymin:.1f},
                ymax=1.03,
                xtick={{{xticks}}},
                xticklabels={{{xtick_labels}}},
                height=5.0cm,
                width=5.8cm,
                xlabel={{\normalsize Sample size $N$}},
                ylabel={{\normalsize Held-out ARI}},
                ylabel style={{yshift=-0.12cm}},
                ]
{chr(10).join(ari_plots)}
            \end{{axis}}
            \begin{{axis}}[
                name=time_panel,
                at={{(ari_panel.south east)}},
                xshift=1.65cm,
                anchor=south west,
                xmode=log,
                ymode=log,
                xmin={xmin:.1f},
                xmax={xmax:.1f},
                ymin={t_ymin:.3g},
                ymax={t_ymax:.3g},
                xtick={{{xticks}}},
                xticklabels={{{xtick_labels}}},
                height=5.0cm,
                width=5.8cm,
                xlabel={{\normalsize Sample size $N$}},
                ylabel={{\normalsize Wall-clock runtime (s)}},
                ylabel style={{yshift=-0.12cm}},
                ]
{chr(10).join(t_plots)}
            \end{{axis}}
            \path let \p1=(kplus_panel.north west), \p2=(time_panel.north east) in
            node[
            draw,
            fill=white,
            line width=0.4pt,
            anchor=south west,
            inner xsep=5pt,
            inner ysep=4pt,
            text width={{(\x2)-(\x1)-10.4pt}},
            font=\scriptsize,
            ] at ($(kplus_panel.north west)+(0,0.4cm)$) {{%
                \makebox[\linewidth][s]{{%
{leg_row1}
                }}%
            }};
        \end{{tikzpicture}}
    }}
\end{{document}}
"""
    (out_dir / "fig_hetero8_n_scaling.tex").write_text(tex, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--N-values", nargs="+", type=int, default=[500, 1000, 2000, 10000, 50000])
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out-dir", default=str(OUTPUTS_DIR / "ablations" / "hetero8_n_scaling"))
    ap.add_argument("--regen-latex", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    N_values = sorted(set(int(n) for n in args.N_values))

    if args.regen_latex:
        df_wide = pd.read_csv(out_dir / "hetero8_n_scaling.csv")
        _write_figure(out_dir, sorted(int(n) for n in df_wide["N"].tolist()), df_wide)
        print(f"Regenerated {out_dir / 'fig_hetero8_n_scaling.tex'}")
        return

    cfg = dict(
        T=25,
        s_G=20.0,
        n_test=2000,
        svi_n_iter=350,
        batch_size=512,
        tau0=2.0,
        kappa0=0.55,
        svi_restarts=10,
        qk_warmup=10,
        qk_warmup_mode="full",
        sort_until=25,
        cavi_max_N=2000,
        cavi_max_iter=500,
        cavi_tol=1e-6,
        cavi_restarts=5,
    )

    tasks = [(N, tr, cfg) for N in N_values for tr in range(int(args.trials))]
    print(f"[Hetero8 N-scaling] N={N_values}, trials={args.trials}, workers={args.workers} ...", flush=True)
    t0 = time.perf_counter()
    all_rows = []
    with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        futs = [ex.submit(_one_trial, t) for t in tasks]
        for done, fut in enumerate(as_completed(futs), 1):
            t_rows = fut.result()
            all_rows.extend(t_rows)
            n_val = t_rows[0]["N"]
            tr_val = t_rows[0]["trial"]
            summary = " | ".join(
                f"{r['method']} K+={r['E_K_plus']:.2f} ARI={r['ARI']:.3f} ({r['time_s']:.1f}s)"
                for r in t_rows
            )
            print(f"  [{done:2d}/{len(tasks)}] N={n_val:5d} tr={tr_val} | {summary}", flush=True)

    m_rank = {m: i for i, m in enumerate(ALL_METHODS)}
    all_rows.sort(key=lambda r: (int(r["N"]), m_rank[r["method"]], int(r["trial"])))
    df_all = pd.DataFrame(all_rows)

    sum_rows = []
    wide_rows = []
    for N in N_values:
        w = dict(N=int(N), K_true=8)
        for m in ALL_METHODS:
            sub = df_all[(df_all["N"] == N) & (df_all["method"] == m)]
            if sub.empty:
                for suf in ("Kplus", "Kplus_sd", "MAE", "ARI", "ARI_sd", "AMI", "PLL", "time", "time_sd"):
                    w[f"{m}_{suf}"] = float("nan")
                continue
            rec = dict(N=int(N), method=m, K_true=8, n_trials=int(len(sub)))
            for col in ("E_K_plus", "MAE", "ARI", "AMI", "PLL", "time_s"):
                vals = sub[col].to_numpy(float)
                rec[col] = float(np.mean(vals))
                rec[f"{col}_sd"] = float(np.std(vals, ddof=0))
            rec["exact_pct"] = 100.0 * float(sub["exact"].mean())
            sum_rows.append(rec)

            w[f"{m}_Kplus"] = rec["E_K_plus"]
            w[f"{m}_Kplus_sd"] = rec["E_K_plus_sd"]
            w[f"{m}_MAE"] = rec["MAE"]
            w[f"{m}_ARI"] = rec["ARI"]
            w[f"{m}_ARI_sd"] = rec["ARI_sd"]
            w[f"{m}_AMI"] = rec["AMI"]
            w[f"{m}_PLL"] = rec["PLL"]
            w[f"{m}_time"] = rec["time_s"]
            w[f"{m}_time_sd"] = rec["time_s_sd"]
        wide_rows.append(w)

    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(out_dir / "summary.csv", index=False, float_format="%.6f")
    df_wide = pd.DataFrame(wide_rows)
    write_dat_and_csv(df_wide, out_dir, "hetero8_n_scaling")
    _write_figure(out_dir, N_values, df_wide)
    (out_dir / "results.json").write_text(
        json.dumps(
            dict(
                config=dict(cfg, N_values=N_values, trials=int(args.trials), workers=int(args.workers)),
                total_wall_s=float(time.perf_counter() - t0),
                summary=sum_rows,
                wide=wide_rows,
                rows=all_rows,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 105)
    print("HETERO8 N-SCALING SUMMARY (K_true = 8, 5 trials)")
    print("=" * 105)
    for _, r in df_sum.iterrows():
        print(
            f"N={int(r['N']):5d} | {r['method']:<10} | "
            f"K+={r['E_K_plus']:5.2f}±{r['E_K_plus_sd']:4.2f} (MAE={r['MAE']:4.2f}, ex={r['exact_pct']:3.0f}%) | "
            f"ARI={r['ARI']:.3f}±{r['ARI_sd']:.3f} AMI={r['AMI']:.3f} PLL={r['PLL']:.2f} | "
            f"time={r['time_s']:5.2f}±{r['time_s_sd']:4.2f}s"
        )
    print(f"\nSaved outputs to {out_dir.resolve()} (total {time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
