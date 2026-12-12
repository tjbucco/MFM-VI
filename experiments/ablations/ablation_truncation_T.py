#!/usr/bin/env python
"""Ablation B: Truncation ceiling T scaling on Pendigits (MFM-SVI vs DP-SVI vs SFM01-SVI)."""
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

from dynmfm_vi.baselines import DPMixtureSVI_GaussianIndep, FiniteMixtureSVI_GaussianIndep
from dynmfm_vi.tied_mfm import TiedMFM_GaussianIndep
from experiments.common import OUTPUTS_DIR, kplus, load_pendigits, write_dat_and_csv
from experiments.svi.export_latex import LATEX_PREAMBLE

METHODS = ("MFM", "DP", "SFM01")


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

    rows = []
    for T in T_values:
        T = int(T)
        builders = {
            "MFM": ("MFM", lambda: TiedMFM_GaussianIndep(Xp, T=T, a0=a0, b0=b0, sort_atoms=True, **common)),
            "DP": ("DP", lambda: DPMixtureSVI_GaussianIndep(Xp, T=T, s1=a0, s2=b0, **common)),
            "SFM01": ("SFM", lambda: FiniteMixtureSVI_GaussianIndep(Xp, T=T, alpha0=0.01 * T, **common)),
        }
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
                    mode_qK=int(km) if m_name == "MFM" else int(round(kp)),
                    ARI=float(adjusted_rand_score(y_held, z)),
                    AMI=float(adjusted_mutual_info_score(y_held, z)),
                    time_s=float(dt),
                    ms_per_iter=float(1000.0 * dt / total_iters),
                )
            )
            del m
            gc.collect()
    return rows


def _write_truncation_figure(out_dir: Path, T_values: list[int], df_wide: pd.DataFrame):
    xticks = ", ".join(str(t) for t in T_values)
    kp_max = max(
        float((df_wide[f"{m}_Kplus"] + df_wide[f"{m}_Kplus_sd"]).max()) for m in METHODS
    )
    t_max = max(
        float((df_wide[f"{m}_time"] + df_wide[f"{m}_time_sd"]).max()) for m in METHODS
    )
    kp_ymax = int(np.ceil(max(kp_max + 2.0, 20.0)))
    t_ymax = round(max(t_max * 1.15, 5.0), 1)
    t_min = min(T_values)
    t_max_x = max(T_values)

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
	ylabel={{\normalsize Held-out $\mathbb{{E}}[K_+]$}},
	ylabel style={{yshift=-0.15cm}},
	legend style={{at={{(0.03,0.97)}}, anchor=north west, align=left, font=\footnotesize}},
	legend cell align={{left}},
	]
	\addplot [solid, mark=*, mark size=1.6pt, red, line width=1.1pt, error bars/.cd, y dir=both, y explicit] table [x=T, y expr=\thisrow{{MFM_Kplus}}, y error=MFM_Kplus_sd] {{truncation_T.dat}};
	\addplot [solid, mark=o, mark size=1.5pt, blue, line width=0.8pt, error bars/.cd, y dir=both, y explicit] table [x=T, y expr=\thisrow{{DP_Kplus}}, y error=DP_Kplus_sd] {{truncation_T.dat}};
	\addplot [solid, mark=square, mark size=1.5pt, olive, line width=0.8pt, error bars/.cd, y dir=both, y explicit] table [x=T, y expr=\thisrow{{SFM01_Kplus}}, y error=SFM01_Kplus_sd] {{truncation_T.dat}};
	\addplot [dotted, black, line width=0.9pt] table [x=T, y expr=\thisrow{{K_true}}] {{truncation_T.dat}};
	\legend{{
		\textcolor{{red}}{{\textbf{{MFM-SVI (proposed)}}}},
		DP-SVI,
		SFM-SVI ($e_0=0.01$),
		True $K=10$,
	}}
\end{{axis}}
\begin{{axis}}[
	at={{(kplus_panel.south east)}},
	xshift=1.8cm,
	anchor=south west,
	ymin=0,
	ymax={t_ymax},
	xmin={t_min - 3},
	xmax={t_max_x + 3},
	xtick={{{xticks}}},
	height=5.6cm,
	width=7.4cm,
	xlabel={{\normalsize Truncation ceiling $T$}},
	ylabel={{\normalsize Wall-clock runtime (s)}},
	ylabel style={{yshift=-0.15cm}},
	legend style={{at={{(0.03,0.97)}}, anchor=north west, align=left, font=\footnotesize}},
	legend cell align={{left}},
	]
	\addplot [solid, mark=*, mark size=1.6pt, red, line width=1.1pt, error bars/.cd, y dir=both, y explicit] table [x=T, y expr=\thisrow{{MFM_time}}, y error=MFM_time_sd] {{truncation_T.dat}};
	\addplot [solid, mark=o, mark size=1.5pt, blue, line width=0.8pt, error bars/.cd, y dir=both, y explicit] table [x=T, y expr=\thisrow{{DP_time}}, y error=DP_time_sd] {{truncation_T.dat}};
	\addplot [solid, mark=square, mark size=1.5pt, olive, line width=0.8pt, error bars/.cd, y dir=both, y explicit] table [x=T, y expr=\thisrow{{SFM01_time}}, y error=SFM01_time_sd] {{truncation_T.dat}};
	\legend{{
		\textcolor{{red}}{{\textbf{{MFM-SVI (proposed)}}}},
		DP-SVI,
		SFM-SVI ($e_0=0.01$),
	}}
\end{{axis}}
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
    ap.add_argument(
        "--out-dir",
        default=str(OUTPUTS_DIR / "ablations" / "truncation_T"),
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    load_pendigits(None)

    T_values = [int(t) for t in args.T_values]
    cfg = dict(
        sF=20.0,
        a0=1.0,
        b0=0.3,
        init="random",
        restarts=8,
        n_iter=500,
        batch_size=256,
        tau0=2.0,
        kappa0=0.55,
    )

    t0 = time.perf_counter()
    seeds = list(range(int(args.seeds)))
    eff_workers = min(int(args.workers), len(seeds))
    all_rows = []

    print(
        f"[Ablation B] Pendigits truncation sweep T={T_values}, seeds={seeds}, workers={eff_workers} ...",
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

    m_rank = {m: i for i, m in enumerate(METHODS)}
    all_rows.sort(key=lambda r: (int(r["T"]), m_rank[r["method"]], int(r["seed"])))
    df_all = pd.DataFrame(all_rows)

    summary_rows = []
    wide_rows = []
    for T in T_values:
        w = dict(T=int(T), K_true=10)
        for m in METHODS:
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
    _write_truncation_figure(out_dir, T_values, df_wide)

    (out_dir / "results.json").write_text(
        json.dumps(
            dict(
                config=dict(cfg, T_values=T_values, seeds=seeds, workers=eff_workers),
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
    print("ABLATION B SUMMARY: Pendigits Truncation T Scaling (K_true = 10, 5 seeds)")
    print("=" * 105)
    for _, r in df_sum.iterrows():
        print(
            f"T={int(r['T']):2d} | {r['method']:<6} | "
            f"K+={r['E_K_plus']:5.2f}±{r['E_K_plus_sd']:4.2f} (MAE={r['MAE']:4.2f}, ex={r['exact_pct']:3.0f}%) | "
            f"ARI={r['ARI']:.3f}±{r['ARI_sd']:.3f} AMI={r['AMI']:.3f} | "
            f"time={r['time_s']:5.2f}±{r['time_s_sd']:4.2f}s ({r['ms_per_iter']:.2f} ms/iter)"
        )
    print(f"\nSaved outputs to {out_dir.resolve()} (total {time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
