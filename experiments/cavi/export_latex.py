"""LaTeX / pgfplots figure and summary table exporters for CAVI benchmarks."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.common.elbo_latex import write_elbo_groupplot_tex, write_elbo_trace_tex
from experiments.common.metrics import (
    aggregate_elbo_traces as _aggregate_elbo_traces,
    pad_pmf as _pad_pmf,
    write_dat_and_csv as _write_dat_and_csv,
)

LATEX_PREAMBLE = r"""\documentclass[varwidth]{standalone}
\usepackage{amsmath,amsfonts,amssymb}
\usepackage{algorithm}
\usepackage{algpseudocode}
\renewcommand{\algorithmicrequire}{\textbf{Input:}}
\renewcommand{\algorithmicensure}{\textbf{Output:}}
\usepackage{array}
\usepackage[caption=false,font=normalsize,labelfont=sf,textfont=sf]{subfig}
\usepackage{textcomp}
\usepackage{enumitem}
\usepackage{stfloats}
\usepackage{url}
\usepackage{verbatim}
\usepackage{cite}
\usepackage{graphicx}
\newcommand{\indep}{\rotatebox[origin=c]{90}{$\models$}}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepackage{pdfpages}
\usepackage{tikz}
\usetikzlibrary{shadows}
\usetikzlibrary{intersections}
\usetikzlibrary{shapes}
\usetikzlibrary{patterns}
\usetikzlibrary{arrows}
\usetikzlibrary{calc,patterns,angles,quotes}
\IfFileExists{macro_preamble.tex}{\input{macro_preamble.tex}}{}
\newcommand{\ist}{\hspace*{.3mm}}

\begin{document}
"""

METHOD_SPECS = {
    "DP": dict(
        legend=r"DP-CAVI",
        table_label=r"DP-CAVI",
        line_style="solid, mark=o, mark size=1.5pt, blue, line width=0.7pt, mark options={solid}",
        pmf_style="solid, mark=none, blue, line width=0.8pt",
        bar_style="draw=blue, fill=blue!45",
    ),
    "SFM01": dict(
        legend=r"SFM-CAVI ($e_0=0.01$)",
        summary_legend=r"SFM-CAVI",
        table_label=r"SFM-CAVI ($e_0=0.01$)",
        line_style="solid, mark=square, mark size=1.5pt, olive, line width=0.7pt, mark options={solid}",
        pmf_style="solid, mark=none, olive, line width=0.8pt",
        bar_style="draw=olive, fill=olive!45",
    ),
    "SFM1": dict(
        legend=r"SFM-CAVI ($e_0=1.0$)",
        table_label=r"SFM-CAVI ($e_0=1.0$)",
        line_style="densely dashed, mark=triangle, mark size=1.6pt, black!65, line width=0.7pt, mark options={solid}",
        pmf_style="densely dashed, mark=none, black!65, line width=0.8pt",
        bar_style="draw=black!70, fill=black!25",
    ),
    "TS": dict(
        legend=r"TS",
        table_label=r"TS (R)",
        line_style="dashdotted, mark=diamond, mark size=1.7pt, orange!90!black, line width=0.8pt, mark options={solid}",
        pmf_style="dashdotted, mark=none, orange!90!black, line width=0.9pt",
        bar_style="draw=orange!90!black, fill=orange!45",
    ),
    "FMELBO": dict(
        legend=r"FM-ELBO",
        table_label=r"FM-ELBO",
        line_style="solid, mark=diamond, mark size=1.6pt, violet!85!black, line width=0.7pt, mark options={solid}",
        pmf_style="solid, mark=none, violet!85!black, line width=0.8pt",
        bar_style="draw=violet!85!black, fill=violet!40",
    ),
    "MFM": dict(
        legend=r"\textcolor{red}{\textbf{MFM-CAVI (proposed)}}",
        table_label=r"\textcolor{red}{\textbf{MFM-CAVI (proposed)}}",
        line_style="solid, mark=*, mark size=1.6pt, red, line width=1.1pt, mark options={solid}",
        pmf_style="solid, mark=none, red, line width=1.1pt",
        bar_style="draw=red, fill=red!65, line width=0.8pt",
    ),
    "MFM_tied": dict(
        legend=r"\textcolor{red}{\textbf{MFM-CAVI (tied)}}",
        table_label=r"\textcolor{red}{\textbf{MFM-CAVI (tied)}}",
        line_style="solid, mark=*, mark size=1.6pt, red, line width=1.1pt, mark options={solid}",
        pmf_style="solid, mark=none, red, line width=1.1pt",
        bar_style="draw=red, fill=red!65, line width=0.8pt",
    ),
    "MFM_untied": dict(
        legend=r"\textcolor{teal!85!black}{\textbf{MFM-CAVI (untied)}}",
        table_label=r"\textcolor{teal!85!black}{\textbf{MFM-CAVI (untied)}}",
        line_style="dashed, mark=pentagon*, mark size=1.6pt, teal!85!black, line width=1.0pt, mark options={solid}",
        pmf_style="dashed, mark=none, teal!85!black, line width=1.0pt",
        bar_style="draw=teal!85!black, fill=teal!45, line width=0.8pt",
    ),
}


def _active_method_keys(
    has_ts: bool,
    for_bar_plot: bool = False,
    has_fmelbo: bool = True,
    available_cols=None,
) -> list[str]:
    if available_cols is None:
        if for_bar_plot:
            keys = ["MFM"]
            if has_ts:
                keys.append("TS")
            keys.extend(["DP", "SFM01", "SFM1"])
            if has_fmelbo:
                keys.append("FMELBO")
            return keys
        keys = ["DP", "SFM01", "SFM1"]
        if has_fmelbo:
            keys.append("FMELBO")
        if has_ts:
            keys.append("TS")
        keys.append("MFM")
        return keys

    col_set = set(available_cols)
    mfm_order = [m for m in ("MFM", "MFM_tied", "MFM_untied") if f"{m}_Kplus" in col_set]
    base_order = [m for m in ("DP", "SFM01", "SFM1") if f"{m}_Kplus" in col_set]
    if for_bar_plot:
        keys = list(mfm_order)
        if has_ts and "TS_Kplus" in col_set:
            keys.append("TS")
        keys.extend(base_order)
        if has_fmelbo and "FMELBO_Kplus" in col_set:
            keys.append("FMELBO")
        return keys
    keys = list(base_order)
    if has_fmelbo and "FMELBO_Kplus" in col_set:
        keys.append("FMELBO")
    if has_ts and "TS_Kplus" in col_set:
        keys.append("TS")
    keys.extend(mfm_order)
    return keys




def _write_tex(path: Path, body: str):
    path.write_text(LATEX_PREAMBLE + body + "\n\\end{document}\n", encoding="utf-8")


def _legend_block(method_keys: list[str], extra_lines: list[str] | None = None) -> str:
    items = [f"\t\t\t\\footnotesize {METHOD_SPECS[k]['legend']}," for k in method_keys]
    if extra_lines:
        items.extend(f"\t\t\t{ln}" for ln in extra_lines)
    return "\n".join(items)


def _write_pmf_tex(path: Path, dat_rel: str, xmax: int, ymax: float,
                   K_true: int, method_keys: list[str],
                   xticks: str, label_x_shift: float = 0.2):
    plots = []
    for k in method_keys:
        plots.append(
            f"\t\t\\addplot [{METHOD_SPECS[k]['pmf_style']}] "
            f"table [x=k, y expr=\\thisrow{{{k}}}] {{{dat_rel}}};"
        )
    plots_str = "\n".join(plots)
    leg_str = _legend_block(method_keys)
    _write_tex(path, rf"""\scalebox{{1}}{{
\begin{{tikzpicture}}
	\begin{{axis}}[
		ymin = 0,
		ymax = {ymax:.2f},
		height = 5.9cm,
		width = 8.3cm,
		xmin = 1,
		xmax = {xmax},
		xtick = {{{xticks}}},
		legend cell align={{left}},
		xlabel={{\normalsize Number of occupied clusters $K_+$}},
		ylabel style={{yshift=-0.25cm}},
		ylabel={{\normalsize Mean posterior $q(K_+)$}},
		legend style={{at={{(0.98,0.97)}}, legend columns=1, anchor=north east, align=left}},
		]
{plots_str}
		\addplot [dotted, black, line width=0.8pt, forget plot] coordinates {{({K_true}, 0) ({K_true}, {ymax:.2f})}};
		\node[anchor=south west, font=\footnotesize] at (axis cs:{K_true + label_x_shift:.2f},{0.87 * ymax:.2f}) {{$K_{{\mathrm{{true}}}}={K_true}$}};
		\legend{{
{leg_str}
		}};
	\end{{axis}}
\end{{tikzpicture}}
}}""")


def _write_trials_line_tex(path: Path, dat_rel: str, x_col: str, xlabel: str,
                           ylabel: str, suffix: str, method_keys: list[str],
                           ymin: float, ymax: float, xmax: int, xticks: str,
                           k_true_line: int | None = None, log_y: bool = False,
                           y_err_suffix: str | None = None):
    plots = []
    for k in method_keys:
        col = f"{k}_{suffix}"
        if y_err_suffix:
            err_col = f"{k}_{y_err_suffix}"
            plots.append(
                f"\t\t\\addplot [{METHOD_SPECS[k]['line_style']}, error bars/.cd, y dir=both, y explicit] "
                f"table [x={x_col}, y expr=\\thisrow{{{col}}}, y error={err_col}] {{{dat_rel}}};"
            )
        else:
            plots.append(
                f"\t\t\\addplot [{METHOD_SPECS[k]['line_style']}] "
                f"table [x={x_col}, y expr=\\thisrow{{{col}}}] {{{dat_rel}}};"
            )
    extra_leg = []
    if k_true_line is not None:
        plots.append(
            f"\t\t\\addplot [dotted, black, line width=0.8pt] "
            f"table [x={x_col}, y expr=\\thisrow{{K_true}}] {{{dat_rel}}};"
        )
        extra_leg.append(rf"\footnotesize True $K={k_true_line}$,")
    plots_str = "\n".join(plots)
    leg_str = _legend_block(method_keys, extra_leg)
    ymode = "\n\t\tymode = log," if log_y else ""
    xmin_val = 0 if x_col == "N" else 1
    _write_tex(path, rf"""\scalebox{{1}}{{
\begin{{tikzpicture}}
	\begin{{axis}}[
		ymin = {ymin},
		ymax = {ymax},{ymode}
		height = 5.9cm,
		width = 8.3cm,
		xmin = {xmin_val},
		xmax = {xmax},
		xtick = {{{xticks}}},
		legend cell align={{left}},
		xlabel={{\normalsize {xlabel}}},
		ylabel style={{yshift=-0.25cm}},
		ylabel={{\normalsize {ylabel}}},
		legend style={{at={{(1.52,0.72)}}, legend columns=1, anchor=east, align=left}},
		]
{plots_str}
		\legend{{
{leg_str}
		}};
	\end{{axis}}
\end{{tikzpicture}}
}}""")


def _summarize_bench(idx: int, name: str, K_true: int, df: pd.DataFrame,
                     method_keys: list[str], ari_col_override: str | None = None) -> dict:
    row = dict(idx=idx, benchmark=name, K_true=K_true)
    for m in method_keys:
        kp = df[f"{m}_Kplus"].dropna().to_numpy(float)
        ex = df[f"{m}_exact"].dropna().to_numpy(float)
        tm = df[f"{m}_time"].dropna().to_numpy(float)
        row[f"{m}_Kplus"] = float(np.mean(kp)) if kp.size else np.nan
        row[f"{m}_Kplus_sd"] = float(np.std(kp)) if kp.size else np.nan
        row[f"{m}_MAE"] = float(np.mean(np.abs(kp - K_true))) if kp.size else np.nan
        row[f"{m}_ratio"] = float(np.mean(kp) / K_true) if kp.size else np.nan
        row[f"{m}_ratio_sd"] = float(np.std(kp) / K_true) if kp.size else np.nan
        row[f"{m}_exact"] = float(np.mean(ex)) if ex.size else np.nan
        row[f"{m}_time"] = float(np.mean(tm)) if tm.size else np.nan
        row[f"{m}_time_sd"] = float(np.std(tm)) if tm.size else np.nan

        ari_col = f"{m}_{ari_col_override}" if ari_col_override else f"{m}_ARI"
        if ari_col in df.columns and not (ari_col_override == "ARI_vs_TS" and m == "TS"):
            ar = df[ari_col].dropna().to_numpy(float)
            row[f"{m}_ARI"] = float(np.mean(ar)) if ar.size else np.nan
            row[f"{m}_ARI_sd"] = float(np.std(ar)) if ar.size else np.nan
        else:
            row[f"{m}_ARI"] = np.nan
            row[f"{m}_ARI_sd"] = np.nan
    return row


def _write_summary_table(path: Path, df_sum: pd.DataFrame, method_keys: list[str]):
    # Put MFM variants first in the table, matching table_svi_summary.tex
    mfm_first = [k for k in ("MFM", "MFM_tied", "MFM_untied") if k in method_keys]
    ordered = mfm_first + [k for k in method_keys if k not in mfm_first]
    lines = [
        "% Auto-generated by run_all_cavi_benchmarks.py",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Benchmark ($K_{\mathrm{true}}$) & Method & $\mathbb{E}[K_+]$ & $\mathrm{MAE}(K_+)$ & Exact (\%) & ARI & Time (s) \\",
        r"\midrule",
    ]
    for r_idx, r in df_sum.iterrows():
        bname = f"{r['benchmark']} ($K={int(r['K_true'])}$)"
        maes = [r[f"{m}_MAE"] for m in ordered if pd.notna(r.get(f"{m}_MAE"))]
        aris = [r[f"{m}_ARI"] for m in ordered if pd.notna(r.get(f"{m}_ARI"))]
        best_mae = min(maes) if maes else np.nan
        best_ari = max(aris) if aris else np.nan
        for j, m in enumerate(ordered):
            if pd.isna(r.get(f"{m}_Kplus")):
                continue
            col0 = bname if j == 0 else ""
            lab = METHOD_SPECS[m]["table_label"]
            kp_s = f"${r[f'{m}_Kplus']:.2f} \\pm {r[f'{m}_Kplus_sd']:.2f}$"
            mae_v = r[f"{m}_MAE"]
            mae_s = f"$\\mathbf{{{mae_v:.2f}}}$" if (np.isfinite(best_mae) and round(mae_v, 2) <= round(best_mae, 2) + 1e-9) else f"${mae_v:.2f}$"
            ex_s = f"{100.0 * r[f'{m}_exact']:.0f}\\%"
            ari_v, ari_sd = r.get(f"{m}_ARI", np.nan), r.get(f"{m}_ARI_sd", np.nan)
            if pd.isna(ari_v):
                ari_s = "---"
            elif np.isfinite(best_ari) and round(ari_v, 3) >= round(best_ari, 3) - 1e-9:
                ari_s = f"$\\mathbf{{{ari_v:.3f}}} \\boldsymbol{{\\pm}} \\mathbf{{{ari_sd:.3f}}}$"
            else:
                ari_s = f"${ari_v:.3f} \\pm {ari_sd:.3f}$"
            tm_s = f"${r[f'{m}_time']:.2f} \\pm {r[f'{m}_time_sd']:.2f}$"
            lines.append(f"{col0} & {lab} & {kp_s} & {mae_s} & {ex_s} & {ari_s} & {tm_s} \\\\")
        if r_idx < len(df_sum) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _export_cavi_elbo_traces(
    histories: list[dict[str, list]] | None,
    out_dir: Path,
    data_dir: Path,
    stem: str,
    title: str,
    method_keys: list[str],
    elbo_panels: list[dict],
    write_fig: bool = True,
):
    if not histories:
        return
    df_elbo = _aggregate_elbo_traces(histories, method_keys)
    if df_elbo.empty:
        return
    _write_dat_and_csv(df_elbo, data_dir, stem)
    if write_fig:
        dat_rel = f"Data/{stem}.dat"
        if write_elbo_trace_tex(
            out_dir / f"fig_{stem}.tex",
            dat_rel,
            df_elbo,
            method_keys,
            METHOD_SPECS,
            LATEX_PREAMBLE,
        ):
            elbo_panels.append(
                dict(
                    stem=stem,
                    title=title,
                    dat_rel=dat_rel,
                    df_elbo=df_elbo,
                    method_keys=method_keys,
                )
            )


def export_all_artifacts(archive: dict, out_dir: Path):
    data_dir = out_dir / "Data"
    data_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    elbo_panels = []
    idx = 0

    any_ts = any(archive.get(k, {}).get("has_ts", False) for k in ("sim4", "thyroid", "fear", "soil"))
    all_cols = set()
    for k in ("sim4", "thyroid", "fear", "soil"):
        rows_k = archive.get(k, {}).get("rows")
        if rows_k:
            all_cols.update(rows_k[0].keys())
    any_fmelbo = "FMELBO_Kplus" in all_cols
    global_methods = _active_method_keys(
        has_ts=any_ts, for_bar_plot=True, has_fmelbo=any_fmelbo,
        available_cols=(all_cols if all_cols else None),
    )
    global_line_methods = _active_method_keys(
        has_ts=any_ts, for_bar_plot=False, has_fmelbo=any_fmelbo,
        available_cols=(all_cols if all_cols else None),
    )

    # --- 1. Sim4 ---
    if "sim4" in archive:
        idx += 1
        s4 = archive["sim4"]
        scfg = s4["config"]
        has_ts_s4 = bool(s4.get("has_ts", False))
        df_all = pd.DataFrame(s4["rows"])
        mkeys = _active_method_keys(
            has_ts_s4, has_fmelbo=("FMELBO_Kplus" in df_all.columns),
            available_cols=df_all.columns,
        )
        summary_N = int(scfg["summary_N"])
        T_s4 = int(scfg["T"])

        # vs-N aggregated summary table
        vs_n_rows = []
        for N_val in sorted(df_all["N"].unique()):
            grp = df_all[df_all["N"] == N_val]
            r_n = dict(N=int(N_val), K_true=int(grp["K_true"].iloc[0]))
            for m in mkeys:
                for col_s in ("Kplus", "ARI", "mu_rmse", "pll", "time"):
                    vals = grp[f"{m}_{col_s}"].dropna().to_numpy(float)
                    r_n[f"{m}_{col_s}"] = float(np.mean(vals)) if vals.size else np.nan
                    r_n[f"{m}_{col_s}_sd"] = float(np.std(vals)) if vals.size else np.nan
            vs_n_rows.append(r_n)
        df_vsn = pd.DataFrame(vs_n_rows)
        _write_dat_and_csv(df_vsn, data_dir, "sim4_vs_N")

        df_s4_sumN = df_all[df_all["N"] == summary_N].copy().reset_index(drop=True)
        _write_dat_and_csv(df_s4_sumN, data_dir, "sim4_trials")
        K_true_sim = int(df_s4_sumN["K_true"].iloc[0])
        sim_label = "Hetero8" if scfg.get("dataset") == "hetero8" else "Sim4"
        summary_rows.append(_summarize_bench(idx, sim_label, K_true_sim, df_s4_sumN, mkeys))

        # PMFs for each posterior N and summary_N
        for n_str, pmf in s4["mean_pmfs"].items():
            df_pmf = pd.DataFrame({"k": np.arange(1, T_s4 + 1)})
            for pk in ("DP", "SFM01", "SFM1", "FMELBO", "MFM", "MFM_tied", "MFM_untied",
                       "TS", "MFM_qK", "MFM_tied_qK", "MFM_untied_qK", "FMELBO_qK", "TS_pK"):
                if pk in pmf:
                    df_pmf[pk] = _pad_pmf(pmf[pk], T_s4)
            _write_dat_and_csv(df_pmf, data_dir, f"sim4_kplus_pmf_N{n_str}")
            if int(n_str) == summary_N:
                _write_dat_and_csv(df_pmf, data_dir, "sim4_kplus_pmf")

        if len(df_vsn) >= 2:
            n_xticks = ", ".join(str(int(v)) for v in df_vsn["N"])
            n_max = int(df_vsn["N"].max()) + 25
            _write_trials_line_tex(
                out_dir / "fig_sim4_kplus_vs_N.tex", "Data/sim4_vs_N.dat", "N",
                "Number of observations $N$", r"Estimated $\mathbb{E}[K_+]$", "Kplus",
                mkeys, ymin=2.0, ymax=max(8.5, K_true_sim + 5.0), xmax=n_max, xticks=n_xticks,
                k_true_line=K_true_sim, y_err_suffix="Kplus_sd",
            )
            _write_trials_line_tex(
                out_dir / "fig_sim4_ari_vs_N.tex", "Data/sim4_vs_N.dat", "N",
                "Number of observations $N$", "Mean ARI", "ARI",
                mkeys, ymin=0.25, ymax=1.02, xmax=n_max, xticks=n_xticks,
                y_err_suffix="ARI_sd",
            )
            _write_trials_line_tex(
                out_dir / "fig_sim4_mu_rmse_vs_N.tex", "Data/sim4_vs_N.dat", "N",
                "Number of observations $N$", r"Center RMSE $\|\hat{\boldsymbol{\mu}} - \boldsymbol{\mu}^\star\|$",
                "mu_rmse", mkeys, ymin=0.0, ymax=1.2, xmax=n_max, xticks=n_xticks,
                y_err_suffix="mu_rmse_sd",
            )
            _write_trials_line_tex(
                out_dir / "fig_sim4_pll_vs_N.tex", "Data/sim4_vs_N.dat", "N",
                "Number of observations $N$", "Predictive log-likelihood",
                "pll", mkeys, ymin=-12.0, ymax=-3.0, xmax=n_max, xticks=n_xticks,
            )
            _write_trials_line_tex(
                out_dir / "fig_sim4_time_vs_N.tex", "Data/sim4_vs_N.dat", "N",
                "Number of observations $N$", "Wall-clock time (s)",
                "time", mkeys, ymin=0.05, ymax=1000 if has_ts_s4 else 20, xmax=n_max,
                xticks=n_xticks, log_y=True,
            )

        # Summary_N per-trial figures & PMF (matching soil/synth)
        n_t = len(df_s4_sumN)
        tx = ", ".join(str(i) for i in range(1, n_t + 1))
        step_k = 2 if T_s4 <= 16 else 4
        xt_pmf = ", ".join(str(k) for k in range(step_k, T_s4 + 1, step_k))
        _write_pmf_tex(out_dir / "fig_sim4_kplus_pmf.tex", "Data/sim4_kplus_pmf.dat",
                       xmax=min(T_s4, max(14, K_true_sim + 6)), ymax=1.05,
                       K_true=K_true_sim, method_keys=mkeys, xticks=xt_pmf)
        _write_trials_line_tex(
            out_dir / "fig_sim4_kplus.tex", "Data/sim4_trials.dat", "trial",
            f"Trial ($N={summary_N}$)", r"Estimated $\mathbb{E}[K_+]$", "Kplus",
            mkeys, ymin=max(1.0, K_true_sim - 4.0), ymax=K_true_sim + 6.0,
            xmax=max(2, n_t), xticks=tx, k_true_line=K_true_sim,
        )
        _write_trials_line_tex(
            out_dir / "fig_sim4_ari.tex", "Data/sim4_trials.dat", "trial",
            f"Trial ($N={summary_N}$)", "ARI", "ARI",
            mkeys, ymin=0.45, ymax=1.02, xmax=max(2, n_t), xticks=tx,
        )
        for n_str, h_list in s4.get("elbo_histories", {}).items():
            is_sum = int(n_str) == summary_N
            _export_cavi_elbo_traces(
                h_list, out_dir, data_dir, f"sim4_elbo_N{n_str}",
                f"{sim_label} ($K_{{\\mathrm{{true}}}}={K_true_sim}$)",
                mkeys, elbo_panels, write_fig=False,
            )
            if is_sum:
                _export_cavi_elbo_traces(
                    h_list, out_dir, data_dir, "sim4_elbo",
                    f"{sim_label} ($K_{{\\mathrm{{true}}}}={K_true_sim}$)",
                    mkeys, elbo_panels, write_fig=True,
                )

    # --- 2. Thyroid ---
    if "thyroid" in archive:
        idx += 1
        th = archive["thyroid"]
        tcfg = th["config"]
        has_ts_th = bool(th.get("has_ts", False))
        T_th = int(tcfg["T"])
        df_th = pd.DataFrame(th["rows"])
        mkeys = _active_method_keys(
            has_ts_th, has_fmelbo=("FMELBO_Kplus" in df_th.columns),
            available_cols=df_th.columns,
        )
        _write_dat_and_csv(df_th, data_dir, "thyroid_trials")
        summary_rows.append(_summarize_bench(idx, "Thyroid", 3, df_th, mkeys))

        pmf = th["mean_pmf"]
        df_pmf = pd.DataFrame({"k": np.arange(1, T_th + 1)})
        for pk in ("DP", "SFM01", "SFM1", "FMELBO", "MFM", "MFM_tied", "MFM_untied",
                   "TS", "MFM_qK", "MFM_tied_qK", "MFM_untied_qK", "FMELBO_qK", "TS_pK"):
            if pk in pmf:
                df_pmf[pk] = _pad_pmf(pmf[pk], T_th)
        _write_dat_and_csv(df_pmf, data_dir, "thyroid_kplus_pmf")

        n_t = len(df_th)
        tx = ", ".join(str(i) for i in range(1, n_t + 1))
        xt_pmf = ", ".join(str(k) for k in range(2, T_th + 1, 2))
        _write_pmf_tex(out_dir / "fig_thyroid_kplus_pmf.tex", "Data/thyroid_kplus_pmf.dat",
                       xmax=T_th, ymax=1.05, K_true=3, method_keys=mkeys, xticks=xt_pmf)
        _write_trials_line_tex(
            out_dir / "fig_thyroid_kplus.tex", "Data/thyroid_trials.dat", "trial",
            "Trial", r"Estimated $\mathbb{E}[K_+]$", "Kplus",
            mkeys, ymin=1.5, ymax=10.0, xmax=max(2, n_t), xticks=tx, k_true_line=3,
        )
        _write_trials_line_tex(
            out_dir / "fig_thyroid_ari.tex", "Data/thyroid_trials.dat", "trial",
            "Trial", "ARI", "ARI",
            mkeys, ymin=0.40, ymax=1.00, xmax=max(2, n_t), xticks=tx,
        )
        _export_cavi_elbo_traces(
            th.get("elbo_histories"), out_dir, data_dir, "thyroid_elbo",
            r"Thyroid ($K_{\mathrm{true}}=3$)", mkeys, elbo_panels,
        )

    # --- 3. Fear ---
    if "fear" in archive:
        idx += 1
        fr = archive["fear"]
        fcfg = fr["config"]
        has_ts_fr = bool(fr.get("has_ts", False))
        T_fr = int(fcfg["T"])
        df_fr = pd.DataFrame(fr["rows"])
        mkeys = _active_method_keys(
            has_ts_fr, has_fmelbo=("FMELBO_Kplus" in df_fr.columns),
            available_cols=df_fr.columns,
        )
        _write_dat_and_csv(df_fr, data_dir, "fear_trials")
        summary_rows.append(
            _summarize_bench(idx, "Fear", 2, df_fr, mkeys,
                             ari_col_override="ARI_vs_TS" if has_ts_fr else None)
        )

        pmf = fr["mean_pmf"]
        df_pmf = pd.DataFrame({"k": np.arange(1, T_fr + 1)})
        for pk in ("DP", "SFM01", "SFM1", "FMELBO", "MFM", "MFM_tied", "MFM_untied",
                   "TS", "MFM_qK", "MFM_tied_qK", "MFM_untied_qK", "FMELBO_qK", "TS_pK"):
            if pk in pmf:
                df_pmf[pk] = _pad_pmf(pmf[pk], T_fr)
        _write_dat_and_csv(df_pmf, data_dir, "fear_kplus_pmf")

        n_t = len(df_fr)
        tx = ", ".join(str(i) for i in range(1, n_t + 1))
        xt_pmf = ", ".join(str(k) for k in range(2, T_fr + 1, 2))
        _write_pmf_tex(out_dir / "fig_fear_kplus_pmf.tex", "Data/fear_kplus_pmf.dat",
                       xmax=T_fr, ymax=1.05, K_true=2, method_keys=mkeys, xticks=xt_pmf)
        _write_trials_line_tex(
            out_dir / "fig_fear_kplus.tex", "Data/fear_trials.dat", "trial",
            "Trial", r"Estimated $\mathbb{E}[K_+]$", "Kplus",
            mkeys, ymin=1.0, ymax=8.0, xmax=max(2, n_t), xticks=tx, k_true_line=2,
        )
        _write_trials_line_tex(
            out_dir / "fig_fear_stern_mae.tex", "Data/fear_trials.dat", "trial",
            "Trial", "Profile MAE vs. Stern et al.", "stern_mae",
            mkeys, ymin=0.0, ymax=0.10, xmax=max(2, n_t), xticks=tx,
        )
        _export_cavi_elbo_traces(
            fr.get("elbo_histories"), out_dir, data_dir, "fear_elbo",
            r"Fear LCA ($K_{\mathrm{true}}=2$)", mkeys, elbo_panels,
        )

    # --- 3b. Soil (Independent Student-t) ---
    if "soil" in archive:
        idx += 1
        sl = archive["soil"]
        slcfg = sl["config"]
        T_sl = int(slcfg["T"])
        df_sl = pd.DataFrame(sl["rows"])
        mkeys = _active_method_keys(
            False, has_fmelbo=("FMELBO_Kplus" in df_sl.columns),
            available_cols=df_sl.columns,
        )
        _write_dat_and_csv(df_sl, data_dir, "soil_trials")
        summary_rows.append(_summarize_bench(idx, "Soil", 6, df_sl, mkeys))

        pmf = sl["mean_pmf"]
        df_pmf = pd.DataFrame({"k": np.arange(1, T_sl + 1)})
        for pk in ("DP", "SFM01", "SFM1", "FMELBO", "MFM", "MFM_tied", "MFM_untied",
                   "MFM_qK", "MFM_tied_qK", "MFM_untied_qK", "FMELBO_qK"):
            if pk in pmf:
                df_pmf[pk] = _pad_pmf(pmf[pk], T_sl)
        _write_dat_and_csv(df_pmf, data_dir, "soil_kplus_pmf")

        n_t = len(df_sl)
        tx = ", ".join(str(i) for i in range(1, n_t + 1))
        xt_pmf = ", ".join(str(k) for k in range(2, T_sl + 1, 2))
        _write_pmf_tex(out_dir / "fig_soil_kplus_pmf.tex", "Data/soil_kplus_pmf.dat",
                       xmax=T_sl, ymax=1.05, K_true=6, method_keys=mkeys, xticks=xt_pmf)
        _write_trials_line_tex(
            out_dir / "fig_soil_kplus.tex", "Data/soil_trials.dat", "trial",
            "Trial", r"Estimated $\mathbb{E}[K_+]$", "Kplus",
            mkeys, ymin=2.0, ymax=14.0, xmax=max(2, n_t), xticks=tx, k_true_line=6,
        )
        _write_trials_line_tex(
            out_dir / "fig_soil_ari.tex", "Data/soil_trials.dat", "trial",
            "Trial", "ARI", "ARI",
            mkeys, ymin=0.35, ymax=0.75, xmax=max(2, n_t), xticks=tx,
        )
        _export_cavi_elbo_traces(
            sl.get("elbo_histories"), out_dir, data_dir, "soil_elbo",
            r"Soil ($K_{\mathrm{true}}=6$)", mkeys, elbo_panels,
        )

    # --- 4. Cross-Benchmark Summary .dat / .csv / Figures / LaTeX Table ---
    if summary_rows:
        df_sum = pd.DataFrame(summary_rows)
        _write_dat_and_csv(df_sum, data_dir, "cavi_summary")

        xt = ", ".join(str(int(v)) for v in df_sum["idx"])
        xt_labs = ", ".join(df_sum["benchmark"].tolist())
        bar_width = 7.5 if len(global_methods) >= 5 else 9.0

        # Summary Figure A: Normalized E[K+] / K_true grouped bars with error bars
        # (direct analogue of outputs/svi_benchmarks/fig_summary_kplus_ratio.tex)
        ratio_plots = "\n".join(
            f"\t\t{'%' if m == 'SFM1' else ''}\\addplot [{METHOD_SPECS[m]['bar_style']}, error bars/.cd, y dir=both, y explicit] "
            f"table [x=idx, y expr=\\thisrow{{{m}_ratio}}, y error={m}_ratio_sd] {{Data/cavi_summary.dat}};"
            for m in global_methods
        )
        leg_str = _legend_block(global_methods)
        ratio_vals = [
            float(df_sum[f"{m}_ratio"].max() + df_sum[f"{m}_ratio_sd"].fillna(0).max())
            for m in global_methods if f"{m}_ratio" in df_sum.columns
        ]
        ymax_ratio = max(2.2, min(4.05, round(max(ratio_vals, default=2.0) * 1.25, 2)))
        bw_sum = "5.0pt" if len(global_methods) >= 6 else "5.8pt"
        has_fear = "Fear" in df_sum["benchmark"].values
        if has_fear:
            fear_idx = int(df_sum.loc[df_sum["benchmark"] == "Fear", "idx"].iloc[0])
            ratio_xfilter = f"\n\t\tx filter/.expression={{x == {fear_idx} ? nan : (x > {fear_idx} ? x-1 : x)}},"
            ratio_xlabs = ", ".join(b for b in df_sum["benchmark"].tolist() if b != "Fear")
        else:
            ratio_xfilter = ""
            ratio_xlabs = xt_labs
        _write_tex(out_dir / "fig_summary_kplus_ratio.tex", rf"""\scalebox{{1}}{{
\begin{{tikzpicture}}
	\begin{{axis}}[
		ybar,
		bar width = {bw_sum},
		ymin = 0,
		ymax = {ymax_ratio:.2f},
		height = 5.3cm,
		width = 7.0cm,
		enlarge x limits = 0.24,
		xtick pos = left,{ratio_xfilter}
		xtick = {{{xt}}},
		xticklabels = {{{ratio_xlabs}}},
		ylabel style={{yshift=-0.10cm}},
		ylabel={{\normalsize $\mathbb{{E}}[K_+] / K_{{\mathrm{{true}}}}$}},
		]
{ratio_plots}
		\draw [dotted, black, line width=0.9pt] (axis cs:0.4,1) -- (axis cs:{len(df_sum) + 0.6},1);
	\end{{axis}}
\end{{tikzpicture}}
}}""")

        # Summary Figure B: Mean ARI grouped bars with error bars
        df_ari = df_sum.copy().reset_index(drop=True)
        if any_ts:
            df_ari["benchmark_ari"] = [
                r"Fear$^\ast$" if b == "Fear" else b for b in df_ari["benchmark"]
            ]
        else:
            df_ari = df_ari[df_ari["benchmark"] != "Fear"].reset_index(drop=True)
            df_ari["benchmark_ari"] = df_ari["benchmark"]
        _write_dat_and_csv(df_ari, data_dir, "cavi_summary_ari")
        ari_xt = ", ".join(str(int(v)) for v in df_ari["idx"])
        ari_has_fear = "Fear" in df_ari["benchmark"].values
        if ari_has_fear:
            ari_fear_idx = int(df_ari.loc[df_ari["benchmark"] == "Fear", "idx"].iloc[0])
            ari_xfilter = f"\n\t\tx filter/.expression={{x == {ari_fear_idx} ? nan : (x > {ari_fear_idx} ? x-1 : x)}},"
            ari_xlabs = ", ".join(b for b in df_ari["benchmark"].tolist() if b != "Fear")
        else:
            ari_xfilter = ""
            ari_xlabs = ", ".join(df_ari["benchmark_ari"].tolist())
        ari_plots = "\n".join(
            f"\t\t{'%' if m == 'SFM1' else ''}\\addplot [{METHOD_SPECS[m]['bar_style']}, error bars/.cd, y dir=both, y explicit] "
            f"table [x=idx, y expr=\\thisrow{{{m}_ARI}}, y error={m}_ARI_sd] {{Data/cavi_summary_ari.dat}};"
            for m in global_methods
        )
        _write_tex(out_dir / "fig_summary_ari.tex", rf"""\scalebox{{1}}{{
\begin{{tikzpicture}}
	\begin{{axis}}[
		ybar,
		bar width = {bw_sum},
		ymin = 0.22,
		ymax = 1.05,
		height = 5.3cm,
		width = 7.0cm,
		enlarge x limits = 0.24,
		xtick pos = left,{ari_xfilter}
		xtick = {{{ari_xt}}},
		xticklabels = {{{ari_xlabs}}},
		ylabel style={{yshift=-0.11cm}},
		ylabel={{\normalsize Mean ARI}},
		]
{ari_plots}
	\end{{axis}}
\end{{tikzpicture}}
}}""")

        # Summary Figure C: Shared legend for (a) and (b)
        leg_entries = "\n".join(
            f"\t\t{'%' if m == 'SFM1' else ''}\\addlegendimage{{ybar, {METHOD_SPECS[m]['bar_style']}}}\n"
            f"\t\t{'%' if m == 'SFM1' else ''}\\addlegendentry{{\\footnotesize {METHOD_SPECS[m].get('summary_legend', METHOD_SPECS[m]['legend'])}}}"
            for m in global_methods
        )
        _write_tex(out_dir / "fig_summary_legend.tex", rf"""\begin{{tikzpicture}}
	\begin{{axis}}[
		hide axis,
		xmin=0, xmax=1,
		ymin=0, ymax=1,
		scale only axis,
		width=1mm, height=1mm,
		ybar,
		legend cell align={{left}},
		legend style={{
			at={{(0.5,0.5)}},
			anchor=center,
			legend columns=3,
			/tikz/every even column/.append style={{column sep=6pt}},
		}},
		]
{leg_entries}
	\end{{axis}}
\end{{tikzpicture}}""")

        # Summary Figure D: Posterior PMFs of K and K_+ by MFM-CAVI vs TS (R)
        if any(k in archive for k in ("sim4", "thyroid", "fear", "soil")):
            _write_post_K_Kplus_MFM_vs_TS_tex(archive, out_dir, data_dir)

        _write_summary_table(out_dir / "table_cavi_summary.tex", df_sum, global_methods)

    if elbo_panels:
        write_elbo_groupplot_tex(
            out_dir / "fig_elbo_traces.tex",
            elbo_panels,
            METHOD_SPECS,
            LATEX_PREAMBLE,
            legend_name="elbo_cavi_leg",
        )


def _cavi_pmf_kmax_xticks(pmf_d: dict, default_kmax: int, T_cap: int) -> tuple[int, str]:
    kmax = min(default_kmax, T_cap) if T_cap > 0 else default_kmax
    for pk in ("MFM_qK", "MFM", "MFM_tied_qK", "MFM_tied", "MFM_untied_qK", "MFM_untied", "TS_pK", "TS"):
        if pk in pmf_d and pmf_d[pk] is not None:
            arr = np.asarray(pmf_d[pk], dtype=float)
            nz = np.where(arr > 0.005)[0] + 1
            if nz.size:
                need = int(nz.max()) + 1
                if need > kmax:
                    kmax = min(T_cap, need + (need % 2))
    step = 2 if kmax <= 16 else 4
    xticks = ", ".join(str(k) for k in range(step, kmax + 1, step))
    return kmax, xticks


def _has_mfm_pmf_pair(pmf_d: dict | None) -> bool:
    if not pmf_d:
        return False
    return ("MFM_qK" in pmf_d and "MFM" in pmf_d) or (
        "MFM_tied_qK" in pmf_d and "MFM_tied" in pmf_d
    ) or ("MFM_untied_qK" in pmf_d and "MFM_untied" in pmf_d)


def _write_post_K_Kplus_MFM_vs_TS_tex(archive: dict, out_dir: Path, data_dir: Path):
    """Export 2xN standalone pgfplots figure comparing MFM-CAVI and TS (R)
    posterior PMFs for K (top row) and K_+ (bottom row) across CAVI benchmarks."""
    specs = []
    if "sim4" in archive:
        s4 = archive["sim4"]
        scfg = s4["config"]
        summary_N = int(scfg["summary_N"])
        sim_label = "Hetero8" if scfg.get("dataset") == "hetero8" else "Sim4"
        K_sim = int(pd.DataFrame(s4["rows"])["K_true"].iloc[0])
        pmf_s4 = s4.get("mean_pmfs", {}).get(str(summary_N))
        if _has_mfm_pmf_pair(pmf_s4):
            kmax_s4, xt_s4 = _cavi_pmf_kmax_xticks(pmf_s4, 14 if K_sim >= 6 else 10, int(scfg.get("T", 25)))
            specs.append(("sim", f"{sim_label} ($K_{{\\mathrm{{true}}}}={K_sim}$)", K_sim, pmf_s4, kmax_s4, xt_s4))

    if "thyroid" in archive:
        th = archive["thyroid"]
        pmf_th = th.get("mean_pmf")
        if _has_mfm_pmf_pair(pmf_th):
            kmax_th, xt_th = _cavi_pmf_kmax_xticks(pmf_th, 10, int(th["config"].get("T", 20)))
            specs.append(("thyroid", r"Thyroid ($K_{\mathrm{true}}=3$)", 3, pmf_th, kmax_th, xt_th))

    if "fear" in archive:
        fr = archive["fear"]
        pmf_fr = fr.get("mean_pmf")
        if _has_mfm_pmf_pair(pmf_fr):
            kmax_fr, xt_fr = _cavi_pmf_kmax_xticks(pmf_fr, 10, int(fr["config"].get("T", 20)))
            specs.append(("fear", r"Fear LCA ($K_{\mathrm{true}}=2$)", 2, pmf_fr, kmax_fr, xt_fr))

    if "soil" in archive:
        sl = archive["soil"]
        pmf_sl = sl.get("mean_pmf")
        if _has_mfm_pmf_pair(pmf_sl):
            kmax_sl, xt_sl = _cavi_pmf_kmax_xticks(pmf_sl, 14, int(sl["config"].get("T", 20)))
            specs.append(("soil", r"Soil ($K_{\mathrm{true}}=6$)", 6, pmf_sl, kmax_sl, xt_sl))

    if not specs:
        return

    any_ts = any(("TS_pK" in sp[3] and "TS" in sp[3]) for sp in specs)
    leg_col_idx = next((idx for idx, sp in enumerate(specs) if "TS_pK" in sp[3] and "TS" in sp[3]), 0)
    use_variants = any(("MFM_tied_qK" in sp[3] or "MFM_untied_qK" in sp[3]) for sp in specs)

    for stem, _, _, pmf_d, kmax, _ in specs:
        cols = {"k": np.arange(1, kmax + 1)}
        if "MFM_qK" in pmf_d and "MFM" in pmf_d:
            cols["MFM_qK"] = _pad_pmf(pmf_d["MFM_qK"], kmax)
            cols["MFM_qKp"] = _pad_pmf(pmf_d["MFM"], kmax)
        for vkey in ("MFM_tied", "MFM_untied"):
            if f"{vkey}_qK" in pmf_d and vkey in pmf_d:
                cols[f"{vkey}_qK"] = _pad_pmf(pmf_d[f"{vkey}_qK"], kmax)
                cols[f"{vkey}_qKp"] = _pad_pmf(pmf_d[vkey], kmax)
        if "TS_pK" in pmf_d:
            cols["TS_pK"] = _pad_pmf(pmf_d["TS_pK"], kmax)
        if "TS" in pmf_d:
            cols["TS_pKp"] = _pad_pmf(pmf_d["TS"], kmax)
        _write_dat_and_csv(pd.DataFrame(cols), data_dir, f"post_K_Kplus_{stem}")

    n_cols = len(specs)
    varw = "28cm" if n_cols >= 4 else "22cm"
    panel_w = "4.6cm" if n_cols >= 4 else "5.4cm"
    hsep = "0.75cm" if n_cols >= 4 else "0.95cm"
    bw = ("3.6pt" if n_cols >= 4 else "3.8pt") if (any_ts or use_variants) else ("4.8pt" if n_cols >= 4 else "5.2pt")

    gp_preamble = LATEX_PREAMBLE.replace(
        r"\documentclass[varwidth]{standalone}",
        rf"\documentclass[varwidth={varw},border=2pt]{{standalone}}",
    ).replace(
        r"\pgfplotsset{compat=1.18}",
        r"\pgfplotsset{compat=1.18}" + "\n" + r"\usepgfplotslibrary{groupplots}",
    )

    top_panels, bot_panels = [], []
    tags_top = [f"({chr(ord('a') + i)})" for i in range(n_cols)]
    tags_bot = [f"({chr(ord('a') + n_cols + i)})" for i in range(n_cols)]

    for j, (stem, title_s, kt, pmf_d, kmax, xticks) in enumerate(specs):
        dat = f"Data/post_K_Kplus_{stem}.dat"
        sp_has_ts = ("TS_pK" in pmf_d and "TS" in pmf_d)
        k_plots = []
        kp_plots = []
        leg_items = []
        if "MFM_tied_qK" in pmf_d and "MFM_tied" in pmf_d:
            k_plots.append(rf"\addplot [draw=red, fill=red!65, line width=0.65pt] table [x=k, y expr=\thisrow{{MFM_tied_qK}}] {{{dat}}};")
            kp_plots.append(rf"\addplot [draw=red, fill=red!65, line width=0.65pt] table [x=k, y expr=\thisrow{{MFM_tied_qKp}}] {{{dat}}};")
            leg_items.append(r"\footnotesize MFM-CAVI (tied)")
        if "MFM_untied_qK" in pmf_d and "MFM_untied" in pmf_d:
            k_plots.append(rf"\addplot [draw=teal!85!black, fill=teal!45, line width=0.65pt] table [x=k, y expr=\thisrow{{MFM_untied_qK}}] {{{dat}}};")
            kp_plots.append(rf"\addplot [draw=teal!85!black, fill=teal!45, line width=0.65pt] table [x=k, y expr=\thisrow{{MFM_untied_qKp}}] {{{dat}}};")
            leg_items.append(r"\footnotesize MFM-CAVI (untied)")
        if not k_plots and "MFM_qK" in pmf_d and "MFM" in pmf_d:
            k_plots.append(rf"\addplot [draw=red, fill=red!65, line width=0.65pt] table [x=k, y expr=\thisrow{{MFM_qK}}] {{{dat}}};")
            kp_plots.append(rf"\addplot [draw=red, fill=red!65, line width=0.65pt] table [x=k, y expr=\thisrow{{MFM_qKp}}] {{{dat}}};")
            leg_items.append(r"\footnotesize MFM-CAVI")
        if sp_has_ts:
            k_plots.append(rf"\addplot [draw=orange!90!black, fill=orange!45, line width=0.6pt] table [x=k, y expr=\thisrow{{TS_pK}}] {{{dat}}};")
            kp_plots.append(rf"\addplot [draw=orange!90!black, fill=orange!45, line width=0.6pt] table [x=k, y expr=\thisrow{{TS_pKp}}] {{{dat}}};")
            leg_items.append(r"\footnotesize TS (R)")

        k_plots_str = "\n\t\t\t".join(k_plots)
        kp_plots_str = "\n\t\t\t".join(kp_plots)
        yl_top = "\n\t\t\tylabel={Posterior pmf of $K$}," if j == 0 else ""
        yl_bot = "\n\t\t\tylabel={Posterior pmf of $K_+$}," if j == 0 else ""
        if j == leg_col_idx:
            leg_cols = len(leg_items)
            leg_opt = (
                "\n\t\t\tlegend to name=postK_cavi_leg,"
                f"\n\t\t\tlegend style={{legend columns={leg_cols}, /tikz/every even column/.append style={{column sep=6pt}}, align=left, font=\\scriptsize}},"
            )
            leg_top = "\n\t\t\t\\legend{" + ", ".join(leg_items) + "};"
        else:
            leg_opt = ""
            leg_top = ""
        top_panels.append(rf"""		\nextgroupplot[
			title={{{tags_top[j]} {title_s}}},
			xmin=0.4, xmax={kmax + 0.6:.1f},
			ymax=1.08,
			xtick={{{xticks}}},
			xlabel={{$K$}},{yl_top}{leg_opt}
			]
			{k_plots_str}
			\draw [dotted, black, line width=0.85pt] (axis cs:{kt}, 0) -- (axis cs:{kt}, 1.08);{leg_top}""")

        bot_panels.append(rf"""		\nextgroupplot[
			title={{{tags_bot[j]} {title_s}}},
			xmin=0.4, xmax={kmax + 0.6:.1f},
			ymax=1.08,
			xtick={{{xticks}}},
			xlabel={{$K_+$}},{yl_bot}
			]
			{kp_plots_str}
			\draw [dotted, black, line width=0.85pt] (axis cs:{kt}, 0) -- (axis cs:{kt}, 1.08);""")

    body = rf"""\scalebox{{1}}{{
\begin{{tikzpicture}}
	\begin{{groupplot}}[
		group style={{
			group name=gp,
			group size={n_cols} by 2,
			horizontal sep={hsep},
			vertical sep=1.45cm,
		}},
		ybar,
		/pgf/bar width={bw},
		height=4.3cm,
		width={panel_w},
		ymin=0,
		tick label style={{font=\footnotesize}},
		title style={{font=\small, yshift=-0.1cm}},
		xlabel style={{font=\small, yshift=0.05cm}},
		ylabel style={{font=\small, yshift=-0.15cm}},
		legend cell align={{left}},
		]
		% ==================== TOP ROW: POSTERIOR OF K ====================
{chr(10).join(top_panels)}

		% ==================== BOTTOM ROW: POSTERIOR OF K_+ ====================
{chr(10).join(bot_panels)}
	\end{{groupplot}}
	\node[anchor=south] at ($(gp c1r1.north west)!0.5!(gp c{n_cols}r1.north east) + (0, 0.55cm)$) {{\pgfplotslegendfromname{{postK_cavi_leg}}}};
\end{{tikzpicture}}
}}"""
    (out_dir / "fig_post_K_Kplus_MFM_vs_TS.tex").write_text(gp_preamble + body + "\n\\end{document}\n", encoding="utf-8")



