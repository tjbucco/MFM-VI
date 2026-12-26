"""LaTeX / pgfplots figure and summary table exporters for SVI benchmarks."""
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

METHODS = ("MFM", "DP", "SFM01", "SFM1", "FMELBO")
ALL_METHODS = ("MFM", "MFM_untied", "MFM_tied", "DP", "SFM01", "SFM1", "FMELBO")
METHOD_SPECS = {
    "MFM": dict(
        legend=r"\textcolor{red}{\textbf{MFM-SVI (proposed)}}",
        summary_legend=r"\textcolor{red}{\textbf{MFM-SVI (proposed)}}",
        post_legend=r"MFM-SVI",
        line_style="solid, mark=*, mark size=1.6pt, red, line width=1.1pt, mark options={solid}",
        trace_style="solid, mark=none, red, line width=1.1pt",
        bar_style="draw=red, fill=red!65, line width=0.8pt",
    ),
    "MFM_untied": dict(
        legend=r"\textcolor{red}{\textbf{MFM-SVI}}",
        summary_legend=r"\textcolor{red}{\textbf{MFM-SVI}}",
        post_legend=r"MFM-SVI",
        line_style="solid, mark=*, mark size=1.6pt, red, line width=1.1pt, mark options={solid}",
        trace_style="solid, mark=none, red, line width=1.1pt",
        bar_style="draw=red, fill=red!65, line width=0.8pt",
    ),
    "MFM_tied": dict(
        legend=r"\textcolor{teal!85!black}{\textbf{sMFM-SVI}}",
        summary_legend=r"\textcolor{teal!85!black}{\textbf{sMFM-SVI}}",
        post_legend=r"sMFM-SVI",
        line_style="dashed, mark=pentagon*, mark size=1.6pt, teal!85!black, line width=1.0pt, mark options={solid}",
        trace_style="dashed, mark=none, teal!85!black, line width=1.0pt",
        bar_style="draw=teal!85!black, fill=teal!45, line width=0.8pt",
    ),
    "DP": dict(
        legend=r"DP-SVI",
        summary_legend=r"DP-SVI",
        line_style="solid, mark=o, mark size=1.5pt, blue, line width=0.7pt, mark options={solid}",
        trace_style="solid, mark=none, blue, line width=0.8pt",
        bar_style="draw=blue, fill=blue!45",
    ),
    "SFM01": dict(
        legend=r"SFM-SVI ($e_0=0.01$)",
        summary_legend=r"SFM-SVI",
        line_style="solid, mark=square, mark size=1.5pt, olive, line width=0.7pt, mark options={solid}",
        trace_style="solid, mark=none, olive, line width=0.8pt",
        bar_style="draw=olive, fill=olive!45",
    ),
    "SFM1": dict(
        legend=r"SFM-SVI ($e_0=1.0$)",
        summary_legend=r"SFM-SVI ($e_0=1.0$)",
        line_style="densely dashed, mark=triangle, mark size=1.6pt, black!65, line width=0.7pt, mark options={solid}",
        trace_style="densely dashed, mark=none, black!65, line width=0.8pt",
        bar_style="draw=black!70, fill=black!25",
    ),
    "FMELBO": dict(
        legend=r"FM-ELBO-Dyn-SVI",
        summary_legend=r"FM-ELBO-Dyn-SVI",
        line_style="solid, mark=diamond*, mark size=1.6pt, violet!85!black, line width=0.8pt, mark options={solid}",
        bar_style="draw=violet!85!black, fill=violet!40",
    ),
}
ALL_BENCHMARKS = (
    "cifar10",
    "pendigits",
    "dbpedia14",
    "ng20",
    "cifar10_vmf",
    "dbpedia14_vmf",
    "zhengmix8eq",
)
SUITES = {
    "new": ["cifar10_vmf", "pendigits", "dbpedia14_vmf", "zhengmix8eq"],
    "old": ["cifar10", "pendigits", "dbpedia14"],
    "paper": ["cifar10", "pendigits", "dbpedia14", "ng20"],
    "vmf": ["cifar10_vmf", "dbpedia14_vmf"],
    "sc": ["zhengmix8eq"],
    "all": ["cifar10", "cifar10_vmf", "dbpedia14", "dbpedia14_vmf", "pendigits", "ng20", "zhengmix8eq"],
}

# =====================================================================
# Data export + LaTeX / pgfplots generation
# =====================================================================
LATEX_PREAMBLE = r"""\documentclass[border=2pt]{standalone}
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


def _write_tex(path: Path, body: str):
    path.write_text(LATEX_PREAMBLE + body + "\n\\end{document}\n", encoding="utf-8")


def _export_bench_seed_figs(out_dir: Path, data_dir: Path, stem: str, title_prefix: str,
                            df: pd.DataFrame, K_true: int, kp_ymax: int, ari_ymin: float, ari_ymax: float):
    _write_dat_and_csv(df, data_dir, f"{stem}_seeds")
    n_s = len(df)
    xticks = ", ".join(str(i) for i in range(1, n_s + 1))
    active = [m for m in ALL_METHODS if f"{m}_Kplus" in df.columns and bool(df[f"{m}_Kplus"].notna().any())]

    kp_cols = [f"{m}_Kplus" for m in active if f"{m}_Kplus" in df.columns]
    if kp_cols:
        kp_vals = df[kp_cols].to_numpy(float)
        if np.isfinite(kp_vals).any():
            kp_ymax = max(kp_ymax, int(np.ceil(np.nanmax(kp_vals))) + 2)
    ari_cols = [f"{m}_ARI" for m in active if f"{m}_ARI" in df.columns]
    if ari_cols:
        ari_vals = df[ari_cols].to_numpy(float)
        if np.isfinite(ari_vals).any():
            ari_ymax = min(1.0, max(ari_ymax, round(float(np.nanmax(ari_vals)) + 0.05, 2)))
            ari_ymin = max(0.0, min(ari_ymin, round(float(np.nanmin(ari_vals)) - 0.05, 2)))

    kp_plots = "\n".join(
        f"\t\t\\addplot [{METHOD_SPECS[m]['line_style']}] table [x=trial, y expr=\\thisrow{{{m}_Kplus}}] {{Data/{stem}_seeds.dat}};"
        for m in active
    )
    ari_plots = "\n".join(
        f"\t\t\\addplot [{METHOD_SPECS[m]['line_style']}] table [x=trial, y expr=\\thisrow{{{m}_ARI}}] {{Data/{stem}_seeds.dat}};"
        for m in active
    )
    leg_lines = "\n".join(f"\t\t\t\\footnotesize {METHOD_SPECS[m]['legend']}," for m in active)

    _write_tex(out_dir / f"fig_{stem}_kplus.tex", rf"""\scalebox{{1}}{{
\begin{{tikzpicture}}
	\begin{{axis}}[
		ymin = 0,
		ymax = {kp_ymax},
		height = 5.9cm,
		width = 8.3cm,
		xmin = 1,
		xmax = {n_s},
		xtick = {{{xticks}}},
		legend cell align={{left}},
		xlabel={{\normalsize Seed}},
		ylabel style={{yshift=-0.25cm}},
		ylabel={{\normalsize Held-out $\mathbb{{E}}[K_+]$}},
		legend style={{at={{(1.52,0.72)}}, legend columns=1, anchor=east, align=left}},
		]
{kp_plots}
		\addplot [dotted, black, line width=0.8pt] table [x=trial, y expr=\thisrow{{K_true}}] {{Data/{stem}_seeds.dat}};
		\legend{{
{leg_lines}
			\footnotesize True $K={K_true}$,
		}};
	\end{{axis}}
\end{{tikzpicture}}
}}""")

    _write_tex(out_dir / f"fig_{stem}_ari.tex", rf"""\scalebox{{1}}{{
\begin{{tikzpicture}}
	\begin{{axis}}[
		ymin = {ari_ymin:.2f},
		ymax = {ari_ymax:.2f},
		height = 5.9cm,
		width = 8.3cm,
		xmin = 1,
		xmax = {n_s},
		xtick = {{{xticks}}},
		legend cell align={{left}},
		xlabel={{\normalsize Seed}},
		ylabel style={{yshift=-0.25cm}},
		ylabel={{\normalsize Held-out ARI ({title_prefix})}},
		legend style={{at={{(1.52,0.72)}}, legend columns=1, anchor=east, align=left}},
		]
{ari_plots}
		\legend{{
{leg_lines}
		}};
	\end{{axis}}
\end{{tikzpicture}}
}}""")


def _summarize_bench(idx: int, name: str, K_true: int, df: pd.DataFrame, active_methods=None):
    methods = list(METHODS) if active_methods is None else list(active_methods)
    row = dict(idx=idx, benchmark=name, K_true=K_true)
    for m in methods:
        col_kp = f"{m}_Kplus"
        if col_kp not in df.columns or not df[col_kp].notna().any():
            for suf in ("Kplus", "Kplus_sd", "MAE", "ratio", "ratio_sd",
                        "ARI", "ARI_sd", "AMI", "AMI_sd", "NMI", "NMI_sd",
                        "PLL", "PLL_sd", "exact", "time", "time_sd"):
                row[f"{m}_{suf}"] = float("nan")
            continue
        kp = df[col_kp].to_numpy(float)
        ar = df[f"{m}_ARI"].to_numpy(float)
        am = df[f"{m}_AMI"].to_numpy(float) if f"{m}_AMI" in df.columns else np.full_like(ar, float("nan"))
        nm = df[f"{m}_NMI"].to_numpy(float) if f"{m}_NMI" in df.columns else np.full_like(ar, float("nan"))
        pl = df[f"{m}_PLL"].to_numpy(float) if f"{m}_PLL" in df.columns else np.full_like(ar, float("nan"))
        ex = df[f"{m}_exact"].to_numpy(float)
        tm = df[f"{m}_time"].to_numpy(float) if f"{m}_time" in df.columns else np.full_like(ar, float("nan"))
        row[f"{m}_Kplus"] = float(np.nanmean(kp))
        row[f"{m}_Kplus_sd"] = float(np.nanstd(kp))
        row[f"{m}_MAE"] = float(np.nanmean(np.abs(kp - K_true)))
        row[f"{m}_ratio"] = float(np.nanmean(kp) / K_true)
        row[f"{m}_ratio_sd"] = float(np.nanstd(kp) / K_true)
        row[f"{m}_ARI"] = float(np.nanmean(ar))
        row[f"{m}_ARI_sd"] = float(np.nanstd(ar))
        row[f"{m}_AMI"] = float(np.nanmean(am))
        row[f"{m}_AMI_sd"] = float(np.nanstd(am))
        row[f"{m}_NMI"] = float(np.nanmean(nm))
        row[f"{m}_NMI_sd"] = float(np.nanstd(nm))
        row[f"{m}_PLL"] = float(np.nanmean(pl)) if np.isfinite(pl).any() else float("nan")
        row[f"{m}_PLL_sd"] = float(np.nanstd(pl)) if np.isfinite(pl).any() else float("nan")
        row[f"{m}_exact"] = float(np.nanmean(ex))
        row[f"{m}_time"] = float(np.nanmean(tm))
        row[f"{m}_time_sd"] = float(np.nanstd(tm))
    return row


def _write_summary_table(path: Path, df_sum: pd.DataFrame, active_methods=None):
    methods = list(ALL_METHODS) if active_methods is None else list(active_methods)
    lines = [
        "% Auto-generated by run_all_svi_benchmarks.py",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Benchmark ($K_{\mathrm{true}}$) & Method & $\mathbb{E}[K_+]$ & $\mathrm{MAE}(K_+)$ & Exact (\%) & ARI & AMI & Time (s) \\",
        r"\midrule",
    ]
    labels = [(m, METHOD_SPECS[m]["legend"]) for m in methods if m in METHOD_SPECS]
    for r_idx, r in df_sum.iterrows():
        bname = f"{r['benchmark']} ($K={int(r['K_true'])}$)"
        avail = [(m, lab) for m, lab in labels if f"{m}_Kplus" in r and not pd.isna(r[f"{m}_Kplus"])]
        if not avail:
            continue
        best_mae = min(r[f"{m}_MAE"] for m, _ in avail)
        best_ari = max(r[f"{m}_ARI"] for m, _ in avail)
        best_ami = max(r[f"{m}_AMI"] for m, _ in avail)
        for j, (m, lab) in enumerate(avail):
            col0 = bname if j == 0 else ""
            kp_s = f"${r[f'{m}_Kplus']:.2f} \\pm {r[f'{m}_Kplus_sd']:.2f}$"
            mae_s = f"${r[f'{m}_MAE']:.2f}$"
            if abs(r[f"{m}_MAE"] - best_mae) < 1e-9:
                mae_s = f"$\\mathbf{{{r[f'{m}_MAE']:.2f}}}$"
            ex_s = f"{100.0 * r[f'{m}_exact']:.0f}\\%"
            ari_s = f"${r[f'{m}_ARI']:.3f} \\pm {r[f'{m}_ARI_sd']:.3f}$"
            if abs(r[f"{m}_ARI"] - best_ari) < 1e-9:
                ari_s = f"$\\mathbf{{{r[f'{m}_ARI']:.3f}}} \\boldsymbol{{\\pm}} \\mathbf{{{r[f'{m}_ARI_sd']:.3f}}}$"
            ami_s = f"${r[f'{m}_AMI']:.3f}$"
            if abs(r[f"{m}_AMI"] - best_ami) < 1e-9:
                ami_s = f"$\\mathbf{{{r[f'{m}_AMI']:.3f}}}$"
            tm_s = f"${r[f'{m}_time']:.1f}$"
            lines.append(f"{col0} & {lab} & {kp_s} & {mae_s} & {ex_s} & {ari_s} & {ami_s} & {tm_s} \\\\")
        if r_idx < len(df_sum) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_all_artifacts(archive: dict, out_dir: Path, selected_benchmarks=None):
    data_dir = out_dir / "Data"
    data_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    idx = 0

    sel = list(ALL_BENCHMARKS) if selected_benchmarks is None else list(selected_benchmarks)
    both_cifar = ("cifar10" in sel and "cifar10" in archive) and ("cifar10_vmf" in sel and "cifar10_vmf" in archive)
    both_dbpedia = ("dbpedia14" in sel and "dbpedia14" in archive) and ("dbpedia14_vmf" in sel and "dbpedia14_vmf" in archive)

    cifar_lbl = "CIFAR-10 (PCA16)" if both_cifar else "CIFAR-10"
    dbpedia_lbl = "DBPedia-14 (PCA20)" if both_dbpedia else "DBPedia-14"
    cifar_vmf_lbl = "CIFAR-10 (vMF768)" if both_cifar else "CIFAR-10-vMF"
    dbpedia_vmf_lbl = "DBPedia-14 (vMF768)" if both_dbpedia else "DBPedia-14-vMF"

    bench_specs = {
        "cifar10": (cifar_lbl, "cifar10", 10, 32, 0.45, 0.88),
        "pendigits": ("Pendigits", "pendigits", 10, 36, 0.30, 0.76),
        "dbpedia14": (dbpedia_lbl, "dbpedia14", 14, 52, 0.35, 0.74),
        "ng20": ("20NG", "ng20", 20, 62, 0.00, 0.35),
        "cifar10_vmf": (cifar_vmf_lbl, "cifar10_vmf", 10, 32, 0.30, 0.95),
        "dbpedia14_vmf": (dbpedia_vmf_lbl, "dbpedia14_vmf", 14, 52, 0.15, 0.70),
        "zhengmix8eq": ("Zhengmix8eq", "zhengmix8eq", 8, 26, 0.20, 0.85),
    }

    all_cols = set()
    for bkey in sel:
        if bkey in archive and archive[bkey].get("rows"):
            all_cols.update(archive[bkey]["rows"][0].keys())
    if "MFM_tied_Kplus" in all_cols or "MFM_untied_Kplus" in all_cols:
        active_methods = [m for m in ALL_METHODS if f"{m}_Kplus" in all_cols]
    else:
        active_methods = list(METHODS)

    exported_keys = []
    elbo_panels = []
    for bkey in sel:
        if bkey not in archive or bkey not in bench_specs:
            continue
        exported_keys.append(bkey)
        label, stem, k_true, kp_ymax, ari_ymin, ari_ymax = bench_specs[bkey]
        idx += 1
        df = pd.DataFrame(archive[bkey]["rows"]).rename(columns={"seed_idx": "trial"})
        _export_bench_seed_figs(out_dir, data_dir, stem, label, df, k_true, kp_ymax, ari_ymin, ari_ymax)
        ehs = archive[bkey].get("elbo_histories")
        if ehs:
            df_elbo = _aggregate_elbo_traces(ehs, active_methods)
            if not df_elbo.empty:
                elbo_stem = f"{stem}_elbo"
                _write_dat_and_csv(df_elbo, data_dir, elbo_stem)
                dat_rel = f"Data/{elbo_stem}.dat"
                if write_elbo_trace_tex(
                    out_dir / f"fig_{elbo_stem}.tex",
                    dat_rel,
                    df_elbo,
                    active_methods,
                    METHOD_SPECS,
                    LATEX_PREAMBLE,
                ):
                    elbo_panels.append(
                        dict(
                            stem=elbo_stem,
                            title=f"{label} ($K_{{\\mathrm{{true}}}}={k_true}$)",
                            dat_rel=dat_rel,
                            df_elbo=df_elbo,
                            method_keys=active_methods,
                        )
                    )
        mq = archive[bkey].get("mean_qK", {})
        mqp = archive[bkey].get("mean_qKp", {})
        mfm_q_keys = [mk for mk in ("MFM", "MFM_untied", "MFM_tied") if mk in mq and mq[mk] is not None]
        if mfm_q_keys:
            T_b = len(mq[mfm_q_keys[0]])
            qk_cols = {"k": np.arange(1, T_b + 1)}
            for mk in mfm_q_keys:
                col_name = "qK_mean" if mk == "MFM" else f"{mk}_qK"
                qk_cols[col_name] = mq[mk]
                stem_pre = "mfm" if mk == "MFM" else mk.lower()
                _write_dat_and_csv(
                    pd.DataFrame({"k": np.arange(1, T_b + 1), "qK_mean": mq[mk]}),
                    data_dir,
                    f"{stem_pre}_qK_{stem}",
                )
                if mk in mqp and mqp[mk] is not None:
                    _write_dat_and_csv(
                        pd.DataFrame({"k": np.arange(1, T_b + 1), "qKp_mean": _pad_pmf(mqp[mk], T_b)}),
                        data_dir,
                        f"{stem_pre}_qKp_{stem}",
                    )
            if "FMELBO" in mq or "MFM" in mfm_q_keys:
                qk_cols["FMELBO_qK"] = mq.get("FMELBO", [0.0] * T_b)
            _write_dat_and_csv(pd.DataFrame(qk_cols), data_dir, f"{stem}_qK")
        summary_rows.append(_summarize_bench(idx, label, k_true, df, active_methods=active_methods))

    # --- Cross-Benchmark Summary .dat / .csv / Figures / LaTeX Table ---
    if summary_rows:
        df_sum = pd.DataFrame(summary_rows)
        _write_dat_and_csv(df_sum, data_dir, "svi_summary")

        has_any_fm = ("FMELBO_Kplus" in df_sum.columns) and bool(df_sum["FMELBO_Kplus"].notna().any())
        xt = ", ".join(str(int(v)) for v in df_sum["idx"])
        n_b = len(df_sum)
        if n_b >= 5:
            two_line_map = {
                "cifar10": r"{CIFAR-10\\(PCA16)}",
                "cifar10_vmf": r"{CIFAR-10\\(vMF768)}",
                "dbpedia14": r"{DBPedia\\(PCA20)}",
                "dbpedia14_vmf": r"{DBPedia\\(vMF768)}",
                "pendigits": r"{Pendigits\\(PCA10)}",
                "ng20": r"{20NG\\(Mult.)}",
                "zhengmix8eq": r"{Zhengmix8eq\\(scRNA)}",
            }
            xt_labs = ", ".join(two_line_map[k] for k in exported_keys)
            xtick_style = "\n\t\txticklabel style={align=center, font=\\scriptsize},"
            enlarge_x = 0.12
            fig_w = 9.60
            fig_h = 5.40
            bar_w = 4.2
        else:
            short_label_map = {
                "cifar10": "CIFAR-10",
                "cifar10_vmf": "CIFAR-10 (vMF768)" if both_cifar else "CIFAR-10",
                "pendigits": "Pendigits",
                "dbpedia14": "DBPedia-14",
                "dbpedia14_vmf": "DBPedia-14 (vMF768)" if both_dbpedia else "DBPedia-14",
                "ng20": "20NG",
                "zhengmix8eq": "PBMC-8",
            }
            xt_labs = ", ".join(short_label_map[k] for k in exported_keys)
            xtick_style = ""
            enlarge_x = 0.24
            fig_w = 7.0 + max(0, n_b - 3) * 3.25
            fig_h = 5.30
            bar_w = 5.8 if has_any_fm else 6.5

        bar_methods = [
            m for m in active_methods
            if f"{m}_ratio" in df_sum.columns and bool(df_sum[f"{m}_ratio"].notna().any())
        ]

        ratio_vals = []
        for m in bar_methods:
            ratio_vals.append(float(np.nanmax((df_sum[f"{m}_ratio"] + df_sum[f"{m}_ratio_sd"]).to_numpy(float))))
        max_ratio = max(ratio_vals) if ratio_vals else 1.5
        ymax_ratio = max(3.60, round(max_ratio + 0.25, 2))

        ari_vals = []
        for m in bar_methods:
            if f"{m}_ARI" in df_sum.columns and df_sum[f"{m}_ARI"].notna().any():
                ari_vals.append(float(np.nanmin((df_sum[f"{m}_ARI"] - df_sum[f"{m}_ARI_sd"]).to_numpy(float))))
        min_ari = min(ari_vals) if ari_vals else 0.0
        ari_ymin = 0.00 if min_ari < 0.25 else 0.25

        ratio_plots = "\n".join(
            f"\t\t{'%' if m == 'SFM1' else ''}\\addplot [{METHOD_SPECS[m]['bar_style']}, error bars/.cd, y dir=both, y explicit] "
            f"table [x=idx, y expr=\\thisrow{{{m}_ratio}}, y error={m}_ratio_sd] {{Data/svi_summary.dat}};"
            for m in bar_methods
        )
        ari_plots = "\n".join(
            f"\t\t{'%' if m == 'SFM1' else ''}\\addplot [{METHOD_SPECS[m]['bar_style']}, error bars/.cd, y dir=both, y explicit] "
            f"table [x=idx, y expr=\\thisrow{{{m}_ARI}}, y error={m}_ARI_sd] {{Data/svi_summary.dat}};"
            for m in bar_methods
        )
        leg_entries = "\n".join(
            f"\t\t{'%' if m == 'SFM1' else ''}\\addlegendimage{{ybar, {METHOD_SPECS[m]['bar_style']}}}\n"
            f"\t\t{'%' if m == 'SFM1' else ''}\\addlegendentry{{\\footnotesize {METHOD_SPECS[m]['summary_legend']}}}"
            for m in bar_methods
        )

        # Summary Figure A: Normalized E[K+] / K_true grouped bars
        _write_tex(out_dir / "fig_summary_kplus_ratio.tex", rf"""\scalebox{{1}}{{
\begin{{tikzpicture}}
	\begin{{axis}}[
		ybar,
		bar width = {bar_w:.1f}pt,
		ymin = 0,
		ymax = {ymax_ratio:.2f},
		height = {fig_h:.2f}cm,
		width = {fig_w:.2f}cm,
		enlarge x limits = {enlarge_x:.2f},
		xtick pos = left,
		xtick = {{{xt}}},
		xticklabels = {{{xt_labs}}},{xtick_style}
		ylabel style={{yshift=-0.10cm}},
		ylabel={{\normalsize $\mathbb{{E}}[K_+] / K_{{\mathrm{{true}}}}$}},
		]
{ratio_plots}
		\draw [dotted, black, line width=0.9pt] (axis cs:0.4,1) -- (axis cs:{len(df_sum) + 0.6},1);
	\end{{axis}}
\end{{tikzpicture}}
}}""")

        # Summary Figure B: ARI grouped bars
        _write_tex(out_dir / "fig_summary_ari.tex", rf"""\scalebox{{1}}{{
\begin{{tikzpicture}}
	\begin{{axis}}[
		ybar,
		bar width = {bar_w:.1f}pt,
		ymin = {ari_ymin:.2f},
		ymax = 1.02,
		height = {fig_h:.2f}cm,
		width = {fig_w:.2f}cm,
		enlarge x limits = {enlarge_x:.2f},
		xtick pos = left,
		xtick = {{{xt}}},
		xticklabels = {{{xt_labs}}},{xtick_style}
		ylabel style={{yshift=-0.11cm}},
		ylabel={{\normalsize Mean ARI}},
		]
{ari_plots}
	\end{{axis}}
\end{{tikzpicture}}
}}""")

        # Summary Figure C: Shared legend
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
			legend columns=2,
			/tikz/every even column/.append style={{column sep=6pt}},
		}},
		]
{leg_entries}
	\end{{axis}}
\end{{tikzpicture}}""")

        _write_post_K_Kplus_MFM_tex(archive, out_dir, data_dir, exported_keys, bench_specs)
        _write_summary_table(out_dir / "table_svi_summary.tex", df_sum, active_methods=active_methods)

    if elbo_panels:
        write_elbo_groupplot_tex(
            out_dir / "fig_elbo_traces.tex",
            elbo_panels,
            METHOD_SPECS,
            LATEX_PREAMBLE,
            legend_name="elbo_svi_leg",
        )


def _svi_pmf_axis_params(qK: np.ndarray, qKp: np.ndarray | None, k_true: int, T_b: int):
    comb = np.maximum(qK, qKp) if qKp is not None else qK
    nz = np.where(comb > 0.002)[0] + 1
    k_lo = min(k_true, int(nz.min())) if nz.size else max(1, k_true - 3)
    k_hi = max(k_true, int(nz.max())) if nz.size else min(T_b, k_true + 6)
    xmin_k = max(1, k_lo - 2)
    xmax_k = min(T_b, k_hi + 2)
    if xmax_k - xmin_k < 8:
        pad = 8 - (xmax_k - xmin_k)
        left = min(xmin_k - 1, pad // 2)
        xmin_k -= left
        xmax_k = min(T_b, xmax_k + (pad - left))
    span = xmax_k - xmin_k
    step = 1 if span <= 6 else (2 if span <= 14 else (4 if span <= 28 else (5 if span <= 35 else 10)))
    first_tick = ((xmin_k + step - 1) // step) * step
    if first_tick > xmax_k:
        first_tick = xmin_k
    ticks = list(range(first_tick, xmax_k + 1, step))
    if not ticks:
        ticks = [xmin_k, xmax_k]
    xticks_str = ", ".join(str(t) for t in ticks)
    max_p = float(comb.max()) if comb.size else 0.5
    ymax_val = min(1.08, max(0.25, float(np.ceil(max_p * 1.18 * 20.0) / 20.0)))
    bw_pt = max(1.8, min(5.5, 85.0 / max(1, span + 1)))
    return xmin_k - 0.6, xmax_k + 0.6, ymax_val, xticks_str, bw_pt


def _write_post_K_Kplus_MFM_tex(archive: dict, out_dir: Path, data_dir: Path,
                                exported_keys: list[str], bench_specs: dict):
    """Export standalone pgfplots figure of MFM-SVI posterior PMFs for K (top) and K_+ (bottom)."""
    specs = []
    for bkey in exported_keys:
        entry = archive.get(bkey, {})
        mq = entry.get("mean_qK", {})
        mfm_keys = [mk for mk in ("MFM", "MFM_untied", "MFM_tied") if mk in mq and mq[mk] is not None]
        if not mfm_keys:
            continue
        label, stem, k_true, _, _, _ = bench_specs[bkey]
        T_b = len(mq[mfm_keys[0]])
        mqp = entry.get("mean_qKp", {})

        df_cols = {"k": np.arange(1, T_b + 1)}
        comb_qK = np.zeros(T_b, dtype=float)
        comb_qKp = None
        has_qkp = False
        for mk in mfm_keys:
            qK_arr = np.asarray(mq[mk], dtype=float)
            df_cols[f"{mk}_qK"] = qK_arr
            comb_qK = np.maximum(comb_qK, qK_arr)
            if mk in mqp and mqp[mk] is not None:
                has_qkp = True
                qKp_arr = _pad_pmf(mqp[mk], T_b)
                df_cols[f"{mk}_qKp"] = qKp_arr
                comb_qKp = qKp_arr if comb_qKp is None else np.maximum(comb_qKp, qKp_arr)
        if "FMELBO" in mq and mq["FMELBO"] is not None:
            df_cols["FMELBO_qK"] = _pad_pmf(mq["FMELBO"], T_b)
        if "FMELBO" in mqp and mqp["FMELBO"] is not None:
            df_cols["FMELBO_qKp"] = _pad_pmf(mqp["FMELBO"], T_b)
        _write_dat_and_csv(pd.DataFrame(df_cols), data_dir, f"post_K_Kplus_{stem}")

        xmin_v, xmax_v, ymax_v, xticks_s, bw_pt = _svi_pmf_axis_params(comb_qK, comb_qKp, k_true, T_b)
        if len(mfm_keys) > 1:
            bw_pt = max(1.4, round(bw_pt * 0.72, 1))
        specs.append(dict(
            stem=stem,
            title=f"{label} ($K_{{\\mathrm{{true}}}}={k_true}$)",
            k_true=k_true,
            mfm_keys=mfm_keys,
            mqp=mqp,
            has_qkp=has_qkp,
            xmin=xmin_v,
            xmax=xmax_v,
            ymax=ymax_v,
            xticks=xticks_s,
            bw_pt=bw_pt,
        ))

    if not specs:
        return

    any_qkp = any(sp["has_qkp"] for sp in specs)
    n = len(specs)
    n_cols = n if n <= 4 else min(4, (n + 1) // 2)
    chunks = [specs[i:i + n_cols] for i in range(0, n, n_cols)]
    n_rows = len(chunks) * (2 if any_qkp else 1)

    varw = "28cm" if n_cols >= 4 else "22cm"
    panel_w = "4.6cm" if n_cols >= 4 else "5.4cm"
    hsep = "0.75cm" if n_cols >= 4 else "0.95cm"

    gp_preamble = LATEX_PREAMBLE.replace(
        r"\documentclass[border=2pt]{standalone}",
        rf"\documentclass[varwidth={varw},border=2pt]{{standalone}}",
    ).replace(
        r"\pgfplotsset{compat=1.18}",
        r"\pgfplotsset{compat=1.18}" + "\n" + r"\usepgfplotslibrary{groupplots}",
    )

    bar_styles = {
        "MFM": "draw=red, fill=red!65, line width=0.65pt",
        "MFM_untied": "draw=red, fill=red!65, line width=0.65pt",
        "MFM_tied": "draw=teal!85!black, fill=teal!45, line width=0.65pt",
    }

    all_blocks = []
    tag_idx = 0
    for c_idx, chunk in enumerate(chunks):
        m = len(chunk)
        top_panels = []
        bot_panels = []
        for j in range(n_cols):
            if j >= m:
                top_panels.append("\t\t\\nextgroupplot[group/empty plot]")
                if any_qkp:
                    bot_panels.append("\t\t\\nextgroupplot[group/empty plot]")
                continue
            sp = chunk[j]
            dat = f"Data/post_K_Kplus_{sp['stem']}.dat"
            t_top = f"({chr(ord('a') + tag_idx + j)})"
            yl_top = "\n\t\t\tylabel={Posterior pmf of $K$}," if j == 0 else ""
            k_plots = "\n\t\t\t".join(
                rf"\addplot [{bar_styles[mk]}] table [x=k, y expr=\thisrow{{{mk}_qK}}] {{{dat}}};"
                for mk in sp["mfm_keys"]
            )
            if c_idx == 0 and j == 0:
                leg_items = ", ".join(rf"\footnotesize {METHOD_SPECS[mk]['post_legend']}" for mk in sp["mfm_keys"])
                leg_cols = len(sp["mfm_keys"])
                leg_opt = (
                    "\n\t\t\tlegend to name=postK_svi_leg,"
                    f"\n\t\t\tlegend style={{legend columns={leg_cols}, /tikz/every even column/.append style={{column sep=6pt}}, align=left, font=\\scriptsize}},"
                )
                leg_cmd = f"\n\t\t\t\\legend{{{leg_items}}};"
            else:
                leg_opt = ""
                leg_cmd = ""
            top_panels.append(rf"""		\nextgroupplot[
			title={{{t_top} {sp['title']}}},
			/pgf/bar width={sp['bw_pt']:.1f}pt,
			xmin={sp['xmin']:.1f}, xmax={sp['xmax']:.1f},
			ymax={sp['ymax']:.2f},
			xtick={{{sp['xticks']}}},
			xlabel={{$K$}},{yl_top}{leg_opt}
			]
			{k_plots}
			\draw [dotted, black, line width=0.85pt] (axis cs:{sp['k_true']}, 0) -- (axis cs:{sp['k_true']}, {sp['ymax']:.2f});{leg_cmd}""")

            if any_qkp:
                if sp["has_qkp"]:
                    t_bot = f"({chr(ord('a') + tag_idx + m + j)})"
                    yl_bot = "\n\t\t\tylabel={Posterior pmf of $K_+$}," if j == 0 else ""
                    kp_plots = "\n\t\t\t".join(
                        rf"\addplot [{bar_styles[mk]}] table [x=k, y expr=\thisrow{{{mk}_qKp}}] {{{dat}}};"
                        for mk in sp["mfm_keys"]
                        if mk in sp["mqp"] and sp["mqp"][mk] is not None
                    )
                    bot_panels.append(rf"""		\nextgroupplot[
			title={{{t_bot} {sp['title']}}},
			/pgf/bar width={sp['bw_pt']:.1f}pt,
			xmin={sp['xmin']:.1f}, xmax={sp['xmax']:.1f},
			ymax={sp['ymax']:.2f},
			xtick={{{sp['xticks']}}},
			xlabel={{$K_+$}},{yl_bot}
			]
			{kp_plots}
			\draw [dotted, black, line width=0.85pt] (axis cs:{sp['k_true']}, 0) -- (axis cs:{sp['k_true']}, {sp['ymax']:.2f});""")
                else:
                    bot_panels.append("\t\t\\nextgroupplot[group/empty plot]")

        tag_idx += m * (2 if any_qkp else 1)
        all_blocks.append(f"\t\t% ==================== CHUNK {c_idx + 1}: POSTERIOR OF K ====================")
        all_blocks.extend(top_panels)
        if any_qkp:
            all_blocks.append(f"\t\t% ==================== CHUNK {c_idx + 1}: POSTERIOR OF K_+ ====================")
            all_blocks.extend(bot_panels)

    body = rf"""\scalebox{{1}}{{
\begin{{tikzpicture}}
	\begin{{groupplot}}[
		group style={{
			group name=gp,
			group size={n_cols} by {n_rows},
			horizontal sep={hsep},
			vertical sep=1.45cm,
		}},
		ybar,
		height=4.3cm,
		width={panel_w},
		ymin=0,
		tick label style={{font=\footnotesize}},
		title style={{font=\small, yshift=-0.1cm}},
		xlabel style={{font=\small, yshift=0.05cm}},
		ylabel style={{font=\small, yshift=-0.15cm}},
		legend cell align={{left}},
		]
{chr(10).join(all_blocks)}
	\end{{groupplot}}
	\node[anchor=south] at ($(gp c1r1.north west)!0.5!(gp c{n_cols}r1.north east) + (0, 0.55cm)$) {{\pgfplotslegendfromname{{postK_svi_leg}}}};
\end{{tikzpicture}}
}}"""
    (out_dir / "fig_post_K_Kplus_MFM.tex").write_text(gp_preamble + body + "\n\\end{document}\n", encoding="utf-8")


# =====================================================================
# CLI
# =====================================================================
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=list(SUITES.keys()), default="new",
                    help="benchmark preset (default: new = cifar10_vmf pendigits dbpedia14_vmf ng20; "
                         "use 'old' for cifar10 pendigits dbpedia14, 'all' for all 6)")
    ap.add_argument("--benchmarks", nargs="+", choices=list(ALL_BENCHMARKS), default=None,
                    help="explicit list of benchmarks to run/export (overrides --suite)")
    ap.add_argument("--seeds", type=int, default=10,
                    help="number of seeds per benchmark (default: 10)")
    ap.add_argument("--workers", type=int, default=6,
                    help="parallel worker processes across seeds (default: 6)")
    ap.add_argument("--cifar-kappa", type=float, default=20.0,
                    help="vMF concentration kappa for cifar10_vmf (default: 20.0)")
    ap.add_argument("--dbpedia-kappa", type=float, default=37.0,
                    help="vMF concentration kappa for dbpedia14_vmf (default: 37.0)")
    ap.add_argument("--skip-fmelbo", action="store_true",
                    help="skip FM-ELBO-Dyn sweep on legacy PCA-Gaussian benchmarks")
    ap.add_argument("--with-new-fmelbo", action="store_true",
                    help="also run FM-ELBO-Dyn sweep on ng20 / cifar10_vmf / dbpedia14_vmf")
    ap.add_argument("--import-cached", action="store_true",
                    help="import existing 10-seed ng20, cifar10_vmf, and dbpedia14_vmf JSONs into all_results.json")
    ap.add_argument("--out-dir", default=str(SCRIPT_DIR / "results_benchmarks"),
                    help="output directory for Data/*.dat, Data/*.csv, and *.tex figures")
    ap.add_argument("--regen-latex", action="store_true",
                    help="regenerate .dat/.csv/.tex from existing all_results.json without refitting")
    ap.add_argument("--n-iter-override", type=int, default=None,
                    help="override n_iter across selected benchmarks (useful for smoke tests)")
    ap.add_argument("--restarts-override", type=int, default=None,
                    help="override n_restarts across selected benchmarks (useful for smoke tests)")
    return ap.parse_args()


def main():
    args = parse_args()
    selected = list(args.benchmarks) if args.benchmarks is not None else list(SUITES[args.suite])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "all_results.json"

    archive = {}
    if json_path.exists():
        archive = json.loads(json_path.read_text(encoding="utf-8"))

    if args.import_cached:
        imported = import_cached_benchmarks(archive, out_dir, args.cifar_kappa, args.dbpedia_kappa)
        if imported:
            json_path.write_text(json.dumps(archive, indent=2), encoding="utf-8")
            print(f"Imported cached benchmarks into {json_path}: {', '.join(imported)}", flush=True)
        else:
            print("No matching cached benchmark files found to import.", flush=True)

    if not args.regen_latex:
        t_start = time.perf_counter()
        legacy_ov = dict(
            n_iter=args.n_iter_override,
            restarts=args.restarts_override,
            run_fmelbo=(False if args.skip_fmelbo else None),
        )
        new_ov = dict(
            n_iter=args.n_iter_override,
            restarts=args.restarts_override,
            run_fmelbo=(True if args.with_new_fmelbo else None),
        )
        if "cifar10" in selected:
            archive["cifar10"] = run_cifar10_benchmark(args.seeds, args.workers, legacy_ov)
        if "pendigits" in selected:
            archive["pendigits"] = run_pendigits_benchmark(args.seeds, args.workers, legacy_ov)
        if "dbpedia14" in selected:
            archive["dbpedia14"] = run_dbpedia14_benchmark(args.seeds, args.workers, legacy_ov)
        if "ng20" in selected:
            archive["ng20"] = run_ng20_benchmark(args.seeds, args.workers, new_ov)
        if "cifar10_vmf" in selected:
            archive["cifar10_vmf"] = run_cifar10_vmf_benchmark(
                args.seeds, args.workers, kappa=args.cifar_kappa, cfg_overrides=new_ov
            )
        if "dbpedia14_vmf" in selected:
            archive["dbpedia14_vmf"] = run_dbpedia14_vmf_benchmark(
                args.seeds, args.workers, kappa=args.dbpedia_kappa, cfg_overrides=new_ov
            )
        json_path.write_text(json.dumps(archive, indent=2), encoding="utf-8")
        print(f"\nSaved raw archive to {json_path} (total {time.perf_counter() - t_start:.1f}s)", flush=True)

    export_all_artifacts(archive, out_dir, selected_benchmarks=selected)

    print("\n" + "=" * 95)
    print(f"EXPORTED DATA & LATEX ARTIFACTS ({', '.join(selected)})")
    print("=" * 95)
    sum_csv = out_dir / "Data" / "svi_summary.csv"
    if sum_csv.exists():
        df_sum = pd.read_csv(sum_csv)
        for _, r in df_sum.iterrows():
            fm_str = (
                f"FM-ELBO-Dyn {r['FMELBO_Kplus']:5.2f} ARI={r['FMELBO_ARI']:.3f} ({r['FMELBO_time']:.1f}s)"
                if not pd.isna(r["FMELBO_Kplus"])
                else "FM-ELBO-Dyn omitted"
            )
            print(
                f"  {r['benchmark']:<18} (K={int(r['K_true']):2d}) | "
                f"MFM {r['MFM_Kplus']:5.2f}±{r['MFM_Kplus_sd']:.2f} ARI={r['MFM_ARI']:.3f} ({r['MFM_time']:.1f}s) | "
                f"DP {r['DP_Kplus']:5.2f} ARI={r['DP_ARI']:.3f} | "
                f"SFM(.01) {r['SFM01_Kplus']:5.2f} ARI={r['SFM01_ARI']:.3f} | "
                f"{fm_str}"
            )
    print(f"\nData files : {(out_dir / 'Data').resolve()}")
    print(f"TeX figures: {out_dir.resolve()}")


if __name__ == "__main__":
    main()

