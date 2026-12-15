"""Shared pgfplots LaTeX helpers for ELBO trace figures."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import ELBO_TRACE_EXCLUDED_METHODS


def _trace_style(spec: dict) -> str:
    return spec.get("trace_style", spec.get("pmf_style", spec["line_style"]))


def _active_elbo_methods(
    df_elbo: pd.DataFrame,
    method_keys: list[str],
    method_specs: dict,
) -> list[str]:
    if df_elbo.empty or "iter" not in df_elbo.columns:
        return []
    return [
        m
        for m in method_keys
        if m not in ELBO_TRACE_EXCLUDED_METHODS
        and m in method_specs
        and f"{m}_elbo" in df_elbo.columns
        and bool(df_elbo[f"{m}_elbo"].notna().any())
    ]


def _elbo_axis_limits(df_elbo: pd.DataFrame, active_methods: list[str]) -> tuple[int, int, str]:
    xmin = int(df_elbo["iter"].min())
    xmax = int(df_elbo["iter"].max())
    if xmax <= xmin:
        xmax = xmin + 1
    method_arrays = []
    for m in active_methods:
        arr = df_elbo[f"{m}_elbo"].dropna().to_numpy(float)
        arr = arr[np.isfinite(arr)]
        if arr.size:
            method_arrays.append(arr)
    if not method_arrays:
        return xmin, xmax, "\n\t\tenlarge y limits = 0.06,"

    y_max = max(float(np.max(arr)) for arr in method_arrays)
    y_min = min(float(np.min(arr)) for arr in method_arrays)
    lo_ref = min(float(np.percentile(arr, 15)) for arr in method_arrays)
    span_full = max(y_max - y_min, 1e-9)
    span_body = max(y_max - lo_ref, 1e-9)
    total_pts = sum(arr.size for arr in method_arrays)
    if span_full > 8.0 * span_body and total_pts >= 6:
        ymin_eff = lo_ref - 0.25 * span_body
        ymax_eff = y_max + 0.08 * span_body
        return xmin, xmax, f"\n\t\tymin = {ymin_eff:.6g},\n\t\tymax = {ymax_eff:.6g},"
    return xmin, xmax, "\n\t\tenlarge y limits = 0.06,"


def write_elbo_trace_tex(
    path: Path,
    dat_rel: str,
    df_elbo: pd.DataFrame,
    method_keys: list[str],
    method_specs: dict,
    latex_preamble: str,
    ylabel: str = "Mean ELBO",
) -> bool:
    """Write a standalone pgfplots figure for one benchmark's ELBO traces."""
    active = _active_elbo_methods(df_elbo, method_keys, method_specs)
    if not active:
        return False

    xmin, xmax, y_opts = _elbo_axis_limits(df_elbo, active)
    plots = [
        f"\t\t\\addplot [{_trace_style(method_specs[m])}] "
        f"table [x=iter, y expr=\\thisrow{{{m}_elbo}}] {{{dat_rel}}};"
        for m in active
    ]
    leg_lines = [f"\t\t\t\\footnotesize {method_specs[m]['legend']}," for m in active]
    body = rf"""\scalebox{{1}}{{
\begin{{tikzpicture}}
	\begin{{axis}}[
		unbounded coords = discard,{y_opts}
		height = 5.9cm,
		width = 8.3cm,
		xmin = {xmin},
		xmax = {xmax},
		legend cell align={{left}},
		xlabel={{\normalsize Iteration}},
		ylabel style={{yshift=-0.15cm}},
		ylabel={{\normalsize {ylabel}}},
		legend style={{at={{(1.52,0.72)}}, legend columns=1, anchor=east, align=left}},
		]
{chr(10).join(plots)}
		\legend{{
{chr(10).join(leg_lines)}
		}};
	\end{{axis}}
\end{{tikzpicture}}
}}"""
    path.write_text(latex_preamble + body + "\n\\end{document}\n", encoding="utf-8")
    return True


def write_elbo_groupplot_tex(
    path: Path,
    panel_specs: list[dict],
    method_specs: dict,
    latex_preamble: str,
    legend_name: str = "elbo_trace_leg",
) -> bool:
    """Write a multi-panel pgfplots groupplot of ELBO traces across benchmarks."""
    prepared = []
    for sp in panel_specs:
        active = _active_elbo_methods(sp["df_elbo"], sp["method_keys"], method_specs)
        if not active:
            continue
        xmin, xmax, y_opts = _elbo_axis_limits(sp["df_elbo"], active)
        prepared.append(dict(sp, active=active, xmin=xmin, xmax=xmax, y_opts=y_opts))
    if not prepared:
        return False

    n = len(prepared)
    n_cols = n if n <= 4 else min(4, (n + 1) // 2)
    chunks = [prepared[i : i + n_cols] for i in range(0, n, n_cols)]
    n_rows = len(chunks)

    varw = "28cm" if n_cols >= 4 else "22cm"
    panel_w = "4.6cm" if n_cols >= 4 else "5.4cm"
    hsep = "0.95cm" if n_cols >= 4 else "1.10cm"

    gp_preamble = latex_preamble
    for old_cls in (r"\documentclass[varwidth]{standalone}", r"\documentclass[border=2pt]{standalone}"):
        gp_preamble = gp_preamble.replace(
            old_cls, rf"\documentclass[varwidth={varw},border=2pt]{{standalone}}"
        )
    gp_preamble = gp_preamble.replace(
        r"\pgfplotsset{compat=1.18}",
        r"\pgfplotsset{compat=1.18}" + "\n" + r"\usepgfplotslibrary{groupplots}",
    )

    leg_flat_idx = max(range(n), key=lambda i: len(prepared[i]["active"]))

    all_panels = []
    flat_idx = 0
    for c_idx, chunk in enumerate(chunks):
        for j in range(n_cols):
            if j >= len(chunk):
                all_panels.append("\t\t\\nextgroupplot[group/empty plot]")
                continue
            sp = chunk[j]
            tag = f"({chr(ord('a') + flat_idx)})"
            yl = "\n\t\t\tylabel={Mean ELBO}," if j == 0 else ""
            plots = "\n\t\t\t".join(
                rf"\addplot [{_trace_style(method_specs[m])}] "
                rf"table [x=iter, y expr=\thisrow{{{m}_elbo}}] {{{sp['dat_rel']}}};"
                for m in sp["active"]
            )
            if flat_idx == leg_flat_idx:
                leg_items = ", ".join(
                    rf"\footnotesize {method_specs[m]['legend']}" for m in sp["active"]
                )
                leg_cols = min(len(sp["active"]), 4)
                leg_opt = (
                    f"\n\t\t\tlegend to name={legend_name},"
                    f"\n\t\t\tlegend style={{legend columns={leg_cols}, "
                    r"/tikz/every even column/.append style={column sep=8pt}, align=left, font=\scriptsize},"
                )
                leg_cmd = f"\n\t\t\t\\legend{{{leg_items}}};"
            else:
                leg_opt = ""
                leg_cmd = ""
            y_opts_indented = sp["y_opts"].replace("\n\t\t", "\n\t\t\t")
            all_panels.append(rf"""		\nextgroupplot[
			title={{{tag} {sp['title']}}},
			unbounded coords=discard,{y_opts_indented}
			xmin={sp['xmin']}, xmax={sp['xmax']},
			xlabel={{Iteration}},{yl}{leg_opt}
			]
			{plots}{leg_cmd}""")
            flat_idx += 1

    body = rf"""\scalebox{{1}}{{
\begin{{tikzpicture}}
	\begin{{groupplot}}[
		group style={{
			group name=gp,
			group size={n_cols} by {n_rows},
			horizontal sep={hsep},
			vertical sep=1.45cm,
		}},
		height=4.3cm,
		width={panel_w},
		tick label style={{font=\footnotesize}},
		title style={{font=\small, yshift=-0.1cm}},
		xlabel style={{font=\small, yshift=0.05cm}},
		ylabel style={{font=\small, yshift=-0.15cm}},
		legend cell align={{left}},
		]
{chr(10).join(all_panels)}
	\end{{groupplot}}
	\node[anchor=south] at ($(gp c1r1.north west)!0.5!(gp c{n_cols}r1.north east) + (0, 0.55cm)$) {{\pgfplotslegendfromname{{{legend_name}}}}};
\end{{tikzpicture}}
}}"""
    path.write_text(gp_preamble + body + "\n\\end{document}\n", encoding="utf-8")
    return True
