"""Generate SOIL summary bar charts and high-DPI realization scatter figure."""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "6")

import argparse
import json
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2, f as f_dist
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from dynmfm_vi.baselines import (
    DPMixtureCAVI_GaussianIndep,
    DPMixtureCAVI_StudentTIndep,
    FiniteMixtureCAVI_GaussianIndep,
    FiniteMixtureCAVI_StudentTIndep,
)
from dynmfm_vi.tied_mfm import CAVI_TiedMFM_GaussianIndep, CAVI_TiedMFM_StudentTIndep
from experiments.common import OUTPUTS_DIR, build_indep_G0, load_soil_split
from experiments.cavi.run_soil import A0, B0, CLASS_NAMES, CLASS_ORDER, MAX_ITER, N_MC, N_RESTARTS, T_DEFAULT, TOL

CAVI_DAT = OUTPUTS_DIR / "cavi_benchmarks" / "Data" / "cavi_summary.dat"
SOIL_OUT = OUTPUTS_DIR / "soil_cavi"
SOIL_CSV = SOIL_OUT / "Data" / "soil_studentt_indep_summary.csv"
SOIL_CKPT = SOIL_OUT / "_ckpt_studentt_10trials.json"
OUT_FIGS = OUTPUTS_DIR / "cavi_benchmarks"
OUT_PNG = SOIL_OUT / "fig_soil_scatter_realization.png"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "pdf.fonttype": 42,
})

METHODS = [
    ("MFM",    "#ff0000", "#ff5959", 0.90),
    ("TS",     "#e67300", "#ffc68c", 0.70),
    ("DP",     "#0000ff", "#8c8cff", 0.70),
    ("SFM01",  "#808000", "#c6c68c", 0.70),
    ("SFM1",   "#4d4d4d", "#bfbfbf", 0.70),
    ("FMELBO", "#6d006d", "#cc99cc", 0.70),
]


def print_soil_ablation_stats():
    d = json.loads(SOIL_CKPT.read_text(encoding="utf-8"))
    rows = d["rows"]
    sp = [r["MFM_sep_time"] / r["MFM_shared_time"] for r in rows]
    q_sh = np.mean([v["MFM_shared_qK"] for v in d["pmfs"].values()], axis=0)
    q_sep = np.mean([v["MFM_sep_qK"] for v in d["pmfs"].values()], axis=0)
    tv = 0.5 * float(np.sum(np.abs(q_sh - q_sep)))
    print(f"SOIL shared vs separate: mean_per_trial_speedup={np.mean(sp):.2f}x, TV(qK)={tv:.4f}")


def load_combined_data():
    cavi_df = pd.read_csv(CAVI_DAT, sep=r"\s+")
    soil_df = pd.read_csv(SOIL_CSV).set_index("method")

    benchmarks = ["Hetero8", "Thyroid", "Zoo", "Soil"]
    ratio_vals = {m[0]: [] for m in METHODS}
    ratio_sds = {m[0]: [] for m in METHODS}
    ari_vals = {m[0]: [] for m in METHODS}
    ari_sds = {m[0]: [] for m in METHODS}

    for b in benchmarks:
        if b != "Soil":
            row = cavi_df[cavi_df["benchmark"] == b].iloc[0]
            for key, _, _, _ in METHODS:
                ratio_vals[key].append(float(row[f"{key}_ratio"]))
                ratio_sds[key].append(float(row[f"{key}_ratio_sd"]))
                ari_vals[key].append(float(row[f"{key}_ARI"]))
                ari_sds[key].append(float(row[f"{key}_ARI_sd"]))
        else:
            k_true = 6.0
            soil_map = {
                "MFM": "MFM_shared",
                "DP": "DP",
                "SFM01": "SFM01",
                "SFM1": "SFM1",
                "FMELBO": "FMELBO",
            }
            for key, _, _, _ in METHODS:
                if key == "TS":
                    ratio_vals[key].append(np.nan)
                    ratio_sds[key].append(np.nan)
                    ari_vals[key].append(np.nan)
                    ari_sds[key].append(np.nan)
                else:
                    srow = soil_df.loc[soil_map[key]]
                    ratio_vals[key].append(float(srow["E_K_plus"]) / k_true)
                    ratio_sds[key].append(float(srow["E_K_plus_sd"]) / k_true)
                    ari_vals[key].append(float(srow["ARI"]))
                    ari_sds[key].append(float(srow["ARI_sd"]))
    return benchmarks, ratio_vals, ratio_sds, ari_vals, ari_sds


def make_bar_pdf(benchmarks, vals_dict, sds_dict, ylabel, ylim, yticks, out_path, ref_line=None):
    # Match pgfplots 7.2cm x 5.3cm aspect ratio (~2.83 x 2.09 in)
    fig, ax = plt.subplots(figsize=(3.15, 2.25))
    x = np.arange(len(benchmarks), dtype=float)
    n_m = len(METHODS)
    bar_w = 0.105
    step = 0.132
    offsets = (np.arange(n_m) - 0.5 * (n_m - 1)) * step

    for i, (key, ec, fc, lw) in enumerate(METHODS):
        ys = np.array(vals_dict[key], dtype=float)
        es = np.array(sds_dict[key], dtype=float)
        valid = np.isfinite(ys)
        ax.bar(
            x[valid] + offsets[i],
            ys[valid],
            width=bar_w,
            color=fc,
            edgecolor=ec,
            linewidth=lw,
            zorder=3,
        )
        # Draw error bars only where sd > 1e-6 (matching pgfplots visual cleanliness)
        err_mask = valid & (es > 1e-6)
        if np.any(err_mask):
            ax.errorbar(
                x[err_mask] + offsets[i],
                ys[err_mask],
                yerr=es[err_mask],
                fmt="none",
                ecolor="black",
                elinewidth=0.65,
                capsize=1.8,
                capthick=0.65,
                zorder=4,
            )

    if ref_line is not None:
        ax.axhline(ref_line, color="black", linestyle=(0, (1.4, 1.8)), linewidth=0.95, zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels(benchmarks, fontsize=9.5)
    ax.set_xlim(-0.56, len(benchmarks) - 1 + 0.56)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.tick_params(axis="y", labelsize=9.5)
    ax.tick_params(axis="x", pad=5)
    ax.set_ylabel(ylabel, fontsize=10.5, labelpad=4)

    fig.tight_layout(pad=0.25)
    fig.savefig(out_path, format="pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Wrote {out_path}")



CLASS_PALETTE = [
    "#d62728",  # RS   (Red Soil)
    "#1f77b4",  # GS   (Grey Soil)
    "#2ca02c",  # DGS  (Damp Grey Soil)
    "#ff7f0e",  # VDGS (Very Damp Grey Soil)
    "#9467bd",  # CC   (Cotton Crop)
    "#8c564b",  # SVS  (Soil w/ Veg. Stubble)
]
EXTRA_COLORS = [
    "#17becf",
    "#e377c2",
    "#bcbd22",
    "#7f7f7f",
    "#aec7e8",
    "#ffbb78",
]

METHOD_LABELS = {
    "MFM_shared": "MFM-CAVI (shared)",
    "DP": "DP-CAVI",
    "SFM01": "SFM-CAVI (e0=0.01)",
}


def fit_row_models(mode: str, sG: float, rep_seed: int, df_val: float | None):
    Y_fit, y_fit, _, _ = load_soil_split(mode)
    G0 = build_indep_G0(Y_fit, sG)
    mfm_prior = dict(
        a0=A0, b0=B0, alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0
    )

    if df_val is not None:
        common = dict(
            T=T_DEFAULT,
            G0=G0,
            use_hyperprior=True,
            n_inner=1,
            df=float(df_val),
            init="multiscale_random",
            random_state=rep_seed,
        )
        specs = (
            ("MFM_shared", CAVI_TiedMFM_StudentTIndep, dict(**mfm_prior, sort_atoms=True)),
            ("DP", DPMixtureCAVI_StudentTIndep, dict(s1=A0, s2=B0)),
            ("SFM01", FiniteMixtureCAVI_StudentTIndep, dict(alpha0=0.01 * T_DEFAULT)),
        )
    else:
        common = dict(
            T=T_DEFAULT,
            G0=G0,
            use_hyperprior=True,
            n_inner=1,
            init="multiscale_random",
            random_state=rep_seed,
        )
        specs = (
            ("MFM_shared", CAVI_TiedMFM_GaussianIndep, dict(**mfm_prior, sort_atoms=True)),
            ("DP", DPMixtureCAVI_GaussianIndep, dict(s1=A0, s2=B0)),
            ("SFM01", FiniteMixtureCAVI_GaussianIndep, dict(alpha0=0.01 * T_DEFAULT)),
        )

    fitted = {}
    z_map = {}
    metrics = {}
    for key, cls, extra in specs:
        m = cls(Y_fit, **common, **extra).fit(
            max_iter=MAX_ITER, tol=TOL, n_restarts=N_RESTARTS, verbose=False
        )
        summ = m.posterior_summaries(n_samples=N_MC, seed=rep_seed)
        z = np.asarray(summ["assignments"], dtype=int).ravel()
        fitted[key] = m
        z_map[key] = z
        metrics[key] = (
            int(np.unique(z).size),
            float(adjusted_rand_score(y_fit, z)),
            float(normalized_mutual_info_score(y_fit, z)),
        )
    return Y_fit, y_fit, fitted, z_map, metrics


def hungarian_color_map(y_true: np.ndarray, z_pred: np.ndarray):
    uniq = np.unique(z_pred)
    C = np.array(
        [[int(np.sum((y_true == c) & (z_pred == k))) for k in uniq] for c in CLASS_ORDER],
        dtype=int,
    )
    row_ind, col_ind = linear_sum_assignment(-C)
    cl_to_color = {}
    cl_to_is_extra = {}
    cl_to_match = {}
    matched_cols = set()
    for r_i, c_i in zip(row_ind, col_ind):
        k = int(uniq[c_i])
        cl_to_color[k] = CLASS_PALETTE[r_i]
        cl_to_is_extra[k] = False
        cl_to_match[k] = CLASS_NAMES[CLASS_ORDER[r_i]]
        matched_cols.add(c_i)

    extra_idx = 0
    for c_i, k in enumerate(uniq):
        if c_i not in matched_cols:
            k_int = int(k)
            cl_to_color[k_int] = EXTRA_COLORS[extra_idx % len(EXTRA_COLORS)]
            cl_to_is_extra[k_int] = True
            dom_r = int(np.argmax(C[:, c_i]))
            cl_to_match[k_int] = f"extra({CLASS_NAMES[CLASS_ORDER[dom_r]]})"
            extra_idx += 1
    return uniq, C, cl_to_color, cl_to_is_extra, cl_to_match


def add_cov_ellipse(ax, mu_2d: np.ndarray, cov_2d: np.ndarray, radius: float, color: str):
    cov_sym = 0.5 * (cov_2d + cov_2d.T)
    vals, vecs = np.linalg.eigh(cov_sym)
    vals = np.maximum(vals, 1e-9)
    order = vals.argsort()[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    width = 2.0 * radius * np.sqrt(vals[0])
    height = 2.0 * radius * np.sqrt(vals[1])
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    ell = Ellipse(
        xy=(float(mu_2d[0]), float(mu_2d[1])),
        width=float(width),
        height=float(height),
        angle=float(angle),
        facecolor="none",
        edgecolor=color,
        linewidth=1.8,
        alpha=0.95,
        zorder=5,
    )
    ax.add_patch(ell)
    ax.scatter(
        [float(mu_2d[0])],
        [float(mu_2d[1])],
        marker="X",
        s=58,
        color=color,
        edgecolors="black",
        linewidths=0.8,
        zorder=6,
    )



def make_scatter_fig():
    rows_spec = [
        dict(
            tag="SOIL-StudentTIndep",
            subtitle="center4 std, df=6, sG=6, seed=50",
            mode="std",
            sG=6.0,
            seed=50,
            df_val=6.0,
        ),
        dict(
            tag="SOIL-GaussIndep",
            subtitle="center4 YJ, sG=8, seed=44",
            mode="yj",
            sG=8.0,
            seed=44,
            df_val=None,
        ),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(16.5, 8.2), constrained_layout=True)

    for r_idx, spec in enumerate(rows_spec):
        Y_fit, y_fit, fitted, z_map, metrics = fit_row_models(
            spec["mode"], spec["sG"], spec["seed"], spec["df_val"]
        )
        pca = PCA(n_components=2, random_state=42).fit(Y_fit)
        emb = pca.transform(Y_fit)
        var_pct = 100.0 * pca.explained_variance_ratio_

        x_min, x_max = float(emb[:, 0].min()), float(emb[:, 0].max())
        y_min, y_max = float(emb[:, 1].min()), float(emb[:, 1].max())
        x_pad = 0.06 * (x_max - x_min)
        y_pad = 0.06 * (y_max - y_min)
        xlim = (x_min - x_pad, x_max + x_pad)
        ylim = (y_min - y_pad, y_max + y_pad)

        print(f"\n=== {spec['tag']} ({spec['subtitle']}) | PCA var={var_pct[0]:.1f}% + {var_pct[1]:.1f}% ===", flush=True)

        # Column 0: True soil classes
        ax0 = axes[r_idx, 0]
        for idx_c, c in enumerate(CLASS_ORDER):
            mask = y_fit == c
            ax0.scatter(
                emb[mask, 0],
                emb[mask, 1],
                s=9,
                alpha=0.65,
                color=CLASS_PALETTE[idx_c],
                label=f"{CLASS_NAMES[c]} (n={int(mask.sum())})",
                edgecolors="none",
            )
        ax0.set_xlim(*xlim)
        ax0.set_ylim(*ylim)
        ax0.set_title("True Soil Classes (K=6)", fontsize=11, fontweight="bold")
        ax0.set_ylabel(
            f"{spec['tag']}\n({spec['subtitle']})\nPC2 ({var_pct[1]:.1f}% var)",
            fontsize=9.5,
        )
        if r_idx == 1:
            ax0.set_xlabel(f"PC1 ({var_pct[0]:.1f}% var)", fontsize=9.5)
        else:
            ax0.set_xlabel(f"PC1 ({var_pct[0]:.1f}% var)", fontsize=9)
        ax0.legend(fontsize=7.6, markerscale=1.8, loc="upper right", framealpha=0.92)
        ax0.grid(alpha=0.22)

        # Columns 1..3: MFM_shared, DP, SFM01
        for col_i, key in enumerate(["MFM_shared", "DP", "SFM01"], 1):
            ax = axes[r_idx, col_i]
            z = z_map[key]
            uniq, C, cl_to_color, cl_to_is_extra, cl_to_match = hungarian_color_map(y_fit, z)
            k_occ, ari_v, nmi_v = metrics[key]

            # Plot matched clusters first as circles, unmatched over-split clusters on top as triangles
            for is_extra_pass in (False, True):
                for k in uniq:
                    k_int = int(k)
                    if cl_to_is_extra[k_int] != is_extra_pass:
                        continue
                    mask = z == k_int
                    if is_extra_pass:
                        ax.scatter(
                            emb[mask, 0],
                            emb[mask, 1],
                            s=15,
                            marker="^",
                            alpha=0.78,
                            color=cl_to_color[k_int],
                            edgecolors="#222222",
                            linewidths=0.35,
                            zorder=3,
                        )
                    else:
                        ax.scatter(
                            emb[mask, 0],
                            emb[mask, 1],
                            s=9,
                            marker="o",
                            alpha=0.65,
                            color=cl_to_color[k_int],
                            edgecolors="none",
                            zorder=2,
                        )

            if key == "MFM_shared":
                m_mfm = fitted["MFM_shared"]
                means_all = m_mfm.component_means()
                covs_all = m_mfm.component_covariances()
                assert means_all.shape == (T_DEFAULT, Y_fit.shape[1])
                assert covs_all.shape == (T_DEFAULT, Y_fit.shape[1], Y_fit.shape[1])
                if spec["df_val"] is not None:
                    rad = float(np.sqrt(2.0 * f_dist.ppf(0.90, 2, float(spec["df_val"]))))
                else:
                    rad = float(np.sqrt(chi2.ppf(0.90, df=2)))

                print(f"  MFM_shared occupied clusters (K_occ={k_occ}, ARI={ari_v:.4f}, NMI={nmi_v:.4f}):", flush=True)
                for col_j, k in enumerate(uniq):
                    k_int = int(k)
                    mu_2d = pca.transform(means_all[k_int : k_int + 1])[0]
                    cov_2d = pca.components_ @ covs_all[k_int] @ pca.components_.T
                    add_cov_ellipse(ax, mu_2d, cov_2d, rad, cl_to_color[k_int])
                    sz = int(np.sum(z == k_int))
                    counts_str = ", ".join(
                        f"{CLASS_NAMES[CLASS_ORDER[r_i]]}:{int(C[r_i, col_j])}"
                        for r_i in range(len(CLASS_ORDER))
                        if C[r_i, col_j] > 0
                    )
                    print(
                        f"    cluster {k_int:2d} -> {cl_to_match[k_int]:>4s} (n={sz:4d}): {counts_str}",
                        flush=True,
                    )
            else:
                print(f"  {key:10s}: K_occ={k_occ}, ARI={ari_v:.4f}, NMI={nmi_v:.4f}", flush=True)

            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_title(
                f"{METHOD_LABELS[key]}\nK_occ={k_occ}, ARI={ari_v:.3f}, NMI={nmi_v:.3f}",
                fontsize=10.5,
                fontweight="bold" if key == "MFM_shared" else "normal",
            )
            ax.set_xlabel(f"PC1 ({var_pct[0]:.1f}% var)", fontsize=9.5 if r_idx == 1 else 9)
            ax.grid(alpha=0.22)

    fig.suptitle(
        "Typical High-Quality SOIL Clustering Realizations (sat.tst, N=2,000, Hungarian-Matched Colors)\n"
        "Circles: matched clusters  |  Triangles (^): extra over-split clusters  |  "
        "Ellipses & X: MFM 90% posterior contours & centroids",
        fontsize=11.5,
        fontweight="bold",
    )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=220, bbox_inches="tight")
    plt.close(fig)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(OUT_PNG, ARTIFACT_PNG)
    print(f"\nSaved {OUT_PNG}\nCopied to {ARTIFACT_PNG}", flush=True)





def make_summary_figs():
    print_soil_ablation_stats()
    benchmarks, ratio_vals, ratio_sds, ari_vals, ari_sds = load_combined_data()
    OUT_FIGS.mkdir(parents=True, exist_ok=True)
    make_bar_pdf(
        benchmarks, ratio_vals, ratio_sds,
        ylabel=r"$\mathbb{E}[K_+] / K_{\mathrm{true}}$",
        ylim=(0.0, 2.75), yticks=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5],
        out_path=OUT_FIGS / "fig_summary_kplus_ratio_CAVI_soil.pdf",
        ref_line=1.0,
    )
    make_bar_pdf(
        benchmarks, ari_vals, ari_sds,
        ylabel=r"Mean ARI",
        ylim=(0.0, 1.05), yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        out_path=OUT_FIGS / "fig_summary_ari_CAVI_soil.pdf",
        ref_line=None,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary", action="store_true", help="Generate CAVI+SOIL summary bar PDFs")
    ap.add_argument("--scatter", action="store_true", help="Generate SOIL realization scatter PNG")
    ap.add_argument("--all", action="store_true", help="Generate both summary and scatter figures (default)")
    args = ap.parse_args()
    do_all = args.all or (not args.summary and not args.scatter)
    if do_all or args.summary:
        make_summary_figs()
    if do_all or args.scatter:
        make_scatter_fig()


if __name__ == "__main__":
    main()
