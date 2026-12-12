"""
postprocessing_ts.py

Python translation of `Postprocessing_TS_mult.R` (plus diagnostics from the end of
`TS_sampler_dynMFM_mult.R`) for the Dynamic MFM Telescoping Sampler.

Resolves label switching conditional on the posterior mode of K_+, recovers
component means, covariances, mixture weights, and observation allocations,
computes full post-burn-in diagnostics, and (optionally) evaluates confusion
matrix, ARI, and NMI against ground truth labels.
"""

from __future__ import annotations

import os
import tempfile

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from dynmfm_vi.samplers.ts_python import (
    TelescopingSamplerDynMFM,
    effective_sample_size,
    generate_simulated_8,
)


@dataclass
class PostprocessedTS:
    # Full post-burn-in diagnostics (over ALL post-burn-in draws)
    burnin_idx: int
    n_post: int
    K_mode: int
    E_K: float
    sd_K: float
    K_quantiles: np.ndarray
    p_K: np.ndarray

    K_plus_mode: int
    E_K_plus: float
    sd_K_plus: float
    K_plus_quantiles: np.ndarray
    p_Kplus: np.ndarray

    E_alpha: float
    sd_alpha: float
    alpha_quantiles: np.ndarray
    mh_accept_rate: float
    ess_K: float
    ess_K_plus: float
    ess_alpha: float

    # Conditional on K_+ == K_plus_mode & label-switching resolution
    n_selected_kplus: int
    n_valid_perms: int
    non_permutation_rate: float
    used_hungarian_fallback: bool
    iterations_valid: np.ndarray
    mu_centers: np.ndarray

    mu_reord: np.ndarray
    sig_reord: np.ndarray
    N_reord: np.ndarray
    eta_reord: np.ndarray
    S_reord: np.ndarray

    mu_mean: np.ndarray
    mu_sd: np.ndarray
    sig_mean: np.ndarray
    N_mean: np.ndarray
    eta_mean: np.ndarray
    S_mode: np.ndarray
    S_prob: np.ndarray

    # Optional ground-truth clustering comparison
    confusion_matrix: Optional[np.ndarray] = None
    confusion_row_pct: Optional[np.ndarray] = None
    ari: Optional[float] = None
    nmi: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)


def _pmf_from_draws(draws: np.ndarray, max_val: int) -> np.ndarray:
    """1-indexed pmf over {1, ..., max_val} -> array of length max_val."""
    counts = np.bincount(draws.astype(int), minlength=max_val + 1)
    return counts[1 : max_val + 1].astype(float) / float(draws.size)


def postprocess_ts(
    result,
    Y: np.ndarray,
    burnin_frac: float = 0.1,
    random_state: int = 12345,
    S_true: Optional[np.ndarray] = None,
    fallback_hungarian: bool = False,
    kmeans_n_init: int = 30,
    verbose: bool = False,
) -> PostprocessedTS:
    """
    Postprocess output from `TelescopingSamplerDynMFM.run()`.

    Parameters
    ----------
    result : TelescopingSamplerResult
    Y : array of shape (N, p)
    burnin_frac : float, default 0.1 (matches `Burnin = floor(0.1 * Nsim)` in R)
    random_state : int, default 12345
    S_true : optional (N,) ground-truth cluster labels for ARI/NMI & confusion matrix
    fallback_hungarian : bool, default False
        If False (matching R's `stop(...)`), raises RuntimeError when `len_valid == 0`.
        If True, falls back to Hungarian assignment to `mu_centers` when 0 exact
        permutations are found (useful on weakly separated mixtures).
    """
    Y = np.asarray(Y, dtype=float)
    N_obs, p = Y.shape
    if N_obs != result.n_obs or p != result.p:
        raise ValueError(f"Y shape {Y.shape} does not match result ({result.n_obs}, {result.p}).")

    post_idx = result.post_burnin_indices(burnin_frac)
    burnin_idx = int(post_idx[0])
    n_post = int(post_idx.size)

    k_post = result.k[post_idx]
    kp_post = result.k_plus[post_idx]
    a_post = result.a[post_idx]
    acc_post = result.accepted[post_idx]

    # Full post-burn-in posteriors on ALL post-burn-in draws
    p_K = _pmf_from_draws(k_post, result.trunc)
    K_mode = int(np.argmax(p_K) + 1)
    E_K = float(np.mean(k_post))
    sd_K = float(np.std(k_post, ddof=1)) if n_post > 1 else 0.0
    K_quantiles = np.quantile(k_post, [0.25, 0.5, 0.75])

    p_Kplus = _pmf_from_draws(kp_post, result.trunc)
    K_plus_mode = int(np.argmax(p_Kplus) + 1)
    E_K_plus = float(np.mean(kp_post))
    sd_K_plus = float(np.std(kp_post, ddof=1)) if n_post > 1 else 0.0
    K_plus_quantiles = np.quantile(kp_post, [0.25, 0.5, 0.75])

    E_alpha = float(np.mean(a_post))
    sd_alpha = float(np.std(a_post, ddof=1)) if n_post > 1 else 0.0
    alpha_quantiles = np.quantile(a_post, [0.25, 0.5, 0.75])
    mh_accept_rate = float(np.mean(acc_post))

    ess_K = effective_sample_size(k_post)
    ess_K_plus = effective_sample_size(kp_post)
    ess_alpha = effective_sample_size(a_post)

    # Filter iterations where K_+ == K_plus_mode
    iterations = post_idx[kp_post == K_plus_mode]
    n_sel = int(iterations.size)
    if verbose:
        print(f"Posterior mode K+ = {K_plus_mode}")
        print(f"Selected iterations = {n_sel} out of {n_post}")
    if n_sel == 0:
        raise RuntimeError("No iterations with the selected K_plus_mode.")

    mu_new = np.empty((n_sel, K_plus_mode, p), dtype=float)
    sig_new = np.empty((n_sel, K_plus_mode, p, p), dtype=float)
    N_00 = np.empty((n_sel, K_plus_mode), dtype=np.int32)
    I_00 = np.empty((n_sel, N_obs), dtype=np.int32)
    eta_new = np.empty((n_sel, K_plus_mode), dtype=float)

    for g, gg in enumerate(iterations):
        off = result.stored_offset(int(gg))
        mu_new[g] = result.means[off][:K_plus_mode]
        sig_new[g] = result.covs[off][:K_plus_mode]
        N_00[g] = result.N_counts[off][:K_plus_mode]
        I_00[g] = result.S[off]
        eta_new[g] = result.eta[off][:K_plus_mode]
        if not np.array_equal(np.bincount(I_00[g], minlength=K_plus_mode), N_00[g]):
            raise RuntimeError(f"Allocation/count mismatch in iteration {gg}.")

    # Cluster component means in point process representation (K_plus_mode * n_sel, p)
    mu_tt = mu_new.reshape(n_sel * K_plus_mode, p)
    if K_plus_mode == 1:
        mu_cl = np.zeros((n_sel, 1), dtype=int)
        mu_centers = mu_tt.mean(axis=0, keepdims=True)
    else:
        km = KMeans(
            n_clusters=K_plus_mode,
            n_init=int(kmeans_n_init),
            max_iter=300,
            random_state=random_state,
        ).fit(mu_tt)
        mu_centers = km.cluster_centers_
        mu_cl = km.labels_.reshape(n_sel, K_plus_mode)

    target_perm = np.arange(K_plus_mode)
    valid_mask = np.all(np.sort(mu_cl, axis=1) == target_perm[None, :], axis=1)
    which_valid = np.flatnonzero(valid_mask)
    len_valid = int(which_valid.size)
    non_perm_rate = 1.0 - float(len_valid) / float(n_sel)

    if verbose:
        print(f"Iterations with valid permutations = {len_valid} out of {n_sel}")
        print(f"Non-permutation rate = {non_perm_rate:.4f}")

    used_fallback = False
    if len_valid == 0:
        if not fallback_hungarian:
            raise RuntimeError(
                "No valid permutations: inspect separation of the component means."
            )
        used_fallback = True
        which_valid = np.arange(n_sel, dtype=int)
        len_valid = n_sel
        perms = np.empty((n_sel, K_plus_mode), dtype=int)
        for g in range(n_sel):
            cost = np.linalg.norm(mu_new[g, :, None, :] - mu_centers[None, :, :], axis=-1)
            _, col_idx = linear_sum_assignment(cost)
            perms[g] = col_idx
    else:
        perms = mu_cl[which_valid]

    iterations_valid = iterations[which_valid]
    mu_reord = np.empty((len_valid, K_plus_mode, p), dtype=float)
    sig_reord = np.empty((len_valid, K_plus_mode, p, p), dtype=float)
    N_reord = np.empty((len_valid, K_plus_mode), dtype=np.int32)
    eta_reord = np.empty((len_valid, K_plus_mode), dtype=float)
    S_reord = np.empty((len_valid, N_obs), dtype=np.int32)

    for g in range(len_valid):
        gg = int(which_valid[g])
        perm = perms[g]
        mu_reord[g, perm] = mu_new[gg]
        sig_reord[g, perm] = sig_new[gg]
        N_reord[g, perm] = N_00[gg]
        eta_reord[g, perm] = eta_new[gg]
        S_reord[g] = perm[I_00[gg]]
        if not np.array_equal(np.bincount(S_reord[g], minlength=K_plus_mode), N_reord[g]):
            raise RuntimeError(f"Relabelling mismatch in selected draw {g}.")

    mu_mean = mu_reord.mean(axis=0)
    mu_sd = mu_reord.std(axis=0, ddof=1) if len_valid > 1 else np.zeros((K_plus_mode, p))
    sig_mean = sig_reord.mean(axis=0)
    N_mean = N_reord.mean(axis=0)
    eta_mean = eta_reord.mean(axis=0)

    # Posterior allocation probabilities S_prob (N, K_plus_mode) & modal allocation
    S_prob = np.empty((N_obs, K_plus_mode), dtype=float)
    for j in range(K_plus_mode):
        S_prob[:, j] = np.mean(S_reord == j, axis=0)
    S_mode = np.argmax(S_prob, axis=1)

    conf_mat = None
    conf_prop = None
    ari = None
    nmi = None
    if S_true is not None:
        S_true_arr = np.asarray(S_true)
        if S_true_arr.shape[0] != N_obs:
            raise ValueError(f"S_true length {S_true_arr.shape[0]} != N_obs={N_obs}.")
        true_vals = np.unique(S_true_arr)
        conf_mat = np.zeros((true_vals.size, K_plus_mode), dtype=int)
        for ti, tv in enumerate(true_vals):
            mask = S_true_arr == tv
            conf_mat[ti] = np.bincount(S_mode[mask], minlength=K_plus_mode)
        row_sums = conf_mat.sum(axis=1, keepdims=True)
        conf_prop = np.divide(conf_mat, np.maximum(row_sums, 1), dtype=float)
        ari = float(adjusted_rand_score(S_true_arr, S_mode))
        nmi = float(normalized_mutual_info_score(S_true_arr, S_mode))
        if verbose:
            print("Confusion matrix (rows=true, cols=estimated):")
            print(conf_mat)
            print(f"Adjusted Rand Index = {ari:.4f}, NMI = {nmi:.4f}")

    return PostprocessedTS(
        burnin_idx=burnin_idx,
        n_post=n_post,
        K_mode=K_mode,
        E_K=E_K,
        sd_K=sd_K,
        K_quantiles=K_quantiles,
        p_K=p_K,
        K_plus_mode=K_plus_mode,
        E_K_plus=E_K_plus,
        sd_K_plus=sd_K_plus,
        K_plus_quantiles=K_plus_quantiles,
        p_Kplus=p_Kplus,
        E_alpha=E_alpha,
        sd_alpha=sd_alpha,
        alpha_quantiles=alpha_quantiles,
        mh_accept_rate=mh_accept_rate,
        ess_K=ess_K,
        ess_K_plus=ess_K_plus,
        ess_alpha=ess_alpha,
        n_selected_kplus=n_sel,
        n_valid_perms=len_valid,
        non_permutation_rate=non_perm_rate,
        used_hungarian_fallback=used_fallback,
        iterations_valid=iterations_valid,
        mu_centers=mu_centers,
        mu_reord=mu_reord,
        sig_reord=sig_reord,
        N_reord=N_reord,
        eta_reord=eta_reord,
        S_reord=S_reord,
        mu_mean=mu_mean,
        mu_sd=mu_sd,
        sig_mean=sig_mean,
        N_mean=N_mean,
        eta_mean=eta_mean,
        S_mode=S_mode,
        S_prob=S_prob,
        confusion_matrix=conf_mat,
        confusion_row_pct=conf_prop,
        ari=ari,
        nmi=nmi,
    )


def plot_ts_diagnostics(
    result,
    pp: PostprocessedTS,
    out_path: str,
    max_k_show: int = 20,
) -> None:
    """Save trace plots, ergodic averages, and K / K_+ posterior bar charts."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    iters = np.arange(1, result.n_sim + 1)
    post = np.arange(pp.burnin_idx, result.n_sim)

    axes[0, 0].plot(iters[post], result.k[post], lw=0.6, alpha=0.8)
    axes[0, 0].set_title(f"Post-burn-in K trace (ESS={pp.ess_K:.0f})")
    axes[0, 0].set_xlabel("Iteration")
    axes[0, 0].set_ylabel("K")

    axes[0, 1].plot(iters[post], result.k_plus[post], lw=0.6, alpha=0.8, color="tab:orange")
    axes[0, 1].set_title(f"Post-burn-in K_+ trace (ESS={pp.ess_K_plus:.0f})")
    axes[0, 1].set_xlabel("Iteration")
    axes[0, 1].set_ylabel("K_+")

    axes[0, 2].plot(iters[post], result.a[post], lw=0.6, alpha=0.8, color="tab:green")
    axes[0, 2].set_title(f"alpha trace (accept={pp.mh_accept_rate:.2f}, ESS={pp.ess_alpha:.0f})")
    axes[0, 2].set_xlabel("Iteration")
    axes[0, 2].set_ylabel("alpha")

    # Running cumulative means
    axes[1, 0].plot(iters, np.cumsum(result.k) / iters, label="K")
    axes[1, 0].plot(iters, np.cumsum(result.k_plus) / iters, label="K_+")
    axes[1, 0].axvline(pp.burnin_idx, color="k", ls="--", lw=0.8)
    axes[1, 0].set_title("Ergodic means of K and K_+")
    axes[1, 0].set_xlabel("Iteration")
    axes[1, 0].legend(fontsize=8)

    k_max = min(max_k_show, pp.p_K.size)
    ks = np.arange(1, k_max + 1)
    axes[1, 1].bar(ks - 0.18, pp.p_K[:k_max], width=0.36, label="p(K|Y)")
    axes[1, 1].bar(ks + 0.18, pp.p_Kplus[:k_max], width=0.36, label="p(K_+|Y)")
    axes[1, 1].set_title("Posterior PMFs of K and K_+")
    axes[1, 1].set_xlabel("Components / Clusters")
    axes[1, 1].legend(fontsize=8)

    axes[1, 2].hist(result.a[post], bins=40, density=True, alpha=0.75, color="tab:green")
    axes[1, 2].axvline(pp.E_alpha, color="k", ls="--", label=f"E={pp.E_alpha:.2f}")
    axes[1, 2].set_title("Posterior of alpha")
    axes[1, 2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_ts_clustering(
    Y: np.ndarray,
    pp: PostprocessedTS,
    out_path: str,
    S_true: Optional[np.ndarray] = None,
) -> None:
    """Save 2D scatterplot of identified clusters (and reference partition if given)."""
    ncols = 2 if S_true is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 5), squeeze=False)
    cmap = plt.get_cmap("tab10" if pp.K_plus_mode <= 10 else "tab20")

    ax = axes[0, 0]
    for k in range(pp.K_plus_mode):
        mask = pp.S_mode == k
        ax.scatter(Y[mask, 0], Y[mask, 1], s=14, alpha=0.65, color=cmap(k % cmap.N), label=f"c{k+1}")
    ax.scatter(pp.mu_mean[:, 0], pp.mu_mean[:, 1], marker="x", s=120, lw=2.5, c="black")
    for k in range(pp.K_plus_mode):
        ax.annotate(str(k + 1), (pp.mu_mean[k, 0], pp.mu_mean[k, 1]), xytext=(4, 4), textcoords="offset points")
    title = f"Telescoping Sampler: K_+ mode = {pp.K_plus_mode}"
    if pp.ari is not None:
        title += f", ARI = {pp.ari:.3f}"
    ax.set_title(title)
    ax.set_xlabel("Y[, 0]")
    ax.set_ylabel("Y[, 1]")

    if S_true is not None:
        ax_t = axes[0, 1]
        u_true = np.unique(S_true)
        for i, tv in enumerate(u_true):
            mask = S_true == tv
            ax_t.scatter(Y[mask, 0], Y[mask, 1], s=14, alpha=0.65, color=cmap(i % cmap.N))
        ax_t.set_title(f"Reference partition (K={u_true.size})")
        ax_t.set_xlabel("Y[, 0]")
        ax_t.set_ylabel("Y[, 1]")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    Y, z_true, eta_true, mu_true, sig_true = generate_simulated_8(N=400, p=2, seed=12345)
    sampler = TelescopingSamplerDynMFM(
        Y, model="hierarchical_f", trunc=100, k0=15, random_state=12345
    )
    res = sampler.run(n_sim=10000, burnin_frac=0.1, verbose=True, progress_every=2500)
    pp = postprocess_ts(res, Y, burnin_frac=0.1, S_true=z_true, verbose=True)
    print(f"Elapsed: {res.elapsed_sec:.2f}s | K_mode={pp.K_mode}, K+_mode={pp.K_plus_mode}, ARI={pp.ari:.4f}")
