"""Initialisation of Beta-Bernoulli atoms.

Mirrors the role of `CAVI.init_utils.init_wishart_atoms` in the Gaussian
code: return variational atom parameters (here `a_hat`, `b_hat` of shape
(T, D)) plus the hard labels used to build them.
"""
import numpy as np

__all__ = [
    "init_beta_atoms",
    "init_beta_atoms_random",
    "multiscale_k_schedule",
    "sample_random_active_k",
    "atom_log_lik",
    "all_atoms_log_lik",
    "seed_kmeanspp",
    "refine_hard",
    "atoms_from_labels",
    "init_wishart_atoms",
    "init_wishart_atoms_outer_kmeans",
]


def multiscale_k_schedule(T, n_obs, n_restarts):
    """Return a length-`n_restarts` schedule of initial cluster counts in
    `[1, min(T, n_obs)]` spanning small, intermediate, and full-truncation scales."""
    k_max = max(1, min(int(T), int(n_obs)))
    n_r = max(1, int(n_restarts))
    if k_max == 1:
        return [1] * n_r
    if n_r == 1:
        return [min(k_max, max(2, int(round(np.sqrt(k_max)))))]
    if n_r <= k_max:
        include_one = (n_r >= 6) or (k_max == 2 and n_r == 2)
        n_hi = n_r - 1 if include_one else n_r
        lo = 2.0 if k_max >= 2 else 1.0
        raw = np.geomspace(lo, float(k_max), n_hi)
        chosen = [1] if include_one else []
        for idx_v, v in enumerate(raw):
            c = k_max if idx_v == n_hi - 1 else int(np.floor(v + 1e-9))
            c = max(1, min(k_max, c))
            while c in chosen and c < k_max:
                c += 1
            while c in chosen and c > 1:
                c -= 1
            chosen.append(c)
        return sorted(chosen)
    base = list(range(1, k_max + 1))
    extra = multiscale_k_schedule(k_max, n_obs, n_r - k_max)
    return base + extra


def sample_random_active_k(T, n_obs, rng):
    """Draw a random number of active seed atoms log-uniformly in [min(2, k_max), k_max]."""
    k_max = max(1, min(int(T), int(n_obs)))
    k_min = min(2, k_max)
    if k_min == k_max:
        return k_max
    u = rng.uniform(np.log(float(k_min)), np.log(float(k_max) + 1.0 - 1e-9))
    return int(np.clip(np.floor(np.exp(u)), k_min, k_max))


def _kmeanspp_binary(Y, T, rng):
    """k-means++ seeding.  On binary data squared Euclidean == Hamming."""
    n = Y.shape[0]
    idx = [int(rng.integers(n))]
    d2 = np.sum((Y - Y[idx[0]]) ** 2, axis=1)
    for _ in range(1, T):
        tot = d2.sum()
        j = int(rng.integers(n)) if tot <= 0 else int(
            rng.choice(n, p=d2 / tot))
        idx.append(j)
        d2 = np.minimum(d2, np.sum((Y - Y[j]) ** 2, axis=1))
    return Y[idx].copy()


def _onehot_stats(Y, labels, T):
    n, D = Y.shape
    Z = np.zeros((n, T))
    Z[np.arange(n), labels] = 1.0
    return Z.T @ Y, Z.sum(axis=0)          # S (T, D), counts (T,)


def _hard_em_bernoulli(Y, T, rng, n_refine, eps, min_count):
    """Hard-assignment EM for a Bernoulli mixture (uniform weights).

    Returns (labels, S, counts, objective)."""
    n, D = Y.shape
    ybar = Y.mean(axis=0)
    C = np.clip(_kmeanspp_binary(Y, T, rng), eps, 1.0 - eps)
    labels = None
    for _ in range(n_refine):
        ll = Y @ np.log(C / (1.0 - C)).T + np.log1p(-C).sum(axis=1)
        new = np.argmax(ll, axis=1)
        if labels is not None and np.array_equal(new, labels):
            break
        labels = new
        S, counts = _onehot_stats(Y, labels, T)
        # Laplace-smoothed centres; reseed starved atoms near a data point
        C = (S + 1.0) / (counts[:, None] + 2.0)
        dead = counts < min_count
        if dead.any():
            picks = rng.choice(n, size=int(dead.sum()), replace=False)
            C[dead] = 0.5 * Y[picks] + 0.5 * ybar[None, :]
        C = np.clip(C, eps, 1.0 - eps)

    ll = Y @ np.log(C / (1.0 - C)).T + np.log1p(-C).sum(axis=1)
    labels = np.argmax(ll, axis=1)
    S, counts = _onehot_stats(Y, labels, T)
    return labels, S, counts, float(ll[np.arange(n), labels].sum())


def init_beta_atoms(Y0, T, a_beta0, b_beta0, scale, random_state,
                    n_seeds=5, n_refine=20, eps=1e-3, min_count=2, k_init=None):
    """Multi-seed hard-EM initialisation of q(beta_k) = Beta(a_k, b_k).

    Parameters
    ----------
    Y0 : (n, D) binary array (an initialisation subsample of the data).
    scale : N / n, so that the pseudo-counts reflect the full data size.
    k_init : optional int in [1, T]. If given, cluster into `k_init` components
        placed in slots 0..k_init-1 (sorted by decreasing count) and leave
        slots k_init..T-1 at the prior Beta(a_beta0, b_beta0).

    Returns
    -------
    a_hat, b_hat : (T, D) arrays.
    labels : (n,) hard labels of the winning seed.
    """
    Y0 = np.asarray(Y0, dtype=float)
    n, D = Y0.shape
    rng = np.random.default_rng(random_state)
    k_eff = T if k_init is None else max(1, min(int(k_init), T, n))

    if k_eff == 1:
        labels = np.zeros(n, dtype=int)
        S = Y0.sum(axis=0, keepdims=True)
        counts = np.array([float(n)])
    else:
        best = None
        for _ in range(int(n_seeds)):
            cand = _hard_em_bernoulli(Y0, k_eff, rng, n_refine, eps, min_count)
            if best is None or cand[3] > best[3]:
                best = cand
        labels, S, counts, _ = best
        if k_init is not None:
            order = np.argsort(-counts, kind="stable")
            S = S[order]
            counts = counts[order]
            inv_order = np.empty(k_eff, dtype=int)
            inv_order[order] = np.arange(k_eff)
            labels = inv_order[labels]

    a_hat = np.full((T, D), float(a_beta0), dtype=float)
    b_hat = np.full((T, D), float(b_beta0), dtype=float)
    a_hat[:k_eff] = a_beta0 + scale * S
    b_hat[:k_eff] = b_beta0 + scale * (counts[:, None] - S)

    # Starved active atoms would sit at E[beta] = 0.5 and never win responsibility.
    dead = counts < min_count
    if dead.any():
        ybar = Y0.mean(axis=0)
        picks = rng.choice(n, size=int(dead.sum()), replace=n < int(dead.sum()))
        loc = np.clip(0.5 * Y0[picks] + 0.5 * ybar[None, :], eps, 1.0 - eps)
        w = max(1.0, 0.01 * scale * n / k_eff)          # weak pseudo-count
        dead_idx = np.flatnonzero(dead)
        a_hat[dead_idx] = a_beta0 + w * loc
        b_hat[dead_idx] = b_beta0 + w * (1.0 - loc)
    return a_hat, b_hat, labels


def init_beta_atoms_random(T, D, random_state, shape=100.0, scale_g=0.01,
                           a_beta0=1.0, b_beta0=1.0, k_init=None, n_obs=None):
    """Random initialisation with varying active seed count.

    Active atoms 0..n_active-1 receive Gamma(shape, scale_g) perturbations;
    remaining atoms n_active..T-1 stay at the prior Beta(a_beta0, b_beta0).
    """
    rng = np.random.default_rng(random_state)
    n_lim = T if n_obs is None else int(n_obs)
    n_active = (
        sample_random_active_k(T, n_lim, rng)
        if k_init is None
        else max(1, min(int(k_init), T, n_lim))
    )
    a_hat = np.full((T, D), float(a_beta0), dtype=float)
    b_hat = np.full((T, D), float(b_beta0), dtype=float)
    a_hat[:n_active] = rng.gamma(shape, scale_g, size=(n_active, D))
    b_hat[:n_active] = rng.gamma(shape, scale_g, size=(n_active, D))
    return a_hat, b_hat, None


# --- Wishart / outer-product initialization helpers ---
from scipy.special import psi as _psi
from sklearn.cluster import KMeans as _KMeans

def atom_log_lik(Y, nu, B, p):
    """E_q[log N(y; 0, Lambda^{-1})] under one Wishart factor (nu, B = W^{-1})."""
    Binv = np.linalg.inv(B)
    logdet_B = np.linalg.slogdet(B)[1]
    psi_p = np.sum(_psi(0.5 * (nu + 1 - np.arange(1, p + 1))))
    E_log_det_Sigma = logdet_B - p * np.log(2) - psi_p
    maha = nu * np.sum((Y @ Binv) * Y, axis=1)
    return -0.5 * (p * np.log(2 * np.pi) + E_log_det_Sigma + maha)


def all_atoms_log_lik(Y, nu, B, p):
    """Vectorized E_q[log N(y; 0, Lambda^{-1})] across all T Wishart factors."""
    i_vec = np.arange(1, p + 1)
    Binv = np.linalg.inv(B)
    logdet_B = np.linalg.slogdet(B)[1]
    psi_p = np.sum(_psi(0.5 * (nu[:, None] + 1.0 - i_vec[None, :])), axis=1)
    E_log_det_Sigma = logdet_B - p * np.log(2.0) - psi_p
    E_Omega_inv = nu[:, None, None] * Binv
    maha = np.einsum('ni,kij,nj->nk', Y, E_Omega_inv, Y, optimize=True)
    return -0.5 * (p * np.log(2.0 * np.pi) + E_log_det_Sigma[None, :] + maha)


def seed_kmeanspp(Y0, T, nu0, B0, rng):
    """
    k-means++-style seeding in the likelihood geometry. Atom k is the prior
    updated with a single observation's outer product; that observation is
    drawn with probability proportional to how poorly the k-1 existing atoms
    explain it. Sign-invariant, so it separates components that differ only
    in covariance.
    """
    M, p = Y0.shape
    n_clust = min(int(T), M)
    nu = np.full(n_clust, nu0 + 1.0)
    B = np.empty((n_clust, p, p))
    best_ll = np.full(M, -np.inf)
    chosen = []
    chosen_mask = np.zeros(M, dtype=bool)
    for k in range(n_clust):
        if k == 0:
            n_k = int(rng.integers(M))
        else:
            d = np.maximum(best_ll.max() - best_ll, 0.0)
            d[chosen_mask] = 0.0
            d_sum = float(d.sum())
            if not np.isfinite(d_sum) or d_sum <= 0.0:
                avail = np.flatnonzero(~chosen_mask)
                n_k = int(rng.choice(avail)) if avail.size else int(rng.integers(M))
            else:
                n_k = int(rng.choice(M, p=d / d_sum))
        chosen.append(n_k)
        chosen_mask[n_k] = True
        B[k] = B0 + np.outer(Y0[n_k], Y0[n_k])
        best_ll = np.maximum(best_ll, atom_log_lik(Y0, nu[k], B[k], p))
    return nu, B


def refine_hard(Y0, nu, B, nu0, B0, n_iter):
    """Hard-assignment coordinate ascent on the init sample (classification VB)."""
    M, p = Y0.shape
    n_clust = len(nu)
    labels = None
    for _ in range(n_iter):
        new_labels = np.argmax(all_atoms_log_lik(Y0, nu, B, p), axis=1)
        if labels is not None and np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for k in range(n_clust):
            Yk = Y0[labels == k]
            if Yk.shape[0] == 0:
                nu[k], B[k] = nu0, B0
            else:
                nu[k], B[k] = nu0 + Yk.shape[0], B0 + Yk.T @ Yk
    ll = all_atoms_log_lik(Y0, nu, B, p)
    return np.argmax(ll, axis=1), float(ll.max(axis=1).sum())


def atoms_from_labels(Y0, labels, T, nu0, B0, scale):
    """Atoms from hard labels, sorted by decreasing occupancy, counts scaled to N."""
    counts = np.bincount(labels, minlength=T)
    order = np.argsort(-counts, kind="stable")
    remap = np.empty(T, dtype=int)
    remap[order] = np.arange(T)
    labels = remap[labels]
    nu_hat = np.full(T, float(nu0))
    B_hat = np.tile(B0, (T, 1, 1))
    for k in range(T):
        Yk = Y0[labels == k]
        if Yk.shape[0] == 0:
            continue
        nu_hat[k] = nu0 + scale * Yk.shape[0]
        B_hat[k] = B0 + scale * (Yk.T @ Yk)
    return nu_hat, B_hat, labels


def init_wishart_atoms(Y0, T, nu0, B0, scale, random_state,
                       n_seeds=5, n_refine=20, k_init=None):
    """
    Recommended initializer: best of n_seeds runs of
    (likelihood-geometry k-means++ seeding -> hard refinement),
    selected by the hard-assignment log-likelihood on the init sample.
    """
    M = Y0.shape[0]
    k_eff = min(int(T), M) if k_init is None else max(1, min(int(k_init), int(T), M))
    rng = np.random.default_rng(random_state)
    best_score, best_labels = -np.inf, None
    for _ in range(n_seeds):
        nu, B = seed_kmeanspp(Y0, k_eff, nu0, B0, rng)
        labels, score = refine_hard(Y0, nu, B, nu0, B0, n_refine)
        if score > best_score:
            best_score, best_labels = score, labels
    return atoms_from_labels(Y0, best_labels, T, nu0, B0, scale)


def init_wishart_atoms_outer_kmeans(Y0, T, nu0, B0, scale, random_state, k_init=None):
    """
    Cheaper alternative: standard K-means on the normalised outer-product
    features vec_upper(y y^T / |y|^2). Sign-invariant and directly clusters
    by covariance direction; feature dimension is p(p+1)/2.
    """
    M, p = Y0.shape
    k_eff = min(int(T), M) if k_init is None else max(1, min(int(k_init), int(T), M))
    Yn = Y0 / np.maximum(np.linalg.norm(Y0, axis=1, keepdims=True), 1e-12)
    iu = np.triu_indices(p)
    Z = (Yn[:, :, None] * Yn[:, None, :])[:, iu[0], iu[1]]
    if k_eff == 1:
        labels = np.zeros(M, dtype=int)
    else:
        km = _KMeans(n_clusters=k_eff, n_init=5, random_state=random_state)
        labels = km.fit_predict(Z)
    return atoms_from_labels(Y0, labels, T, nu0, B0, scale)
