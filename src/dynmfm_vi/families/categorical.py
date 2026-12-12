"""Shared Dirichlet-Categorical component family (Latent Class Analysis).

Drop-in sibling to `BetaBernoulliAtoms` and `NormalWishartAtoms`, implementing
multivariate categorical (product-multinomial) components for Latent Class
Analysis (e.g., the Stern et al., 1994 Fear dataset in Section 6.3.2 of
Frühwirth-Schnatter, Malsiner-Walli, & Grün, 2021).

Data representation
-------------------
Each observation y_i = (y_{i,1}, ..., y_{i,J}) has J categorical features where
feature j has C_j categories. `Y` is passed as the concatenated one-hot float
matrix of shape `(N, D)` with `D = sum(cat_sizes)` and `cat_sizes = (C_1, ..., C_J)`.

Model
-----
    y_{i,j} | z_i = k  ~  Cat(theta_{k,j})           independently for j = 1..J
    theta_{k,j}        ~  Dir_{C_j}(a_{0,j})         (uniform: a_{0,j} = 1)
    q(theta_{k,j})     =  Dir_{C_j}(a_hat_{k,j})

Variational expectations:
    E_q[log theta_{k,j,c}] = psi(a_hat_{k,j,c}) - psi(sum_{c'} a_hat_{k,j,c'})
    E_q[log p(y_i | z_i = k)] = sum_{j,c} y_{i,j,c} E_q[log theta_{k,j,c}]
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln, logsumexp, psi

__all__ = [
    "DirichletCategoricalAtoms",
    "encode_categorical_onehot",
    "init_categorical_atoms",
    "init_categorical_atoms_random",
]


def encode_categorical_onehot(Y_int: np.ndarray, cat_sizes=None):
    """
    Convert 1-indexed (or 0-indexed) integer categorical matrix `Y_int` of shape
    `(N, J)` into a concatenated one-hot float matrix of shape `(N, sum(C_j))`.

    If `Y_int.min() >= 1`, categories are treated as 1..C_j; otherwise 0..C_j-1.
    Returns `(Y_onehot, cat_sizes_tuple)`.
    """
    arr = np.asarray(Y_int, dtype=int)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D integer array, got shape {arr.shape}")
    N, J = arr.shape
    min_val = int(arr.min())
    offset = 1 if min_val >= 1 else 0
    zero_based = arr - offset
    if zero_based.min() < 0:
        raise ValueError("Categorical values must be non-negative integers.")
    if cat_sizes is None:
        cat_sizes = tuple(int(zero_based[:, j].max()) + 1 for j in range(J))
    else:
        cat_sizes = tuple(int(c) for c in cat_sizes)
        if len(cat_sizes) != J:
            raise ValueError(f"len(cat_sizes)={len(cat_sizes)} != J={J}")
    D = sum(cat_sizes)
    out = np.zeros((N, D), dtype=float)
    pos = 0
    rows = np.arange(N)
    for j, cj in enumerate(cat_sizes):
        vals = zero_based[:, j]
        if vals.max() >= cj:
            raise ValueError(f"Feature {j} contains category >= {cj}")
        out[rows, pos + vals] = 1.0
        pos += cj
    return out, cat_sizes


def _kmeanspp_onehot(Y: np.ndarray, T: int, rng: np.random.Generator) -> np.ndarray:
    n = Y.shape[0]
    idx = [int(rng.integers(n))]
    d2 = np.sum((Y - Y[idx[0]]) ** 2, axis=1)
    for _ in range(1, T):
        tot = float(d2.sum())
        if tot <= 0.0:
            j = int(rng.integers(n))
        else:
            j = int(rng.choice(n, p=d2 / tot))
        idx.append(j)
        d2 = np.minimum(d2, np.sum((Y - Y[j]) ** 2, axis=1))
    return Y[idx].copy()


def _normalize_blocks(M: np.ndarray, slices, eps: float = 1e-3) -> np.ndarray:
    out = np.empty_like(M, dtype=float)
    for s, e in slices:
        blk = np.maximum(M[:, s:e], eps)
        out[:, s:e] = blk / blk.sum(axis=1, keepdims=True)
    return out


def _hard_em_categorical(
    Y: np.ndarray,
    T: int,
    slices,
    rng: np.random.Generator,
    n_refine: int = 20,
    eps: float = 1e-3,
    min_count: int = 2,
):
    n, D = Y.shape
    ybar = Y.mean(axis=0)
    P = _normalize_blocks(_kmeanspp_onehot(Y, T, rng) + 0.1 * ybar[None, :], slices, eps=eps)
    labels = None
    for _ in range(n_refine):
        ll = Y @ np.log(P).T
        new = np.argmax(ll, axis=1)
        if labels is not None and np.array_equal(new, labels):
            break
        labels = new
        Z = np.zeros((n, T), dtype=float)
        Z[np.arange(n), labels] = 1.0
        S = Z.T @ Y
        counts = Z.sum(axis=0)
        P = _normalize_blocks(S + 1.0, slices, eps=eps)
        dead = counts < min_count
        if dead.any():
            picks = rng.choice(n, size=int(dead.sum()), replace=True)
            P[dead] = _normalize_blocks(0.5 * Y[picks] + 0.5 * ybar[None, :], slices, eps=eps)
    ll = Y @ np.log(P).T
    labels = np.argmax(ll, axis=1)
    Z = np.zeros((n, T), dtype=float)
    Z[np.arange(n), labels] = 1.0
    S = Z.T @ Y
    counts = Z.sum(axis=0)
    return labels, S, counts, float(ll[np.arange(n), labels].sum())


def init_categorical_atoms(
    Y0: np.ndarray,
    T: int,
    a_dir0: np.ndarray,
    slices,
    scale: float,
    random_state: int,
    n_seeds: int = 8,
    n_refine: int = 25,
    eps: float = 1e-3,
    min_count: int = 2,
    k_init=None,
):
    """Multi-seed hard-EM initialisation of q(theta_{k,j}) = Dir(a_hat_{k,j})."""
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
            cand = _hard_em_categorical(Y0, k_eff, slices, rng, n_refine=n_refine, eps=eps, min_count=min_count)
            if best is None or cand[3] > best[3]:
                best = cand
        labels, S, counts, _ = best

        # Sort initial atoms by decreasing cluster count so occupied clusters start in low indices
        order = np.argsort(-counts, kind="stable")
        S = S[order]
        counts = counts[order]
        inv_order = np.empty(k_eff, dtype=int)
        inv_order[order] = np.arange(k_eff)
        labels = inv_order[labels]

    a_hat = np.broadcast_to(a_dir0, (T, D)).copy()
    a_hat[:k_eff] = a_dir0[None, :] + scale * S
    dead = counts < min_count
    if dead.any():
        ybar = Y0.mean(axis=0)
        picks = rng.choice(n, size=int(dead.sum()), replace=True)
        loc = _normalize_blocks(0.5 * Y0[picks] + 0.5 * ybar[None, :], slices, eps=eps)
        w = max(0.5, 0.02 * scale * n / k_eff)
        dead_idx = np.flatnonzero(dead)
        a_hat[dead_idx] = a_dir0[None, :] + w * loc
    return a_hat, labels


def init_categorical_atoms_random(T: int, D: int, a_dir0: np.ndarray, random_state: int,
                                  k_init=None, n_obs=None, Y0=None, scale: float = 1.0):
    from dynmfm_vi.init_utils import sample_random_active_k
    rng = np.random.default_rng(random_state)
    n_lim = T if n_obs is None else int(n_obs)
    n_active = (
        sample_random_active_k(T, n_lim, rng)
        if k_init is None
        else max(1, min(int(k_init), T, n_lim))
    )
    a_hat = np.broadcast_to(a_dir0, (T, D)).copy()
    if Y0 is not None and Y0.shape[0] > 0:
        n0 = Y0.shape[0]
        idx = rng.choice(n0, size=n_active, replace=n0 < n_active)
        n_eff = max(2.0, 0.05 * scale * n0 / n_active)
        ybar = Y0.mean(axis=0)
        a_hat[:n_active] = a_dir0[None, :] + n_eff * (0.7 * Y0[idx] + 0.3 * ybar[None, :])
    else:
        a_hat[:n_active] = a_dir0[None, :] + rng.gamma(100.0, 0.01, size=(n_active, D))
    return a_hat, None


class DirichletCategoricalAtoms:
    """Mixin for product-categorical (LCA) components with Dirichlet priors."""

    _atom_params = ("a_hat",)
    _family = "categorical"

    # ---- setup ----
    def _setup_atoms(self, cat_sizes, a_dir0=1.0):
        self.cat_sizes = tuple(int(c) for c in cat_sizes)
        D = sum(self.cat_sizes)
        if self.p != D:
            raise ValueError(
                f"One-hot Y has {self.p} columns, but sum(cat_sizes)={D} for cat_sizes={self.cat_sizes}."
            )
        slices = []
        pos = 0
        for cj in self.cat_sizes:
            slices.append((pos, pos + cj))
            pos += cj
        self._cat_slices = tuple(slices)

        if np.isscalar(a_dir0):
            self.a_dir0 = np.full(D, float(a_dir0), dtype=float)
        else:
            self.a_dir0 = np.asarray(a_dir0, dtype=float).copy()
            if self.a_dir0.shape != (D,):
                raise ValueError(f"a_dir0 must be scalar or length {D}, got shape {self.a_dir0.shape}")
        if np.any(self.a_dir0 <= 0.0):
            raise ValueError("All Dirichlet prior parameters a_dir0 must be strictly positive.")
        self._atoms_stale = True

    def _invalidate_atoms(self):
        self._atoms_stale = True

    def _compute_atom_expectations(self):
        if not self._atoms_stale:
            return
        E_log_theta = np.empty_like(self.a_hat, dtype=float)
        for s, e in self._cat_slices:
            blk = self.a_hat[:, s:e]
            E_log_theta[:, s:e] = psi(blk) - psi(blk.sum(axis=1, keepdims=True))
        self.E_log_theta = E_log_theta
        self._atoms_stale = False

    # ---- likelihood ----
    def _expected_log_lik(self, Yb):
        """E_q[log p(y_i | z_i = k)], shape (n, T)."""
        self._compute_atom_expectations()
        return Yb @ self.E_log_theta.T

    # ---- global step ----
    def _atom_stats(self, Yb, w, scale):
        """Intermediate natural parameters from responsibilities w (n, T)."""
        return self.a_dir0[None, :] + scale * (w.T @ Yb)

    def _blend_atoms(self, rho, Yb, w, scale):
        a_c = self._atom_stats(Yb, w, scale)
        self.a_hat = (1.0 - rho) * self.a_hat + rho * a_c
        self._invalidate_atoms()

    # ---- KL ----
    def _kl_atoms(self):
        """Sum over features j of KL(Dir(a_hat_{k,j}) || Dir(a_{0,j})), shape (T,)."""
        self._compute_atom_expectations()
        kl = np.zeros(self.T, dtype=float)
        for s, e in self._cat_slices:
            a_hat = self.a_hat[:, s:e]
            a0 = self.a_dir0[s:e]
            a_hat_sum = a_hat.sum(axis=1)
            a0_sum = float(a0.sum())
            kl += (
                gammaln(a_hat_sum)
                - gammaln(a_hat).sum(axis=1)
                - gammaln(a0_sum)
                + float(gammaln(a0).sum())
                + np.sum((a_hat - a0[None, :]) * self.E_log_theta[:, s:e], axis=1)
            )
        return kl

    # ---- posterior summaries ----
    def category_probs(self):
        """Posterior mean E_q[theta_{k,j,c}], shape (T, D)."""
        out = np.empty_like(self.a_hat, dtype=float)
        for s, e in self._cat_slices:
            blk = self.a_hat[:, s:e]
            out[:, s:e] = blk / blk.sum(axis=1, keepdims=True)
        return out

    def category_sds(self):
        """Posterior SD sqrt(Var_q[theta_{k,j,c}]), shape (T, D)."""
        out = np.empty_like(self.a_hat, dtype=float)
        for s, e in self._cat_slices:
            blk = self.a_hat[:, s:e]
            tot = blk.sum(axis=1, keepdims=True)
            p = blk / tot
            out[:, s:e] = np.sqrt(np.maximum(p * (1.0 - p) / (tot + 1.0), 0.0))
        return out

    # ---- predictive ----
    def _predict_log_lik(self, Y_new, weights, eps=1e-12):
        Y_new = np.asarray(Y_new, dtype=float)
        P = np.clip(self.category_probs(), eps, 1.0)
        w = np.maximum(np.asarray(weights, dtype=float), 0.0)
        w = w / w.sum()
        lp = Y_new @ np.log(P).T + np.log(np.maximum(w, eps))[None, :]
        return float(np.mean(logsumexp(lp, axis=1)))

    # ---- initialization ----
    def _atom_init(self, Y0, scale, random_state, mode="kmeans", k_init=None):
        if mode in ("random", "multiscale_random"):
            k_eff = self.T if (mode == "random" and k_init is None) else k_init
            self.a_hat, _ = init_categorical_atoms_random(
                self.T, self.p, self.a_dir0, random_state,
                k_init=k_eff, n_obs=Y0.shape[0], Y0=Y0, scale=scale
            )
        elif mode == "multiscale_kmeans":
            k_eff = self.T if k_init is None else max(1, min(int(k_init), self.T, Y0.shape[0]))
            self.a_hat, _ = init_categorical_atoms(
                Y0,
                self.T,
                self.a_dir0,
                self._cat_slices,
                scale,
                random_state,
                n_seeds=8,
                n_refine=25,
                k_init=k_eff,
            )
        else:
            self.a_hat, _ = init_categorical_atoms(
                Y0,
                self.T,
                self.a_dir0,
                self._cat_slices,
                scale,
                random_state,
                n_seeds=8,
                n_refine=25,
            )
        self._invalidate_atoms()
