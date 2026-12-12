"""Shared Dirichlet-Multinomial component family (bag-of-words / UMI counts).

Drop-in sibling to `BetaBernoulliAtoms`, `DirichletCategoricalAtoms`, and
`NormalWishartAtoms`, implementing conjugate Dirichlet-Multinomial components
with native support for both dense arrays and `scipy.sparse` CSR count matrices:

Model
-----
    y_i | z_i = k  ~  Multinomial(L_i, theta_k),   L_i = sum_v y_{i,v}
    theta_k        ~  Dir_V(a_{0,1}, ..., a_{0,V})
    q(theta_k)     =  Dir_V(a_hat_{k,1}, ..., a_hat_{k,V})

Variational expectations:
    E_q[log theta_{k,v}] = psi(a_hat_{k,v}) - psi(sum_{v'} a_hat_{k,v'})
    E_q[log p(y_i | z_i = k)] = sum_v y_{i,v} E_q[log theta_{k,v}] + log h(y_i)
where log h(y_i) = log Gamma(L_i + 1) - sum_v log Gamma(y_{i,v} + 1).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.special import gammaln, logsumexp, psi

__all__ = [
    "DirichletMultinomialAtoms",
    "init_multinomial_atoms",
    "init_multinomial_atoms_random",
]


def _multinomial_log_h(Y) -> np.ndarray:
    """Compute log(L_n! / prod_v y_{n,v}!) fast for dense or CSR count matrices."""
    if sp.issparse(Y):
        Y_csr = Y.tocsr()
        L = np.asarray(Y_csr.sum(axis=1)).ravel()
        log_h = gammaln(L + 1.0)
        mask = Y_csr.data > 1.0
        if np.any(mask):
            row_idx = np.repeat(np.arange(Y_csr.shape[0]), np.diff(Y_csr.indptr))
            sum_lg = np.zeros(Y_csr.shape[0], dtype=float)
            np.add.at(sum_lg, row_idx[mask], gammaln(Y_csr.data[mask] + 1.0))
            log_h -= sum_lg
        return log_h

    L = Y.sum(axis=1)
    log_h = gammaln(L + 1.0)
    rows, cols = np.nonzero(Y > 1.0)
    if rows.size > 0:
        sum_lg = np.zeros(Y.shape[0], dtype=float)
        np.add.at(sum_lg, rows, gammaln(Y[rows, cols] + 1.0))
        log_h -= sum_lg
    return log_h


def _kmeanspp_l1(Y_prob, T: int, rng: np.random.Generator) -> np.ndarray:
    n, V = Y_prob.shape
    is_sp = sp.issparse(Y_prob)
    row_sq = np.asarray(Y_prob.power(2).sum(axis=1)).ravel() if is_sp else np.sum(Y_prob ** 2, axis=1)

    j0 = int(rng.integers(n))
    c0 = Y_prob[j0].toarray().ravel() if is_sp else Y_prob[j0].copy()
    centers = [c0]
    d2 = np.maximum(row_sq + float(np.sum(c0 * c0)) - 2.0 * np.asarray(Y_prob @ c0).ravel(), 0.0)
    for _ in range(1, T):
        tot = float(d2.sum())
        j = int(rng.integers(n)) if tot <= 0.0 else int(rng.choice(n, p=d2 / tot))
        cj = Y_prob[j].toarray().ravel() if is_sp else Y_prob[j].copy()
        centers.append(cj)
        dj = np.maximum(row_sq + float(np.sum(cj * cj)) - 2.0 * np.asarray(Y_prob @ cj).ravel(), 0.0)
        d2 = np.minimum(d2, dj)
    return np.vstack(centers)


def _hard_em_multinomial(
    Y,
    T: int,
    rng: np.random.Generator,
    n_refine: int = 20,
    eps: float = 1e-6,
    min_count: int = 2,
):
    n, V = Y.shape
    is_sp = sp.issparse(Y)
    L = np.maximum(np.asarray(Y.sum(axis=1)).ravel(), 1.0)
    Y_prob = Y.multiply(1.0 / L[:, None]).tocsr() if is_sp else (Y / L[:, None])
    word_sums = np.asarray(Y.sum(axis=0)).ravel()
    total_words = float(word_sums.sum())
    p_corpus = (word_sums + eps) / (total_words + V * eps)

    P = 0.85 * _kmeanspp_l1(Y_prob, T, rng) + 0.15 * p_corpus[None, :]
    P = np.maximum(P, eps)
    P /= P.sum(axis=1, keepdims=True)

    labels = None
    for _ in range(n_refine):
        ll = np.asarray(Y @ np.log(P).T, dtype=float)
        new = np.argmax(ll, axis=1)
        if labels is not None and np.array_equal(new, labels):
            break
        labels = new
        Z = np.zeros((n, T), dtype=float)
        Z[np.arange(n), labels] = 1.0
        S = np.asarray((Y.T @ Z).T, dtype=float) if is_sp else (np.ascontiguousarray(Z.T) @ Y)
        counts = Z.sum(axis=0)
        P = S + 1.0
        P /= P.sum(axis=1, keepdims=True)
        dead = counts < min_count
        if dead.any():
            picks = rng.choice(n, size=int(dead.sum()), replace=True)
            picks_prob = Y_prob[picks].toarray() if is_sp else Y_prob[picks]
            P_dead = 0.7 * picks_prob + 0.3 * p_corpus[None, :]
            P_dead = np.maximum(P_dead, eps)
            P[dead] = P_dead / P_dead.sum(axis=1, keepdims=True)

    ll = np.asarray(Y @ np.log(P).T, dtype=float)
    labels = np.argmax(ll, axis=1)
    Z = np.zeros((n, T), dtype=float)
    Z[np.arange(n), labels] = 1.0
    S = np.asarray((Y.T @ Z).T, dtype=float) if is_sp else (np.ascontiguousarray(Z.T) @ Y)
    counts = Z.sum(axis=0)
    return labels, S, counts, float(ll[np.arange(n), labels].sum())


def init_multinomial_atoms(
    Y0,
    T: int,
    a_dir0: np.ndarray,
    scale: float,
    random_state: int,
    n_seeds: int = 5,
    n_refine: int = 20,
    eps: float = 1e-6,
    min_count: int = 2,
    k_init=None,
):
    """Multi-seed hard-EM initialisation of q(theta_k) = Dir(a_hat_k)."""
    is_sp = sp.issparse(Y0)
    if is_sp:
        Y0 = Y0.tocsr().astype(np.float64)
    else:
        Y0 = np.asarray(Y0, dtype=float)
    n, V = Y0.shape
    rng = np.random.default_rng(random_state)
    k_eff = T if k_init is None else max(1, min(int(k_init), T, n))

    if k_eff == 1:
        labels = np.zeros(n, dtype=int)
        S = np.asarray(Y0.sum(axis=0), dtype=float).reshape(1, V)
        counts = np.array([float(n)])
    else:
        best = None
        for _ in range(int(n_seeds)):
            cand = _hard_em_multinomial(
                Y0, k_eff, rng, n_refine=n_refine, eps=eps, min_count=min_count
            )
            if best is None or cand[3] > best[3]:
                best = cand
        labels, S, counts, _ = best
        order = np.argsort(-counts, kind="stable")
        S = S[order]
        counts = counts[order]
        inv_order = np.empty(k_eff, dtype=int)
        inv_order[order] = np.arange(k_eff)
        labels = inv_order[labels]

    a_hat = np.broadcast_to(a_dir0, (T, V)).copy()
    a_hat[:k_eff] = a_dir0[None, :] + scale * S
    dead = counts < min_count
    if dead.any():
        L = np.maximum(np.asarray(Y0.sum(axis=1)).ravel(), 1.0)
        word_sums = np.asarray(Y0.sum(axis=0)).ravel()
        p_corpus = (word_sums + eps) / (float(word_sums.sum()) + V * eps)
        mean_L = max(1.0, float(L.mean()))
        picks = rng.choice(n, size=int(dead.sum()), replace=True)
        Y_picks = Y0[picks].toarray() if is_sp else Y0[picks]
        picks_prob = Y_picks / L[picks, None]
        loc = 0.7 * picks_prob + 0.3 * p_corpus[None, :]
        loc = np.maximum(loc, eps)
        loc /= loc.sum(axis=1, keepdims=True)
        w = max(1.0, 0.02 * scale * n / k_eff) * mean_L
        dead_idx = np.flatnonzero(dead)
        a_hat[dead_idx] = a_dir0[None, :] + w * loc
    return a_hat, labels


def init_multinomial_atoms_random(
    T: int,
    V: int,
    a_dir0: np.ndarray,
    random_state: int,
    k_init=None,
    n_obs=None,
    Y0=None,
    scale: float = 1.0,
):
    """Random initialisation with optional multiscale active-atom count."""
    from dynmfm_vi.init_utils import sample_random_active_k

    rng = np.random.default_rng(random_state)
    n_lim = T if n_obs is None else int(n_obs)
    n_active = (
        sample_random_active_k(T, n_lim, rng)
        if k_init is None
        else max(1, min(int(k_init), T, n_lim))
    )
    a_hat = np.broadcast_to(a_dir0, (T, V)).copy()
    if Y0 is not None and Y0.shape[0] > 0:
        is_sp = sp.issparse(Y0)
        n0 = Y0.shape[0]
        word_sums = np.asarray(Y0.sum(axis=0)).ravel()
        row_sums = np.asarray(Y0.sum(axis=1)).ravel()
        p_corpus = (word_sums + 1e-6) / (float(word_sums.sum()) + V * 1e-6)
        mean_L = max(1.0, float(row_sums.mean()))
        idx = rng.choice(n0, size=n_active, replace=n0 < n_active)
        Y_seed = Y0[idx].toarray() if is_sp else Y0[idx]
        p_seed = Y_seed / np.maximum(Y_seed.sum(axis=1, keepdims=True), 1.0)
        n_eff = max(2.0, 0.02 * scale * n0 / n_active)
        a_hat[:n_active] = a_dir0[None, :] + (n_eff * mean_L) * (
            0.7 * p_seed + 0.3 * p_corpus[None, :]
        )
    else:
        a_hat[:n_active] = a_dir0[None, :] + rng.gamma(100.0, 0.01, size=(n_active, V))
    return a_hat, None


class DirichletMultinomialAtoms:
    """Mixin for Multinomial count components with conjugate Dirichlet priors."""

    _atom_params = ("a_hat",)
    _family = "multinomial"

    # ---- setup ----
    def _setup_atoms(self, a_dir0=0.5, include_log_h=True):
        V = self.p
        if np.isscalar(a_dir0):
            self.a_dir0 = np.full(V, float(a_dir0), dtype=float)
        else:
            self.a_dir0 = np.asarray(a_dir0, dtype=float).copy()
            if self.a_dir0.shape != (V,):
                raise ValueError(
                    f"a_dir0 must be scalar or length {V}, got shape {self.a_dir0.shape}"
                )
        if np.any(self.a_dir0 <= 0.0):
            raise ValueError("All Dirichlet prior parameters a_dir0 must be strictly positive.")
        self.include_log_h = bool(include_log_h)
        self._atoms_stale = True

    def _invalidate_atoms(self):
        self._atoms_stale = True

    def _compute_atom_expectations(self):
        if not self._atoms_stale:
            return
        self.E_log_theta = psi(self.a_hat) - psi(self.a_hat.sum(axis=1, keepdims=True))
        self._atoms_stale = False

    # ---- likelihood ----
    def _expected_log_lik(self, Yb):
        """E_q[log p(y_i | z_i = k)], shape (n, T)."""
        self._compute_atom_expectations()
        ll = np.asarray(Yb @ self.E_log_theta.T, dtype=float)
        if self.include_log_h:
            ll = ll + _multinomial_log_h(Yb)[:, None]
        return ll

    # ---- global step ----
    def _atom_stats(self, Yb, w, scale):
        """Intermediate natural parameters from responsibilities w (n, T)."""
        if sp.issparse(Yb):
            S = np.asarray((Yb.T @ w).T, dtype=float)
        else:
            S = np.ascontiguousarray(w.T) @ Yb
        return self.a_dir0[None, :] + scale * S

    def _blend_atoms(self, rho, Yb, w, scale):
        a_c = self._atom_stats(Yb, w, scale)
        self.a_hat = (1.0 - rho) * self.a_hat + rho * a_c
        self._invalidate_atoms()

    # ---- KL ----
    def _kl_atoms(self):
        """KL(Dir(a_hat_k) || Dir(a_dir0)), shape (T,)."""
        self._compute_atom_expectations()
        a_hat = self.a_hat
        a0 = self.a_dir0
        a_hat_sum = a_hat.sum(axis=1)
        a0_sum = float(a0.sum())
        return (
            gammaln(a_hat_sum)
            - gammaln(a_hat).sum(axis=1)
            - gammaln(a0_sum)
            + float(gammaln(a0).sum())
            + np.sum((a_hat - a0[None, :]) * self.E_log_theta, axis=1)
        )

    # ---- posterior summaries ----
    def topic_probs(self):
        """Posterior mean E_q[theta_{k,v}], shape (T, V)."""
        return self.a_hat / self.a_hat.sum(axis=1, keepdims=True)

    # ---- predictive ----
    def _predict_log_lik(self, Y_new, weights, eps=1e-12):
        Y_arr = (
            Y_new.tocsr().astype(np.float64)
            if sp.issparse(Y_new)
            else np.asarray(Y_new, dtype=float)
        )
        P = np.clip(self.topic_probs(), eps, 1.0)
        w = np.maximum(np.asarray(weights, dtype=float), 0.0)
        w = w / w.sum()
        lp = np.asarray(Y_arr @ np.log(P).T, dtype=float) + np.log(np.maximum(w, eps))[None, :]
        if self.include_log_h:
            lp = lp + _multinomial_log_h(Y_arr)[:, None]
        return float(np.mean(logsumexp(lp, axis=1)))

    # ---- initialization ----
    def _atom_init(self, Y0, scale, random_state, mode="multiscale_random", k_init=None):
        if mode in ("random", "multiscale_random"):
            k_eff = self.T if (mode == "random" and k_init is None) else k_init
            self.a_hat, _ = init_multinomial_atoms_random(
                self.T,
                self.p,
                self.a_dir0,
                random_state,
                k_init=k_eff,
                n_obs=Y0.shape[0],
                Y0=Y0,
                scale=scale,
            )
        elif mode == "multiscale_kmeans":
            k_eff = (
                self.T
                if k_init is None
                else max(1, min(int(k_init), self.T, Y0.shape[0]))
            )
            self.a_hat, _ = init_multinomial_atoms(
                Y0,
                self.T,
                self.a_dir0,
                scale,
                random_state,
                n_seeds=5,
                n_refine=20,
                k_init=k_eff,
            )
        else:
            self.a_hat, _ = init_multinomial_atoms(
                Y0,
                self.T,
                self.a_dir0,
                scale,
                random_state,
                n_seeds=5,
                n_refine=20,
            )
        self._invalidate_atoms()
