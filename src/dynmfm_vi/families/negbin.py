"""Negative Binomial (Gamma-Poisson scale mixture) component family for overdispersed counts.

Model
-----
    y_{n,v} | z_n = k, u_{n,v}, lam_{k,v} ~ Poisson(s_n * u_{n,v} * lam_{k,v})
    u_{n,v}                                ~ Gamma(r, r)       (mean 1, var 1/r)
    lam_{k,v}                              ~ Gamma(alpha_{0,v}, beta_0)

Marginalizing u_{n,v} yields the Negative Binomial distribution:
    y_{n,v} | z_n = k, lam_{k,v} ~ NB(r, p = s_n lam_{k,v} / (r + s_n lam_{k,v}))
with mean mu = s_n lam_{k,v} and overdispersed variance mu + mu^2 / r.

Collapsed Variational Bound
---------------------------
Under q(lam_{k,v}) = Gamma(alpha_hat_{k,v}, beta_hat_{k,v}), setting
q(u_{n,v} | z_n = k) = Gamma(r + y_{n,v}, r + s_n lam_hat_{k,v}) where
lam_hat_{k,v} = E_q[lam_{k,v}] = alpha_hat_{k,v} / beta_hat_{k,v} collapses u_{n,v}
cleanly:

    L_{n,k} = sum_v [ y_{n,v} (E_q[log lam_{k,v}] + log s_n)
                      + r log r - (r + y_{n,v}) log(r + s_n lam_hat_{k,v})
                      + log Gamma(r + y_{n,v}) - log Gamma(r) - log Gamma(y_{n,v} + 1) ]

and the coordinate update for q(lam_k) is:
    alpha_hat_{k,v} = alpha_{0,v} + sum_n w_{n,k} y_{n,v}
    beta_hat_{k,v}  = beta_0 + sum_n w_{n,k} s_n (r + y_{n,v}) / (r + s_n lam_hat_{k,v})

Supports both `exposure="none"` (s_n = 1, fast O(nnz * T) CSR sparse inner products)
and `exposure="size_factor"` (s_n = L_n / mean(L), handling library-size heterogeneity)
for both dense arrays and `scipy.sparse` CSR count matrices.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.special import gammaln, logsumexp, psi

__all__ = [
    "NegativeBinomialAtoms",
    "init_negbin_atoms",
    "init_negbin_atoms_random",
    "_nb_log_h",
]


def _nb_log_h(Y, r: float) -> np.ndarray:
    """Compute sum_v [log Gamma(r + y_{n,v}) - log Gamma(r) - log Gamma(y_{n,v} + 1)].

    Since terms with y_{n,v} == 0 equal zero identically, only nonzero entries
    contribute, making sparse CSR computation O(nnz(Y)).
    """
    if sp.issparse(Y):
        Y_csr = Y.tocsr()
        out = np.zeros(Y_csr.shape[0], dtype=np.float64)
        if Y_csr.nnz == 0:
            return out
        vals = Y_csr.data
        term = gammaln(r + vals) - gammaln(r) - gammaln(vals + 1.0)
        row_idx = np.repeat(np.arange(Y_csr.shape[0]), np.diff(Y_csr.indptr))
        np.add.at(out, row_idx, term)
        return out

    Y_arr = np.asarray(Y, dtype=np.float64)
    out = np.zeros(Y_arr.shape[0], dtype=np.float64)
    rows, cols = np.nonzero(Y_arr > 0.0)
    if rows.size > 0:
        vals = Y_arr[rows, cols]
        term = gammaln(r + vals) - gammaln(r) - gammaln(vals + 1.0)
        np.add.at(out, rows, term)
    return out


def _kmeanspp_rows(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = X.shape[0]
    row_sq = np.sum(X * X, axis=1)
    j0 = int(rng.integers(n))
    centers = [X[j0].copy()]
    d2 = np.maximum(row_sq + float(np.sum(centers[0] ** 2)) - 2.0 * (X @ centers[0]), 0.0)
    for _ in range(1, k):
        tot = float(d2.sum())
        j = int(rng.integers(n)) if tot <= 0.0 else int(rng.choice(n, p=d2 / tot))
        cj = X[j].copy()
        centers.append(cj)
        dj = np.maximum(row_sq + float(np.sum(cj ** 2)) - 2.0 * (X @ cj), 0.0)
        d2 = np.minimum(d2, dj)
    return np.vstack(centers)


def _extract_profile(Y0, exposure: str, mean_L: float):
    """Return dense/sparse Y0_f64, s_vec (n,), and Y0_norm_for_init (n, V) dense."""
    is_sp = sp.issparse(Y0)
    n = Y0.shape[0]
    if exposure == "size_factor":
        L = np.asarray(Y0.sum(axis=1)).ravel()
        s_vec = np.maximum(L / mean_L, 1e-6)
        Y0_prof = Y0.multiply(1.0 / s_vec[:, None]).toarray() if is_sp else (np.asarray(Y0, float) / s_vec[:, None])
    else:
        s_vec = np.ones(n, dtype=np.float64)
        Y0_prof = Y0.toarray() if is_sp else np.asarray(Y0, dtype=np.float64)
    return Y0_prof, s_vec


def init_negbin_atoms(
    Y0,
    T: int,
    alpha0: np.ndarray,
    beta0: float,
    r_disp: float,
    scale: float,
    random_state: int,
    exposure: str = "size_factor",
    mean_L: float = 1.0,
    n_seeds: int = 3,
    n_refine: int = 15,
    k_init=None,
):
    """Hard-EM / k-means++ initialization on log1p normalized profiles."""
    is_sp = sp.issparse(Y0)
    n, V = Y0.shape
    rng = np.random.default_rng(random_state)
    k_eff = T if k_init is None else max(1, min(int(k_init), T, n))
    Y0_prof, s_vec = _extract_profile(Y0, exposure, mean_L)
    X_log = np.log1p(Y0_prof)

    if k_eff == 1:
        labels = np.zeros(n, dtype=int)
    else:
        best_obj = np.inf
        best_labels = None
        row_sq = np.sum(X_log * X_log, axis=1)
        for _ in range(int(n_seeds)):
            M = _kmeanspp_rows(X_log, k_eff, rng)
            labels = None
            for _ in range(int(n_refine)):
                d2 = np.maximum(
                    row_sq[:, None] + np.sum(M * M, axis=1)[None, :] - 2.0 * (X_log @ M.T),
                    0.0,
                )
                new = np.argmin(d2, axis=1)
                if labels is not None and np.array_equal(new, labels):
                    break
                labels = new
                for k in range(k_eff):
                    mask = labels == k
                    if np.any(mask):
                        M[k] = X_log[mask].mean(axis=0)
                    else:
                        M[k] = X_log[int(rng.integers(n))]
            d2 = np.maximum(
                row_sq[:, None] + np.sum(M * M, axis=1)[None, :] - 2.0 * (X_log @ M.T),
                0.0,
            )
            obj = float(np.min(d2, axis=1).sum())
            if obj < best_obj:
                best_obj = obj
                best_labels = np.argmin(d2, axis=1)
        labels = best_labels

    Z = np.zeros((n, k_eff), dtype=np.float64)
    Z[np.arange(n), labels] = 1.0
    counts = Z.sum(axis=0)
    order = np.argsort(-counts, kind="stable")
    counts = counts[order]
    Z = Z[:, order]

    Y0_arr = Y0.tocsr().astype(np.float64) if is_sp else np.asarray(Y0, dtype=np.float64)
    S_y = np.asarray((Y0_arr.T @ Z).T, dtype=np.float64) if is_sp else (np.ascontiguousarray(Z.T) @ Y0_arr)
    S_s = Z.T @ s_vec  # (k_eff,)

    alpha_hat = np.broadcast_to(alpha0, (T, V)).copy()
    beta_hat = np.full((T, V), float(beta0), dtype=np.float64)
    alpha_hat[:k_eff] = alpha0[None, :] + scale * S_y
    beta_hat[:k_eff] = float(beta0) + scale * S_s[:, None]

    dead = counts < 2.0
    if np.any(dead):
        global_rate = Y0_prof.mean(axis=0)
        n_eff = max(2.0, 0.02 * scale * n / k_eff)
        picks = rng.choice(n, size=int(dead.sum()), replace=True)
        loc_rate = 0.7 * Y0_prof[picks] + 0.3 * global_rate[None, :]
        d_idx = np.flatnonzero(dead)
        alpha_hat[d_idx] = alpha0[None, :] + n_eff * loc_rate
        beta_hat[d_idx] = float(beta0) + n_eff
    return alpha_hat, beta_hat


def init_negbin_atoms_random(
    Y0,
    T: int,
    alpha0: np.ndarray,
    beta0: float,
    scale: float,
    random_state: int,
    exposure: str = "size_factor",
    mean_L: float = 1.0,
    k_init=None,
):
    """Multiscale random initialization smoothed with empirical mean rates."""
    from dynmfm_vi.init_utils import sample_random_active_k

    n, V = Y0.shape
    rng = np.random.default_rng(random_state)
    n_active = (
        sample_random_active_k(T, n, rng)
        if k_init is None
        else max(1, min(int(k_init), T, n))
    )
    alpha_hat = np.broadcast_to(alpha0, (T, V)).copy()
    beta_hat = np.full((T, V), float(beta0), dtype=np.float64)
    if n > 0:
        Y0_prof, _ = _extract_profile(Y0, exposure, mean_L)
        global_rate = Y0_prof.mean(axis=0)
        idx = rng.choice(n, size=n_active, replace=n < n_active)
        n_eff = max(2.0, 0.02 * scale * n / n_active)
        loc_rate = 0.7 * Y0_prof[idx] + 0.3 * global_rate[None, :]
        alpha_hat[:n_active] = alpha0[None, :] + n_eff * loc_rate
        beta_hat[:n_active] = float(beta0) + n_eff
    return alpha_hat, beta_hat


class NegativeBinomialAtoms:
    """Mixin for Gamma-Poisson / Negative Binomial overdispersed count components."""

    _atom_params = ("a_nb_hat", "b_nb_hat")
    _family = "negbin"

    def _setup_atoms(
        self,
        r: float = 2.0,
        gamma_a0=None,
        gamma_b0: float = 1.0,
        exposure: str = "size_factor",
        include_log_h: bool = True,
        chunk_size: int = 4096,
    ):
        r = float(r)
        if r <= 0.0:
            raise ValueError("Dispersion parameter r must be strictly positive.")
        if exposure not in ("none", "size_factor"):
            raise ValueError(f"exposure must be 'none' or 'size_factor', got {exposure!r}")
        self.r_disp = r
        self.nb_b0 = float(gamma_b0)
        if self.nb_b0 <= 0.0:
            raise ValueError("gamma_b0 must be strictly positive.")
        self.exposure = exposure
        self.include_log_h = bool(include_log_h)
        self.nb_chunk_size = int(chunk_size)

        L_all = np.asarray(self.Y.sum(axis=1)).ravel()
        self._mean_L = max(float(L_all.mean()), 1e-6) if self.N > 0 else 1.0

        V = self.p
        if gamma_a0 is None:
            col_sums = np.asarray(self.Y.sum(axis=0)).ravel()
            if self.exposure == "size_factor":
                s_all = np.maximum(L_all / self._mean_L, 1e-6)
                denom = max(float(s_all.sum()), 1e-6)
            else:
                denom = max(float(self.N), 1.0)
            mean_rate = col_sums / denom
            self.nb_a0 = np.maximum(self.nb_b0 * mean_rate, 1e-3)
        elif np.isscalar(gamma_a0):
            self.nb_a0 = np.full(V, float(gamma_a0), dtype=np.float64)
        else:
            self.nb_a0 = np.asarray(gamma_a0, dtype=np.float64).copy()
            if self.nb_a0.shape != (V,):
                raise ValueError(f"gamma_a0 must be scalar or length {V}, got {self.nb_a0.shape}")
        if np.any(self.nb_a0 <= 0.0):
            raise ValueError("All gamma_a0 entries must be strictly positive.")
        self._atoms_stale = True

    def _invalidate_atoms(self):
        self._atoms_stale = True

    def _compute_atom_expectations(self):
        if not self._atoms_stale:
            return
        self.E_lam = self.a_nb_hat / self.b_nb_hat
        self.E_log_lam = psi(self.a_nb_hat) - np.log(self.b_nb_hat)
        if self.exposure == "none":
            r = self.r_disp
            log_r_lam = np.log(r + self.E_lam)
            self._nb_const = np.sum(r * (np.log(r) - log_r_lam), axis=1)
            self._nb_M = self.E_log_lam - log_r_lam
        self._atoms_stale = False

    def _size_factors(self, Yb) -> tuple[np.ndarray, np.ndarray]:
        L_b = np.asarray(Yb.sum(axis=1)).ravel()
        s_n = np.maximum(L_b / self._mean_L, 1e-6)
        return L_b, s_n

    def _expected_log_lik_chunk(self, Yc) -> np.ndarray:
        r = self.r_disp
        n, V = Yc.shape
        if self.exposure == "none":
            ll = np.asarray(Yc @ self._nb_M.T, dtype=np.float64) + self._nb_const[None, :]
            if self.include_log_h:
                ll = ll + _nb_log_h(Yc, r)[:, None]
            return ll

        L_b, s_n = self._size_factors(Yc)
        ll = np.asarray(Yc @ self.E_log_lam.T, dtype=np.float64)
        base = L_b * np.log(s_n)
        if self.include_log_h:
            base = base + _nb_log_h(Yc, r)
        ll = ll + base[:, None]

        Yc_d = Yc.toarray() if sp.issparse(Yc) else np.asarray(Yc, dtype=np.float64)
        r_plus_y = r + Yc_d
        r_V_log_r = r * V * np.log(r)
        for k in range(self.T):
            denom = r + np.outer(s_n, self.E_lam[k])
            ll[:, k] += r_V_log_r - np.sum(r_plus_y * np.log(denom), axis=1)
        return ll

    def _expected_log_lik(self, Yb):
        self._compute_atom_expectations()
        n = Yb.shape[0]
        if self.exposure == "none" or n <= self.nb_chunk_size:
            return self._expected_log_lik_chunk(Yb)
        out = np.empty((n, self.T), dtype=np.float64)
        bs = self.nb_chunk_size
        for i in range(0, n, bs):
            out[i : i + bs] = self._expected_log_lik_chunk(Yb[i : i + bs])
        return out

    def _atom_stats(self, Yb, w, scale):
        self._compute_atom_expectations()
        is_sp = sp.issparse(Yb)
        r = self.r_disp
        if is_sp:
            S = np.asarray((Yb.T @ w).T, dtype=np.float64)
        else:
            S = np.ascontiguousarray(w.T) @ np.asarray(Yb, dtype=np.float64)
        alpha_c = self.nb_a0[None, :] + scale * S

        if self.exposure == "none":
            Nk = scale * w.sum(axis=0)
            beta_c = self.nb_b0 + (r * Nk[:, None] + scale * S) / (r + self.E_lam)
            return alpha_c, beta_c

        _, s_n = self._size_factors(Yb)
        Yb_d = Yb.toarray() if is_sp else np.asarray(Yb, dtype=np.float64)
        r_plus_y = r + Yb_d
        beta_c = np.full((self.T, self.p), self.nb_b0, dtype=np.float64)
        for k in range(self.T):
            denom = r + np.outer(s_n, self.E_lam[k])
            Eu = r_plus_y / denom
            ws = w[:, k] * s_n
            beta_c[k] += scale * (ws @ Eu)
        return alpha_c, beta_c

    def _blend_atoms(self, rho, Yb, w, scale):
        a_c, b_c = self._atom_stats(Yb, w, scale)
        self.a_nb_hat = (1.0 - rho) * self.a_nb_hat + rho * a_c
        self.b_nb_hat = (1.0 - rho) * self.b_nb_hat + rho * b_c
        self._invalidate_atoms()

    def _kl_atoms(self):
        """Sum over v of KL(Gamma(a_nb_hat_{k,v}, b_nb_hat_{k,v}) || Gamma(nb_a0_v, nb_b0))."""
        self._compute_atom_expectations()
        a1, b1 = self.a_nb_hat, self.b_nb_hat
        a0, b0 = self.nb_a0[None, :], self.nb_b0
        kl = (
            (a1 - a0) * psi(a1)
            - gammaln(a1)
            + gammaln(a0)
            + a0 * (np.log(b1) - np.log(b0))
            + a1 * (b0 - b1) / b1
        )
        return np.sum(np.maximum(kl, 0.0), axis=1)

    def component_rates(self):
        """Posterior mean rates E_q[lam_{k,v}], shape (T, V)."""
        self._compute_atom_expectations()
        return self.E_lam.copy()

    def _predict_log_lik(self, Y_new, weights, eps=1e-12):
        self._compute_atom_expectations()
        Y_arr = (
            Y_new.tocsr().astype(np.float64)
            if sp.issparse(Y_new)
            else np.asarray(Y_new, dtype=np.float64)
        )
        w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
        w = w / w.sum()
        log_w = np.log(np.maximum(w, eps))
        r = self.r_disp
        n, V = Y_arr.shape
        tot = 0.0

        if self.exposure == "none":
            log_lam = np.log(np.maximum(self.E_lam, 1e-300))
            log_r_lam = np.log(r + self.E_lam)
            M = log_lam - log_r_lam
            cst = np.sum(r * (np.log(r) - log_r_lam), axis=1) + log_w
            lp = np.asarray(Y_arr @ M.T, dtype=np.float64) + cst[None, :]
            if self.include_log_h:
                lp = lp + _nb_log_h(Y_arr, r)[:, None]
            return float(np.mean(logsumexp(lp, axis=1)))

        log_lam = np.log(np.maximum(self.E_lam, 1e-300))
        bs = self.nb_chunk_size
        r_V_log_r = r * V * np.log(r)
        for i in range(0, n, bs):
            Yc = Y_arr[i : i + bs]
            L_c, s_c = self._size_factors(Yc)
            lp = np.asarray(Yc @ log_lam.T, dtype=np.float64)
            base = L_c * np.log(s_c)
            if self.include_log_h:
                base = base + _nb_log_h(Yc, r)
            lp = lp + base[:, None] + log_w[None, :]
            Yc_d = Yc.toarray() if sp.issparse(Yc) else Yc
            r_plus_y = r + Yc_d
            for k in range(self.T):
                denom = r + np.outer(s_c, self.E_lam[k])
                lp[:, k] += r_V_log_r - np.sum(r_plus_y * np.log(denom), axis=1)
            tot += float(np.sum(logsumexp(lp, axis=1)))
        return tot / n

    def _atom_init(self, Y0, scale, random_state, mode="multiscale_random", k_init=None):
        if mode in ("random", "multiscale_random"):
            k_eff = self.T if (mode == "random" and k_init is None) else k_init
            self.a_nb_hat, self.b_nb_hat = init_negbin_atoms_random(
                Y0,
                self.T,
                self.nb_a0,
                self.nb_b0,
                scale,
                random_state,
                exposure=self.exposure,
                mean_L=self._mean_L,
                k_init=k_eff,
            )
        elif mode == "multiscale_kmeans":
            k_eff = (
                self.T
                if k_init is None
                else max(1, min(int(k_init), self.T, Y0.shape[0]))
            )
            self.a_nb_hat, self.b_nb_hat = init_negbin_atoms(
                Y0,
                self.T,
                self.nb_a0,
                self.nb_b0,
                self.r_disp,
                scale,
                random_state,
                exposure=self.exposure,
                mean_L=self._mean_L,
                k_init=k_eff,
            )
        else:
            self.a_nb_hat, self.b_nb_hat = init_negbin_atoms(
                Y0,
                self.T,
                self.nb_a0,
                self.nb_b0,
                self.r_disp,
                scale,
                random_state,
                exposure=self.exposure,
                mean_L=self._mean_L,
            )
        self._invalidate_atoms()
