"""Spherical von Mises-Fisher (vMF) component family for L2-normalized embeddings.

Model
-----
    y_i | z_i = k, mu_k ~ vMF(mu_k, kappa_k)    on S^{p-1}
    mu_k                ~ vMF(m_0, kappa_0)     (uniform prior when kappa_0 = 0)
    q(mu_k)             = vMF(m_hat_k, c_hat_k)

Conjugate variational update:
    tau_k = kappa_0 m_0 + kappa_k s_k,   s_k = sum_i w_{i,k} y_i
    c_hat_k = ||tau_k||_2,               m_hat_k = tau_k / c_hat_k
    E_q[mu_k] = A_p(c_hat_k) m_hat_k,    A_p(c) = I_{p/2}(c) / I_{p/2-1}(c)

Optionally adapts shared concentration kappa (Empirical Bayes / coordinate ascent on ELBO):
    A_p(kappa) = reg(sum_k E_q[mu_k]^T s_k / sum_k N_k)
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import quad
from scipy.special import gammaln, ive, logsumexp

__all__ = [
    "VonMisesFisherAtoms",
    "init_vmf_atoms",
    "init_vmf_atoms_random",
    "_log_iv",
    "_log_Cp",
    "_A_p",
    "_inv_A_p",
]


def _olver_log_iv(v: float, x: np.ndarray) -> np.ndarray:
    """Olver's 4-term uniform asymptotic expansion for log I_v(x) (DLMF 10.41.3).

    Uniformly accurate across all z = x / v > 0 when v is large (v >= 20).
    """
    x_arr = np.asarray(x, dtype=np.float64)
    z = np.maximum(x_arr / v, 1e-300)
    sq = np.sqrt(1.0 + z * z)
    eta = sq + np.log(z / (1.0 + sq))
    t = 1.0 / sq
    t2 = t * t
    t3 = t2 * t
    t4 = t2 * t2
    t5 = t4 * t
    t6 = t4 * t2
    t7 = t6 * t
    t9 = t7 * t2
    u1 = (3.0 * t - 5.0 * t3) / 24.0
    u2 = (81.0 * t2 - 462.0 * t4 + 385.0 * t6) / 1152.0
    u3 = (30375.0 * t3 - 369603.0 * t5 + 765765.0 * t7 - 425425.0 * t9) / 414720.0
    corr = 1.0 + u1 / v + u2 / (v * v) + u3 / (v * v * v)
    return (
        v * eta
        - 0.5 * np.log(2.0 * np.pi * v)
        - 0.25 * np.log1p(z * z)
        + np.log(np.maximum(corr, 1e-300))
    )


def _log_iv(v: float, x) -> np.ndarray:
    """Overflow/underflow-safe log I_v(x) for x >= 0 and any v >= 0."""
    x_arr = np.asarray(x, dtype=np.float64)
    scalar = x_arr.ndim == 0
    x_1d = np.atleast_1d(x_arr).astype(np.float64)
    out = np.empty_like(x_1d)

    if v == 0.0:
        val = ive(0.0, x_1d)
        out = np.log(np.maximum(val, 1e-300)) + x_1d
        return out[0] if scalar else out

    small = x_1d < 1e-12
    out[small] = v * np.log(np.maximum(0.5 * x_1d[small], 1e-300)) - gammaln(v + 1.0)
    nz = ~small
    if np.any(nz):
        xz = x_1d[nz]
        if v < 25.0:
            iv_vals = ive(v, xz)
            good = np.isfinite(iv_vals) & (iv_vals > 1e-250)
            res = np.empty_like(xz)
            if np.any(good):
                res[good] = np.log(iv_vals[good]) + xz[good]
            if np.any(~good):
                res[~good] = _olver_log_iv(v, xz[~good])
            out[nz] = res
        else:
            out[nz] = _olver_log_iv(v, xz)
    return float(out[0]) if scalar else out


def _log_Cp(p: int, kappa) -> np.ndarray:
    """Log normalizing constant log C_p(kappa) of vMF on S^{p-1}."""
    k_arr = np.asarray(kappa, dtype=np.float64)
    scalar = k_arr.ndim == 0
    k_1d = np.atleast_1d(k_arr).astype(np.float64)
    out = np.empty_like(k_1d)
    zero_val = gammaln(0.5 * p) - 0.5 * p * np.log(np.pi) - np.log(2.0)

    small = k_1d < 1e-8
    out[small] = zero_val - (k_1d[small] ** 2) / (4.0 * p)  # log C_p(0) + O(k^2)
    nz = ~small
    if np.any(nz):
        kz = k_1d[nz]
        v = 0.5 * p - 1.0
        out[nz] = v * np.log(kz) - 0.5 * p * np.log(2.0 * np.pi) - _log_iv(v, kz)
    return float(out[0]) if scalar else out


def _A_p(p: int, kappa) -> np.ndarray:
    """Mean resultant length A_p(kappa) = I_{p/2}(kappa) / I_{p/2-1}(kappa) in [0, 1)."""
    k_arr = np.asarray(kappa, dtype=np.float64)
    scalar = k_arr.ndim == 0
    k_1d = np.atleast_1d(k_arr).astype(np.float64)
    out = np.zeros_like(k_1d)

    nz = k_1d > 1e-12
    if np.any(nz):
        kz = k_1d[nz]
        if p < 50:
            num = ive(0.5 * p, kz)
            den = ive(0.5 * p - 1.0, kz)
            good = np.isfinite(num) & np.isfinite(den) & (den > 1e-250)
            res = np.empty_like(kz)
            if np.any(good):
                res[good] = np.clip(num[good] / den[good], 0.0, 1.0 - 1e-15)
            if np.any(~good):
                # Moderate/small k where v ~ 20: continued fraction
                k_bad = kz[~good]
                r = np.zeros_like(k_bad)
                k2 = k_bad * k_bad
                for m in range(120, 0, -1):
                    r = k2 / ((p + 2 * m) + r)
                res[~good] = np.clip(k_bad / (p + r), 0.0, 1.0 - 1e-15)
            out[nz] = res
        else:
            log_ratio = _olver_log_iv(0.5 * p, kz) - _olver_log_iv(0.5 * p - 1.0, kz)
            out[nz] = np.clip(np.exp(np.minimum(log_ratio, 0.0)), 0.0, 1.0 - 1e-15)
    return float(out[0]) if scalar else out


def _inv_A_p(p: int, R) -> np.ndarray:
    """Invert A_p(kappa) = R via Sra (2012) initializer + damped Newton."""
    R_arr = np.asarray(R, dtype=np.float64)
    scalar = R_arr.ndim == 0
    R_1d = np.clip(np.atleast_1d(R_arr).astype(np.float64), 0.0, 1.0 - 1e-8)
    k = R_1d * (p - R_1d * R_1d) / np.maximum(1.0 - R_1d * R_1d, 1e-12)
    mask = R_1d > 1e-10
    if np.any(mask):
        km = k[mask]
        Rm = R_1d[mask]
        for _ in range(5):
            Ak = _A_p(p, km)
            err = Ak - Rm
            deriv = np.maximum(1.0 - Ak * Ak - ((p - 1.0) / np.maximum(km, 1e-12)) * Ak, 1e-12)
            step = np.clip(err / deriv, -0.5 * km, 2.0 * km)
            km = np.maximum(km - step, 1e-10)
        k[mask] = km
    return float(k[0]) if scalar else k


def _as_unit_f64(X: np.ndarray, normalize: bool = True) -> np.ndarray:
    X64 = np.asarray(X, dtype=np.float64)
    if normalize:
        norms = np.maximum(np.linalg.norm(X64, axis=1, keepdims=True), 1e-12)
        X64 = X64 / norms
    return X64


def _spherical_kmeanspp(Y0_u: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = Y0_u.shape[0]
    j0 = int(rng.integers(n))
    centers = [Y0_u[j0].copy()]
    d2 = np.maximum(2.0 - 2.0 * (Y0_u @ centers[0]), 0.0)
    for _ in range(1, k):
        tot = float(d2.sum())
        j = int(rng.integers(n)) if tot <= 0.0 else int(rng.choice(n, p=d2 / tot))
        cj = Y0_u[j].copy()
        centers.append(cj)
        dj = np.maximum(2.0 - 2.0 * (Y0_u @ cj), 0.0)
        d2 = np.minimum(d2, dj)
    return np.vstack(centers)


def init_vmf_atoms(
    Y0: np.ndarray,
    T: int,
    kappa_init: float,
    scale: float,
    random_state: int,
    n_seeds: int = 3,
    n_refine: int = 15,
    k_init=None,
    normalize_input: bool = True,
):
    """Spherical k-means initialization returning (Nk_hat, s_hat, kappa_hat)."""
    Y0_u = _as_unit_f64(Y0, normalize=normalize_input)
    n, p = Y0_u.shape
    rng = np.random.default_rng(random_state)
    k_eff = T if k_init is None else max(1, min(int(k_init), T, n))

    if k_eff == 1:
        labels = np.zeros(n, dtype=int)
        counts = np.array([float(n)])
        sums = Y0_u.sum(axis=0, keepdims=True)
    else:
        best_obj = -np.inf
        best = None
        for _ in range(int(n_seeds)):
            M = _spherical_kmeanspp(Y0_u, k_eff, rng)
            labels = None
            for _ in range(int(n_refine)):
                sims = Y0_u @ M.T
                new = np.argmax(sims, axis=1)
                if labels is not None and np.array_equal(new, labels):
                    break
                labels = new
                Z = np.zeros((n, k_eff), dtype=np.float64)
                Z[np.arange(n), labels] = 1.0
                sums_c = np.ascontiguousarray(Z.T) @ Y0_u
                cnts = Z.sum(axis=0)
                empty = cnts < 1.0
                if np.any(empty):
                    picks = rng.choice(n, size=int(empty.sum()), replace=True)
                    sums_c[empty] = Y0_u[picks]
                norms = np.maximum(np.linalg.norm(sums_c, axis=1, keepdims=True), 1e-12)
                M = sums_c / norms
            sims = Y0_u @ M.T
            labels = np.argmax(sims, axis=1)
            obj = float(sims[np.arange(n), labels].sum())
            if obj > best_obj:
                best_obj = obj
                Z = np.zeros((n, k_eff), dtype=np.float64)
                Z[np.arange(n), labels] = 1.0
                best = (Z.sum(axis=0), np.ascontiguousarray(Z.T) @ Y0_u)
        counts, sums = best
        order = np.argsort(-counts, kind="stable")
        counts = counts[order]
        sums = sums[order]

    Nk_hat = np.zeros(T, dtype=np.float64)
    s_hat = np.zeros((T, p), dtype=np.float64)
    kappa_hat = np.full(T, float(kappa_init), dtype=np.float64)
    Nk_hat[:k_eff] = scale * counts
    s_hat[:k_eff] = scale * sums

    dead = Nk_hat[:k_eff] < 2.0
    if np.any(dead):
        n_eff = max(2.0, 0.01 * scale * n / k_eff)
        picks = rng.choice(n, size=int(dead.sum()), replace=True)
        d_idx = np.flatnonzero(dead)
        Nk_hat[d_idx] = n_eff
        s_hat[d_idx] = n_eff * Y0_u[picks]
    return Nk_hat, s_hat, kappa_hat


def init_vmf_atoms_random(
    Y0: np.ndarray,
    T: int,
    kappa_init: float,
    scale: float,
    random_state: int,
    k_init=None,
    normalize_input: bool = True,
):
    """Multiscale random spherical initialization using spherical k-means++ seeds."""
    from dynmfm_vi.init_utils import sample_random_active_k

    Y0_u = _as_unit_f64(Y0, normalize=normalize_input)
    n, p = Y0_u.shape
    rng = np.random.default_rng(random_state)
    n_active = (
        sample_random_active_k(T, n, rng)
        if k_init is None
        else max(1, min(int(k_init), T, n))
    )
    seeds = _spherical_kmeanspp(Y0_u, n_active, rng)
    n_eff = max(2.0, 0.01 * scale * n / n_active)
    Nk_hat = np.zeros(T, dtype=np.float64)
    s_hat = np.zeros((T, p), dtype=np.float64)
    kappa_hat = np.full(T, float(kappa_init), dtype=np.float64)
    Nk_hat[:n_active] = n_eff
    s_hat[:n_active] = (0.5 * n_eff) * seeds
    return Nk_hat, s_hat, kappa_hat


class VonMisesFisherAtoms:
    """Mixin for spherical von Mises-Fisher components on S^{p-1}."""

    _atom_params = ("Nk_hat", "s_hat", "kappa_hat")
    _family = "vmf"

    def _setup_atoms(
        self,
        kappa: float = 200.0,
        learn_shared_kappa: bool = False,
        kappa0: float = 0.0,
        m0=None,
        kappa_min: float = 1.0,
        kappa_max: float = 2000.0,
        kappa_prior_n: float = 10.0,
        kappa_prior_R=None,
        normalize_input: bool = True,
        chunk_size: int = 10000,
    ):
        self.kappa_init = float(kappa)
        self.learn_shared_kappa = bool(learn_shared_kappa)
        self.kappa0 = float(kappa0)
        self.kappa_min = float(kappa_min)
        self.kappa_max = float(kappa_max)
        self.kappa_prior_n = float(kappa_prior_n)
        self.kappa_prior_R = (
            float(_A_p(self.p, self.kappa_init))
            if kappa_prior_R is None
            else float(kappa_prior_R)
        )
        self.normalize_input = bool(normalize_input)
        self.vmf_chunk_size = int(chunk_size)
        if m0 is None:
            self.m0 = np.zeros(self.p, dtype=np.float64)
            self.m0[0] = 1.0
        else:
            m0_arr = np.asarray(m0, dtype=np.float64).ravel()
            self.m0 = m0_arr / max(float(np.linalg.norm(m0_arr)), 1e-12)
        if self.learn_shared_kappa and self.kappa_prior_n > 0.0 and self.kappa_max > self.kappa_min:
            n0 = self.kappa_prior_n
            R0 = self.kappa_prior_R
            k_star = float(np.clip(_inv_A_p(self.p, R0), self.kappa_min, self.kappa_max))
            g_max = n0 * float(_log_Cp(self.p, k_star)) + n0 * R0 * k_star
            pts = [k_star] if (self.kappa_min < k_star < self.kappa_max) else None
            integral, _ = quad(
                lambda k: float(
                    np.exp(n0 * float(_log_Cp(self.p, k)) + n0 * R0 * k - g_max)
                ),
                self.kappa_min,
                self.kappa_max,
                points=pts,
                epsabs=1e-10,
                epsrel=1e-10,
                limit=200,
            )
            self._log_Z_kappa = float(g_max + np.log(max(integral, 1e-300)))
        else:
            self._log_Z_kappa = 0.0
        self._atoms_stale = True

    def _invalidate_atoms(self):
        self._atoms_stale = True

    def _compute_atom_expectations(self):
        if not self._atoms_stale:
            return
        tau = (
            self.kappa0 * self.m0[None, :]
            + self.kappa_hat[:, None] * self.s_hat
        )
        self.c_hat = np.linalg.norm(tau, axis=1)
        self.m_hat = np.where(
            self.c_hat[:, None] > 1e-12,
            tau / np.maximum(self.c_hat[:, None], 1e-12),
            self.m0[None, :],
        )
        self.A_c = _A_p(self.p, self.c_hat)
        self.E_mu = self.A_c[:, None] * self.m_hat
        self.W_lik = self.kappa_hat[:, None] * self.E_mu
        self.log_C_k = _log_Cp(self.p, self.kappa_hat)
        self._atoms_stale = False

    def _expected_log_lik(self, Yb):
        self._compute_atom_expectations()
        n = Yb.shape[0]
        if n <= max(20000, self.vmf_chunk_size):
            Yu = _as_unit_f64(Yb, normalize=self.normalize_input)
            return Yu @ self.W_lik.T + self.log_C_k[None, :]
        out = np.empty((n, self.T), dtype=np.float64)
        bs = self.vmf_chunk_size
        WT = self.W_lik.T
        for i in range(0, n, bs):
            Yu = _as_unit_f64(Yb[i : i + bs], normalize=self.normalize_input)
            out[i : i + bs] = Yu @ WT + self.log_C_k[None, :]
        return out

    def _atom_stats(self, Yb, w, scale):
        Yu = _as_unit_f64(Yb, normalize=self.normalize_input)
        Nk = scale * w.sum(axis=0)
        s = scale * (np.ascontiguousarray(w.T) @ Yu)
        return Nk, s

    def _blend_atoms(self, rho, Yb, w, scale):
        Nk_c, s_c = self._atom_stats(Yb, w, scale)
        self.Nk_hat = (1.0 - rho) * self.Nk_hat + rho * Nk_c
        self.s_hat = (1.0 - rho) * self.s_hat + rho * s_c
        self._invalidate_atoms()

        if self.learn_shared_kappa:
            self._compute_atom_expectations()
            N_tot = float(np.sum(self.Nk_hat))
            if N_tot > 1e-12:
                R_num = float(np.sum(self.E_mu * self.s_hat))
                R_raw = float(np.clip(R_num / N_tot, 1e-4, 1.0 - 1e-4))
                n0 = self.kappa_prior_n
                R_reg = (N_tot * R_raw + n0 * self.kappa_prior_R) / (N_tot + n0)
                kappa_new = float(
                    np.clip(_inv_A_p(self.p, R_reg), self.kappa_min, self.kappa_max)
                )
                self.kappa_hat[:] = kappa_new
                self._invalidate_atoms()

    def _log_prior_kappa(self) -> float:
        if not self.learn_shared_kappa or self.kappa_prior_n <= 0.0:
            return 0.0
        k = float(self.kappa_hat[0])
        log_p = (
            self.kappa_prior_n * float(_log_Cp(self.p, k))
            + self.kappa_prior_n * self.kappa_prior_R * k
            - self._log_Z_kappa
        )
        return float(log_p)

    def _kl_atoms(self):
        self._compute_atom_expectations()
        log_C_q = _log_Cp(self.p, self.c_hat)
        log_C_p = _log_Cp(self.p, self.kappa0)
        dot = self.m_hat @ self.m0
        kl = log_C_q - log_C_p + self.A_c * (self.c_hat - self.kappa0 * dot)
        return np.maximum(kl, 0.0)

    def component_means(self):
        self._compute_atom_expectations()
        return self.m_hat.copy()

    def _predict_log_lik(self, Y_new, weights, eps=1e-12):
        self._compute_atom_expectations()
        w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
        w = w / w.sum()
        log_w = np.log(np.maximum(w, eps))
        M_k = (self.kappa_hat[:, None] * self.m_hat).T
        cst = self.log_C_k + log_w
        n = Y_new.shape[0]
        bs = self.vmf_chunk_size
        tot = 0.0
        for i in range(0, n, bs):
            Yu = _as_unit_f64(Y_new[i : i + bs], normalize=self.normalize_input)
            lp = Yu @ M_k + cst[None, :]
            tot += float(np.sum(logsumexp(lp, axis=1)))
        return tot / n

    def _atom_init(self, Y0, scale, random_state, mode="multiscale_random", k_init=None):
        if mode in ("random", "multiscale_random"):
            k_eff = self.T if (mode == "random" and k_init is None) else k_init
            self.Nk_hat, self.s_hat, self.kappa_hat = init_vmf_atoms_random(
                Y0,
                self.T,
                self.kappa_init,
                scale,
                random_state,
                k_init=k_eff,
                normalize_input=self.normalize_input,
            )
        elif mode == "multiscale_kmeans":
            k_eff = (
                self.T
                if k_init is None
                else max(1, min(int(k_init), self.T, Y0.shape[0]))
            )
            self.Nk_hat, self.s_hat, self.kappa_hat = init_vmf_atoms(
                Y0,
                self.T,
                self.kappa_init,
                scale,
                random_state,
                n_seeds=3,
                n_refine=15,
                k_init=k_eff,
                normalize_input=self.normalize_input,
            )
        else:
            self.Nk_hat, self.s_hat, self.kappa_hat = init_vmf_atoms(
                Y0,
                self.T,
                self.kappa_init,
                scale,
                random_state,
                n_seeds=3,
                n_refine=15,
                normalize_input=self.normalize_input,
            )
        self._invalidate_atoms()
