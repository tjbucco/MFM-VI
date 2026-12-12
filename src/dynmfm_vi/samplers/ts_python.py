"""
ts_sampler_dynmfm.py

Python translation and CAVI-matched adaptation of `TS_sampler_dynMFM_mult.R`
(Telescoping Sampler for Dynamic Mixtures of Finite Mixtures,
Frühwirth-Schnatter, Malsiner-Walli, & Grün, Bayesian Analysis 2021).

Conventions (Python vs R)
-------------------------
- Data matrix `Y` has shape `(N, p)` (N observations, p features), whereas the
  reference R script stores `Y` transposed as `p x T`.
- Latent allocations `S` are 0-indexed integers in `{0, ..., K - 1}`.
- Component counts `k` (K) and occupied cluster counts `k_plus` (K_+) are
  positive integers in `{1, ..., trunc}`.

Supported Model Modes
---------------------
1. `model="hierarchical_f"` (exact translation of `TS_sampler_dynMFM_mult.R`):
   - K - 1 ~ BNB(a_lambda=1, a_pi=4, b_pi=3) truncated at `trunc` (default 100)
   - alpha ~ F(adf1=6, adf2=3)
   - eta | K, alpha ~ Dir_K(alpha / K)
   - mu_k ~ N(b0, B0), with b0 = median(Y), B0 = diag(R0^2), R0 = range(Y)
   - Sigma_k^{-1} ~ W_FS(c0, C0),  C0 ~ W_FS(g0, G0)
     where c0 = 2.5 + (p - 1)/2, g0 = 0.5 + (p - 1)/2,
     G0 = (100 * g0 / c0) * diag(1 / R0^2)
     (using standard Wishart df = 2*c0, scale = 0.5 * C0^{-1}, matching `bayesm::rwishart`).

2. `model="niw_gamma"` (adapted to match CAVI_MFM / CAVIMFM_journalpaper.tex):
   - K - 1 ~ BNB(a_lambda, a_pi, b_pi) truncated at `trunc` (= T)
   - alpha ~ Gamma(a0, b0)  [shape a0, rate b0]
   - eta | K, alpha ~ Dir_K(alpha / K)
   - Sigma_k ~ InvWishart_std(nu0, B0),  mu_k | Sigma_k ~ N(m0, Sigma_k / beta0)
     (conjugate Normal-Inverse-Wishart prior; Step 2(a) uses exact block Gibbs
      draws from the conjugate NIW posterior, Step 2(b) is omitted, Step 3(b) uses
      the Gamma prior on alpha, and Step 4(a) samples empty components from NIW).
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.special import betaln, gammaln, logsumexp
from sklearn.cluster import KMeans


# ---------------------------------------------------------------------------
# Mathematical & sampling helpers
# ---------------------------------------------------------------------------
def log_bnb_pmf(k_vals: np.ndarray, a_lambda: float, a_pi: float, b_pi: float) -> np.ndarray:
    """
    Log pmf of K where K - 1 ~ BNB(a_lambda, a_pi, b_pi), evaluated at integer k_vals >= 1.
    Matches R `lp_k`:
        lgamma(a_l + k - 1) + lbeta(a_l + a_pi, k - 1 + b_pi)
        - lgamma(a_l) - lgamma(k) - lbeta(a_pi, b_pi)
    and `scipy.stats.betanbinom.logpmf(k - 1, a_lambda, a_pi, b_pi)`.
    """
    x = np.asarray(k_vals, dtype=float)
    return (
        gammaln(a_lambda + x - 1.0)
        + betaln(a_lambda + a_pi, x - 1.0 + b_pi)
        - gammaln(a_lambda)
        - gammaln(x)
        - betaln(a_pi, b_pi)
    )


def log_f_pdf(x: float, df1: float, df2: float) -> float:
    """Log density of F(df1, df2) up to constants (exact full logpdf included)."""
    r = df1 / df2
    return float(
        0.5 * df1 * np.log(r)
        - betaln(0.5 * df1, 0.5 * df2)
        + (0.5 * df1 - 1.0) * np.log(x)
        - 0.5 * (df1 + df2) * np.log1p(r * x)
    )


def _bartlett_lower_tri(df: float, p: int, rng: np.random.Generator) -> np.ndarray:
    """
    Lower-triangular Bartlett factor A such that A @ A.T ~ Wishart(df, I_p).
    Supports any real df > p - 1.
    """
    if df <= p - 1.0:
        raise ValueError(f"Wishart degrees of freedom df={df} must exceed p - 1 = {p - 1}.")
    A = np.zeros((p, p), dtype=float)
    # A[i, i]^2 ~ chi2(df - i) = 2 * Gamma((df - i) / 2, scale=1)
    idx = np.arange(p, dtype=float)
    diag_sq = 2.0 * rng.gamma(0.5 * (df - idx), scale=1.0)
    np.fill_diagonal(A, np.sqrt(diag_sq))
    if p > 1:
        tril_i, tril_j = np.tril_indices(p, k=-1)
        A[tril_i, tril_j] = rng.standard_normal(tril_i.size)
    return A


def sample_wishart_bartlett(
    df: float, scale_chol: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """
    Draw W ~ Wishart(df, V) where V = scale_chol @ scale_chol.T (scale_chol lower-tri).
    E[W] = df * V.
    """
    p = scale_chol.shape[0]
    A = _bartlett_lower_tri(df, p, rng)
    LA = scale_chol @ A
    W = LA @ LA.T
    return 0.5 * (W + W.T)


def sample_invwishart_bartlett(
    df: float,
    psi_chol: np.ndarray,
    rng: np.random.Generator,
    need_inv: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
    """
    Draw Sigma ~ InvWishart(df, Psi) where Psi = psi_chol @ psi_chol.T (psi_chol lower-tri).
    E[Sigma] = Psi / (df - p - 1) for df > p + 1, and Sigma^{-1} ~ Wishart(df, Psi^{-1}).

    Returns
    -------
    Sigma : (p, p) SPD matrix
    Sigma_inv : (p, p) SPD precision matrix (or None if `need_inv=False`)
    U_cov : (p, p) factor satisfying Sigma = U_cov @ U_cov.T (usable for N(mu, Sigma/beta))
    """
    p = psi_chol.shape[0]
    A = _bartlett_lower_tri(df, p, rng)
    # Sigma = psi_chol @ A^{-T} @ A^{-1} @ psi_chol.T => U_cov = psi_chol @ A^{-T}
    X = np.linalg.solve(A, psi_chol.T)
    U_cov = X.T
    Sigma = U_cov @ U_cov.T
    Sigma = 0.5 * (Sigma + Sigma.T)

    if not need_inv:
        return Sigma, None, U_cov

    # Sigma^{-1} = (psi_chol^{-T} @ A) @ (psi_chol^{-T} @ A).T
    M = np.linalg.solve(psi_chol.T, A)
    Sigma_inv = M @ M.T
    Sigma_inv = 0.5 * (Sigma_inv + Sigma_inv.T)
    return Sigma, Sigma_inv, U_cov


def sample_dirichlet_robust(
    alpha_vec: np.ndarray, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Draw eta ~ Dir(alpha_vec) in log-space so tiny concentration parameters (< 1)
    never underflow to exact zero or trigger log(0) = -inf.

    Uses the standard log-Gamma identity: for a < 1,
        Gamma(a, 1) = Gamma(a + 1, 1) * U^{1/a},   U ~ Uniform(0, 1),
    so log G = log Gamma(a + 1, 1) + log(U) / a.
    """
    a = np.asarray(alpha_vec, dtype=float)
    if a.size == 1:
        return np.ones(1, dtype=float), np.zeros(1, dtype=float)

    log_g = np.empty_like(a)
    small = a < 1.0
    if np.any(small):
        a_s = a[small]
        g_plus = rng.gamma(a_s + 1.0, scale=1.0)
        u = np.maximum(rng.random(a_s.size), 1e-300)
        log_g[small] = np.log(np.maximum(g_plus, 1e-300)) + np.log(u) / a_s
    if np.any(~small):
        g_l = rng.gamma(a[~small], scale=1.0)
        log_g[~small] = np.log(np.maximum(g_l, 1e-300))

    lse = float(logsumexp(log_g))
    log_eta = log_g - lse
    eta = np.exp(log_eta)
    eta /= eta.sum()
    return eta, log_eta


def mvn_logpdf_batch(Y: np.ndarray, means: np.ndarray, covs: np.ndarray) -> np.ndarray:
    """
    Evaluate log N(Y[n]; means[k], covs[k]) for all n=0..N-1, k=0..K-1.

    Parameters
    ----------
    Y : (N, p)
    means : (K, p)
    covs : (K, p, p)

    Returns
    -------
    log_lik : (N, K)
    """
    N, p = Y.shape
    K = means.shape[0]
    try:
        L = np.linalg.cholesky(covs)  # (K, p, p)
    except np.linalg.LinAlgError:
        eye_p = np.eye(p)
        covs_reg = covs.copy()
        for k in range(K):
            jitter = 1e-10
            for _ in range(6):
                try:
                    np.linalg.cholesky(covs_reg[k])
                    break
                except np.linalg.LinAlgError:
                    covs_reg[k] = covs_reg[k] + jitter * eye_p
                    jitter *= 10.0
        L = np.linalg.cholesky(covs_reg)

    logdet = 2.0 * np.sum(np.log(np.diagonal(L, axis1=1, axis2=2)), axis=1)  # (K,)
    const = p * np.log(2.0 * np.pi)

    # Chunk over components when buffer exceeds ~64 MB
    max_elems = 8_000_000
    chunk_k = max(1, min(K, max_elems // max(1, N * p)))
    log_lik = np.empty((N, K), dtype=float)
    for start in range(0, K, chunk_k):
        end = min(K, start + chunk_k)
        diff = Y[None, :, :] - means[start:end, None, :]  # (kc, N, p)
        # Solve L[k] @ Z[k] = diff[k].T -> shape (kc, p, N)
        Z = np.linalg.solve(L[start:end], np.transpose(diff, (0, 2, 1)))
        maha = np.sum(Z * Z, axis=1)  # (kc, N)
        log_lik[:, start:end] = (-0.5 * (const + logdet[start:end, None] + maha)).T
    return log_lik


def effective_sample_size(x: np.ndarray) -> float:
    """
    Estimate MCMC effective sample size (ESS) via FFT autocorrelation and
    Geyer's initial positive sequence truncation.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 4:
        return float(n)
    x_c = x - np.mean(x)
    var = float(np.dot(x_c, x_c) / n)
    if var <= 0.0:
        return float(n)

    n_fft = 1 << (2 * n - 1).bit_length()
    f_x = np.fft.rfft(x_c, n=n_fft)
    acf = np.fft.irfft(f_x * np.conjugate(f_x), n=n_fft)[:n]
    acf /= acf[0]

    # Sum pairs (Geyer's initial positive sequence)
    tau = 1.0
    for k in range(1, n - 1, 2):
        pair_sum = acf[k] + acf[k + 1]
        if pair_sum <= 0.0:
            break
        tau += 2.0 * pair_sum
    return float(max(1.0, min(float(n), n / tau)))


# ---------------------------------------------------------------------------
# Data generators matching TS_sampler_dynMFM_mult.R & paper benchmarks
# ---------------------------------------------------------------------------
def generate_simulated_8(
    N: int = 400,
    p: int = 2,
    seed: int = 12345,
    sep_scale: float = 1.0,
    eta: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate the 8-component Gaussian mixture dataset from `TS_sampler_dynMFM_mult.R`
    (lines 16-40) and SFS 2021 Appendix D.4.
    `sep_scale` scales the cluster mean grid relative to its centroid (1.0 = original 4x5 spacing).
    `eta` optionally overrides the mixture weights (length 8); defaults to uniform 1/8.

    Returns Y (N, p), z (N,) 0-indexed, eta (8,), mu (8, p), sigma (8, p, p).
    """
    if p < 2 or p % 2 != 0:
        raise ValueError("generate_simulated_8 requires even p >= 2.")
    rng = np.random.default_rng(seed)
    base_mus = np.array([
        [2.0, 0.0],
        [2.0, 5.0],
        [6.0, 0.0],
        [6.0, 5.0],
        [10.0, 0.0],
        [10.0, 5.0],
        [14.0, 0.0],
        [14.0, 5.0],
    ], dtype=float)
    if sep_scale != 1.0:
        center = base_mus.mean(axis=0, keepdims=True)
        base_mus = center + float(sep_scale) * (base_mus - center)
    n_rep = p // 2
    if n_rep > 1:
        # Match Appendix D.4: replicate 2D grid & divide by sqrt(n_rep) to preserve pairwise distances
        mus = np.tile(base_mus, (1, n_rep)) / np.sqrt(n_rep)
    else:
        mus = base_mus
    if eta is None:
        eta_vec = np.full(8, 0.125, dtype=float)
    else:
        eta_vec = np.asarray(eta, dtype=float).copy()
        if eta_vec.shape != (8,) or np.any(eta_vec < 0.0) or eta_vec.sum() <= 0.0:
            raise ValueError("eta must be a non-negative length-8 weight vector with positive sum.")
        eta_vec /= eta_vec.sum()
    sigmas = np.broadcast_to(np.eye(p), (8, p, p)).copy()
    z = rng.choice(8, size=N, replace=True, p=eta_vec)
    Y = mus[z] + rng.standard_normal((N, p))
    return Y, z, eta_vec, mus, sigmas


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------
@dataclass
class TelescopingSamplerResult:
    """Stores draws and timing/diagnostics from `TelescopingSamplerDynMFM.run()`."""

    model: str
    n_sim: int
    n_obs: int
    p: int
    trunc: int
    store_start_idx: int

    k: np.ndarray
    k_plus: np.ndarray
    a: np.ndarray
    rho: np.ndarray
    accepted: np.ndarray

    # Stored iterations (from store_start_idx to n_sim - 1)
    means: List[np.ndarray]
    covs: List[np.ndarray]
    N_counts: List[np.ndarray]
    S: np.ndarray
    eta: List[np.ndarray]
    C0: Optional[List[np.ndarray]] = None

    elapsed_sec: float = 0.0
    step_timings: Dict[str, float] = field(default_factory=dict)
    hyperparams: Dict[str, Any] = field(default_factory=dict)

    def post_burnin_indices(self, burnin_frac: float = 0.1) -> np.ndarray:
        """Return global iteration indices [burnin, n_sim) matching R `(Burnin+1):Nsim`."""
        burnin = int(np.floor(burnin_frac * self.n_sim))
        if burnin < self.store_start_idx:
            raise ValueError(
                f"burnin={burnin} precedes store_start_idx={self.store_start_idx}; "
                "pass store_burnin=True or larger burnin_frac."
            )
        return np.arange(burnin, self.n_sim, dtype=int)

    def stored_offset(self, global_iter: int) -> int:
        return int(global_iter) - self.store_start_idx

    def predictive_log_lik(
        self, Y_new: np.ndarray, burnin_frac: float = 0.1, thin: int = 1
    ) -> float:
        """
        Monte Carlo posterior predictive log-likelihood averaged over rows of `Y_new`:
            (1 / N_new) * sum_n log ( (1 / M) * sum_m sum_{k=1}^{K^(m)} eta_k^(m) N(y_n; mu_k^(m), Sigma_k^(m)) )
        """
        Y_new = np.asarray(Y_new, dtype=float)
        if Y_new.ndim == 1:
            Y_new = Y_new[:, None]
        post_idx = self.post_burnin_indices(burnin_frac)[:: max(1, int(thin))]
        M = post_idx.size
        if M == 0:
            raise ValueError("No post-burn-in draws available for predictive_log_lik.")

        n_new = Y_new.shape[0]
        log_pred_draws = np.empty((M, n_new), dtype=float)
        for idx_m, gg in enumerate(post_idx):
            off = self.stored_offset(int(gg))
            mu_g = self.means[off]
            cov_g = self.covs[off]
            eta_g = self.eta[off]
            log_lik = mvn_logpdf_batch(Y_new, mu_g, cov_g)  # (N_new, K)
            log_w = np.log(np.maximum(eta_g, 1e-300))[None, :]
            log_pred_draws[idx_m] = logsumexp(log_lik + log_w, axis=1)

        log_pred = logsumexp(log_pred_draws, axis=0) - np.log(float(M))
        return float(np.mean(log_pred))


# ---------------------------------------------------------------------------
# Telescoping Sampler for Dynamic MFM
# ---------------------------------------------------------------------------
class TelescopingSamplerDynMFM:
    """
    Telescoping Gibbs Sampler (Frühwirth-Schnatter, Malsiner-Walli, & Grün, 2021)
    for Multivariate Gaussian Dynamic Mixtures of Finite Mixtures.

    Supports both:
      - `model="hierarchical_f"` (faithful translation of `TS_sampler_dynMFM_mult.R`)
      - `model="niw_gamma"` (adapted to share the exact same model as `CAVI_MFM_Gaussian`)
    """

    def __init__(
        self,
        Y: np.ndarray,
        model: str = "niw_gamma",
        trunc: Optional[int] = None,
        k0: int = 15,
        # BNB prior on K - 1
        a_l: float = 1.0,
        a_pi: float = 4.0,
        b_pi: float = 3.0,
        # F(adf1, adf2) prior on alpha (hierarchical_f mode)
        adf1: float = 6.0,
        adf2: float = 3.0,
        # Gamma(a0, b0) prior on alpha_eta (niw_gamma mode: shape a0, rate b0)
        a0: float = 1.0,
        b0: float = 0.3,
        # NIW prior on (mu_k, Sigma_k) (niw_gamma mode)
        m0: Optional[np.ndarray] = None,
        beta0: float = 0.05,
        nu0: Optional[float] = None,
        B0: Optional[np.ndarray] = None,
        # MH random-walk proposal SD on log(alpha), and initialization mode
        proposal_sd: Optional[float] = None,
        init_means: Optional[str] = None,
        random_state: int = 12345,
    ):
        Y = np.asarray(Y, dtype=float)
        if Y.ndim != 2:
            raise ValueError(f"Expected 2D array Y of shape (N, p), got shape {Y.shape}.")
        if not np.all(np.isfinite(Y)):
            raise ValueError("All entries of Y must be finite.")
        self.Y = Y
        self.N, self.p = Y.shape
        if self.N < 2 or self.p < 1:
            raise ValueError(f"Need N >= 2 and p >= 1, got N={self.N}, p={self.p}.")

        if model not in ("hierarchical_f", "niw_gamma"):
            raise ValueError(f"Unknown model={model!r}; expected 'hierarchical_f' or 'niw_gamma'.")
        self.model = model

        if init_means is None:
            init_means = "prior" if model == "hierarchical_f" else "kmeans"
        if init_means not in ("prior", "kmeans"):
            raise ValueError(f"Unknown init_means={init_means!r}; expected 'prior' or 'kmeans'.")
        self.init_means = init_means

        if trunc is None:
            trunc = 100 if model == "hierarchical_f" else 15
        self.trunc = int(trunc)
        if self.trunc < 1:
            raise ValueError("trunc must be >= 1.")

        self.k0 = int(min(k0, self.N, self.trunc))
        if self.k0 < 1:
            raise ValueError("k0 must be >= 1.")

        self.a_l = float(a_l)
        self.a_pi = float(a_pi)
        self.b_pi = float(b_pi)

        self.adf1 = float(adf1)
        self.adf2 = float(adf2)
        self.a0 = float(a0)
        self.b0 = float(b0)

        if proposal_sd is None:
            proposal_sd = 0.35 if model == "hierarchical_f" else 1.0
        self.proposal_sd = float(proposal_sd)
        self.random_state = int(random_state)
        self._emp_cov = np.atleast_2d(np.cov(self.Y, rowvar=False))

        # Component parameter priors
        if self.model == "hierarchical_f":
            self.b0_loc = np.median(self.Y, axis=0)
            R0 = np.ptp(self.Y, axis=0)
            if np.any(R0 <= 0.0):
                raise ValueError("Each variable must have a positive range for the hierarchical_f prior.")
            self.R0 = R0
            self.B0_loc = np.diag(R0 ** 2)
            self.B0_loc_inv = np.diag(1.0 / (R0 ** 2))
            self.B0_loc_chol = np.diag(R0)
            self.c0 = 2.5 + (self.p - 1.0) / 2.0
            self.g0 = 0.5 + (self.p - 1.0) / 2.0
            self.G0 = (100.0 * self.g0 / self.c0) * np.diag(1.0 / (R0 ** 2))
        else:
            self.beta0 = float(beta0)
            self.nu0 = float(self.p + 4 if nu0 is None else nu0)
            if self.nu0 <= self.p - 1.0:
                raise ValueError(f"nu0={self.nu0} must exceed p - 1 = {self.p - 1}.")
            self.m0 = self.Y.mean(axis=0) if m0 is None else np.asarray(m0, dtype=float).copy()
            if B0 is None:
                emp_cov = np.atleast_2d(np.cov(self.Y, rowvar=False))
                self.B0_niw = emp_cov * (self.nu0 - self.p - 1.0)
            else:
                self.B0_niw = np.asarray(B0, dtype=float).copy()
            self.B0_niw = 0.5 * (self.B0_niw + self.B0_niw.T)
            self.B0_niw_chol = np.linalg.cholesky(self.B0_niw)
            self._m0_outer = self.beta0 * np.outer(self.m0, self.m0)

        # Precompute prior log p_T(K) on K = 1..trunc
        self._all_k = np.arange(1, self.trunc + 1, dtype=int)
        self._log_pK_all = log_bnb_pmf(self._all_k, self.a_l, self.a_pi, self.b_pi)

    def _initialize_state(self, rng: np.random.Generator) -> Dict[str, Any]:
        k_init = self.k0
        eta_init = np.full(k_init, 1.0 / k_init, dtype=float)
        log_eta_init = np.log(eta_init)

        if self.model == "hierarchical_f":
            a_init = float(rng.f(self.adf1, self.adf2))
        else:
            a_init = float(rng.gamma(self.a0, scale=1.0 / self.b0))
        a_init = max(a_init, 1e-6)

        km = KMeans(n_clusters=k_init, n_init=30, max_iter=300, random_state=self.random_state)
        S_init = km.fit_predict(self.Y).astype(np.int32)
        N_init = np.bincount(S_init, minlength=k_init).astype(np.int32)

        if self.model == "hierarchical_f":
            C0_init = self.g0 * np.linalg.inv(self.G0)
            if self.init_means == "kmeans":
                means_init = km.cluster_centers_.copy()
            else:
                means_init = (
                    self.b0_loc[None, :]
                    + rng.standard_normal((k_init, self.p)) @ self.B0_loc_chol.T
                )
            covs_init = np.broadcast_to(0.5 * C0_init, (k_init, self.p, self.p)).copy()
        else:
            if self.init_means == "kmeans":
                means_init = km.cluster_centers_.copy()
                covs_init = np.broadcast_to(0.5 * self._emp_cov, (k_init, self.p, self.p)).copy()
            else:
                means_init = np.empty((k_init, self.p), dtype=float)
                covs_init = np.empty((k_init, self.p, self.p), dtype=float)
                for j in range(k_init):
                    Sig, _, U = sample_invwishart_bartlett(
                        self.nu0, self.B0_niw_chol, rng, need_inv=False
                    )
                    covs_init[j] = Sig
                    means_init[j] = self.m0 + (U @ rng.standard_normal(self.p)) / np.sqrt(self.beta0)
            C0_init = None

        return dict(
            k=k_init,
            k_plus=k_init,
            a=a_init,
            eta=eta_init,
            log_eta=log_eta_init,
            S=S_init,
            N_counts=N_init,
            means=means_init,
            covs=covs_init,
            C0=C0_init,
        )

    def _log_prior_alpha(self, x: float) -> float:
        if self.model == "hierarchical_f":
            return log_f_pdf(x, self.adf1, self.adf2)
        return (self.a0 - 1.0) * np.log(x) - self.b0 * x

    def run(
        self,
        n_sim: int = 50000,
        burnin_frac: float = 0.1,
        store_burnin: bool = False,
        verbose: bool = False,
        progress_every: int = 5000,
        seed: Optional[int] = None,
    ) -> TelescopingSamplerResult:
        """
        Run the telescoping MCMC sampler for `n_sim` total iterations (iteration 0 is initialization,
        iterations 1..n_sim-1 are Gibbs/MH sweeps, matching R's `1:Nsim` loop).
        """
        n_sim = int(n_sim)
        if n_sim < 2:
            raise ValueError("n_sim must be >= 2.")
        rng = np.random.default_rng(self.random_state if seed is None else int(seed))
        burnin_idx = int(np.floor(burnin_frac * n_sim))
        store_start = 0 if store_burnin else burnin_idx
        n_store = n_sim - store_start

        t_start = time.perf_counter()
        timings = {"step1_alloc": 0.0, "step2_params": 0.0, "step3_K_alpha": 0.0, "step4_empty_eta": 0.0}

        state = self._initialize_state(rng)
        k_curr = state["k"]
        k_plus_curr = state["k_plus"]
        a_curr = state["a"]
        eta_curr = state["eta"]
        log_eta_curr = state["log_eta"]
        S_curr = state["S"]
        N_curr = state["N_counts"]
        means_curr = state["means"]
        covs_curr = state["covs"]
        C0_curr = state["C0"]

        k_trace = np.zeros(n_sim, dtype=np.int32)
        k_plus_trace = np.zeros(n_sim, dtype=np.int32)
        a_trace = np.zeros(n_sim, dtype=float)
        rho_trace = np.zeros(n_sim, dtype=float)
        acc_trace = np.zeros(n_sim, dtype=np.int8)

        k_trace[0] = k_curr
        k_plus_trace[0] = k_plus_curr
        a_trace[0] = a_curr

        means_store: List[np.ndarray] = []
        covs_store: List[np.ndarray] = []
        N_store: List[np.ndarray] = []
        eta_store: List[np.ndarray] = []
        C0_store: Optional[List[np.ndarray]] = [] if self.model == "hierarchical_f" else None
        S_store = np.empty((n_store, self.N), dtype=np.int16 if self.trunc < 32767 else np.int32)

        if store_start == 0:
            means_store.append(means_curr.copy())
            covs_store.append(covs_curr.copy())
            N_store.append(N_curr.copy())
            eta_store.append(eta_curr.copy())
            S_store[0] = S_curr
            if C0_store is not None:
                C0_store.append(C0_curr.copy())

        Y = self.Y
        N, p = self.N, self.p
        trunc = self.trunc
        s_prop = self.proposal_sd

        for g in range(1, n_sim):
            if verbose and progress_every and (g % progress_every == 0):
                print(f"[TS] iteration {g}/{n_sim} (K={k_curr}, K+={k_plus_curr}, alpha={a_curr:.3f})")

            # ------------------------------------------------------------------
            # Step 1: Update partition C (sample S and relabel non-empty first)
            # ------------------------------------------------------------------
            t0 = time.perf_counter()
            log_lik = mvn_logpdf_batch(Y, means_curr, covs_curr)  # (N, k_curr)
            logmat = log_eta_curr[None, :] + log_lik
            logmat -= np.max(logmat, axis=1, keepdims=True)
            probs = np.exp(logmat)
            probs /= np.sum(probs, axis=1, keepdims=True)
            cum = np.cumsum(probs, axis=1)
            cum[:, -1] = 1.0
            u = rng.random((N, 1))
            S_curr = np.minimum((u > cum).sum(axis=1), k_curr - 1).astype(np.int32)

            N_raw = np.bincount(S_curr, minlength=k_curr).astype(np.int32)
            ikp = np.flatnonzero(N_raw > 0)
            ke1 = np.flatnonzero(N_raw == 0)
            k_plus_curr = int(ikp.size)
            indices = np.concatenate([ikp, ke1])

            N_occ = N_raw[ikp]
            means_old_occ = means_curr[ikp]
            new_labels = np.empty(k_curr, dtype=np.int32)
            new_labels[indices] = np.arange(k_curr, dtype=np.int32)
            S_curr = new_labels[S_curr]
            timings["step1_alloc"] += time.perf_counter() - t0

            # ------------------------------------------------------------------
            # Step 2: Update parameters of the K_+ non-empty components
            # ------------------------------------------------------------------
            t0 = time.perf_counter()
            means_occ = np.empty((k_plus_curr, p), dtype=float)
            covs_occ = np.empty((k_plus_curr, p, p), dtype=float)

            # Group observation indices via argsort (avoids K_+ full scans of S_curr)
            order = np.argsort(S_curr, kind="mergesort")
            Y_sorted = Y[order]
            split_pts = np.cumsum(N_occ)

            if self.model == "hierarchical_f":
                Varsum = np.zeros((p, p), dtype=float)
                start_idx = 0
                for j in range(k_plus_curr):
                    end_idx = int(split_pts[j])
                    Yj = Y_sorted[start_idx:end_idx]
                    start_idx = end_idx
                    nj = int(N_occ[j])

                    res = Yj - means_old_occ[j]
                    sum2 = res.T @ res
                    CK = C0_curr + 0.5 * sum2
                    CK = 0.5 * (CK + CK.T)
                    ck = self.c0 + 0.5 * nj
                    CK_chol = np.linalg.cholesky(2.0 * CK)
                    Sig_j, Sig_inv_j, _ = sample_invwishart_bartlett(2.0 * ck, CK_chol, rng)
                    covs_occ[j] = Sig_j
                    Varsum += Sig_inv_j

                    yk_m = Yj.mean(axis=0)
                    BK_inv = self.B0_loc_inv + nj * Sig_inv_j
                    BK_inv = 0.5 * (BK_inv + BK_inv.T)
                    BK = np.linalg.inv(BK_inv)
                    BK = 0.5 * (BK + BK.T)
                    rhs = self.B0_loc_inv @ self.b0_loc + nj * (Sig_inv_j @ yk_m)
                    bk = BK @ rhs
                    BK_chol = np.linalg.cholesky(BK)
                    means_occ[j] = bk + BK_chol @ rng.standard_normal(p)

                # Step 2(b): update hyperparameter matrix C0
                V1 = self.G0 + Varsum
                V1 = 0.5 * (V1 + V1.T)
                V1_inv = np.linalg.inv(V1)
                V1_inv = 0.5 * (V1_inv + V1_inv.T)
                scale_C0_chol = np.linalg.cholesky(0.5 * V1_inv)
                nu1 = self.g0 + k_plus_curr * self.c0
                C0_curr = sample_wishart_bartlett(2.0 * nu1, scale_C0_chol, rng)
            else:
                # Conjugate block Gibbs draw from NIW(m_j, beta_j, nu_j, B_j)
                start_idx = 0
                for j in range(k_plus_curr):
                    end_idx = int(split_pts[j])
                    Yj = Y_sorted[start_idx:end_idx]
                    start_idx = end_idx
                    nj = float(N_occ[j])

                    yk_m = Yj.mean(axis=0)
                    centered = Yj - yk_m
                    Sk = centered.T @ centered
                    beta_j = self.beta0 + nj
                    nu_j = self.nu0 + nj
                    m_j = (self.beta0 * self.m0 + nj * yk_m) / beta_j
                    diff_m = yk_m - self.m0
                    B_j = self.B0_niw + Sk + (self.beta0 * nj / beta_j) * np.outer(diff_m, diff_m)
                    B_j = 0.5 * (B_j + B_j.T)
                    B_j_chol = np.linalg.cholesky(B_j)

                    Sig_j, _, U_j = sample_invwishart_bartlett(
                        nu_j, B_j_chol, rng, need_inv=False
                    )
                    covs_occ[j] = Sig_j
                    means_occ[j] = m_j + (U_j @ rng.standard_normal(p)) / np.sqrt(beta_j)

            timings["step2_params"] += time.perf_counter() - t0

            # ------------------------------------------------------------------
            # Step 3: Draw new K | C, alpha and alpha | C, K
            # ------------------------------------------------------------------
            t0 = time.perf_counter()
            if k_plus_curr > trunc:
                raise RuntimeError(f"K_+={k_plus_curr} exceeds truncation level trunc={trunc}.")

            K_vals = self._all_k[k_plus_curr - 1 :]  # k_plus_curr .. trunc
            lp_k = self._log_pK_all[k_plus_curr - 1 :]
            lrat1 = (
                k_plus_curr * np.log(a_curr)
                + gammaln(K_vals + 1.0)
                - k_plus_curr * np.log(K_vals)
                - gammaln(K_vals - k_plus_curr + 1.0)
            )
            inv_K = a_curr / K_vals[None, :]
            logsumK = np.sum(
                gammaln(N_occ[:, None] + inv_K) - gammaln(1.0 + inv_K),
                axis=0,
            )
            lpK = lp_k + lrat1 + logsumK
            pK = np.exp(lpK - np.max(lpK))
            pK /= pK.sum()
            k_curr = int(rng.choice(K_vals, p=pK))

            # Step 3(b): Random-walk MH on log(alpha)
            la_p = np.log(a_curr) + rng.normal(0.0, s_prop)
            a_p = float(np.exp(la_p))

            def _log_post_alpha_body(x: float) -> float:
                logpa = self._log_prior_alpha(x)
                logpa1 = gammaln(x) - gammaln(N + x) + k_plus_curr * np.log(x)
                xk = x / k_curr
                logsuma2 = float(np.sum(gammaln(N_occ + xk) - gammaln(1.0 + xk)))
                return logpa + logpa1 + logsuma2 + np.log(x)

            lrho = _log_post_alpha_body(a_p) - _log_post_alpha_body(a_curr)
            rho_val = min(0.0, float(lrho)) if np.isfinite(lrho) else -np.inf
            accept = int(np.isfinite(lrho) and (np.log(max(rng.random(), 1e-300)) < rho_val))
            if accept == 1:
                a_curr = a_p
            timings["step3_K_alpha"] += time.perf_counter() - t0

            # ------------------------------------------------------------------
            # Step 4: Add K - K_+ empty components from prior and draw eta_K
            # ------------------------------------------------------------------
            t0 = time.perf_counter()
            if k_curr > k_plus_curr:
                ke = k_curr - k_plus_curr
                N_curr = np.concatenate([N_occ, np.zeros(ke, dtype=np.int32)])
                means_empty = np.empty((ke, p), dtype=float)
                covs_empty = np.empty((ke, p, p), dtype=float)
                if self.model == "hierarchical_f":
                    C0_scaled_chol = np.linalg.cholesky(2.0 * C0_curr)
                    for j in range(ke):
                        covs_empty[j], _, _ = sample_invwishart_bartlett(
                            2.0 * self.c0, C0_scaled_chol, rng, need_inv=False
                        )
                    means_empty = self.b0_loc[None, :] + rng.standard_normal((ke, p)) @ self.B0_loc_chol.T
                else:
                    for j in range(ke):
                        Sig_e, _, U_e = sample_invwishart_bartlett(
                            self.nu0, self.B0_niw_chol, rng, need_inv=False
                        )
                        covs_empty[j] = Sig_e
                        means_empty[j] = self.m0 + (U_e @ rng.standard_normal(p)) / np.sqrt(self.beta0)
                means_curr = np.vstack([means_occ, means_empty])
                covs_curr = np.concatenate([covs_occ, covs_empty], axis=0)
            else:
                N_curr = N_occ
                means_curr = means_occ
                covs_curr = covs_occ

            et = a_curr / k_curr + N_curr
            eta_curr, log_eta_curr = sample_dirichlet_robust(et, rng)
            timings["step4_empty_eta"] += time.perf_counter() - t0

            # ------------------------------------------------------------------
            # Record state
            # ------------------------------------------------------------------
            k_trace[g] = k_curr
            k_plus_trace[g] = k_plus_curr
            a_trace[g] = a_curr
            rho_trace[g] = rho_val
            acc_trace[g] = accept

            if g >= store_start:
                means_store.append(means_curr.copy())
                covs_store.append(covs_curr.copy())
                N_store.append(N_curr.copy())
                eta_store.append(eta_curr.copy())
                S_store[g - store_start] = S_curr
                if C0_store is not None:
                    C0_store.append(C0_curr.copy())

        elapsed = time.perf_counter() - t_start
        hyper = dict(
            a_l=self.a_l, a_pi=self.a_pi, b_pi=self.b_pi,
            proposal_sd=self.proposal_sd, k0=self.k0, trunc=self.trunc,
        )
        if self.model == "hierarchical_f":
            hyper.update(adf1=self.adf1, adf2=self.adf2, c0=self.c0, g0=self.g0)
        else:
            hyper.update(a0=self.a0, b0=self.b0, beta0=self.beta0, nu0=self.nu0)

        return TelescopingSamplerResult(
            model=self.model,
            n_sim=n_sim,
            n_obs=N,
            p=p,
            trunc=trunc,
            store_start_idx=store_start,
            k=k_trace,
            k_plus=k_plus_trace,
            a=a_trace,
            rho=rho_trace,
            accepted=acc_trace,
            means=means_store,
            covs=covs_store,
            N_counts=N_store,
            S=S_store,
            eta=eta_store,
            C0=C0_store,
            elapsed_sec=elapsed,
            step_timings=timings,
            hyperparams=hyper,
        )
