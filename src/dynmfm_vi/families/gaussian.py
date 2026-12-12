"""Gaussian components with unknown mean and precision (Normal-Wishart).

    y_i | z_i = k  ~  N(mu_k, Lambda_k^{-1})
    Lambda_k       ~  W(nu0, B0^{-1})
    mu_k | Lambda_k~  N(m0, (beta0 Lambda_k)^{-1})

q(mu_k, Lambda_k) = N(mu_k | m_k, (beta_k Lambda_k)^{-1}) W(Lambda_k | nu_k, C_k^{-1})

This is the zero-mean Wishart family of the original code with the mean freed.
Zero-mean components can only distinguish clusters by their scale about the
origin, which is wrong for anything whose groups differ in location -- digits,
flow cytometry, essentially any real clustering problem.

Parameterisation
----------------
Atoms are stored as *blended expected sufficient statistics*

    Nk_hat (T,)      s_hat (T, D)      S_hat (T, D, D)
      = sum_i r_ik     = sum_i r_ik y_i  = sum_i r_ik y_i y_i^T

and the natural parameters are derived from them:

    beta_k = beta0 + Nk          nu_k = nu0 + Nk
    m_k    = (beta0 m0 + s_k) / beta_k
    C_k    = B0 + S_k + beta0 m0 m0^T - beta_k m_k m_k^T

The last identity is the usual
    C_k = B0 + N_k S_k^{emp} + (beta0 N_k / (beta0 + N_k))(xbar - m0)(xbar - m0)^T
rewritten so that it is affine in (Nk, s, S).  That matters: the SVI global
step is a natural-gradient step, which is a convex combination in expected
sufficient statistic space, so blending (Nk, s, S) is exactly correct and
needs no special handling.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["LOKY_MAX_CPU_COUNT"] = "6"

import numpy as np
from scipy.special import psi, gammaln, multigammaln
from sklearn.cluster import KMeans

from dynmfm_vi.init_utils import sample_random_active_k

__all__ = ["NormalWishartAtoms", "IndependentNormalWishartAtoms", "init_gaussian_atoms"]


class NormalWishartAtoms:
    """Drop-in replacement for BetaBernoulliAtoms."""

    _atom_params = ("Nk_hat", "s_hat", "S_hat")
    _family = "gaussian"

    # ---- setup ----
    def _setup_atoms(self, nu0=None, sF=1.0, beta0=0.01, m0=None,
                     B0=None, B0_mode="identity"):
        """B0_mode:
            "identity" -- B0 = sF * I   (scale depends on how you scaled X)
            "cov"      -- B0 = sF * Cov(X), m0 = mean(X) unless given.
                          Makes the prior affine-equivariant, so results no
                          longer depend on per-marker standardisation.
            "cavi_genmix_example" -- B0 = (self.nu0 - D - 1.0) * Cov(X), m0 = mean(X) unless given.
        If `B0` is provided explicitly, it overrides `B0_mode` (and `m0` defaults to zeros)."""
        D = self.p
        self.sF = float(sF)
        self.B0_mode = B0_mode
        if B0 is not None:
            default_nu0 = D + 4 if B0_mode == "cavi_genmix_example" else D + 2
            self.nu0 = float(default_nu0 if nu0 is None else nu0)
            if self.nu0 <= D - 1:
                raise ValueError(f"nu0 must exceed p - 1 = {D - 1}")
            self.B0 = np.asarray(B0, float).copy()
            if self.B0.shape != (D, D):
                raise ValueError(f"B0 must have shape ({D}, {D}), got {self.B0.shape}")
        elif B0_mode == "cavi_genmix_example":
            self.nu0 = float(D + 4 if nu0 is None else nu0)
            if self.nu0 <= D - 1:
                raise ValueError(f"nu0 must exceed p - 1 = {D - 1}")
            emp_cov = np.atleast_2d(np.cov(self.Y, rowvar=False))
            self.B0 = emp_cov * (self.nu0 - D - 1.0)
            if m0 is None:
                m0 = self.Y.mean(axis=0)
        elif B0_mode == "cov":
            self.nu0 = float(D + 2 if nu0 is None else nu0)
            if self.nu0 <= D - 1:
                raise ValueError(f"nu0 must exceed p - 1 = {D - 1}")
            C = np.atleast_2d(np.cov(self.Y, rowvar=False)) + 1e-8 * np.eye(D)
            self.B0 = self.sF * C
            if m0 is None:
                m0 = self.Y.mean(axis=0)
        elif B0_mode == "identity":
            self.nu0 = float(D + 2 if nu0 is None else nu0)
            if self.nu0 <= D - 1:
                raise ValueError(f"nu0 must exceed p - 1 = {D - 1}")
            self.B0 = self.sF * np.eye(D)
        else:
            raise ValueError(
                f"Unknown B0_mode={B0_mode!r}; expected 'identity', 'cov', or 'cavi_genmix_example'."
            )
        self.beta0 = float(beta0)
        self.m0 = np.zeros(D) if m0 is None else np.asarray(m0, float)
        self.logdet_B0 = np.linalg.slogdet(self.B0)[1]
        self._m0outer = self.beta0 * np.outer(self.m0, self.m0)
        self._atoms_stale = True

    def _invalidate_atoms(self):
        self._atoms_stale = True

    # ---- derived quantities ----
    def _compute_atom_expectations(self):
        if not self._atoms_stale:
            return
        D = self.p
        Nk, s, S = self.Nk_hat, self.s_hat, self.S_hat

        self.beta_hat = self.beta0 + Nk
        self.nu_hat = self.nu0 + Nk
        self.m_hat = (self.beta0 * self.m0[None, :] + s) / self.beta_hat[:, None]

        C = (self.B0[None] + S + self._m0outer[None]
             - self.beta_hat[:, None, None]
             * np.einsum('ki,kj->kij', self.m_hat, self.m_hat))
        C = 0.5 * (C + np.transpose(C, (0, 2, 1)))          # symmetrise
        # Only add minimal jitter if Cholesky fails (avoids perturbing B0 when Nk == 0)
        eye_D = np.eye(D)
        for k in range(self.T):
            try:
                np.linalg.cholesky(C[k])
            except np.linalg.LinAlgError:
                C[k] = C[k] + 1e-8 * eye_D
        self.C_hat = C
        self.C_inv = np.linalg.inv(C)
        self.logdet_C = np.linalg.slogdet(C)[1]

        i_vec = np.arange(1, D + 1)
        self.psi_p_nu = np.sum(
            psi(0.5 * (self.nu_hat[:, None] + 1 - i_vec[None, :])), axis=1)
        self.E_log_det_Lambda = (self.psi_p_nu + D * np.log(2.0)
                                 - self.logdet_C)
        self._atoms_stale = False

    def _maha(self, Yb, scaled=True):
        """(y - m_k)^T C_k^{-1} (y - m_k), shape (n, T).

        Vectorised when the (n, T, D) buffer is small enough (< ~200 MB);
        otherwise looped over components to keep memory at (n, D)."""
        n = Yb.shape[0]
        if n * self.T * self.p * 8 < 2e8:
            d = Yb[:, None, :] - self.m_hat[None, :, :]          # (n, T, D)
            return np.einsum('nki,kij,nkj->nk', d, self.C_inv, d,
                             optimize=True)
        out = np.empty((n, self.T))
        for k in range(self.T):
            d = Yb - self.m_hat[k]
            out[:, k] = np.einsum('ni,ni->n', d @ self.C_inv[k], d)
        return out

    # ---- likelihood ----
    def _expected_log_lik(self, Yb):
        self._compute_atom_expectations()
        D = self.p
        maha = self._maha(Yb)
        return 0.5 * (self.E_log_det_Lambda[None, :]
                      - D * np.log(2 * np.pi)
                      - D / self.beta_hat[None, :]
                      - self.nu_hat[None, :] * maha)

    # ---- global step ----
    def _atom_stats(self, Yb, w, scale):
        Nk = scale * w.sum(axis=0)
        s = scale * (Yb.T @ w).T
        S = scale * np.einsum('nk,ni,nj->kij', w, Yb, Yb, optimize=True)
        return Nk, s, S

    def _blend_atoms(self, rho, Yb, w, scale):
        Nk_c, s_c, S_c = self._atom_stats(Yb, w, scale)
        self.Nk_hat = (1 - rho) * self.Nk_hat + rho * Nk_c
        self.s_hat = (1 - rho) * self.s_hat + rho * s_c
        self.S_hat = (1 - rho) * self.S_hat + rho * S_c
        self._invalidate_atoms()

    # ---- KL(q || prior), one value per atom ----
    def _kl_atoms(self):
        self._compute_atom_expectations()
        D = self.p
        nu_q, nu_p = self.nu_hat, self.nu0
        beta_q, beta_p = self.beta_hat, self.beta0
        E_logdet = self.E_log_det_Lambda

        # --- Gaussian part: E_q[ log q(mu|Lambda) - log p(mu|Lambda) ] ---
        dm = self.m_hat - self.m0[None, :]
        maha_m = np.einsum('ki,kij,kj->k', dm, self.C_inv, dm)
        kl_mu = 0.5 * (D * (np.log(beta_q) - np.log(beta_p))
                       - D * (1.0 - beta_p / beta_q)
                       + beta_p * nu_q * maha_m)

        # --- Wishart part: KL( W(nu_q, C_q^-1) || W(nu_p, B0^-1) ) ---
        tr = np.einsum('ij,kji->k', self.B0, self.C_inv)
        logB_q = (0.5 * nu_q * self.logdet_C
                  - 0.5 * nu_q * D * np.log(2.0)
                  - multigammaln(0.5 * nu_q, D))
        logB_p = (0.5 * nu_p * self.logdet_B0
                  - 0.5 * nu_p * D * np.log(2.0)
                  - multigammaln(0.5 * nu_p, D))
        kl_lam = (logB_q - logB_p
                  + 0.5 * (nu_q - nu_p) * E_logdet
                  + 0.5 * nu_q * (tr - D))
        return kl_mu + kl_lam

    # ---- posterior predictive: multivariate t ----
    def _predict_log_lik(self, Y_new, weights, eps=1e-12):
        """log sum_k w_k St(y | m_k, L_k, df_k), averaged over rows.

        Exact under q: marginalising the Normal-Wishart gives a Student-t,
        so this is the true variational posterior predictive, not a plug-in.
        """
        from scipy.special import logsumexp
        self._compute_atom_expectations()
        D = self.p
        Y_new = np.asarray(Y_new, float)
        df = self.nu_hat - D + 1.0
        fac = (self.beta_hat * df) / (self.beta_hat + 1.0)   # L_k = fac * C^-1
        w = np.maximum(np.asarray(weights, float), 0.0)
        w = w / w.sum()

        maha = self._maha(Y_new) * fac[None, :]
        logdet_L = D * np.log(fac) - self.logdet_C
        lp = (gammaln(0.5 * (df + D))[None, :] - gammaln(0.5 * df)[None, :]
              - 0.5 * D * np.log(df * np.pi)[None, :]
              + 0.5 * logdet_L[None, :]
              - 0.5 * (df + D)[None, :] * np.log1p(maha / df[None, :])
              + np.log(np.maximum(w, eps))[None, :])
        return float(np.mean(logsumexp(lp, axis=1)))

    # ---- summaries ----
    def component_means(self):
        self._compute_atom_expectations()
        return self.m_hat.copy()

    def component_covariances(self):
        """E[Sigma_k] = C_k / (nu_k - D - 1)."""
        self._compute_atom_expectations()
        denom = np.maximum(self.nu_hat - self.p - 1.0, 1e-6)
        return self.C_hat / denom[:, None, None]

    # ---- initialisation ----
    def _atom_init(self, Y0, scale, random_state, mode="kmeans", k_init=None):
        N0, D = Y0.shape
        if mode in ("random", "multiscale_random"):
            rng = np.random.default_rng(random_state)
            if k_init is not None:
                n_active = max(1, min(int(k_init), self.T, N0))
            elif mode == "multiscale_random":
                n_active = sample_random_active_k(self.T, N0, rng)
            else:
                n_active = self.T
            idx = rng.choice(N0, size=n_active, replace=N0 < n_active)
            n_eff = max(2.0, 0.01 * scale * N0 / n_active)
            M = Y0[idx]
            cov = np.atleast_2d(np.cov(Y0.T)) + 1e-6 * np.eye(D)
            self.Nk_hat = np.zeros(self.T)
            self.s_hat = np.zeros((self.T, D))
            self.S_hat = np.zeros((self.T, D, D))
            self.Nk_hat[:n_active] = n_eff
            self.s_hat[:n_active] = n_eff * M
            self.S_hat[:n_active] = n_eff * (
                np.einsum('ki,kj->kij', M, M) + cov[None]
            )
        elif mode == "multiscale_kmeans":
            k_eff = (
                min(self.T, N0)
                if k_init is None
                else max(1, min(int(k_init), self.T, N0))
            )
            if k_eff == 1:
                labels = np.zeros(N0, dtype=int)
            else:
                labels = KMeans(
                    n_clusters=k_eff, n_init=10, random_state=random_state
                ).fit_predict(Y0)
            uniq, counts = np.unique(labels, return_counts=True)
            order = np.argsort(-counts, kind="stable")
            Nk = np.zeros(self.T)
            s = np.zeros((self.T, D))
            S = np.zeros((self.T, D, D))
            for k, u in enumerate(uniq[order][: self.T]):
                Yk = Y0[labels == u]
                if Yk.shape[0] == 0:
                    continue
                Nk[k] = scale * float(Yk.shape[0])
                s[k] = scale * Yk.sum(axis=0)
                S[k] = scale * (Yk.T @ Yk)
            self.Nk_hat = Nk
            self.s_hat = s
            self.S_hat = S
        elif mode == "kmeans_mixgen_example":
            n_init = min(self.T, N0)
            
            # 1. Run K-Means
            kmeans = KMeans(n_clusters=n_init, n_init=10, random_state=random_state)
            labels = kmeans.fit_predict(Y0)
            
            # 2. Allocate sufficient statistics buffers
            Nk = np.zeros(self.T)
            s = np.zeros((self.T, D))
            S = np.zeros((self.T, D, D))  # Uncentered sum of squares: \sum y_i y_i^T
            
            for k in range(n_init):
                Yk = Y0[labels == k]
                nk = Yk.shape[0]
                if nk == 0:
                    continue  # Keep as 0 so parameters revert to prior in _compute_atom_expectations
                    
                Nk[k] = nk
                s[k] = Yk.sum(axis=0)
                S[k] = Yk.T @ Yk  # MUST BE UNCENTERED for _compute_atom_expectations
                
            self.Nk_hat = Nk
            self.s_hat = s
            self.S_hat = S
    
        elif mode == "kmeans":
            self.Nk_hat, self.s_hat, self.S_hat = init_gaussian_atoms(
                Y0, self.T, scale, random_state)
        else:
            raise ValueError(
                f"Unknown atom initialization mode={mode!r}; expected 'kmeans', 'multiscale_kmeans', 'random', or 'kmeans_mixgen_example'."
            )
        self._invalidate_atoms()


class IndependentNormalWishartAtoms:
    """Gaussian components with independent Normal mean and Wishart precision
    priors, plus an optional Wishart hyperprior on the precision scale matrix.

    Standard Wishart convention W_D(nu, R^{-1}) with E[W] = nu R^{-1}:
        mu_k ~ N(m0, B0_mu)                       (independent of Lambda_k)
        Lambda_k | Psi ~ W_D(nu0, Psi^{-1}),      nu0 = 2 * c0
        Psi ~ W_D(nu_psi0, G0^{-1}),              nu_psi0 = 2 * g0   (if use_hyperprior)
    where Psi = 2 * C0 in the notation of TS_sampler_dynMFM_mult.R.
    """

    _atom_params = ("P_hat", "h_hat", "nu_hat", "C_hat")
    _hyper_params = ("nu_psi_hat", "G_psi_hat")
    _family = "gaussian_indep"

    @staticmethod
    def _safe_inv_and_logdet(mat):
        D = mat.shape[0]
        m = 0.5 * (mat + mat.T)
        try:
            L = np.linalg.cholesky(m)
        except np.linalg.LinAlgError:
            m = m + 1e-8 * np.eye(D)
            L = np.linalg.cholesky(m)
        L_inv = np.linalg.inv(L)
        inv_m = L_inv.T @ L_inv
        inv_m = 0.5 * (inv_m + inv_m.T)
        logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
        return inv_m, logdet

    # ---- setup ----
    def _setup_atoms(
        self,
        m0=None,
        B0_mu=None,
        c0=None,
        nu0=None,
        g0=None,
        G0=None,
        C0=None,
        use_hyperprior=True,
        n_inner=1,
    ):
        D = self.p
        self.use_hyperprior = bool(use_hyperprior)
        self.n_inner = int(n_inner)
        if self.n_inner < 1:
            raise ValueError("n_inner must be >= 1.")

        need_range = (
            B0_mu is None
            or (self.use_hyperprior and G0 is None)
            or ((not self.use_hyperprior) and C0 is None and G0 is None)
        )
        if need_range:
            R0 = np.ptp(self.Y, axis=0)
            if np.any(R0 <= 0.0):
                raise ValueError(
                    "Each variable must have a positive range for the specified prior."
                )

        if m0 is None:
            self.m0 = np.median(self.Y, axis=0)
        else:
            self.m0 = np.asarray(m0, float).copy()
            if self.m0.shape != (D,):
                raise ValueError(f"m0 must have shape ({D},), got {self.m0.shape}")

        if B0_mu is None:
            self.B0_mu = np.diag(R0 ** 2)
        else:
            B0_arr = np.asarray(B0_mu, float).copy()
            if B0_arr.shape != (D, D):
                raise ValueError(f"B0_mu must have shape ({D}, {D}), got {B0_arr.shape}")
            self.B0_mu = 0.5 * (B0_arr + B0_arr.T)
        self.B0_mu_inv, self.logdet_B0_mu = self._safe_inv_and_logdet(self.B0_mu)
        self._B0_mu_inv_m0 = self.B0_mu_inv @ self.m0

        c0_val = 2.5 + 0.5 * (D - 1.0) if c0 is None else float(c0)
        self.c0 = c0_val
        self.nu0 = 2.0 * c0_val if nu0 is None else float(nu0)
        if self.nu0 <= D - 1.0:
            raise ValueError(f"nu0 must exceed p - 1 = {D - 1}")

        g0_val = 0.5 + 0.5 * (D - 1.0) if g0 is None else float(g0)
        self.g0 = g0_val
        self.nu_psi0 = 2.0 * g0_val

        if self.use_hyperprior:
            if self.nu_psi0 <= D - 1.0:
                raise ValueError(f"nu_psi0 must exceed p - 1 = {D - 1}")
            if G0 is None:
                self.G0 = (100.0 * g0_val / c0_val) * np.diag(1.0 / (R0 ** 2))
            else:
                G0_arr = np.asarray(G0, float).copy()
                if G0_arr.shape != (D, D):
                    raise ValueError(f"G0 must have shape ({D}, {D}), got {G0_arr.shape}")
                self.G0 = 0.5 * (G0_arr + G0_arr.T)
            _, self.logdet_G0 = self._safe_inv_and_logdet(self.G0)
            self.logB_p_psi = (
                0.5 * self.nu_psi0 * self.logdet_G0
                - 0.5 * self.nu_psi0 * D * np.log(2.0)
                - multigammaln(0.5 * self.nu_psi0, D)
            )
            self.Psi_fixed = None
            self.logdet_Psi_fixed = None
        else:
            if C0 is not None:
                C0_arr = np.asarray(C0, float).copy()
                if C0_arr.shape != (D, D):
                    raise ValueError(f"C0 must have shape ({D}, {D}), got {C0_arr.shape}")
                self.Psi_fixed = 2.0 * 0.5 * (C0_arr + C0_arr.T)
            else:
                if G0 is None:
                    G0_tmp = (100.0 * g0_val / c0_val) * np.diag(1.0 / (R0 ** 2))
                else:
                    G0_tmp = np.asarray(G0, float).copy()
                    if G0_tmp.shape != (D, D):
                        raise ValueError(f"G0 must have shape ({D}, {D}), got {G0_tmp.shape}")
                G0_inv, _ = self._safe_inv_and_logdet(G0_tmp)
                self.Psi_fixed = 2.0 * g0_val * G0_inv
            _, self.logdet_Psi_fixed = self._safe_inv_and_logdet(self.Psi_fixed)
            self.G0 = None
            self.logdet_G0 = None
            self.logB_p_psi = 0.0

        self._atoms_stale = True

    def _invalidate_atoms(self):
        self._atoms_stale = True

    # ---- derived quantities ----
    def _refresh_mu_moments(self):
        D = self.p
        V_hat = np.empty((self.T, D, D))
        logdet_P = np.empty(self.T)
        for k in range(self.T):
            V_hat[k], logdet_P[k] = self._safe_inv_and_logdet(self.P_hat[k])
        self.V_hat = V_hat
        self.logdet_P = logdet_P
        self.m_hat = np.einsum("kij,kj->ki", self.V_hat, self.h_hat)

    def _compute_atom_expectations(self):
        if not self._atoms_stale:
            return
        D = self.p
        i_vec = np.arange(1, D + 1, dtype=float)

        if self.use_hyperprior:
            G_psi_inv, logdet_G_psi = self._safe_inv_and_logdet(self.G_psi_hat)
            self.G_psi_inv = G_psi_inv
            self.logdet_G_psi = logdet_G_psi
            self.E_Psi = self.nu_psi_hat * G_psi_inv
            self.E_log_det_Psi = (
                float(np.sum(psi(0.5 * (self.nu_psi_hat + 1.0 - i_vec))))
                + D * np.log(2.0)
                - logdet_G_psi
            )
        else:
            self.G_psi_inv = None
            self.logdet_G_psi = None
            self.E_Psi = self.Psi_fixed
            self.E_log_det_Psi = self.logdet_Psi_fixed

        self._refresh_mu_moments()

        C_inv = np.empty((self.T, D, D))
        logdet_C = np.empty(self.T)
        for k in range(self.T):
            C_inv[k], logdet_C[k] = self._safe_inv_and_logdet(self.C_hat[k])
        self.C_inv = C_inv
        self.logdet_C = logdet_C
        self.E_Lambda = self.nu_hat[:, None, None] * C_inv
        self.psi_p_nu = np.sum(
            psi(0.5 * (self.nu_hat[:, None] + 1.0 - i_vec[None, :])), axis=1
        )
        self.E_log_det_Lambda = self.psi_p_nu + D * np.log(2.0) - self.logdet_C
        self._atoms_stale = False

    def _maha(self, Yb, mat=None):
        """(y - m_k)^T mat_k (y - m_k), shape (n, T), defaulting to mat = C_inv."""
        if mat is None:
            mat = self.C_inv
        n = Yb.shape[0]
        if n * self.T * self.p * 8 < 2e8:
            d = Yb[:, None, :] - self.m_hat[None, :, :]
            return np.einsum("nki,kij,nkj->nk", d, mat, d, optimize=True)
        out = np.empty((n, self.T))
        for k in range(self.T):
            d = Yb - self.m_hat[k]
            out[:, k] = np.einsum("ni,ni->n", d @ mat[k], d)
        return out

    # ---- likelihood ----
    def _expected_log_lik(self, Yb):
        self._compute_atom_expectations()
        D = self.p
        maha = self._maha(Yb, self.C_inv)
        tr_lv = np.einsum("kij,kji->k", self.E_Lambda, self.V_hat)
        return 0.5 * (
            self.E_log_det_Lambda[None, :]
            - D * np.log(2.0 * np.pi)
            - self.nu_hat[None, :] * maha
            - tr_lv[None, :]
        )

    # ---- global step ----
    def _update_from_centered_stats(self, Nk, s, ybar, S_cent, rho, n_steps=None):
        n_steps = self.n_inner if n_steps is None else int(n_steps)
        pos = Nk > 1e-15

        for _ in range(n_steps):
            self._compute_atom_expectations()

            # 1. Update q(mu_k) = N(m_k, V_k) in natural parameters (P_hat, h_hat)
            P_target = self.B0_mu_inv[None, :, :] + Nk[:, None, None] * self.E_Lambda
            h_target = self._B0_mu_inv_m0[None, :] + np.einsum(
                "kij,kj->ki", self.E_Lambda, s
            )
            P_new = (1.0 - rho) * self.P_hat + rho * P_target
            self.P_hat = 0.5 * (P_new + np.transpose(P_new, (0, 2, 1)))
            self.h_hat = (1.0 - rho) * self.h_hat + rho * h_target
            self._refresh_mu_moments()

            # 2. Update q(Lambda_k) = W(nu_hat, C_hat^{-1})
            dm = np.zeros((self.T, self.p))
            dm[pos] = ybar[pos] - self.m_hat[pos]
            scatter = S_cent + Nk[:, None, None] * (
                np.einsum("ki,kj->kij", dm, dm) + self.V_hat
            )
            nu_target = self.nu0 + Nk
            C_target = self.E_Psi[None, :, :] + scatter
            self.nu_hat = (1.0 - rho) * self.nu_hat + rho * nu_target
            C_new = (1.0 - rho) * self.C_hat + rho * C_target
            self.C_hat = 0.5 * (C_new + np.transpose(C_new, (0, 2, 1)))
            self._invalidate_atoms()

    def _blend_atoms(self, rho, Yb, w, scale):
        D = self.p
        Nk = scale * w.sum(axis=0)
        s = scale * (Yb.T @ w).T
        ybar = np.zeros((self.T, D))
        S_cent = np.zeros((self.T, D, D))
        pos = Nk > 1e-15
        ybar[pos] = s[pos] / Nk[pos, None]
        for k in np.flatnonzero(pos):
            d = Yb - ybar[k]
            S_cent[k] = scale * ((d * w[:, k : k + 1]).T @ d)
        self._update_from_centered_stats(Nk, s, ybar, S_cent, rho)

    def _update_atom_hyperprior(self, damping=1.0):
        if not self.use_hyperprior:
            return
        self._compute_atom_expectations()
        nu_psi_target = self.nu_psi0 + self.T * self.nu0
        G_psi_target = self.G0 + self.E_Lambda.sum(axis=0)
        self.nu_psi_hat = (1.0 - damping) * self.nu_psi_hat + damping * nu_psi_target
        G_new = (1.0 - damping) * self.G_psi_hat + damping * G_psi_target
        self.G_psi_hat = 0.5 * (G_new + G_new.T)
        self._invalidate_atoms()

    # ---- KL(q || prior) ----
    def _kl_atoms(self):
        self._compute_atom_expectations()
        D = self.p

        # Gaussian mean KL: KL(N(m_k, V_k) || N(m0, B0_mu))
        tr_mu = np.einsum("ij,kji->k", self.B0_mu_inv, self.V_hat)
        dm = self.m_hat - self.m0[None, :]
        maha_mu = np.einsum("ki,ij,kj->k", dm, self.B0_mu_inv, dm)
        kl_mu = 0.5 * (
            tr_mu + maha_mu - D + self.logdet_B0_mu + self.logdet_P
        )

        # Precision KL: E_q(Psi)[ KL(W(nu_k, C_k^{-1}) || W(nu0, Psi^{-1})) ]
        nu_q, nu_p = self.nu_hat, self.nu0
        logB_q = (
            0.5 * nu_q * self.logdet_C
            - 0.5 * nu_q * D * np.log(2.0)
            - multigammaln(0.5 * nu_q, D)
        )
        logB_p_E = (
            0.5 * nu_p * self.E_log_det_Psi
            - 0.5 * nu_p * D * np.log(2.0)
            - multigammaln(0.5 * nu_p, D)
        )
        tr_lam = np.einsum("ij,kji->k", self.E_Psi, self.E_Lambda)
        kl_lam = (
            logB_q
            - logB_p_E
            + 0.5 * (nu_q - nu_p) * self.E_log_det_Lambda
            + 0.5 * (tr_lam - nu_q * D)
        )
        return kl_mu + kl_lam

    def _kl_hyperprior(self):
        if not self.use_hyperprior:
            return 0.0
        self._compute_atom_expectations()
        D = self.p
        nu_q, nu_p = self.nu_psi_hat, self.nu_psi0
        logB_q = (
            0.5 * nu_q * self.logdet_G_psi
            - 0.5 * nu_q * D * np.log(2.0)
            - multigammaln(0.5 * nu_q, D)
        )
        tr_psi = float(np.einsum("ij,ji->", self.G0, self.G_psi_inv))
        return float(
            logB_q
            - self.logB_p_psi
            + 0.5 * (nu_q - nu_p) * self.E_log_det_Psi
            + 0.5 * nu_q * (tr_psi - D)
        )

    # ---- posterior predictive: moment-matched multivariate t ----
    def _predict_log_lik(self, Y_new, weights, eps=1e-12):
        """Moment-matched multivariate Student-t predictive log-likelihood."""
        from scipy.special import logsumexp

        self._compute_atom_expectations()
        D = self.p
        Y_new = np.asarray(Y_new, float)
        w = np.maximum(np.asarray(weights, float), 0.0)
        w = w / w.sum()

        df = np.maximum(self.nu_hat - D + 1.0, 2.0 + 1e-6)
        cov_fac = np.maximum(self.nu_hat - D - 1.0, 1e-6)
        S_scale = (
            self.C_hat + cov_fac[:, None, None] * self.V_hat
        ) / df[:, None, None]

        S_inv = np.empty((self.T, D, D))
        logdet_S = np.empty(self.T)
        for k in range(self.T):
            S_inv[k], logdet_S[k] = self._safe_inv_and_logdet(S_scale[k])

        maha = self._maha(Y_new, S_inv)
        lp = (
            gammaln(0.5 * (df + D))[None, :]
            - gammaln(0.5 * df)[None, :]
            - 0.5 * D * np.log(df * np.pi)[None, :]
            - 0.5 * logdet_S[None, :]
            - 0.5 * (df + D)[None, :] * np.log1p(maha / df[None, :])
            + np.log(np.maximum(w, eps))[None, :]
        )
        return float(np.mean(logsumexp(lp, axis=1)))

    # ---- summaries ----
    def component_means(self):
        self._compute_atom_expectations()
        return self.m_hat.copy()

    def component_covariances(self):
        """E[Sigma_k] = C_k / (nu_k - D - 1)."""
        self._compute_atom_expectations()
        denom = np.maximum(self.nu_hat - self.p - 1.0, 1e-6)
        return self.C_hat / denom[:, None, None]

    def hyperprior_C0_mean(self):
        """E[C_0] = 0.5 * E[Psi] (matching TS_sampler_dynMFM_mult.R parameterization)."""
        self._compute_atom_expectations()
        return 0.5 * self.E_Psi.copy()

    # ---- initialisation ----
    def _atom_init(self, Y0, scale, random_state, mode="kmeans", k_init=None):
        N0, D = Y0.shape
        if mode in ("random", "multiscale_random"):
            rng = np.random.default_rng(random_state)
            if k_init is not None:
                n_active = max(1, min(int(k_init), self.T, N0))
            elif mode == "multiscale_random":
                n_active = sample_random_active_k(self.T, N0, rng)
            else:
                n_active = self.T
            idx = rng.choice(N0, size=n_active, replace=N0 < n_active)
            n_eff = max(2.0, 0.01 * scale * N0 / n_active)
            Nk = np.zeros(self.T)
            ybar = np.zeros((self.T, D))
            s = np.zeros((self.T, D))
            S_cent = np.zeros((self.T, D, D))
            cov = np.atleast_2d(np.cov(Y0.T)) + 1e-6 * np.eye(D)
            Nk[:n_active] = n_eff
            ybar[:n_active] = Y0[idx]
            s[:n_active] = n_eff * Y0[idx]
            S_cent[:n_active] = n_eff * cov
        elif mode == "multiscale_kmeans":
            k_eff = (
                min(self.T, N0)
                if k_init is None
                else max(1, min(int(k_init), self.T, N0))
            )
            if k_eff == 1:
                labels = np.zeros(N0, dtype=int)
            else:
                labels = KMeans(
                    n_clusters=k_eff, n_init=10, random_state=random_state
                ).fit_predict(Y0)
            uniq, counts = np.unique(labels, return_counts=True)
            order = np.argsort(-counts, kind="stable")
            Nk = np.zeros(self.T)
            s = np.zeros((self.T, D))
            ybar = np.zeros((self.T, D))
            S_cent = np.zeros((self.T, D, D))
            for k, u in enumerate(uniq[order][: self.T]):
                Yk = Y0[labels == u]
                nk = Yk.shape[0]
                if nk == 0:
                    continue
                Nk[k] = scale * float(nk)
                s[k] = scale * Yk.sum(axis=0)
                ybar[k] = s[k] / Nk[k]
                d = Yk - ybar[k]
                S_cent[k] = scale * (d.T @ d)
        elif mode == "kmeans_mixgen_example":
            n_init = min(self.T, N0)
            labels = KMeans(
                n_clusters=n_init, n_init=10, random_state=random_state
            ).fit_predict(Y0)
            Nk = np.zeros(self.T)
            s = np.zeros((self.T, D))
            ybar = np.zeros((self.T, D))
            S_cent = np.zeros((self.T, D, D))
            for k in range(n_init):
                Yk = Y0[labels == k]
                nk = Yk.shape[0]
                if nk == 0:
                    continue
                Nk[k] = scale * float(nk)
                s[k] = scale * Yk.sum(axis=0)
                ybar[k] = s[k] / Nk[k]
                d = Yk - ybar[k]
                S_cent[k] = scale * (d.T @ d)
        elif mode == "kmeans":
            Nk, s, S = init_gaussian_atoms(Y0, self.T, scale, random_state)
            pos = Nk > 1e-15
            ybar = np.zeros((self.T, D))
            ybar[pos] = s[pos] / Nk[pos, None]
            S_cent = np.zeros((self.T, D, D))
            for k in np.flatnonzero(pos):
                sc = S[k] - Nk[k] * np.outer(ybar[k], ybar[k])
                sc = 0.5 * (sc + sc.T)
                eigvals, eigvecs = np.linalg.eigh(sc)
                if eigvals.min() < 0.0:
                    sc = (eigvecs * np.maximum(eigvals, 0.0)) @ eigvecs.T
                    sc = 0.5 * (sc + sc.T)
                S_cent[k] = sc
        else:
            raise ValueError(
                f"Unknown atom initialization mode={mode!r}; expected 'kmeans', 'multiscale_kmeans', 'random', or 'kmeans_mixgen_example'."
            )

        if self.use_hyperprior:
            self.nu_psi_hat = self.nu_psi0
            self.G_psi_hat = self.G0.copy()
            G0_inv, _ = self._safe_inv_and_logdet(self.G0)
            E_Psi_0 = self.nu_psi0 * G0_inv
        else:
            self.nu_psi_hat = None
            self.G_psi_hat = None
            E_Psi_0 = self.Psi_fixed

        self.P_hat = np.broadcast_to(self.B0_mu_inv, (self.T, D, D)).copy()
        self.h_hat = np.broadcast_to(self._B0_mu_inv_m0, (self.T, D)).copy()
        self.nu_hat = np.full(self.T, self.nu0)
        self.C_hat = np.broadcast_to(E_Psi_0, (self.T, D, D)).copy()
        self._invalidate_atoms()
        self._update_from_centered_stats(
            Nk, s, ybar, S_cent, rho=1.0, n_steps=max(2, self.n_inner)
        )
        if mode == "multiscale_kmeans" and self.use_hyperprior:
            self._update_atom_hyperprior(damping=1.0)


# =====================================================================
def _kmeanspp(Y, T, rng):
    n = Y.shape[0]
    idx = [int(rng.integers(n))]
    d2 = np.sum((Y - Y[idx[0]]) ** 2, axis=1)
    for _ in range(1, T):
        tot = d2.sum()
        j = int(rng.integers(n)) if tot <= 0 else int(rng.choice(n, p=d2 / tot))
        idx.append(j)
        d2 = np.minimum(d2, np.sum((Y - Y[j]) ** 2, axis=1))
    return Y[idx].copy()


def init_gaussian_atoms(Y0, T, scale, random_state, n_seeds=5, n_refine=25):
    """k-means initialisation returning blended sufficient statistics."""
    Y0 = np.asarray(Y0, float)
    n, D = Y0.shape
    rng = np.random.default_rng(random_state)
    best, best_obj = None, np.inf
    sq = np.sum(Y0 ** 2, axis=1)

    for _ in range(n_seeds):
        M = _kmeanspp(Y0, T, rng)
        labels = None
        for _ in range(n_refine):
            d2 = sq[:, None] - 2.0 * (Y0 @ M.T) + np.sum(M ** 2, axis=1)[None]
            new = np.argmin(d2, axis=1)
            if labels is not None and np.array_equal(new, labels):
                break
            labels = new
            for k in range(T):
                m = labels == k
                if m.sum() >= 1:
                    M[k] = Y0[m].mean(axis=0)
                else:                       # reseed the emptiest cluster
                    M[k] = Y0[int(rng.integers(n))]
        obj = float(np.min(d2, axis=1).sum())
        if obj < best_obj:
            best_obj, best = obj, (labels.copy(), M.copy())

    labels, M = best
    Z = np.zeros((n, T))
    Z[np.arange(n), labels] = 1.0
    Nk = scale * Z.sum(axis=0)
    s = scale * (Y0.T @ Z).T
    S = scale * np.einsum('nk,ni,nj->kij', Z, Y0, Y0, optimize=True)

    # starved atoms: place at their centre with a weak pseudo-count so they
    # stay competitive instead of collapsing to the prior
    dead = Nk < 2.0
    if dead.any():
        w = max(2.0, 0.01 * scale * n / T)
        cov = np.cov(Y0.T) + 1e-6 * np.eye(D)
        Nk[dead] = w
        s[dead] = w * M[dead]
        S[dead] = w * (np.einsum('ki,kj->kij', M[dead], M[dead]) + cov[None])
    return Nk, s, S
