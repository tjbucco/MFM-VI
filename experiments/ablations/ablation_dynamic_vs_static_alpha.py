#!/usr/bin/env python
"""2x2 Methodological Ablation: Dynamic (alpha/K) vs. Static (gamma) x Random vs. Fixed concentration.

Matches the paper's exact inference architecture:
  - Separate-Dirichlet (_CAVIMFMCore, keep_r_tol=0.0) for all CAVI benchmarks
    (Hetero8, Imbalanced6, Thyroid, Soil-StudentT)
  - Shared-Dirichlet   (_TiedMFMCore)                 for SVI benchmarks
    (Pendigits)

Evaluates 7 controlled configurations:
  1. dyn_rand     : Dynamic (alpha/K), Random alpha ~ Gamma(1, 0.3)   [proposed]
  2. dyn_fix_mean : Dynamic (alpha/K), Fixed  alpha = 10/3 (prior mean)
  3. dyn_fix_1    : Dynamic (alpha/K), Fixed  alpha = 1.0
  4. stat_rand    : Static  (gamma),   Random gamma ~ Gamma(1, 0.3)   [shifted-linearized]
  5. stat_fix_4   : Static  (gamma),   Fixed  gamma = 4.0             [balanced static MFM]
  6. stat_fix_1   : Static  (gamma),   Fixed  gamma = 1.0             [Miller & Harrison default]
  7. stat_fix_005 : Static  (gamma),   Fixed  gamma = 0.05            [sparse static MFM]
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "6")

import argparse
import gc
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import gammaln, logsumexp, psi
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from dynmfm_vi.families.gaussian import IndependentNormalWishartAtoms
from dynmfm_vi.families.studentt import IndependentStudentTAtoms
from dynmfm_vi.mfm import CAVI_MFM_GaussianIndep, _CAVIMFMCore
from dynmfm_vi.tied_mfm import TiedMFM_GaussianIndep, _TiedMFMCore
from experiments.common import (
    DATA_DIR,
    OUTPUTS_DIR,
    assign_observations,
    build_indep_G0,
    generate_hetero8,
    kplus,
    load_pendigits,
    load_soil_split,
    load_thyroid_data,
)


# =====================================================================
# Separate-Dirichlet Mixin for CAVI (_CAVIMFMCore)
# =====================================================================
class _SeparateAblationPriorMixin:
    """Adds prior_type in {'dynamic', 'static'} and fixed_alpha (None or >0)
    to separate-Dirichlet _CAVIMFMCore (used for all CAVI benchmarks)."""

    def __init__(self, *args, prior_type: str = "dynamic", fixed_alpha: float | None = None, **kwargs):
        if prior_type not in ("dynamic", "static"):
            raise ValueError(f"prior_type must be 'dynamic' or 'static', got {prior_type!r}")
        self.prior_type = str(prior_type)
        self.fixed_alpha = None if fixed_alpha is None else float(fixed_alpha)
        if self.fixed_alpha is not None:
            if not np.isfinite(self.fixed_alpha) or self.fixed_alpha <= 0.0:
                raise ValueError(f"fixed_alpha must be positive and finite, got {self.fixed_alpha!r}")
            kwargs["a0"] = self.fixed_alpha
            kwargs["b0"] = 1.0
        super().__init__(*args, **kwargs)

    def _F_tilde_global(self, kappa):
        if self.prior_type == "dynamic" and self.fixed_alpha is None:
            return super()._F_tilde_global(kappa)
        a_hat = self.alpha_hat[kappa - 1]
        E_log_eta = psi(a_hat) - psi(a_hat.sum())
        S_k = float(E_log_eta.sum())
        H_k = float(self._dirichlet_entropy(a_hat))
        if self.prior_type == "dynamic":
            af = self.fixed_alpha
            return gammaln(af) - kappa * gammaln(af / kappa) + (af / kappa - 1.0) * S_k + H_k

        # Static MFM: eta_kappa | kappa, gamma ~ Dir(gamma, ..., gamma)
        if self.fixed_alpha is None:
            ab = self.alpha_bar
            E_log_gamma = psi(self.a_eta_hat) - np.log(self.b_eta_hat)
            return (
                (kappa - 1) * E_log_gamma
                - np.log(kappa)
                + gammaln(kappa * ab + 1.0)
                - kappa * gammaln(ab + 1.0)
                + (ab - 1.0) * S_k
                + H_k
            )
        gf = self.fixed_alpha
        return gammaln(kappa * gf) - kappa * gammaln(gf) + (gf - 1.0) * S_k + H_k

    def _full_initialize(self, random_state, k_init=None, qk_init="elbo"):
        super()._full_initialize(random_state, k_init=k_init, qk_init=qk_init)
        if self.prior_type == "static":
            # Replace initial dynamic ab0/kappa prior offset with static ab0, then recompute q(gamma)
            ab0 = self.a0 / self.b0
            for kappa in self.kappas:
                counts_init = np.maximum(self.alpha_hat[kappa - 1] - (ab0 / kappa), 0.0)
                self.alpha_hat[kappa - 1] = ab0 + counts_init
            self.a_eta_hat, self.b_eta_hat = self.a0, self.b0
            self.alpha_bar = ab0
            self._update_q_alpha_eta()

    def _reorder_atoms(self, *args, **kwargs):
        if self.prior_type == "dynamic":
            return super()._reorder_atoms(*args, **kwargs)
        order = np.argsort(-self.mixture_weights(), kind="stable")
        if np.array_equal(order, np.arange(self.T)):
            return None
        for name in self._atom_params:
            setattr(self, name, getattr(self, name)[order])
        self._invalidate_atoms()
        E_sorted = self._expected_log_lik(self.Y)
        for kappa in self.kappas[self.active]:
            log_rho = E_sorted[:, :kappa] - np.log(kappa)
            rk = np.exp(log_rho - logsumexp(log_rho, axis=1, keepdims=True))
            self.alpha_hat[kappa - 1] = self.alpha_bar + rk.sum(axis=0)
        self._cavi_cache = None
        return E_sorted

    def _cavi_iteration(self, damping=1.0, update_qK=True, qk_temp=1.0, do_sort=None, elbo_gated_sort=False):
        if self.prior_type == "dynamic":
            return super()._cavi_iteration(
                damping=damping, update_qK=update_qK, qk_temp=qk_temp,
                do_sort=do_sort, elbo_gated_sort=elbo_gated_sort,
            )
        damping = float(damping)
        if not (0.0 < damping <= 1.0):
            raise ValueError("damping must satisfy 0 < damping <= 1.")

        if getattr(self, "_cavi_cache", None) is None:
            self._init_local_cache()

        cache = self._cavi_cache
        counts = cache["counts"]
        w = self._compute_w_from_cache(cache)

        self._blend_atoms(damping, self.Y, w, scale=1.0)
        self._update_atom_hyperprior(damping=damping)

        for kappa in self.kappas[self.active]:
            target = self.alpha_bar + counts[kappa - 1]
            if damping >= 1.0:
                self.alpha_hat[kappa - 1] = target
            else:
                self.alpha_hat[kappa - 1] = (
                    (1.0 - damping) * self.alpha_hat[kappa - 1] + damping * target
                )

        sort_flag = self.sort_atoms if do_sort is None else bool(do_sort)
        E_new = self._reorder_atoms() if sort_flag else None

        self._update_q_alpha_eta()

        if E_new is None:
            E_new = self._expected_log_lik(self.Y)
        out_new = self._local_step(E_new, keep_r=self._should_cache_r(), want_kplus=True)

        if update_qK:
            self._update_qK_from_local(out_new["ell"], damping=damping, qk_temp=qk_temp)

        kp, o_k = self._kplus_from_occ(out_new["occ"])
        self._cavi_cache = dict(
            E=E_new, r=out_new["r"], counts=out_new["counts"],
            ell=out_new["ell"], occ=out_new["occ"],
        )
        self._E_K_plus = kp
        self._o_k = o_k
        return self._elbo_from_ell(out_new["ell"]), kp

    def _update_q_alpha_eta(self):
        if self.fixed_alpha is not None:
            self.a_eta_hat = float(self.fixed_alpha)
            self.b_eta_hat = 1.0
            self.alpha_bar = float(self.fixed_alpha)
            return
        if self.prior_type == "dynamic":
            super()._update_q_alpha_eta()
            return

        # Static + Random gamma ~ Gamma(a0, b0) via shift-and-linearize
        ab = self.a_eta_hat / self.b_eta_hat
        self.a_eta_hat = self.a0 + np.sum(self.pi * self.kappas) - 1.0
        s = 0.0
        for kappa in self.kappas[self.active]:
            s += self.pi[kappa - 1] * (
                kappa * (psi(kappa * ab + 1.0) - psi(ab + 1.0))
                + self._E_log_eta(kappa).sum()
            )
        self.b_eta_hat = max(1e-6, self.b0 - s)
        self.alpha_bar = self.a_eta_hat / self.b_eta_hat

    def _gamma_kl(self):
        if self.fixed_alpha is not None:
            return 0.0
        return super()._gamma_kl()


# =====================================================================
# Shared-Dirichlet Mixin for SVI (_TiedMFMCore)
# =====================================================================
class _SharedAblationPriorMixin:
    """Adds prior_type in {'dynamic', 'static'} and fixed_alpha (None or >0)
    to shared-Dirichlet _TiedMFMCore (used for SVI benchmarks)."""

    def __init__(self, *args, prior_type: str = "dynamic", fixed_alpha: float | None = None, **kwargs):
        if prior_type not in ("dynamic", "static"):
            raise ValueError(f"prior_type must be 'dynamic' or 'static', got {prior_type!r}")
        self.prior_type = str(prior_type)
        self.fixed_alpha = None if fixed_alpha is None else float(fixed_alpha)
        if self.fixed_alpha is not None:
            if not np.isfinite(self.fixed_alpha) or self.fixed_alpha <= 0.0:
                raise ValueError(f"fixed_alpha must be positive and finite, got {self.fixed_alpha!r}")
            kwargs["a0"] = self.fixed_alpha
            kwargs["b0"] = 1.0
        super().__init__(*args, **kwargs)

    def _F_tilde(self, S, H):
        k = self.kappas
        if self.prior_type == "dynamic":
            if self.fixed_alpha is None:
                return super()._F_tilde(S, H)
            af = self.fixed_alpha
            return gammaln(af) - k * gammaln(af / k) + (af / k - 1.0) * S + H

        if self.fixed_alpha is None:
            ab = self.alpha_bar
            E_log_gamma = psi(self.a_eta_hat) - np.log(self.b_eta_hat)
            return (
                (k - 1) * E_log_gamma
                - np.log(k)
                + gammaln(k * ab + 1.0)
                - k * gammaln(ab + 1.0)
                + (ab - 1.0) * S
                + H
            )
        gf = self.fixed_alpha
        return gammaln(k * gf) - k * gammaln(gf) + (gf - 1.0) * S + H

    def _prior_a(self):
        if self.prior_type == "dynamic":
            return super()._prior_a()
        return np.full(self.T, max(float(self.alpha_bar), 1e-6), dtype=float)

    def _update_q_alpha_eta(self):
        if self.fixed_alpha is not None:
            self.a_eta_hat = float(self.fixed_alpha)
            self.b_eta_hat = 1.0
            self.alpha_bar = float(self.fixed_alpha)
            return
        if self.prior_type == "dynamic":
            super()._update_q_alpha_eta()
            return

        ab = self.a_eta_hat / self.b_eta_hat
        _, _, S, _ = self._prefix()
        k = self.kappas
        self.a_eta_hat = self.a0 + np.sum(self.pi * k) - 1.0
        s = np.sum(self.pi * (k * (psi(k * ab + 1.0) - psi(ab + 1.0)) + S))
        self.b_eta_hat = max(1e-6, self.b0 - s)
        self.alpha_bar = self.a_eta_hat / self.b_eta_hat

    def _gamma_kl(self):
        if self.fixed_alpha is not None:
            return 0.0
        return super()._gamma_kl()


# Composed ablation classes: Separate-Dirichlet for CAVI, Shared-Dirichlet for SVI
class AblationCAVI_GaussianIndep(IndependentNormalWishartAtoms, _SeparateAblationPriorMixin, _CAVIMFMCore):
    pass


class AblationCAVI_StudentTIndep(IndependentStudentTAtoms, _SeparateAblationPriorMixin, _CAVIMFMCore):
    pass


class AblationSVI_GaussianIndep(IndependentNormalWishartAtoms, _SharedAblationPriorMixin, _TiedMFMCore):
    pass


# =====================================================================
# Imbalanced Synthetic DGP (K_true = 6, p = 2, ~19:1 weight skew)
# =====================================================================
def generate_imbalanced6(
    N: int = 600, seed: int = 12345
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """2D heterogeneous Gaussian mixture with strongly skewed geometric weights.

    Expected cluster counts at N=600: ~288, 150, 78, 42, 27, 15.
    Low dimension (p=2) keeps atom KL modest so the Dirichlet weight prior
    directly affects minority-cluster survival and cardinality inference.
    """
    rng = np.random.default_rng(int(seed))
    true_eta = np.array([0.48, 0.25, 0.13, 0.07, 0.045, 0.025], dtype=float)
    K = len(true_eta)

    radii = np.array([3.8, 4.0, 4.1, 4.2, 4.3, 4.4], dtype=float)
    angles = np.linspace(0.0, 2.0 * np.pi, K, endpoint=False)
    true_mu = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])

    eig_pairs = [
        (1.10, 0.55),
        (0.95, 0.50),
        (0.80, 0.45),
        (0.65, 0.40),
        (0.50, 0.35),
        (0.40, 0.30),
    ]
    true_cov = np.empty((K, 2, 2), dtype=float)
    for k, (lam1, lam2) in enumerate(eig_pairs):
        th = angles[k] + np.pi / 4.0
        c, s = np.cos(th), np.sin(th)
        R = np.array([[c, -s], [s, c]], dtype=float)
        true_cov[k] = R @ np.diag([lam1, lam2]) @ R.T

    for _ in range(100):
        counts = rng.multinomial(int(N), true_eta)
        if np.all(counts >= 3):
            break
    else:
        counts = np.maximum(np.round(int(N) * true_eta).astype(int), 3)
        counts[0] += int(N) - int(counts.sum())

    Y_parts, z_parts = [], []
    for k in range(K):
        Y_parts.append(rng.multivariate_normal(true_mu[k], true_cov[k], size=int(counts[k])))
        z_parts.append(np.full(int(counts[k]), k, dtype=int))
    Y = np.vstack(Y_parts)
    z = np.concatenate(z_parts)
    perm = rng.permutation(len(z))
    return Y[perm], z[perm], true_eta, true_mu, true_cov


# =====================================================================
# Variant Registry & Helpers
# =====================================================================
VARIANTS: dict[str, dict] = {
    "dyn_rand": dict(
        label="Dynamic + Random",
        tex_prior=r"Dynamic ($\alpha_\eta/K$)",
        tex_conc=r"Random $\mathrm{Ga}(1,0.3)$",
        prior_type="dynamic",
        fixed_alpha=None,
    ),
    "dyn_fix_mean": dict(
        label="Dynamic + Fixed(10/3)",
        tex_prior=r"Dynamic ($\alpha_\eta/K$)",
        tex_conc=r"Fixed $\alpha_\eta=10/3$",
        prior_type="dynamic",
        fixed_alpha=10.0 / 3.0,
    ),
    "dyn_fix_1": dict(
        label="Dynamic + Fixed(1)",
        tex_prior=r"Dynamic ($\alpha_\eta/K$)",
        tex_conc=r"Fixed $\alpha_\eta=1$",
        prior_type="dynamic",
        fixed_alpha=1.0,
    ),
    "stat_rand": dict(
        label="Static + Random",
        tex_prior=r"Static ($\gamma$)",
        tex_conc=r"Random $\mathrm{Ga}(1,0.3)$",
        prior_type="static",
        fixed_alpha=None,
    ),
    "stat_fix_4": dict(
        label="Static + Fixed(4)",
        tex_prior=r"Static ($\gamma$)",
        tex_conc=r"Fixed $\gamma=4$",
        prior_type="static",
        fixed_alpha=4.0,
    ),
    "stat_fix_1": dict(
        label="Static + Fixed(1)",
        tex_prior=r"Static ($\gamma$)",
        tex_conc=r"Fixed $\gamma=1$",
        prior_type="static",
        fixed_alpha=1.0,
    ),
    "stat_fix_005": dict(
        label="Static + Fixed(0.05)",
        tex_prior=r"Static ($\gamma$)",
        tex_conc=r"Fixed $\gamma=0.05$",
        prior_type="static",
        fixed_alpha=0.05,
    ),
}

ALL_BENCHMARKS = ("hetero8", "imbalanced6", "thyroid", "soil", "pendigits")


def _svi_indep_G0(Y: np.ndarray, s_F: float) -> np.ndarray:
    p = Y.shape[1]
    R0 = np.maximum(np.ptp(Y, axis=0), 1e-6)
    c0 = 2.5 + 0.5 * (p - 1.0)
    g0 = 0.5 + 0.5 * (p - 1.0)
    return ((100.0 * g0 / c0) * np.diag(1.0 / (R0 ** 2))) / float(s_F)


def _hungarian_balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean per-class recall after optimal one-to-one Hungarian label matching."""
    t_vals = np.unique(y_true)
    p_vals = np.unique(y_pred)
    C = np.zeros((len(t_vals), len(p_vals)), dtype=int)
    for i, tv in enumerate(t_vals):
        mt = y_true == tv
        for j, pv in enumerate(p_vals):
            C[i, j] = int(np.sum(mt & (y_pred == pv)))
    r_ind, c_ind = linear_sum_assignment(-C)
    recalls = np.zeros(len(t_vals), dtype=float)
    row_totals = C.sum(axis=1)
    for r, c in zip(r_ind, c_ind):
        if row_totals[r] > 0:
            recalls[r] = C[r, c] / float(row_totals[r])
    return float(np.mean(recalls))


# =====================================================================
# Self-Test (parity, algebraic limits & exact separate-CAVI monotonicity)
# =====================================================================
def run_self_test():
    print("[Self-Test] Verifying parity, algebraic limits, and Separate-CAVI ELBO monotonicity...", flush=True)
    Y, _, _, _, _ = generate_imbalanced6(N=240, seed=7)
    G0 = build_indep_G0(Y, 12.0)
    base_cavi = dict(
        T=10, G0=G0, use_hyperprior=True, n_inner=1, init="kmeans",
        keep_r_tol=0.0, sort_atoms=False, random_state=42,
    )

    # 1. Parity check vs stock CAVI_MFM_GaussianIndep and TiedMFM_GaussianIndep
    m_ref = CAVI_MFM_GaussianIndep(Y, a0=1.0, b0=0.3, **base_cavi).fit(
        max_iter=30, tol=None, elbo_every=1, n_restarts=1, verbose=False
    )
    m_abl = AblationCAVI_GaussianIndep(
        Y, a0=1.0, b0=0.3, prior_type="dynamic", fixed_alpha=None, **base_cavi
    ).fit(max_iter=30, tol=None, elbo_every=1, n_restarts=1, verbose=False)
    assert abs(m_ref.compute_elbo()[0] - m_abl.compute_elbo()[0]) < 1e-10, "Separate CAVI parity failed"

    base_svi = dict(T=10, G0=G0, use_hyperprior=True, init="random", sort_atoms=True, random_state=42)
    s_ref = TiedMFM_GaussianIndep(Y, a0=1.0, b0=0.3, **base_svi).fit(
        n_iter=30, batch_size=64, tau0=2.0, kappa0=0.55, n_restarts=1, verbose=False
    )
    s_abl = AblationSVI_GaussianIndep(
        Y, a0=1.0, b0=0.3, prior_type="dynamic", fixed_alpha=None, **base_svi
    ).fit(n_iter=30, batch_size=64, tau0=2.0, kappa0=0.55, n_restarts=1, verbose=False)
    assert abs(s_ref.compute_elbo()[0] - s_abl.compute_elbo()[0]) < 1e-10, "Shared SVI parity failed"
    print("  [OK] Exact parity with CAVI_MFM_GaussianIndep and TiedMFM_GaussianIndep")

    # 2. Strict monotonicity of Separate-Dirichlet CAVI across all core cells
    for name in ("dyn_rand", "dyn_fix_1", "stat_rand", "stat_fix_4", "stat_fix_1"):
        spec = VARIANTS[name]
        m = AblationCAVI_GaussianIndep(
            Y, a0=1.0, b0=0.3, prior_type=spec["prior_type"], fixed_alpha=spec["fixed_alpha"], **base_cavi
        ).fit(max_iter=35, tol=None, elbo_every=1, n_restarts=1, verbose=False)
        elbos = np.array([e for _, e, _ in m.elbo_history], dtype=float)
        min_diff = float(np.min(np.diff(elbos)))
        assert np.all(np.isfinite(elbos)), f"{name}: non-finite ELBO"
        assert min_diff >= -1e-6 * max(1.0, abs(elbos[0])), f"{name}: ELBO decreased by {min_diff:.3e}"
        print(
            f"  [OK] Sep-CAVI {name:<10} | ELBO {elbos[0]:.2f} -> {elbos[-1]:.2f} "
            f"(min delta={min_diff:+.2e}) | E[K+]={m._E_K_plus:.2f} | E[alpha]={m.alpha_bar:.3f}"
        )

    # 3. Tight-Gamma limit check on Separate-Dirichlet CAVI & Shared-Dirichlet SVI
    for ptype, c_val in (("dynamic", 1.5), ("static", 0.7)):
        m_fix = AblationCAVI_GaussianIndep(
            Y, prior_type=ptype, fixed_alpha=c_val, **base_cavi
        ).fit(max_iter=25, tol=1e-7, n_restarts=1, verbose=False)
        m_lim = AblationCAVI_GaussianIndep(
            Y, a0=1e7 * c_val, b0=1e7, prior_type=ptype, fixed_alpha=None, **base_cavi
        ).fit(max_iter=25, tol=1e-7, n_restarts=1, verbose=False)
        gap_cavi = abs(m_fix.compute_elbo()[0] - m_lim.compute_elbo()[0])
        assert gap_cavi < 1e-2, f"Sep-CAVI {ptype} limit mismatch: {gap_cavi:.4f}"

        s_fix = AblationSVI_GaussianIndep(
            Y, prior_type=ptype, fixed_alpha=c_val, **base_svi
        ).fit(n_iter=25, batch_size=64, tau0=2.0, kappa0=0.55, n_restarts=1, verbose=False)
        s_lim = AblationSVI_GaussianIndep(
            Y, a0=1e7 * c_val, b0=1e7, prior_type=ptype, fixed_alpha=None, **base_svi
        ).fit(n_iter=25, batch_size=64, tau0=2.0, kappa0=0.55, n_restarts=1, verbose=False)
        gap_svi = abs(s_fix.compute_elbo()[0] - s_lim.compute_elbo()[0])
        assert gap_svi < 1e-1, f"Shared-SVI {ptype} limit mismatch: {gap_svi:.4f}"
        print(f"  [OK] {ptype:<7} tight-Gamma limit | Sep-CAVI |diff|={gap_cavi:.2e}, Shared-SVI |diff|={gap_svi:.2e}")
    print("[Self-Test] All checks passed.\n", flush=True)


# =====================================================================
# Single-Job Workers
# =====================================================================
def _run_cavi_job(args_tuple) -> dict:
    """Run one Separate-Dirichlet CAVI trial matching experiments/cavi/run_benchmarks.py."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "6"

    benchmark, tr, v_key, cfg = args_tuple
    spec = VARIANTS[v_key]
    seed = int(cfg["cavi_seed"]) + int(tr)

    Y_held = None
    y_held = None
    if benchmark == "hetero8":
        Y, z_true, _, _, _ = generate_hetero8(
            N=500, p=4, spacing=5.5, seed=12345 + 100 * int(tr)
        )
        Y_held = generate_hetero8(
            N=1000, p=4, spacing=5.5, seed=912345 + int(tr)
        )[0]
        T, K_true = 25, 8
        G0 = build_indep_G0(Y, 20.0)
        cls = AblationCAVI_GaussianIndep
        fam_kw = {}
        init_mode = "kmeans"
        n_restarts = int(cfg["hetero8_restarts"])
        max_iter, tol = 500, 1e-6
    elif benchmark == "imbalanced6":
        Y, z_true, _, _, _ = generate_imbalanced6(N=600, seed=12345 + 100 * int(tr))
        Y_held, y_held, _, _, _ = generate_imbalanced6(N=1000, seed=912345 + int(tr))
        T, K_true = 20, 6
        G0 = build_indep_G0(Y, 12.0)
        cls = AblationCAVI_GaussianIndep
        fam_kw = {}
        init_mode = "kmeans"
        n_restarts = int(cfg["imbalanced6_restarts"])
        max_iter, tol = 500, 1e-6
    elif benchmark == "thyroid":
        Y, z_true, _, _ = load_thyroid_data(None, Path(cfg["data_dir"]) / "thyroid")
        T, K_true = 20, 3
        G0 = build_indep_G0(Y, 12.0)
        cls = AblationCAVI_GaussianIndep
        fam_kw = {}
        init_mode = "kmeans"
        n_restarts = int(cfg["thyroid_restarts"])
        max_iter, tol = 500, 1e-6
    elif benchmark == "soil":
        Y, z_true, Y_held, y_held = load_soil_split("std")
        T, K_true = 20, 6
        G0 = build_indep_G0(Y, 6.0)
        cls = AblationCAVI_StudentTIndep
        fam_kw = dict(df=6.0)
        init_mode = "random"
        n_restarts = int(cfg["soil_restarts"])
        max_iter, tol = 400, 1e-5
    else:
        raise ValueError(f"Unknown CAVI benchmark: {benchmark!r}")

    kw = dict(
        T=T,
        a0=1.0,
        b0=0.3,
        alpha_lambda_prior=1.0,
        alpha_pi_prior=4.0,
        beta_pi_prior=3.0,
        G0=G0,
        use_hyperprior=True,
        n_inner=1,
        init=init_mode,
        keep_r_tol=0.0,
        sort_atoms=True,
        random_state=seed,
        prior_type=spec["prior_type"],
        fixed_alpha=spec["fixed_alpha"],
        **fam_kw,
    )

    t0 = time.perf_counter()
    m = cls(Y, **kw).fit(
        max_iter=max_iter,
        tol=tol,
        tol_mode="abs",
        n_restarts=n_restarts,
        qk_warmup=int(cfg["cavi_qk_warmup"]),
        verbose=False,
    )
    dt = time.perf_counter() - t0

    ps = m.posterior_summaries(n_samples=10000, seed=seed)
    elbo = float(m.compute_elbo()[0])
    ekp = float(ps["E_K_plus"])
    mode_qk = int(ps["K_map"])
    kp_mode = int(ps["K_plus_mode"])
    z_hat = np.asarray(ps["assignments"], dtype=int).ravel()
    pll = float(m.predictive_log_lik(Y_held)) if Y_held is not None else float("nan")
    ari_held = (
        float(adjusted_rand_score(y_held, assign_observations(m, Y_held)))
        if (Y_held is not None and y_held is not None)
        else float("nan")
    )

    row = dict(
        benchmark=benchmark,
        regime="CAVI (sep)",
        trial=int(tr) + 1,
        seed=seed,
        K_true=K_true,
        T=T,
        variant=v_key,
        prior_type=spec["prior_type"],
        conc_mode="random" if spec["fixed_alpha"] is None else f"fixed({spec['fixed_alpha']:g})",
        ELBO=elbo,
        E_K_plus=ekp,
        mode_qK=mode_qk,
        K_plus_mode=kp_mode,
        MAE=float(abs(ekp - K_true)),
        exact=int(round(ekp) == K_true),
        exact_mode=int(kp_mode == K_true),
        ARI=float(adjusted_rand_score(z_true, z_hat)),
        AMI=float(adjusted_mutual_info_score(z_true, z_hat)),
        BalAcc=_hungarian_balanced_accuracy(z_true, z_hat),
        ARI_heldout=ari_held,
        PLL=pll,
        E_alpha=float(m.alpha_bar),
        time_s=float(dt),
    )
    del m
    gc.collect()
    return row


def _run_pendigits_job(args_tuple) -> dict:
    """Run one Shared-Dirichlet SVI seed matching experiments/svi/run_benchmarks.py."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "6"

    seed, v_key, cfg = args_tuple
    spec = VARIANTS[v_key]
    seed = int(seed)
    T, K_true = 35, 10
    held_per_class = 150

    X_all, y_all = load_pendigits(None)
    rng = np.random.default_rng(seed)
    held_idx = np.concatenate(
        [rng.permutation(np.where(y_all == c)[0])[:held_per_class] for c in range(10)]
    )
    mask = np.ones(len(y_all), dtype=bool)
    mask[held_idx] = False
    Xp, held, y_held = X_all[mask], X_all[held_idx], y_all[held_idx]

    mu = Xp.mean(axis=0)
    sd = np.where(Xp.std(axis=0) > 0, Xp.std(axis=0), 1.0)
    Xp = (Xp - mu) / sd
    held = (held - mu) / sd
    pca = PCA(n_components=10, random_state=seed)
    Xp = pca.fit_transform(Xp)
    held = pca.transform(held)

    G0 = _svi_indep_G0(Xp, s_F=20.0)
    kw = dict(
        T=T,
        a0=1.0,
        b0=0.3,
        alpha_lambda_prior=1.0,
        alpha_pi_prior=4.0,
        beta_pi_prior=3.0,
        G0=G0,
        use_hyperprior=True,
        init="random",
        init_size=None,
        sort_atoms=True,
        random_state=seed,
        prior_type=spec["prior_type"],
        fixed_alpha=spec["fixed_alpha"],
    )

    t0 = time.perf_counter()
    m = AblationSVI_GaussianIndep(Xp, **kw).fit(
        n_iter=int(cfg["pendigits_n_iter"]),
        batch_size=256,
        tau0=2.0,
        kappa0=0.55,
        elbo_every=0,
        elbo_size=None,
        n_restarts=int(cfg["pendigits_restarts"]),
        verbose=False,
    )
    dt = time.perf_counter() - t0

    elbo = float(m.compute_elbo(None)[0])
    ekp, mode_qk = kplus(m, "MFM", held)
    z_hat = m.assign(held)
    pll = float(m.predictive_log_lik(held))

    row = dict(
        benchmark="pendigits",
        regime="SVI (shared)",
        trial=seed + 1,
        seed=seed,
        K_true=K_true,
        T=T,
        variant=v_key,
        prior_type=spec["prior_type"],
        conc_mode="random" if spec["fixed_alpha"] is None else f"fixed({spec['fixed_alpha']:g})",
        ELBO=elbo,
        E_K_plus=float(ekp),
        mode_qK=int(mode_qk),
        K_plus_mode=int(round(ekp)),
        MAE=float(abs(ekp - K_true)),
        exact=int(round(ekp) == K_true),
        exact_mode=int(mode_qk == K_true),
        ARI=float(adjusted_rand_score(y_held, z_hat)),
        AMI=float(adjusted_mutual_info_score(y_held, z_hat)),
        BalAcc=_hungarian_balanced_accuracy(y_held, z_hat),
        ARI_heldout=float(adjusted_rand_score(y_held, z_hat)),
        PLL=pll,
        E_alpha=float(m.alpha_bar),
        time_s=float(dt),
    )
    del m
    gc.collect()
    return row


# =====================================================================
# LaTeX Export
# =====================================================================
def _write_latex_table(path: Path, df_sum: pd.DataFrame, bench_order: list[str]):
    bench_titles = {
        "hetero8": r"\textsc{Hetero8} (CAVI-sep, $K=8, T=25$)",
        "imbalanced6": r"\textsc{Imbal6} (CAVI-sep, $K=6, T=20$)",
        "thyroid": r"\textsc{Thyroid} (CAVI-sep, $K=3, T=20$)",
        "soil": r"\textsc{Soil} (CAVI-sep $t$, $K=6, T=20$)",
        "pendigits": r"\textsc{Pendigits} (SVI-shared, $K=10, T=35$)",
    }
    lines = [
        "% Auto-generated by ablation_dynamic_vs_static_alpha.py",
        "% Separate-Dirichlet for CAVI benchmarks; Shared-Dirichlet for SVI benchmarks.",
        r"\begin{tabular}{lllcccccccc}",
        r"\toprule",
        r"Benchmark & Prior & Concentration & $\mathbb{E}[K_+]$ & $\mathrm{MAE}(K_+)$ & Exact (\%) & ARI & AMI & BalAcc & $\hat{\alpha}$ / $\hat{\gamma}$ \\",
        r"\midrule",
    ]

    present = [b for b in bench_order if b in set(df_sum["benchmark"])]
    for b_idx, b in enumerate(present):
        sub = df_sum[df_sum["benchmark"] == b].copy()
        best_mae = float(sub["MAE"].min())
        best_ari = float(sub["ARI"].max())
        best_ami = float(sub["AMI"].max())
        best_bal = float(sub["BalAcc"].max())
        for r_i, (_, r) in enumerate(sub.iterrows()):
            spec = VARIANTS[r["variant"]]
            b_col = bench_titles.get(b, b) if r_i == 0 else ""
            p_col = spec["tex_prior"]
            c_col = spec["tex_conc"]
            if r["variant"] == "dyn_rand":
                p_col = r"\textbf{" + p_col + "}"
                c_col = r"\textbf{" + c_col + "}"
            kp_s = f"${r['E_K_plus']:.2f} \\pm {r['E_K_plus_sd']:.2f}$"
            mae_s = (
                f"$\\mathbf{{{r['MAE']:.2f}}}$"
                if abs(r["MAE"] - best_mae) < 1e-9
                else f"${r['MAE']:.2f}$"
            )
            ex_s = f"{r['exact_pct']:.0f}\\%"
            ari_s = (
                f"$\\mathbf{{{r['ARI']:.3f}}} \\pm {r['ARI_sd']:.3f}$"
                if abs(r["ARI"] - best_ari) < 1e-9
                else f"${r['ARI']:.3f} \\pm {r['ARI_sd']:.3f}$"
            )
            ami_s = (
                f"$\\mathbf{{{r['AMI']:.3f}}}$"
                if abs(r["AMI"] - best_ami) < 1e-9
                else f"${r['AMI']:.3f}$"
            )
            bal_s = (
                f"$\\mathbf{{{r['BalAcc']:.3f}}}$"
                if abs(r["BalAcc"] - best_bal) < 1e-9
                else f"${r['BalAcc']:.3f}$"
            )
            a_s = f"${r['E_alpha']:.2f}$"
            lines.append(
                f"{b_col} & {p_col} & {c_col} & {kp_s} & {mae_s} & {ex_s} & {ari_s} & {ami_s} & {bal_s} & {a_s} \\\\"
            )
        if b_idx < len(present) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# =====================================================================
# CLI & Main
# =====================================================================
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--benchmarks",
        nargs="+",
        choices=list(ALL_BENCHMARKS),
        default=["hetero8", "imbalanced6", "soil", "thyroid", "pendigits"],
        help="Benchmarks to include (default: hetero8 imbalanced6 soil thyroid pendigits)",
    )
    ap.add_argument(
        "--variants",
        nargs="+",
        choices=list(VARIANTS.keys()),
        default=list(VARIANTS.keys()),
        help="Ablation cells to run (default: all 7)",
    )
    ap.add_argument("--cavi-trials", type=int, default=10, help="Trials for CAVI benchmarks (default: 10)")
    ap.add_argument("--cavi-qk-warmup", type=int, default=0, help="q(K) warmup iterations for CAVI (default: 0)")
    ap.add_argument("--pendigits-seeds", type=int, default=10, help="Seeds for Pendigits SVI (default: 10)")
    ap.add_argument("--hetero8-restarts", type=int, default=5)
    ap.add_argument("--imbalanced6-restarts", type=int, default=10)
    ap.add_argument("--thyroid-restarts", type=int, default=10)
    ap.add_argument("--soil-restarts", type=int, default=15)
    ap.add_argument("--pendigits-restarts", type=int, default=20)
    ap.add_argument("--pendigits-n-iter", type=int, default=300)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--self-test", action="store_true", help="Run parity + algebraic + monotonicity self-test and exit")
    ap.add_argument("--skip-self-test", action="store_true", help="Skip initial quick self-test")
    ap.add_argument(
        "--out-dir",
        default=str(OUTPUTS_DIR / "ablations" / "dynamic_vs_static_alpha"),
    )
    return ap.parse_args()


def main():
    args = parse_args()
    if args.self_test:
        run_self_test()
        return
    if not args.skip_self_test:
        run_self_test()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if "thyroid" in args.benchmarks:
        load_thyroid_data(None, DATA_DIR / "thyroid")
    if "soil" in args.benchmarks:
        load_soil_split("std")
    if "pendigits" in args.benchmarks:
        load_pendigits(None)

    cfg = dict(
        cavi_seed=42,
        data_dir=str(DATA_DIR),
        cavi_qk_warmup=int(args.cavi_qk_warmup),
        hetero8_restarts=int(args.hetero8_restarts),
        imbalanced6_restarts=int(args.imbalanced6_restarts),
        thyroid_restarts=int(args.thyroid_restarts),
        soil_restarts=int(args.soil_restarts),
        pendigits_restarts=int(args.pendigits_restarts),
        pendigits_n_iter=int(args.pendigits_n_iter),
    )

    all_rows: list[dict] = []
    t_all = time.perf_counter()

    cavi_benches = [b for b in args.benchmarks if b != "pendigits"]
    cavi_tasks = [
        (bench, tr, v_key, cfg)
        for bench in cavi_benches
        for v_key in args.variants
        for tr in range(int(args.cavi_trials))
    ]
    svi_tasks = (
        [(seed, v_key, cfg) for v_key in args.variants for seed in range(int(args.pendigits_seeds))]
        if "pendigits" in args.benchmarks
        else []
    )

    with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        if cavi_tasks:
            print(
                f"[Ablation C] Running {len(cavi_tasks)} Separate-Dirichlet CAVI jobs across {cavi_benches} "
                f"(workers={args.workers}) ...",
                flush=True,
            )
            done = 0
            for fut in as_completed([ex.submit(_run_cavi_job, t) for t in cavi_tasks]):
                r = fut.result()
                all_rows.append(r)
                done += 1
                if done % 10 == 0 or done == len(cavi_tasks):
                    print(
                        f"  [CAVI {done:3d}/{len(cavi_tasks)}] {r['benchmark']:<11} {r['variant']:<12} "
                        f"tr={r['trial']:2d} | K+={r['E_K_plus']:.2f} ARI={r['ARI']:.3f} "
                        f"BalAcc={r['BalAcc']:.3f} alpha={r['E_alpha']:.2f} ({r['time_s']:.1f}s)",
                        flush=True,
                    )

        if svi_tasks:
            print(
                f"[Ablation C] Running {len(svi_tasks)} Shared-Dirichlet SVI jobs on pendigits "
                f"(workers={args.workers}) ...",
                flush=True,
            )
            for fut in as_completed([ex.submit(_run_pendigits_job, t) for t in svi_tasks]):
                r = fut.result()
                all_rows.append(r)
                print(
                    f"  [SVI] pendigits {r['variant']:<12} seed={r['seed']} | "
                    f"K+={r['E_K_plus']:.2f} ARI={r['ARI']:.3f} BalAcc={r['BalAcc']:.3f} "
                    f"alpha={r['E_alpha']:.2f} ({r['time_s']:.1f}s)",
                    flush=True,
                )

    bench_rank = {b: i for i, b in enumerate(ALL_BENCHMARKS)}
    var_rank = {v: i for i, v in enumerate(VARIANTS.keys())}
    all_rows.sort(key=lambda r: (bench_rank[r["benchmark"]], var_rank[r["variant"]], int(r["trial"])))
    df_all = pd.DataFrame(all_rows)

    summary_rows = []
    for bench in [b for b in ALL_BENCHMARKS if b in args.benchmarks]:
        for v_key in args.variants:
            sub = df_all[(df_all["benchmark"] == bench) & (df_all["variant"] == v_key)]
            if sub.empty:
                continue
            rec = dict(
                benchmark=bench,
                regime=str(sub["regime"].iloc[0]),
                K_true=int(sub["K_true"].iloc[0]),
                T=int(sub["T"].iloc[0]),
                n_runs=int(len(sub)),
                variant=v_key,
                prior_type=str(sub["prior_type"].iloc[0]),
                conc_mode=str(sub["conc_mode"].iloc[0]),
            )
            for col in (
                "ELBO", "E_K_plus", "mode_qK", "K_plus_mode", "MAE",
                "ARI", "AMI", "BalAcc", "ARI_heldout", "PLL", "E_alpha", "time_s",
            ):
                vals = sub[col].to_numpy(float)
                valid = vals[np.isfinite(vals)]
                rec[col] = float(np.mean(valid)) if valid.size > 0 else float("nan")
                rec[f"{col}_sd"] = float(np.std(valid, ddof=0)) if valid.size > 0 else float("nan")
            rec["exact_pct"] = 100.0 * float(sub["exact"].mean())
            rec["exact_mode_pct"] = 100.0 * float(sub["exact_mode"].mean())
            summary_rows.append(rec)

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(out_dir / "summary.csv", index=False, float_format="%.6f")
    _write_latex_table(out_dir / "table_ablation_dynamic_static_alpha.tex", df_sum, list(args.benchmarks))
    (out_dir / "results.json").write_text(
        json.dumps(
            dict(
                config=dict(
                    benchmarks=list(args.benchmarks),
                    variants=list(args.variants),
                    cavi_trials=int(args.cavi_trials),
                    cavi_qk_warmup=int(args.cavi_qk_warmup),
                    pendigits_seeds=int(args.pendigits_seeds),
                    pendigits_restarts=int(args.pendigits_restarts),
                    pendigits_n_iter=int(args.pendigits_n_iter),
                    workers=int(args.workers),
                    total_wall_s=float(time.perf_counter() - t_all),
                ),
                summary=summary_rows,
                rows=all_rows,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 140)
    print("ABLATION C SUMMARY: Dynamic vs. Static MFM  x  Random vs. Fixed Concentration (CAVI=Separate, SVI=Shared)")
    print("=" * 140)
    for _, r in df_sum.iterrows():
        pll_s = f"PLL={r['PLL']:6.2f}" if np.isfinite(r["PLL"]) else "PLL=   nan"
        print(
            f"{r['benchmark']:<11} [{r['regime']:<12}] | {r['variant']:<12} | "
            f"K+={r['E_K_plus']:5.2f}±{r['E_K_plus_sd']:4.2f} (MAE={r['MAE']:4.2f}, ex={r['exact_pct']:3.0f}%) | "
            f"ARI={r['ARI']:.3f}±{r['ARI_sd']:.3f} AMI={r['AMI']:.3f} Bal={r['BalAcc']:.3f} | "
            f"{pll_s} | alpha={r['E_alpha']:5.2f}±{r['E_alpha_sd']:4.2f} | {r['time_s']:5.2f}s"
        )
    print(f"\nSaved outputs to {out_dir.resolve()} (total {time.perf_counter() - t_all:.1f}s)")


if __name__ == "__main__":
    main()