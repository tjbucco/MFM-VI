#!/usr/bin/env python
"""Phase 2 (Weakness 1): Shared-atom decoupling & Soil/Pendigits ELBO paradox diagnostic.

Part A: Full-dataset Soil Student's t ELBO parity check (<1e-10) between sMFM-CAVI & MFM-CAVI.
Part B: Soil (5 trials, seeds 42..46) comparison + FM-ELBO-Dyn k=1..20 curve + warm-start tests A1/A2
        + sort_until=5 vs 25 check for MFM-CAVI.
Part C: Pendigits (5 seeds 0..4) comparison + FM-ELBO-Dyn-SVI k=1..35 curve (raw & T=35 embedded ELBO)
        + warm-start test B (concentrated & uniform q(K)) + qk_warmup hysteresis sweep (3,10,30,50).

Outputs saved to experiments/diagnostics/elbo_paradox/.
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
from scipy.special import gammaln, logsumexp, psi
from scipy.stats import betanbinom
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from dynmfm_vi.mfm import (
    CAVI_MFM_StudentTIndep,
    FixedDynCAVI_StudentTIndep,
    FixedDynSVI_GaussianIndep,
    SVI_MFM_GaussianIndep,
    _MFMCore,
)
from dynmfm_vi.tied_mfm import CAVI_TiedMFM_StudentTIndep, TiedMFM_GaussianIndep
from experiments.ablations.ablation_dynamic_vs_static_alpha import (
    AblationCAVI_StudentTIndep,
    AblationSVI_GaussianIndep,
    _SeparateAblationPriorMixin,
)
from experiments.common import assign_observations, build_indep_G0, load_pendigits, load_soil_split
from experiments.svi.run_benchmarks import _indep_G0

OUT_DIR = Path(__file__).resolve().parent / "elbo_paradox"
MFM_PRIOR = dict(a0=1.0, b0=0.3, alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0)


# ---------------------------------------------------------------------
# Separate-Dirichlet SVI static/fixed ablation class
# ---------------------------------------------------------------------
class _SeparateSVIAblationMixin:
    """Adds prior_type in {'dynamic', 'static'} and fixed_alpha to _MFMCore (SVI)."""

    def __init__(self, *args, prior_type: str = "dynamic", fixed_alpha: float | None = None, **kwargs):
        self.prior_type = str(prior_type)
        self.fixed_alpha = None if fixed_alpha is None else float(fixed_alpha)
        if self.fixed_alpha is not None:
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
        if self.fixed_alpha is None:
            ab = self.alpha_bar
            E_log_gamma = psi(self.a_eta_hat) - np.log(self.b_eta_hat)
            return (
                (kappa - 1) * E_log_gamma - np.log(kappa)
                + gammaln(kappa * ab + 1.0) - kappa * gammaln(ab + 1.0)
                + (ab - 1.0) * S_k + H_k
            )
        gf = self.fixed_alpha
        return gammaln(kappa * gf) - kappa * gammaln(gf) + (gf - 1.0) * S_k + H_k

    def _full_initialize(self, random_state, k_init=None, qk_init="elbo"):
        super()._full_initialize(random_state, k_init=k_init, qk_init=qk_init)
        if self.prior_type == "static":
            ab0 = self.a0 / self.b0
            for kappa in self.kappas:
                counts_init = np.maximum(self.alpha_hat[kappa - 1] - (ab0 / kappa), 0.0)
                self.alpha_hat[kappa - 1] = ab0 + counts_init
            self.a_eta_hat, self.b_eta_hat = self.a0, self.b0
            self.alpha_bar = ab0
            self._update_q_alpha_eta()

    def _svi_iteration(self, idx, rho, update_qK=True, qk_temp=1.0, do_sort=None, elbo_gated_sort=False):
        if self.prior_type == "dynamic":
            return super()._svi_iteration(
                idx, rho, update_qK=update_qK, qk_temp=qk_temp,
                do_sort=do_sort, elbo_gated_sort=elbo_gated_sort,
            )
        Yb = self.Y[idx]
        scale = self.N / idx.size
        act = self.active

        out = self._local_step(self._expected_log_lik(Yb), accumulate_w=True)
        ell, counts, w = out["ell"], out["counts"], out["w"]

        if update_qK:
            phi = np.full(self.T, -np.inf)
            for kappa in self.kappas[act]:
                score = self._F_tilde_global(kappa) + scale * ell[kappa - 1].sum()
                if qk_temp != 1.0:
                    score = float(qk_temp) * score
                phi[kappa - 1] = self.log_pT_K[kappa - 1] + score

        self._blend_atoms(rho, Yb, w, scale)
        self._update_atom_hyperprior(damping=rho)

        for kappa in self.kappas[act]:
            a_check = self.alpha_bar + scale * counts[kappa - 1]
            self.alpha_hat[kappa - 1] = (1.0 - rho) * self.alpha_hat[kappa - 1] + rho * a_check

        if update_qK:
            new = np.full(self.T, -np.inf)
            new[act] = (1.0 - rho) * self.log_pi[act] + rho * phi[act]
            self.log_pi = new - logsumexp(new)
            self.pi = np.exp(self.log_pi)

        sort_flag = self.sort_atoms if do_sort is None else bool(do_sort)
        if sort_flag:
            self._sort_batch = (Yb, scale)
            try:
                self._reorder_atoms()
            finally:
                del self._sort_batch
        self._update_q_alpha_eta()

    def _reorder_atoms(self, *args, **kwargs):
        if self.prior_type == "dynamic":
            return super()._reorder_atoms(*args, **kwargs)
        order = np.argsort(-self.mixture_weights(), kind="stable")
        if np.array_equal(order, np.arange(self.T)):
            return
        for name in self._atom_params:
            setattr(self, name, getattr(self, name)[order])
        self._invalidate_atoms()
        Y_eval, scale = getattr(self, "_sort_batch", (self.Y, 1.0))
        E_sorted = None
        for kappa in self.kappas[self.active]:
            full = np.zeros(self.T)
            full[:kappa] = self.alpha_hat[kappa - 1]
            new = full[order][:kappa]
            if np.any(new <= 0.0):
                if E_sorted is None:
                    E_sorted = self._expected_log_lik(Y_eval)
                log_rho = E_sorted[:, :kappa] - np.log(kappa)
                rk = np.exp(log_rho - logsumexp(log_rho, axis=1, keepdims=True))
                self.alpha_hat[kappa - 1] = self.alpha_bar + scale * rk.sum(axis=0)
            else:
                self.alpha_hat[kappa - 1] = new

    def _update_q_alpha_eta(self):
        if self.fixed_alpha is not None:
            self.a_eta_hat = float(self.fixed_alpha)
            self.b_eta_hat = 1.0
            self.alpha_bar = float(self.fixed_alpha)
            return
        if self.prior_type == "dynamic":
            return super()._update_q_alpha_eta()
        ab = self.a_eta_hat / self.b_eta_hat
        self.a_eta_hat = self.a0 + np.sum(self.pi * self.kappas) - 1.0
        s = 0.0
        for kappa in self.kappas[self.active]:
            s += self.pi[kappa - 1] * (
                kappa * (psi(kappa * ab + 1.0) - psi(ab + 1.0)) + self._E_log_eta(kappa).sum()
            )
        self.b_eta_hat = max(1e-6, self.b0 - s)
        self.alpha_bar = self.a_eta_hat / self.b_eta_hat

    def _gamma_kl(self):
        if self.fixed_alpha is not None:
            return 0.0
        return super()._gamma_kl()


class AblationSVI_Sep_GaussianIndep(IndependentNormalWishartAtoms, _SeparateSVIAblationMixin, _MFMCore):
    pass


# ---------------------------------------------------------------------
# Embedding helpers
# ---------------------------------------------------------------------
def _bnb_log_prior(T: int) -> np.ndarray:
    lp = betanbinom.logpmf(np.arange(T, dtype=int), 1.0, 4.0, 3.0)
    return lp - logsumexp(lp)


def _embed_fm_into_mfm(dst, fm_model, T: int, qk_mode: str = "point", is_tied: bool = False) -> None:
    """Embed a k*-component FiniteMixture into a T-component MFM/sMFM (atoms sorted desc by weight)."""
    k_star = fm_model.T
    fm_model._compute_atom_expectations()
    w_fm = fm_model.mixture_weights()
    order = np.argsort(-w_fm, kind="stable")

    D = dst.p
    # Set hyperprior state first so we have E_Psi for unused prior atoms
    dst.nu_psi_hat = float(fm_model.nu_psi_hat)
    dst.G_psi_hat = fm_model.G_psi_hat.copy()
    G_psi_inv, _ = dst._safe_inv_and_logdet(dst.G_psi_hat)
    E_Psi = dst.nu_psi_hat * G_psi_inv

    P_hat = np.broadcast_to(dst.B0_mu_inv, (T, D, D)).copy()
    h_hat = np.broadcast_to(dst._B0_mu_inv_m0, (T, D)).copy()
    nu_hat = np.full(T, dst.nu0, dtype=float)
    C_hat = np.broadcast_to(E_Psi, (T, D, D)).copy()

    P_hat[:k_star] = fm_model.P_hat[order]
    h_hat[:k_star] = fm_model.h_hat[order]
    nu_hat[:k_star] = fm_model.nu_hat[order]
    C_hat[:k_star] = fm_model.C_hat[order]

    dst.P_hat, dst.h_hat, dst.nu_hat, dst.C_hat = P_hat, h_hat, nu_hat, C_hat
    dst._invalidate_atoms()
    # One exact closed-form hyperprior update for T atoms
    dst._update_atom_hyperprior(damping=1.0)
    # Re-align unused slots' C_hat to the updated E_Psi if k_star < T
    if k_star < T:
        dst._compute_atom_expectations()
        dst.C_hat[k_star:] = dst.E_Psi[None, :, :]
        dst._invalidate_atoms()

    dst.active = np.ones(T, dtype=bool)
    if qk_mode == "point":
        dst.log_pi = np.full(T, -np.inf, dtype=float)
        dst.log_pi[k_star - 1] = 0.0
        dst.pi = np.zeros(T, dtype=float)
        dst.pi[k_star - 1] = 1.0
    elif qk_mode == "uniform":
        dst.log_pi = np.full(T, -np.log(T), dtype=float)
        dst.pi = np.full(T, 1.0 / T, dtype=float)
    else:
        raise ValueError(qk_mode)

    fm_alpha = fm_model.alpha_hat[-1] if isinstance(fm_model.alpha_hat, list) else fm_model.alpha_hat
    a_sorted = np.maximum(fm_alpha[order], 1e-6)
    ab_prior = float(getattr(dst, "fixed_alpha", None) or (dst.a0 / dst.b0))
    if is_tied:
        a_full = np.full(T, ab_prior, dtype=float)
        a_full[:k_star] = a_sorted
        dst.a = a_full
    else:
        dst.alpha_hat = []
        prior_offset = (lambda k: ab_prior) if getattr(dst, "prior_type", "dynamic") == "static" else (lambda k: ab_prior / k)
        for k in range(1, T + 1):
            ak = np.full(k, prior_offset(k), dtype=float)
            m = min(k, k_star)
            ak[:m] = a_sorted[:m]
            dst.alpha_hat.append(ak)

    if (
        hasattr(fm_model, "a_eta_hat")
        and getattr(dst, "fixed_alpha", None) is None
        and getattr(dst, "prior_type", "dynamic") == "dynamic"
    ):
        dst.a_eta_hat = float(fm_model.a_eta_hat)
        dst.b_eta_hat = float(fm_model.b_eta_hat)
        dst.alpha_bar = float(fm_model.alpha_bar)
    else:
        dst.a_eta_hat, dst.b_eta_hat = float(dst.a0), float(dst.b0)
        dst.alpha_bar = dst.a_eta_hat / dst.b_eta_hat
        dst._update_q_alpha_eta()
    dst._cavi_cache = None


def _copy_tied_to_untied(untied, tied) -> None:
    for name in tied._atom_params:
        setattr(untied, name, np.copy(getattr(tied, name)))
    for name in tied._hyper_params:
        v = getattr(tied, name)
        setattr(untied, name, v.copy() if isinstance(v, np.ndarray) else v)
    untied.pi = tied.pi.copy()
    untied.log_pi = tied.log_pi.copy()
    untied.active = tied.active.copy()
    untied.a_eta_hat = float(tied.a_eta_hat)
    untied.b_eta_hat = float(tied.b_eta_hat)
    untied.alpha_bar = float(tied.alpha_bar)
    untied.alpha_hat = [tied.a[:k].copy() for k in range(1, tied.T + 1)]
    untied._invalidate_atoms()
    untied._cavi_cache = None


def _run_cavi_no_sort(model, max_iter: int, tol: float):
    L0, kp0 = model._init_local_cache()
    prev_L = float(L0)
    for it in range(1, max_iter + 1):
        L, kp = model._cavi_iteration(damping=1.0, update_qK=True, do_sort=False)
        if tol is not None and it >= 2 and abs(L - prev_L) < tol:
            break
        prev_L = float(L)
    model._finalize_responsibilities()
    return float(L0), float(kp0), float(L), float(kp)


def _run_svi_warm(model, n_iter: int, batch_size: int, tau0: float, kappa0: float, seed: int):
    L0, kp0 = model.compute_elbo(None)
    rng = np.random.default_rng(seed)
    B = min(int(batch_size), model.N)
    for it in range(1, n_iter + 1):
        rho = (tau0 + it) ** (-kappa0)
        idx = rng.choice(model.N, size=B, replace=False)
        model._svi_iteration(idx, rho, update_qK=True, do_sort=False)
    Lf, kpf = model.compute_elbo(None)
    model._finalize_responsibilities()
    return float(L0), float(kp0), float(Lf), float(kpf)


# ---------------------------------------------------------------------
# Part A: Full-dataset Soil Student's t ELBO parity check
# ---------------------------------------------------------------------
def run_part_a_parity() -> dict:
    Y_fit, _, _, _ = load_soil_split("std")
    G0 = build_indep_G0(Y_fit, 6.0)
    kw = dict(T=20, G0=G0, use_hyperprior=True, n_inner=1, df=6.0, init="random", random_state=42, **MFM_PRIOR)
    m_tied = CAVI_TiedMFM_StudentTIndep(Y_fit, **kw).fit(
        max_iter=400, tol=1e-5, tol_mode="abs", n_restarts=1, qk_warmup=0, sort_until=25, verbose=False
    )
    m_untied = CAVI_MFM_StudentTIndep(Y_fit, keep_r_tol=0.0, **kw)
    _copy_tied_to_untied(m_untied, m_tied)
    L_tied, kp_tied = m_tied.compute_elbo()
    L_untied, kp_untied = m_untied.compute_elbo()
    diff_L = float(abs(L_tied - L_untied))
    diff_kp = float(abs(kp_tied - kp_untied))
    assert diff_L < 1e-10, f"Full-dataset Soil Student-t ELBO parity failed: diff={diff_L:.3e}"
    print(f"[Part A] Full Soil (N={len(Y_fit)}, T=20) Student-t ELBO parity: tied={L_tied:.12f}, untied={L_untied:.12f}, diff={diff_L:.3e}, kp_diff={diff_kp:.3e}")
    return dict(N=int(len(Y_fit)), T=20, L_tied=float(L_tied), L_untied=float(L_untied), diff_L=diff_L, diff_kp=diff_kp)


# ---------------------------------------------------------------------
# Part B: Soil (5 trials)
# ---------------------------------------------------------------------
def _soil_worker(tr: int):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    seed = 42 + tr
    Y_fit, y_fit, Y_held, y_held = load_soil_split("std")
    G0 = build_indep_G0(Y_fit, 6.0)
    T = 20
    max_iter, tol, n_restarts = 400, 1e-5, 15
    bnb_lp = _bnb_log_prior(T)
    common = dict(T=T, G0=G0, use_hyperprior=True, n_inner=1, df=6.0, init="random", random_state=seed)

    rows = []
    fm_curve = []

    def _rec(method: str, m, extra=None):
        ps = m.posterior_summaries(n_samples=2000, seed=seed)
        z_fit = np.asarray(ps["assignments"], dtype=int)
        z_held = assign_observations(m, Y_held)
        L_val = float(m.compute_elbo()[0])
        r = dict(
            benchmark="Soil",
            trial=tr + 1,
            seed=seed,
            method=method,
            ELBO=L_val,
            E_K_plus=float(ps["E_K_plus"]),
            K_map=int(ps["K_map"]),
            PLL=float(m.predictive_log_lik(Y_held)),
            ARI_fit=float(adjusted_rand_score(y_fit, z_fit)),
            ARI_held=float(adjusted_rand_score(y_held, z_held)),
        )
        if extra:
            r.update(extra)
        rows.append(r)

    # 1. sMFM-CAVI (Dynamic, su=25)
    m_smfm = CAVI_TiedMFM_StudentTIndep(Y_fit, sort_atoms=True, **MFM_PRIOR, **common).fit(
        max_iter=max_iter, tol=tol, tol_mode="abs", n_restarts=n_restarts, qk_warmup=0, sort_until=25
    )
    _rec("sMFM_dyn_su25", m_smfm)

    # 2. MFM-CAVI (Dynamic, su=5)
    m_mfm5 = CAVI_MFM_StudentTIndep(Y_fit, keep_r_tol=0.0, sort_atoms=True, **MFM_PRIOR, **common).fit(
        max_iter=max_iter, tol=tol, tol_mode="abs", n_restarts=n_restarts, qk_warmup=0, sort_until=5
    )
    _rec("MFM_dyn_su5", m_mfm5)

    # 3. MFM-CAVI (Dynamic, su=25)
    m_mfm25 = CAVI_MFM_StudentTIndep(Y_fit, keep_r_tol=0.0, sort_atoms=True, **MFM_PRIOR, **common).fit(
        max_iter=max_iter, tol=tol, tol_mode="abs", n_restarts=n_restarts, qk_warmup=0, sort_until=25
    )
    _rec("MFM_dyn_su25", m_mfm25)

    # 4. MFM-CAVI (Static gamma=1, su=5)
    m_mfm_s1 = AblationCAVI_StudentTIndep(
        Y_fit, prior_type="static", fixed_alpha=1.0, keep_r_tol=0.0, sort_atoms=True,
        alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0, **common
    ).fit(max_iter=max_iter, tol=tol, tol_mode="abs", n_restarts=n_restarts, qk_warmup=0, sort_until=5)
    _rec("MFM_stat1_su5", m_mfm_s1)

    # 5. FM-ELBO-Dyn k=1..20 curve
    best_lp = -np.inf
    best_fm = None
    best_k = -1
    for k in range(1, T + 1):
        ckw = dict(common)
        ckw["T"] = k
        mk = FixedDynCAVI_StudentTIndep(Y_fit, sort_atoms=False, keep_r_tol=0.0, **MFM_PRIOR, **ckw).fit(
            max_iter=max_iter, tol=tol, n_restarts=n_restarts, qk_warmup=0, sort_until=0, verbose=False
        )
        Lk, ekp = mk.compute_elbo()
        lp_k = float(bnb_lp[k - 1] + Lk)
        # Compute exact embedded T=20 dynamic ELBO
        m_emb = CAVI_MFM_StudentTIndep(Y_fit, keep_r_tol=0.0, sort_atoms=False, **MFM_PRIOR, **common)
        _embed_fm_into_mfm(m_emb, mk, T=T, qk_mode="point", is_tied=False)
        L_emb = float(m_emb.compute_elbo()[0])
        z_fit = mk.assign(Y_fit)
        z_held = mk.assign(Y_held)
        fm_curve.append(
            dict(
                trial=tr + 1,
                seed=seed,
                k=k,
                L_k=float(Lk),
                log_pT_plus_Lk=lp_k,
                embedded_T_ELBO=L_emb,
                E_K_plus=float(ekp),
                PLL=float(mk.predictive_log_lik(Y_held)),
                ARI_fit=float(adjusted_rand_score(y_fit, z_fit)),
                ARI_held=float(adjusted_rand_score(y_held, z_held)),
            )
        )
        if lp_k > best_lp:
            best_lp = lp_k
            best_fm = mk
            best_k = k
        del m_emb

    # Record best FM-ELBO-Dyn row
    fm_best_row = [x for x in fm_curve if x["k"] == best_k][0]
    rows.append(
        dict(
            benchmark="Soil",
            trial=tr + 1,
            seed=seed,
            method="FMELBO_dyn",
            ELBO=float(fm_best_row["embedded_T_ELBO"]),
            raw_logpT_Lk=float(fm_best_row["log_pT_plus_Lk"]),
            E_K_plus=float(fm_best_row["E_K_plus"]),
            K_map=int(best_k),
            PLL=float(fm_best_row["PLL"]),
            ARI_fit=float(fm_best_row["ARI_fit"]),
            ARI_held=float(fm_best_row["ARI_held"]),
        )
    )

    # 6. Warm-start A1: MFM-CAVI (Dynamic) initialized from converged sMFM-CAVI (Dynamic)
    m_a1 = CAVI_MFM_StudentTIndep(Y_fit, keep_r_tol=0.0, sort_atoms=False, **MFM_PRIOR, **common)
    _copy_tied_to_untied(m_a1, m_smfm)
    L0, kp0, Lf, kpf = _run_cavi_no_sort(m_a1, max_iter=max_iter, tol=tol)
    _rec("warm_MFM_dyn_from_sMFM", m_a1, dict(init_ELBO=L0, init_K_plus=kp0))

    # 7. Warm-start A2a: MFM-CAVI (Static gamma=1) from FM-ELBO-Dyn k*
    m_a2a = AblationCAVI_StudentTIndep(
        Y_fit, prior_type="static", fixed_alpha=1.0, keep_r_tol=0.0, sort_atoms=False,
        alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0, **common
    )
    _embed_fm_into_mfm(m_a2a, best_fm, T=T, qk_mode="point", is_tied=False)
    L0, kp0, Lf, kpf = _run_cavi_no_sort(m_a2a, max_iter=max_iter, tol=tol)
    _rec("warm_MFM_stat1_from_FMELBO_dyn", m_a2a, dict(init_ELBO=L0, init_K_plus=kp0, src_k=best_k))

    # 8. Warm-start A2b: MFM-CAVI (Dynamic) from FM-ELBO-Dyn k*
    m_a2b = CAVI_MFM_StudentTIndep(Y_fit, keep_r_tol=0.0, sort_atoms=False, **MFM_PRIOR, **common)
    _embed_fm_into_mfm(m_a2b, best_fm, T=T, qk_mode="point", is_tied=False)
    L0, kp0, Lf, kpf = _run_cavi_no_sort(m_a2b, max_iter=max_iter, tol=tol)
    _rec("warm_MFM_dyn_from_FMELBO_dyn", m_a2b, dict(init_ELBO=L0, init_K_plus=kp0, src_k=best_k))

    gc.collect()
    return rows, fm_curve


# ---------------------------------------------------------------------
# Part C: Pendigits (5 seeds)
# ---------------------------------------------------------------------
def _pendigits_worker(seed: int):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    X_all, y_all = load_pendigits(None)
    rng = np.random.default_rng(seed)
    held_idx = np.concatenate([rng.permutation(np.where(y_all == c)[0])[:150] for c in range(10)])
    mask = np.ones(len(y_all), bool)
    mask[held_idx] = False
    Y_tr, Y_te, y_te = X_all[mask], X_all[held_idx], y_all[held_idx]
    mu = Y_tr.mean(axis=0)
    sd = np.where(Y_tr.std(axis=0) > 0, Y_tr.std(axis=0), 1.0)
    Y_tr = (Y_tr - mu) / sd
    Y_te = (Y_te - mu) / sd
    pca = PCA(n_components=10, random_state=seed)
    Y_tr = pca.fit_transform(Y_tr)
    Y_te = pca.transform(Y_te)

    G0 = _indep_G0(Y_tr, 20.0)
    T = 35
    bnb_lp = _bnb_log_prior(T)
    common = dict(T=T, G0=G0, use_hyperprior=True, init="random", init_size=None, random_state=seed)
    fit_kw = dict(n_iter=300, batch_size=256, tau0=2.0, kappa0=0.55, elbo_every=0, elbo_size=None, n_restarts=20, verbose=False)

    rows = []
    fm_curve = []

    def _rec(method: str, m, extra=None):
        L_val, ekp_tr = m.compute_elbo(None)
        E = m._expected_log_lik(Y_te)
        ekp_te = float(m._local(E, want_kplus=True)["E_K_plus"])
        z_te = m.assign(Y_te)
        r = dict(
            benchmark="Pendigits",
            trial=seed + 1,
            seed=seed,
            method=method,
            ELBO=float(L_val),
            E_K_plus_train=float(ekp_tr),
            E_K_plus=ekp_te,
            K_map=int(m.kappas[np.argmax(m.pi)]),
            PLL=float(m.predictive_log_lik(Y_te)),
            ARI=float(adjusted_rand_score(y_te, z_te)),
            AMI=float(adjusted_mutual_info_score(y_te, z_te)),
        )
        if extra:
            r.update(extra)
        rows.append(r)

    # 1. Core 4 MFM variants
    m_mfm_dyn = SVI_MFM_GaussianIndep(Y_tr, sort_atoms=True, **MFM_PRIOR, **common).fit(**fit_kw, qk_warmup=3, sort_until=5)
    _rec("MFM_dyn_w3", m_mfm_dyn)
    del m_mfm_dyn

    m_mfm_s1 = AblationSVI_Sep_GaussianIndep(
        Y_tr, prior_type="static", fixed_alpha=1.0, sort_atoms=True,
        alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0, **common
    ).fit(**fit_kw, qk_warmup=3, sort_until=5)
    _rec("MFM_stat1_w3", m_mfm_s1)
    del m_mfm_s1

    m_smfm_dyn = TiedMFM_GaussianIndep(Y_tr, sort_atoms=True, **MFM_PRIOR, **common).fit(**fit_kw, qk_warmup=3, sort_until=25)
    _rec("sMFM_dyn_w3", m_smfm_dyn)
    del m_smfm_dyn

    m_smfm_s1 = AblationSVI_GaussianIndep(
        Y_tr, prior_type="static", fixed_alpha=1.0, sort_atoms=True,
        alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0, **common
    ).fit(**fit_kw, qk_warmup=3, sort_until=25)
    _rec("sMFM_stat1_w3", m_smfm_s1)
    del m_smfm_s1

    # 2. qk_warmup hysteresis sweep (10, 30, 50)
    for w in (10, 30, 50):
        ms_d = TiedMFM_GaussianIndep(Y_tr, sort_atoms=True, **MFM_PRIOR, **common).fit(**fit_kw, qk_warmup=w, sort_until=25)
        _rec(f"sMFM_dyn_w{w}", ms_d)
        del ms_d
        ms_s = AblationSVI_GaussianIndep(
            Y_tr, prior_type="static", fixed_alpha=1.0, sort_atoms=True,
            alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0, **common
        ).fit(**fit_kw, qk_warmup=w, sort_until=25)
        _rec(f"sMFM_stat1_w{w}", ms_s)
        del ms_s
    gc.collect()

    # 3. FM-ELBO-Dyn-SVI k=1..35 curve (raw & embedded T=35 ELBO)
    best_lp = -np.inf
    best_fm = None
    best_k = -1
    for k in range(1, T + 1):
        mk = FixedDynSVI_GaussianIndep(
            Y_tr, T=k, G0=G0, use_hyperprior=True,
            init="random", init_size=None, random_state=seed, **MFM_PRIOR,
        ).fit(**fit_kw, qk_warmup=0, sort_until=0)
        Lk, ekp_tr = mk.compute_elbo(None)
        lp_k = float(bnb_lp[k - 1] + Lk)
        # Embed into T=35 dynamic tied model to compare on exact same ELBO functional
        m_emb = TiedMFM_GaussianIndep(Y_tr, sort_atoms=False, **MFM_PRIOR, **common)
        _embed_fm_into_mfm(m_emb, mk, T=T, qk_mode="point", is_tied=True)
        L_emb = float(m_emb.compute_elbo(None)[0])
        del m_emb
        ekp_te = float(mk._local_step(mk._expected_log_lik(Y_te), want_kplus=True)["E_K_plus"])
        z_te = mk.assign(Y_te)
        fm_curve.append(
            dict(
                trial=seed + 1,
                seed=seed,
                k=k,
                L_k=float(Lk),
                log_pT_plus_Lk=lp_k,
                embedded_T_ELBO=L_emb,
                E_K_plus_train=float(ekp_tr),
                E_K_plus=ekp_te,
                PLL=float(mk.predictive_log_lik(Y_te)),
                ARI=float(adjusted_rand_score(y_te, z_te)),
                AMI=float(adjusted_mutual_info_score(y_te, z_te)),
            )
        )
        if lp_k > best_lp:
            best_lp = lp_k
            best_fm = mk
            best_k = k
        else:
            del mk
    gc.collect()

    fm_best_row = [x for x in fm_curve if x["k"] == best_k][0]
    rows.append(
        dict(
            benchmark="Pendigits",
            trial=seed + 1,
            seed=seed,
            method="FMELBO_dyn",
            ELBO=float(fm_best_row["embedded_T_ELBO"]),
            raw_logpT_Lk=float(fm_best_row["log_pT_plus_Lk"]),
            E_K_plus_train=float(fm_best_row["E_K_plus_train"]),
            E_K_plus=float(fm_best_row["E_K_plus"]),
            K_map=int(best_k),
            PLL=float(fm_best_row["PLL"]),
            ARI=float(fm_best_row["ARI"]),
            AMI=float(fm_best_row["AMI"]),
        )
    )

    # 4. Warm-start test B: sMFM-SVI (Dynamic) & MFM-SVI (Dynamic) from optimal k* FM-ELBO-Dyn-SVI
    for variant, cls, is_tied in (
        ("sMFM_dyn", TiedMFM_GaussianIndep, True),
        ("MFM_dyn", SVI_MFM_GaussianIndep, False),
    ):
        for qk_mode in ("point", "uniform"):
            mw = cls(Y_tr, sort_atoms=False, **MFM_PRIOR, **common)
            _embed_fm_into_mfm(mw, best_fm, T=T, qk_mode=qk_mode, is_tied=is_tied)
            L0, kp0, _, _ = _run_svi_warm(mw, n_iter=300, batch_size=256, tau0=2.0, kappa0=0.55, seed=seed)
            _rec(f"warm_{variant}_qK{qk_mode}", mw, dict(init_ELBO=L0, init_K_plus=kp0, src_k=best_k))
            del mw

    del best_fm
    gc.collect()
    return rows, fm_curve


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parts", nargs="+", choices=["a", "b", "c"], default=["a", "b", "c"])
    ap.add_argument("--soil-trials", type=int, default=5)
    ap.add_argument("--pendigits-seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    summary = {}

    if "a" in args.parts:
        summary["part_a_parity"] = run_part_a_parity()

    if "b" in args.parts:
        print(f"\n[Part B] Running Soil ELBO paradox diagnostics ({args.soil_trials} trials)...", flush=True)
        soil_rows, soil_curves = [], []
        with ProcessPoolExecutor(max_workers=min(args.workers, args.soil_trials)) as ex:
            futs = [ex.submit(_soil_worker, tr) for tr in range(args.soil_trials)]
            for i, fut in enumerate(as_completed(futs), 1):
                r, c = fut.result()
                soil_rows.extend(r)
                soil_curves.extend(c)
                print(f"  [Soil {i}/{args.soil_trials}] done", flush=True)
        df_s = pd.DataFrame(soil_rows)
        df_sc = pd.DataFrame(soil_curves)
        df_s.to_csv(OUT_DIR / "soil_raw.csv", index=False, float_format="%.6f")
        df_sc.to_csv(OUT_DIR / "soil_fm_curve_raw.csv", index=False, float_format="%.6f")
        s_sum = df_s.groupby("method", sort=False).agg(
            ELBO=("ELBO", "mean"), ELBO_sd=("ELBO", "std"),
            init_ELBO=("init_ELBO", "mean"),
            E_K_plus=("E_K_plus", "mean"), E_K_plus_sd=("E_K_plus", "std"),
            K_map=("K_map", "mean"),
            PLL=("PLL", "mean"),
            ARI_fit=("ARI_fit", "mean"), ARI_held=("ARI_held", "mean"),
        ).reset_index()
        s_sum.to_csv(OUT_DIR / "soil_summary.csv", index=False, float_format="%.6f")
        sc_sum = df_sc.groupby("k").mean(numeric_only=True).reset_index()
        sc_sum.to_csv(OUT_DIR / "soil_fm_curve_mean.csv", index=False, float_format="%.6f")
        print("\n--- Soil Summary ---")
        print(s_sum.to_string(index=False))

    if "c" in args.parts:
        print(f"\n[Part C] Running Pendigits ELBO paradox diagnostics ({args.pendigits_seeds} seeds)...", flush=True)
        pd_rows, pd_curves = [], []
        with ProcessPoolExecutor(max_workers=min(args.workers, args.pendigits_seeds)) as ex:
            futs = [ex.submit(_pendigits_worker, s) for s in range(args.pendigits_seeds)]
            for i, fut in enumerate(as_completed(futs), 1):
                r, c = fut.result()
                pd_rows.extend(r)
                pd_curves.extend(c)
                print(f"  [Pendigits {i}/{args.pendigits_seeds}] done", flush=True)
        df_p = pd.DataFrame(pd_rows)
        df_pc = pd.DataFrame(pd_curves)
        df_p.to_csv(OUT_DIR / "pendigits_raw.csv", index=False, float_format="%.6f")
        df_pc.to_csv(OUT_DIR / "pendigits_fm_curve_raw.csv", index=False, float_format="%.6f")
        p_sum = df_p.groupby("method", sort=False).agg(
            ELBO=("ELBO", "mean"), ELBO_sd=("ELBO", "std"),
            init_ELBO=("init_ELBO", "mean"),
            E_K_plus=("E_K_plus", "mean"), E_K_plus_sd=("E_K_plus", "std"),
            K_map=("K_map", "mean"),
            PLL=("PLL", "mean"),
            ARI=("ARI", "mean"), AMI=("AMI", "mean"),
        ).reset_index()
        p_sum.to_csv(OUT_DIR / "pendigits_summary.csv", index=False, float_format="%.6f")
        pc_sum = df_pc.groupby("k").mean(numeric_only=True).reset_index()
        pc_sum.to_csv(OUT_DIR / "pendigits_fm_curve_mean.csv", index=False, float_format="%.6f")
        print("\n--- Pendigits Summary ---")
        print(p_sum.to_string(index=False))

    summary["total_wall_s"] = time.perf_counter() - t_start
    (OUT_DIR / "meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved to {OUT_DIR} (total {summary['total_wall_s']:.1f}s)")


if __name__ == "__main__":
    main()
