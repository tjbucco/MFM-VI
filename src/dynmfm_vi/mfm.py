"""Dynamic mixture of finite mixtures (MFM), UNTIED variant: stochastic VI
with a separate Dirichlet q(eta_kappa) for every candidate kappa.

This is the reference implementation that tied_mfm.py approximates.  Keep it
for comparison; use tied_mfm.py at large T.

Model
-----
    K ~ p_K (BetaNegBinomial, truncated at T)      alpha ~ Gamma(a0, b0)
    eta_K | K, alpha ~ Dir(alpha/K, ..., alpha/K)
    z_i | eta_K ~ Cat(eta_K)       theta_k ~ G0       y_i | z_i ~ f(y | theta_{z_i})

Variational family
------------------
    q(K) = Cat(pi)      q(alpha) = Gamma(a_eta, b_eta)
    q(theta_k), k = 1..T      shared atoms, one family (see component_fams/)
    q(eta_kappa) = Dir(alpha_hat_kappa)     ONE Dirichlet PER CANDIDATE
    q(z_i | K = kappa) = Cat(r_i^kappa)

Untied vs tied
--------------
Here each candidate owns its own alpha_hat_kappa (length kappa), so the local
step loops over active candidates: O(B T^2) per iteration, and a (B, kappa)
responsibility matrix per candidate if retained.  tied_mfm.py replaces the
T Dirichlets by one Dir(a_1..a_T) whose renormalised prefixes are the
candidates' Dirichlets, which makes the local step O(B T) with no loop.  The
two agree to displayed precision on MAP K, E[K_+] and E[alpha] at T <= 40
(see README_longtail.md); the tied version is ~50x faster at T = 200.

Two places where the untied version is the *exact* one and the tied version
approximates: (1) the coordinate update alpha_hat_kappa = alpha_bar/kappa +
counts is closed-form here, while the tied a_k has no closed form; (2) atom
sorting is exact under tying but requires re-aligning candidate Dirichlet
parameters here (see _reorder_atoms).

Memory
------
The local step is streamed over candidates: r^kappa is formed one candidate
at a time and only the aggregates (ell, counts, w, E[K_+]) are kept.
Materialising every r^kappa costs sum_kappa N kappa 8 bytes (~66 GB at
N = 7291, T = 150).  Full responsibilities are retained at the end only for
candidates carrying q(K) mass >= keep_r_tol.

Known limitation in non-stationary streams
------------------------------------------
Atom updates are gated by w_ik = sum_{kappa>=k} pi_kappa r^kappa_ik.  Once
q(K) concentrates at kappa*, atoms beyond kappa* receive no data and cannot
be opened by data that arrives later.  Dense initialisation avoids this;
sparse init in a population-ordered stream triggers it.  Shared with the
tied version; a principled exploration mechanism is future work.

Initialisation and streaming
----------------------------
Atoms are initialised from `init_data` if given (else a subsample of Y of
size `init_size`) with pseudo-counts scaled by `init_scale` (default
N / n_init, commensurate with the N/B-scaled minibatch updates -- an unscaled
init is overwritten by the first few batches).  `atom_kw` such as
`B0_mode="cov", prior_data=calibration_buffer` reach the atom family.
fit(..., batch_order=[idx_1, idx_2, ...]) processes batches in that order.
Note: trust_region.py and stream_replay.py operate on the tied parameters
(a, log_pi) and do not support this class.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "6")

import time
import warnings
import numpy as np
import scipy.sparse as sp
from scipy.special import psi, gammaln, logsumexp, xlogy
from scipy.stats import betanbinom

from dynmfm_vi.init_utils import multiscale_k_schedule
from dynmfm_vi.families.betabernoulli import BetaBernoulliAtoms, sample_kplus
from dynmfm_vi.families.multinomial import DirichletMultinomialAtoms
from dynmfm_vi.families.negbin import NegativeBinomialAtoms
from dynmfm_vi.families.vmf import VonMisesFisherAtoms
from dynmfm_vi.families.gaussian import (
    IndependentNormalWishartAtoms,
    NormalWishartAtoms,
)
from dynmfm_vi.families.categorical import DirichletCategoricalAtoms
from dynmfm_vi.families.studentt import IndependentStudentTAtoms, StudentTAtoms
from dynmfm_vi.families.wishart import ZeroMeanWishartAtoms


class _MFMCore:
    """Atom-family-agnostic untied dynamic MFM.  Compose with an atom family."""

    _hyper_params = ()

    def _update_atom_hyperprior(self, damping=1.0):
        pass

    def _kl_hyperprior(self):
        return 0.0
    
    def __init__(self, Y, T, a0=1.0, b0=0.3,
                 alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0,
                 init="kmeans", init_size=None, init_data=None, init_scale=None,
                 keep_r_tol=1e-4, sort_atoms=True, random_state=42, **atom_kw):
        if sp.issparse(Y):
            self.Y = Y.tocsr().astype(np.float64)
        elif isinstance(Y, np.ndarray) and Y.dtype in (np.float16, np.float32):
            self.Y = Y[:, None] if Y.ndim == 1 else Y
        else:
            self.Y = np.asarray(Y, dtype=float)
            if self.Y.ndim == 1:
                self.Y = self.Y[:, None]
        self.N, self.p = self.Y.shape
        self.T = int(T)
        self.kappas = np.arange(1, self.T + 1)
        self.init, self.init_size = init, init_size
        if init_data is None:
            self.init_data = None
        elif sp.issparse(init_data):
            self.init_data = init_data.tocsr().astype(np.float64)
        elif isinstance(init_data, np.ndarray) and init_data.dtype in (np.float16, np.float32):
            self.init_data = init_data[:, None] if init_data.ndim == 1 else init_data
        else:
            self.init_data = np.asarray(init_data, float)
        self.init_scale = init_scale
        self.keep_r_tol = float(keep_r_tol)
        self.sort_atoms = bool(sort_atoms)
        self.random_state = random_state
        self.a0, self.b0 = float(a0), float(b0)
        self._setup_atoms(**atom_kw)

        log_pK = betanbinom.logpmf(np.arange(self.T), alpha_lambda_prior,
                                   alpha_pi_prior, beta_pi_prior)
        self.log_pT_K = log_pK - logsumexp(log_pK)
        self._full_initialize(self.random_state)

    # =================================================================
    # Local step -- looped over candidates (the untied cost)
    # =================================================================
    def _E_log_eta(self, kappa):
        a = self.alpha_hat[kappa - 1]
        return psi(a) - psi(a.sum())

    def _local_step(self, E_log_lik, keep_r=False, accumulate_w=False,
                    want_kplus=False):
        """One pass over the active candidates.  Returns a dict with
            ell[kappa-1]    : (n,) logsumexp_k log rho_ik^kappa
            counts[kappa-1] : (kappa,) sum_i r_ik^kappa
            w               : (n, T) sum_kappa pi_kappa r^kappa, or None
            E_K_plus        : sum_kappa pi_kappa sum_k (1 - prod_i(1-r_ik))
            o_k             : (T,) marginal occupancy prob per atom, or None
            occ             : list of per-kappa occupancy probs (1 - prod_i(1-r_ik)), or None
            r[kappa-1]      : (n, kappa) where keep_r says so, else None
        `keep_r` may be a bool or a boolean mask over candidates."""
        n = E_log_lik.shape[0]
        keep_mask = (np.full(self.T, bool(keep_r)) if np.isscalar(keep_r)
                     else np.asarray(keep_r, dtype=bool))
        r, ell, counts = [None] * self.T, [None] * self.T, [None] * self.T
        occ = [None] * self.T if want_kplus else None
        w = np.zeros((n, self.T)) if accumulate_w else None
        o_k = np.zeros(self.T) if want_kplus else None
        kplus = 0.0
        for kappa in self.kappas[self.active]:
            log_rho = self._E_log_eta(kappa)[None, :] + E_log_lik[:, :kappa]
            lse = logsumexp(log_rho, axis=1)
            rk = np.exp(log_rho - lse[:, None])
            ell[kappa - 1] = lse
            counts[kappa - 1] = rk.sum(axis=0)
            if accumulate_w:
                w[:, :kappa] += self.pi[kappa - 1] * rk
            if want_kplus:
                log_empty = np.sum(np.log1p(-np.minimum(rk, 1.0 - 1e-16)), axis=0)
                occ_k = -np.expm1(log_empty)
                occ[kappa - 1] = occ_k
                o_k[:kappa] += self.pi[kappa - 1] * occ_k
                kplus += self.pi[kappa - 1] * float(np.sum(occ_k))
            if keep_mask[kappa - 1]:
                r[kappa - 1] = rk
        return dict(r=r, ell=ell, counts=counts, w=w,
                    E_K_plus=float(kplus), o_k=o_k, occ=occ)

    def _resp_for(self, E_log_lik, kappa):
        log_rho = self._E_log_eta(kappa)[None, :] + E_log_lik[:, :kappa]
        return np.exp(log_rho - logsumexp(log_rho, axis=1, keepdims=True))

    def _keep_mask(self):
        mask = self.active & (self.pi >= self.keep_r_tol)
        mask[np.argmax(self.pi)] = True
        return mask

    # =================================================================
    # Candidate score
    # =================================================================
    @staticmethod
    def _dirichlet_entropy(a):
        a0 = a.sum()
        return (gammaln(a).sum() - gammaln(a0) + (a0 - a.size) * psi(a0)
                - np.sum((a - 1.0) * psi(a)))

    def _F_tilde_global(self, kappa):
        """E[log p(eta_kappa | kappa, alpha)] + H[q(eta_kappa)], log-Gamma
        terms at alpha_bar = E[alpha] (plug-in)."""
        a_hat = self.alpha_hat[kappa - 1]
        E_log_eta = psi(a_hat) - psi(a_hat.sum())
        ab = self.alpha_bar
        E_log_alpha = psi(self.a_eta_hat) - np.log(self.b_eta_hat)
        return ((kappa - 1) * E_log_alpha - kappa * np.log(kappa)
                + gammaln(ab + 1.0) - kappa * gammaln(ab / kappa + 1.0)
                + (ab / kappa - 1.0) * E_log_eta.sum()
                + self._dirichlet_entropy(a_hat))

    # =================================================================
    # Initialisation / state
    # =================================================================
    def _init_atoms(self, random_state, k_init=None):
        if self.init_data is not None:
            Y0 = self.init_data
        else:
            rng = np.random.default_rng(random_state)
            if self.init_size is None or self.init_size >= self.N:
                Y0 = self.Y
            else:
                Y0 = self.Y[rng.choice(self.N, size=self.init_size, replace=False)]
        scale = self.N / Y0.shape[0] if self.init_scale is None else float(self.init_scale)
        if k_init is None:
            self._atom_init(Y0, scale, random_state, mode=self.init)
        else:
            self._atom_init(Y0, scale, random_state, mode=self.init, k_init=k_init)
        return Y0, scale
    
    def _infer_n_active(self, k_init=None):
        if k_init is not None:
            return max(1, min(int(k_init), self.T))
        if hasattr(self, "Nk_hat"):
            idx = np.flatnonzero(self.Nk_hat > 1e-12)
            return int(idx.max()) + 1 if idx.size else self.T
        if hasattr(self, "nu_hat") and hasattr(self, "nu0"):
            idx = np.flatnonzero(self.nu_hat > self.nu0 + 1e-9)
            return int(idx.max()) + 1 if idx.size else self.T
        kl = self._kl_atoms()
        idx = np.flatnonzero(kl > 1e-8)
        return int(idx.max()) + 1 if idx.size else self.T

    def _full_initialize(self, random_state, k_init=None, qk_init="elbo"):
        if qk_init not in ("elbo", "uniform", "uniform_tail", "full", "n_active"):
            raise ValueError(
                f"qk_init must be 'elbo', 'uniform', 'uniform_tail', 'full', or 'n_active', got {qk_init!r}."
            )
        self.active = np.ones(self.T, dtype=bool)
        self.a_eta_hat, self.b_eta_hat = self.a0, self.b0
        self.alpha_bar = self.a_eta_hat / self.b_eta_hat
        Y0, scale = self._init_atoms(random_state, k_init=k_init)

        # local bound under uniform weights eta_kappa = 1/kappa (streamed)
        E = self._expected_log_lik(Y0)
        log_evidence = np.empty(self.T)
        self.alpha_hat = [None] * self.T
        for kappa in self.kappas:
            log_rho = E[:, :kappa] - np.log(kappa)
            lse = logsumexp(log_rho, axis=1)
            rk = np.exp(log_rho - lse[:, None])
            log_evidence[kappa - 1] = scale * lse.sum()
            self.alpha_hat[kappa - 1] = self.alpha_bar / kappa + scale * rk.sum(axis=0)
        if qk_init == "elbo":
            log_pi = self.log_pT_K + log_evidence
            self.log_pi = log_pi - logsumexp(log_pi)
            self.pi = np.exp(self.log_pi)
        elif qk_init == "uniform":
            self.log_pi = np.full(self.T, -np.log(self.T), dtype=float)
            self.pi = np.full(self.T, 1.0 / self.T, dtype=float)
        elif qk_init == "uniform_tail":
            k_lo = min(self.T, max(2, self.T // 4))
            cnt = self.T - k_lo + 1
            self.log_pi = np.full(self.T, -np.inf, dtype=float)
            self.log_pi[k_lo - 1 :] = -np.log(cnt)
            self.pi = np.zeros(self.T, dtype=float)
            self.pi[k_lo - 1 :] = 1.0 / cnt
        elif qk_init == "n_active":
            n_act = self._infer_n_active(k_init=k_init)
            self.log_pi = np.full(self.T, -np.inf, dtype=float)
            self.log_pi[n_act - 1] = 0.0
            self.pi = np.zeros(self.T, dtype=float)
            self.pi[n_act - 1] = 1.0
        else:  # "full"
            self.log_pi = np.full(self.T, -np.inf, dtype=float)
            self.log_pi[-1] = 0.0
            self.pi = np.zeros(self.T, dtype=float)
            self.pi[-1] = 1.0
        self._update_q_alpha_eta()

        self.elbo_history, self.active_history = [], []
        self.r, self._E_K_plus = None, float("nan")
        self._o_k = np.full(self.T, float("nan"))
        self._cavi_cache = None

    def _save_state(self):
        st = dict(pi=self.pi.copy(), log_pi=self.log_pi.copy(),
                  active=self.active.copy(),
                  a_eta_hat=self.a_eta_hat, b_eta_hat=self.b_eta_hat,
                  alpha_bar=self.alpha_bar,
                  alpha_hat=[None if a is None else a.copy() for a in self.alpha_hat],
                  elbo_history=list(self.elbo_history),
                  active_history=list(self.active_history))
        st.update({k: np.copy(getattr(self, k)) for k in self._atom_params})
        for k in self._hyper_params:
            v = getattr(self, k)
            st[k] = v.copy() if isinstance(v, np.ndarray) else v
        return st

    def _restore_state(self, st):
        for k, v in st.items():
            setattr(self, k, v)
        self._invalidate_atoms()
        self._cavi_cache = None

    # =================================================================
    # SVI iteration
    # =================================================================
    def _svi_iteration(self, idx, rho, update_qK=True, qk_temp=1.0, do_sort=None, elbo_gated_sort=True):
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

        for kappa in self.kappas[act]:                     # exact coordinate step
            a_check = self.alpha_bar / kappa + scale * counts[kappa - 1]
            self.alpha_hat[kappa - 1] = (1 - rho) * self.alpha_hat[kappa - 1] + rho * a_check

        if update_qK:
            new = np.full(self.T, -np.inf)
            new[act] = (1 - rho) * self.log_pi[act] + rho * phi[act]
            self.log_pi = new - logsumexp(new)
            self.pi = np.exp(self.log_pi)

        sort_flag = self.sort_atoms if do_sort is None else bool(do_sort)
        if sort_flag and not elbo_gated_sort:
            self._sort_batch = (Yb, scale)
            try:
                self._reorder_atoms()
            finally:
                del self._sort_batch
        self._update_q_alpha_eta()
        if sort_flag and elbo_gated_sort:
            self._sort_batch = (Yb, scale)
            try:
                self._reorder_atoms_elbo_gated_svi(Yb, scale, rho, update_qK=update_qK, qk_temp=qk_temp)
            finally:
                del self._sort_batch

    def _reorder_atoms_elbo_gated_svi(self, Yb, scale, rho, update_qK=True, qk_temp=1.0):
        order = np.argsort(-self.mixture_weights(), kind="stable")
        if np.array_equal(order, np.arange(self.T)):
            return False
        self._sort_proposals = getattr(self, "_sort_proposals", 0) + 1
        E_b = self._expected_log_lik(Yb)
        out_cur = self._local_step(E_b, want_kplus=False)
        L_curr = self._elbo_from_ell_svi(out_cur["ell"], scale)
        snap = self._save_sort_snapshot()

        for name in self._atom_params:
            setattr(self, name, getattr(self, name)[order])
        self._invalidate_atoms()
        E_sorted = E_b[:, order]
        for kappa in self.kappas[self.active]:
            full = np.zeros(self.T)
            full[:kappa] = self.alpha_hat[kappa - 1]
            new = full[order][:kappa]
            if np.any(new <= 0.0):
                log_rho = E_sorted[:, :kappa] - np.log(kappa)
                rk = np.exp(log_rho - logsumexp(log_rho, axis=1, keepdims=True))
                self.alpha_hat[kappa - 1] = self.alpha_bar / kappa + scale * rk.sum(axis=0)
            else:
                self.alpha_hat[kappa - 1] = new
        self._update_q_alpha_eta()
        out_prop = self._local_step(E_sorted, want_kplus=False)
        if update_qK:
            act = self.active
            phi = np.full(self.T, -np.inf)
            for kappa in self.kappas[act]:
                score = self._F_tilde_global(kappa) + scale * out_prop["ell"][kappa - 1].sum()
                if qk_temp != 1.0:
                    score = float(qk_temp) * score
                phi[kappa - 1] = self.log_pT_K[kappa - 1] + score
            new_lp = np.full(self.T, -np.inf)
            new_lp[act] = phi[act]
            self.log_pi = new_lp - logsumexp(new_lp)
            self.pi = np.exp(self.log_pi)
        L_prop = self._elbo_from_ell_svi(out_prop["ell"], scale)
        if np.isfinite(L_prop) and L_prop >= L_curr:
            self._sort_accepts = getattr(self, "_sort_accepts", 0) + 1
            return True
        self._restore_sort_snapshot(snap)
        return False

    def _elbo_from_ell_svi(self, ell, scale):
        act = self.active
        F = np.zeros(self.T)
        for kappa in self.kappas[act]:
            F[kappa - 1] = self._F_tilde_global(kappa) + scale * ell[kappa - 1].sum()
        pos = act & (self.pi > 0.0)
        elbo = np.sum(self.pi[pos] * (self.log_pT_K[pos] + F[pos]))
        elbo -= np.sum(xlogy(self.pi[act], self.pi[act]))
        elbo -= self._gamma_kl() + self._kl_atoms().sum() + self._kl_hyperprior()
        elbo += getattr(self, "_log_prior_kappa", lambda: 0.0)()
        return float(elbo)

    def _save_sort_snapshot(self):
        snap = dict(
            pi=self.pi.copy(),
            log_pi=self.log_pi.copy(),
            a_eta_hat=self.a_eta_hat,
            b_eta_hat=self.b_eta_hat,
            alpha_bar=self.alpha_bar,
            alpha_hat=[None if a is None else a.copy() for a in self.alpha_hat],
            _E_K_plus=getattr(self, "_E_K_plus", float("nan")),
            _o_k=self._o_k.copy() if hasattr(self, "_o_k") else None,
            _cavi_cache=getattr(self, "_cavi_cache", None),
        )
        for k in self._atom_params:
            snap[k] = np.copy(getattr(self, k))
        return snap

    def _restore_sort_snapshot(self, snap):
        for k, v in snap.items():
            setattr(self, k, v)
        self._invalidate_atoms()

    def mixture_weights(self):
        """Marginal weight of atom k: sum_{kappa>=k} pi_kappa E[eta_{kappa,k}]."""
        w = np.zeros(self.T)
        for kappa in self.kappas[self.active]:
            a = self.alpha_hat[kappa - 1]
            w[:kappa] += self.pi[kappa - 1] * (a / a.sum())
        return w

    def _reorder_atoms(self):
        """Sort atoms by marginal weight (removes the shared-atom ordering
        artefact that pins q(K) to the truncation).  When an atom moves into
        a smaller candidate kappa's window, re-initialise that candidate's
        Dirichlet parameters symmetrically from the sorted atom likelihoods
        so newly promoted atoms enter on equal footing.  Exact under tying."""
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
            full[:kappa] = self.alpha_hat[kappa - 1]       # all > 0
            new = full[order][:kappa]
            if np.any(new <= 0.0):
                if E_sorted is None:
                    E_sorted = self._expected_log_lik(Y_eval)
                log_rho = E_sorted[:, :kappa] - np.log(kappa)
                rk = np.exp(log_rho - logsumexp(log_rho, axis=1, keepdims=True))
                self.alpha_hat[kappa - 1] = self.alpha_bar / kappa + scale * rk.sum(axis=0)
            else:
                self.alpha_hat[kappa - 1] = new

    def _update_q_alpha_eta(self):
        ab = self.a_eta_hat / self.b_eta_hat
        self.a_eta_hat = self.a0 + np.sum(self.pi * self.kappas) - 1.0
        s = 0.0
        for kappa in self.kappas[self.active]:
            s += self.pi[kappa - 1] * (psi(ab + 1.0) - psi(ab / kappa + 1.0)
                                       + self._E_log_eta(kappa).sum() / kappa)
        self.b_eta_hat = max(1e-6, self.b0 - s)
        self.alpha_bar = self.a_eta_hat / self.b_eta_hat

    # =================================================================
    # ELBO
    # =================================================================
    def _gamma_kl(self):
        a1, b1, a0, b0 = self.a_eta_hat, self.b_eta_hat, self.a0, self.b0
        return ((a1 - a0) * psi(a1) - gammaln(a1) + gammaln(a0)
                + a0 * (np.log(b1) - np.log(b0)) + a1 * (b0 - b1) / b1)

    def compute_elbo(self, idx=None):
        """(elbo, E[K_+]).  On a subsample the local term is rescaled by
        N / |idx|; global terms are not."""
        Yb, scale = (self.Y, 1.0) if idx is None else (self.Y[idx], self.N / len(idx))
        act = self.active
        out = self._local_step(self._expected_log_lik(Yb), want_kplus=True)
        F = np.zeros(self.T)
        for kappa in self.kappas[act]:
            F[kappa - 1] = self._F_tilde_global(kappa) + scale * out["ell"][kappa - 1].sum()
        pos = act & (self.pi > 0.0)
        elbo = np.sum(self.pi[pos] * (self.log_pT_K[pos] + F[pos]))
        elbo -= np.sum(xlogy(self.pi[act], self.pi[act]))
        elbo -= self._gamma_kl() + self._kl_atoms().sum() + self._kl_hyperprior()
        elbo += getattr(self, "_log_prior_kappa", lambda: 0.0)()
        return float(elbo), out["E_K_plus"]

    # =================================================================
    # Candidate pruning (monotone; pruned candidates have pi = 0)
    # =================================================================
    def _apply_active(self, keep):
        keep = keep & self.active
        if not keep.any():
            return 0
        n = int(self.active.sum() - keep.sum())
        if n == 0:
            return 0
        self.active = keep
        self.log_pi[~keep] = -np.inf
        self.log_pi -= logsumexp(self.log_pi)
        self.pi = np.exp(self.log_pi)
        self._update_q_alpha_eta()
        return n

    def _prune_by_kplus(self, E_K_plus, margin):
        """Stage 1: drop kappa < E[K_+] - margin (K >= K_+ a.s.).  Start
        this late enough that E[K_+] has stabilised; it is irreversible."""
        keep = ~(self.kappas < E_K_plus - margin)
        keep[np.argmax(self.pi)] = True
        return self._apply_active(keep)

    def _prune_by_posterior(self, tol):
        """Stage 2: keep the contiguous range carrying q(K) mass >= 1 - tol."""
        act = np.where(self.active)[0]
        if act.size <= 1:
            return 0
        order = act[np.argsort(-self.pi[act])]
        cum = np.cumsum(self.pi[order])
        kept = order[:int(np.searchsorted(cum, 1 - tol)) + 1]
        keep = np.zeros(self.T, bool)
        keep[kept.min():kept.max() + 1] = True
        return self._apply_active(keep)

    @staticmethod
    def _due(it, after, every):
        if not after or it < after:
            return False
        return it == after or (every and (it - after) % every == 0)

    @staticmethod
    def _validate_schedule_args(
        qk_warmup, qk_warmup_mode, sort_every, sort_after, sort_until
    ):
        if isinstance(qk_warmup, (bool, np.bool_)):
            raise ValueError(f"qk_warmup must be an integer >= 0, got {qk_warmup!r}.")
        qk_warmup = int(qk_warmup)
        if qk_warmup < 0:
            raise ValueError(f"qk_warmup must be >= 0, got {qk_warmup}.")
        if qk_warmup_mode not in ("uniform", "uniform_tail", "full", "n_active", "tempered"):
            raise ValueError(
                f"qk_warmup_mode must be 'uniform', 'uniform_tail', 'full', 'n_active', or 'tempered', got {qk_warmup_mode!r}."
            )
        if isinstance(sort_every, (bool, np.bool_)):
            raise ValueError(f"sort_every must be an integer >= 1, got {sort_every!r}.")
        sort_every = int(sort_every)
        if sort_every < 1:
            raise ValueError(f"sort_every must be >= 1, got {sort_every}.")
        if sort_after is not None and isinstance(sort_after, (bool, np.bool_)):
            raise ValueError(f"sort_after must be an integer >= 0, got {sort_after!r}.")
        sort_after = qk_warmup if sort_after is None else int(sort_after)
        if sort_after < 0:
            raise ValueError(f"sort_after must be >= 0, got {sort_after}.")
        if sort_until is None:
            sort_until_it = None
        elif isinstance(sort_until, str):
            if sort_until != "warmup":
                raise ValueError(
                    f"sort_until must be None, 'warmup', or a non-negative int, got {sort_until!r}."
                )
            sort_until_it = qk_warmup
        elif isinstance(sort_until, (bool, np.bool_)) or not isinstance(
            sort_until, (int, np.integer)
        ):
            raise ValueError(
                f"sort_until must be None, 'warmup', or a non-negative int, got {sort_until!r}."
            )
        else:
            sort_until_it = int(sort_until)
            if sort_until_it < 0:
                raise ValueError(f"sort_until must be >= 0, got {sort_until_it}.")
        return qk_warmup, qk_warmup_mode, sort_every, sort_after, sort_until_it

    @staticmethod
    def _qk_init_mode(qk_warmup, qk_warmup_mode):
        if qk_warmup <= 0:
            return "elbo"
        if qk_warmup_mode in ("full", "n_active", "uniform_tail"):
            return qk_warmup_mode
        return "uniform"

    def _warmup_step_params(
        self, it, qk_warmup, qk_warmup_mode, sort_every, sort_after, sort_until_it
    ):
        if qk_warmup > 0 and it <= qk_warmup:
            if qk_warmup_mode in ("uniform", "uniform_tail", "full", "n_active"):
                update_qK, qk_temp = False, 1.0
            else:
                update_qK = True
                qk_temp = float(self.N) ** (it / float(qk_warmup) - 1.0)
        else:
            update_qK, qk_temp = True, 1.0
        can_sort = self.sort_atoms and (sort_until_it is None or it <= sort_until_it)
        do_sort = (
            can_sort
            and (it >= sort_after)
            and (sort_every == 1 or (it - sort_after) % sort_every == 0)
        )
        return update_qK, qk_temp, do_sort, can_sort

    def _finish_qk_warmup_qK(self, qk_warmup_mode):
        if qk_warmup_mode in ("full", "n_active", "uniform_tail"):
            act_n = int(self.active.sum())
            self.log_pi = np.full(self.T, -np.inf, dtype=float)
            self.log_pi[self.active] = -np.log(act_n)
            self.pi = np.exp(self.log_pi)
            self._update_q_alpha_eta()
            return True
        return False

    # =================================================================
    # Fit
    # =================================================================
    def fit(self, n_iter=1000, batch_size=256, tau0=1.0, kappa0=0.7,
            elbo_every=0, elbo_size=None, n_restarts=1,
            prune_after=None, prune_every=0, prune_margin=5,
            prune_pi_after=None, prune_pi_every=0, prune_pi_tol=1e-3,
            qk_warmup=3, qk_warmup_mode="uniform",
            sort_every=1, sort_after=None, sort_until=5,
            elbo_gated_sort=True,
            shared_elbo_idx=True, use_k_schedule=False,
            verbose=False, callback=None, callback_every=0, batch_order=None):
        """Pruning schedule is in iterations; express it in epochs from the
        caller (after ~10 epochs, margin 5 recovers the no-prune answer).
        Set `sort_until` to a non-negative int to stop sorting atoms after
        that iteration, or `'warmup'` to stop immediately after `qk_warmup`."""
        qk_warmup, qk_warmup_mode, sort_every, sort_after, sort_until_it = (
            self._validate_schedule_args(
                qk_warmup, qk_warmup_mode, sort_every, sort_after, sort_until
            )
        )

        self._t0 = time.perf_counter()
        best, best_state = -np.inf, None
        B = min(int(batch_size), self.N)
        k_schedule_inits = ("multiscale_kmeans", "multiscale_wishart_kmeanspp", "multiscale_outer_kmeans")
        if use_k_schedule:
            k_schedule_inits = k_schedule_inits + ("multiscale_random",)
        k_schedule = (
            multiscale_k_schedule(self.T, self.N, n_restarts)
            if self.init in k_schedule_inits
            else None
        )
        qk_init_mode = self._qk_init_mode(qk_warmup, qk_warmup_mode)
        shared_idx = None
        if shared_elbo_idx and elbo_size is not None and elbo_size < self.N:
            shared_idx = np.random.default_rng(self.random_state).choice(
                self.N, elbo_size, replace=False
            )

        for restart in range(n_restarts):
            seed = self.random_state + 1000 * restart
            rng = np.random.default_rng(seed)
            if k_schedule is not None:
                self._full_initialize(seed, k_init=k_schedule[restart], qk_init=qk_init_mode)
            elif restart > 0 or qk_init_mode != "elbo":
                self._full_initialize(seed, qk_init=qk_init_mode)
            if shared_elbo_idx:
                elbo_idx = shared_idx
            else:
                elbo_idx = (None if elbo_size is None or elbo_size >= self.N
                            else rng.choice(self.N, elbo_size, replace=False))
            for it in range(1, n_iter + 1):
                rho = (tau0 + it) ** (-kappa0)
                idx = (rng.choice(self.N, size=B, replace=False)
                       if batch_order is None else np.asarray(batch_order[it - 1]))
                update_qK, qk_temp, do_sort, can_sort = self._warmup_step_params(
                    it, qk_warmup, qk_warmup_mode, sort_every, sort_after, sort_until_it
                )
                if qk_warmup > 0 and it == qk_warmup and can_sort:
                    do_sort = True
                self._svi_iteration(
                    idx, rho, update_qK=update_qK, qk_temp=qk_temp,
                    do_sort=do_sort, elbo_gated_sort=elbo_gated_sort,
                )
                if qk_warmup > 0 and it == qk_warmup:
                    self._finish_qk_warmup_qK(qk_warmup_mode)
                if self._due(it, prune_after, prune_every):
                    _, kp = self.compute_elbo(elbo_idx)
                    n = self._prune_by_kplus(kp, prune_margin)
                    if verbose and n:
                        print(f"iter {it}: K+ prune {n}, E[K+]={kp:.2f}")
                if self._due(it, prune_pi_after, prune_pi_every):
                    n = self._prune_by_posterior(prune_pi_tol)
                    if verbose and n:
                        print(f"iter {it}: q(K) prune {n}, MAP K={self.kappas[np.argmax(self.pi)]}")
                self.active_history.append((it, int(self.active.sum())))
                if callback is not None and callback_every and it % callback_every == 0:
                    callback(self, it, time.perf_counter() - self._t0)
                if elbo_every and it % elbo_every == 0:
                    L, kp = self.compute_elbo(elbo_idx)
                    self.elbo_history.append((it, L, time.perf_counter() - self._t0))
                    if verbose:
                        print(f"iter {it}: ELBO {L:.4f}  E[K+] {kp:.2f}  "
                              f"MAP K {self.kappas[np.argmax(self.pi)]}  "
                              f"E[alpha] {self.alpha_bar:.2f}  active {self.active.sum()}")
            L, kp = self.compute_elbo(elbo_idx)
            self.elbo_history.append((n_iter, L, time.perf_counter() - self._t0))
            if L > best:
                best, best_state = L, self._save_state()
        self._restore_state(best_state)
        self._finalize_responsibilities()
        return self

    def _finalize_responsibilities(self):
        out = self._local_step(self._expected_log_lik(self.Y),
                               keep_r=self._keep_mask(), want_kplus=True)
        self.r = out["r"]
        self._E_K_plus = out["E_K_plus"]
        self._o_k = out["o_k"]

    # =================================================================
    # Summaries
    # =================================================================
    def predictive_log_lik(self, Y_new):
        return self._predict_log_lik(Y_new, self.mixture_weights())

    def assign(self, Y_new):
        """Hard assignments of new data at the MAP K."""
        if sp.issparse(Y_new):
            Y_arr = Y_new.tocsr().astype(np.float64)
        elif isinstance(Y_new, np.ndarray) and Y_new.dtype in (np.float16, np.float32):
            Y_arr = Y_new[:, None] if Y_new.ndim == 1 else Y_new
        else:
            Y_arr = np.asarray(Y_new, float)
        E = self._expected_log_lik(Y_arr)
        kmap = int(self.kappas[np.argmax(self.pi)])
        return np.argmax(self._resp_for(E, kmap), axis=1)

    def posterior_summaries(self, n_samples=500, seed=None):
        """q_K is the posterior over K; K_plus_pmf is the MC pmf of the
        number of occupied components, with kappa drawn from q(K).  Compare
        methods on E_K_plus / K_plus_pmf; report q_K separately."""
        if self.r is None:
            self._finalize_responsibilities()
        rng = np.random.default_rng(seed)
        have = np.array([rk is not None for rk in self.r])
        p = np.where(have, self.pi, 0.0)
        p = p / p.sum()
        draws = rng.choice(self.kappas, size=n_samples, p=p)
        Kplus = np.empty(n_samples, dtype=int)
        for kappa in np.unique(draws):
            sel = draws == kappa
            Kplus[sel] = sample_kplus(self.r[kappa - 1], int(sel.sum()), rng)
        pmf = np.bincount(Kplus, minlength=self.T + 1)[1:self.T + 1] / n_samples
        kmap = int(self.kappas[np.argmax(self.pi)])
        return dict(q_K=self.pi.copy(), active=self.active.copy(),
                    E_K=float(np.sum(self.pi * self.kappas)),
                    K_plus_pmf=pmf, E_K_plus=float(self._E_K_plus),
                    K_plus_mode=int(np.argmax(pmf)) + 1, K_map=kmap,
                    o_k=self._o_k.copy(),
                    E_alpha=float(self.a_eta_hat / self.b_eta_hat),
                    sd_alpha=float(np.sqrt(self.a_eta_hat) / self.b_eta_hat),
                    mixture_weights=self.mixture_weights(),
                    assignments=np.argmax(self.r[kmap - 1], axis=1))

    _local = _local_step

class _CAVIMFMCore(_MFMCore):
    def _should_cache_r(self):
        return (self.N * self.T * (self.T + 1) // 2) * 8 <= 200_000_000

    def _elbo_from_ell(self, ell, scale=1.0):
        act = self.active
        F = np.zeros(self.T)
        for kappa in self.kappas[act]:
            F[kappa - 1] = self._F_tilde_global(kappa) + scale * ell[kappa - 1].sum()
        pos = act & (self.pi > 0.0)
        elbo = np.sum(self.pi[pos] * (self.log_pT_K[pos] + F[pos]))
        elbo -= np.sum(xlogy(self.pi[act], self.pi[act]))
        elbo -= self._gamma_kl() + self._kl_atoms().sum() + self._kl_hyperprior()
        elbo += getattr(self, "_log_prior_kappa", lambda: 0.0)()
        return float(elbo)

    def _kplus_from_occ(self, occ):
        o_k = np.zeros(self.T)
        for kappa in self.kappas[self.active]:
            o_k[:kappa] += self.pi[kappa - 1] * occ[kappa - 1]
        return float(np.sum(o_k)), o_k

    def _init_local_cache(self):
        E_cur = self._expected_log_lik(self.Y)
        out = self._local_step(E_cur, keep_r=self._should_cache_r(), want_kplus=True)
        kp, o_k = self._kplus_from_occ(out["occ"])
        self._cavi_cache = dict(
            E=E_cur, r=out["r"], counts=out["counts"], ell=out["ell"], occ=out["occ"]
        )
        self._E_K_plus = kp
        self._o_k = o_k
        return self._elbo_from_ell(out["ell"]), kp

    def _compute_w_from_cache(self, cache):
        w = np.zeros((self.N, self.T))
        if self._should_cache_r():
            for kappa in self.kappas[self.active]:
                w[:, :kappa] += self.pi[kappa - 1] * cache["r"][kappa - 1]
        else:
            E_old = cache["E"]
            for kappa in self.kappas[self.active]:
                log_rho = self._E_log_eta(kappa)[None, :] + E_old[:, :kappa]
                rk = np.exp(log_rho - logsumexp(log_rho, axis=1, keepdims=True))
                w[:, :kappa] += self.pi[kappa - 1] * rk
        return w

    def _update_qK_from_local(self, ell, damping=1.0, qk_temp=1.0):
        act = self.active
        phi = np.full(self.T, -np.inf)

        for kappa in self.kappas[act]:
            score = self._F_tilde_global(kappa) + ell[kappa - 1].sum()
            if qk_temp != 1.0:
                score = float(qk_temp) * score
            phi[kappa - 1] = self.log_pT_K[kappa - 1] + score

        target_log_pi = phi.copy()
        target_log_pi[act] -= logsumexp(target_log_pi[act])

        if damping >= 1.0:
            self.log_pi = target_log_pi
        else:
            new = np.full(self.T, -np.inf)
            new[act] = (
                (1.0 - damping) * self.log_pi[act]
                + damping * target_log_pi[act]
            )
            new[act] -= logsumexp(new[act])
            self.log_pi = new

        self.pi = np.exp(self.log_pi)

    def _reorder_atoms(self, elbo_gated_sort=True, E_curr=None, out_curr=None,
                       L_curr=None, update_qK=True, damping=1.0, qk_temp=1.0):
        """Sort atoms by marginal weight and symmetrically re-initialize
        every active candidate's Dirichlet parameters from the sorted atoms'
        expected log-likelihoods so promoted atoms enter on equal footing.
        When elbo_gated_sort=True, accept the proposed permutation only if
        the surrogate ELBO does not decrease."""
        order = np.argsort(-self.mixture_weights(), kind="stable")
        if np.array_equal(order, np.arange(self.T)):
            return (False, E_curr, out_curr, L_curr) if elbo_gated_sort else None
        if not elbo_gated_sort:
            for name in self._atom_params:
                setattr(self, name, getattr(self, name)[order])
            self._invalidate_atoms()
            E_sorted = self._expected_log_lik(self.Y)
            for kappa in self.kappas[self.active]:
                log_rho = E_sorted[:, :kappa] - np.log(kappa)
                rk = np.exp(log_rho - logsumexp(log_rho, axis=1, keepdims=True))
                self.alpha_hat[kappa - 1] = self.alpha_bar / kappa + rk.sum(axis=0)
            self._cavi_cache = None
            return E_sorted

        self._sort_proposals = getattr(self, "_sort_proposals", 0) + 1
        snap = self._save_sort_snapshot()
        for name in self._atom_params:
            setattr(self, name, getattr(self, name)[order])
        self._invalidate_atoms()
        E_sorted = E_curr[:, order]
        for kappa in self.kappas[self.active]:
            full = np.zeros(self.T)
            full[:kappa] = self.alpha_hat[kappa - 1]
            new = full[order][:kappa]
            if np.any(new <= 0.0):
                log_rho = E_sorted[:, :kappa] - np.log(kappa)
                rk = np.exp(log_rho - logsumexp(log_rho, axis=1, keepdims=True))
                self.alpha_hat[kappa - 1] = self.alpha_bar / kappa + rk.sum(axis=0)
            else:
                self.alpha_hat[kappa - 1] = new
        self._update_q_alpha_eta()
        out_prop = self._local_step(E_sorted, keep_r=self._should_cache_r(), want_kplus=True)
        if update_qK:
            self._update_qK_from_local(out_prop["ell"], damping=damping, qk_temp=qk_temp)
        L_prop = self._elbo_from_ell(out_prop["ell"])
        if np.isfinite(L_prop) and L_prop >= L_curr:
            self._sort_accepts = getattr(self, "_sort_accepts", 0) + 1
            return True, E_sorted, out_prop, L_prop
        self._restore_sort_snapshot(snap)
        return False, E_curr, out_curr, L_curr

    def _cavi_iteration(self, damping=1.0, update_qK=True, qk_temp=1.0, do_sort=None, elbo_gated_sort=True):
        """One full sweep matching Algorithm 1 of the manuscript:
        atoms -> eta -> alpha_eta (and alpha_bar) -> atom expectations -> S -> K.
        Uses a single full-data local pass per iteration."""
        damping = float(damping)
        if not (0.0 < damping <= 1.0):
            raise ValueError("damping must satisfy 0 < damping <= 1.")

        if getattr(self, "_cavi_cache", None) is None:
            self._init_local_cache()

        cache = self._cavi_cache
        counts = cache["counts"]
        w = self._compute_w_from_cache(cache)

        # Step 2 (Algorithm 1): Full-data atom update (damping=1 gives exact CAVI update).
        self._blend_atoms(damping, self.Y, w, scale=1.0)
        self._update_atom_hyperprior(damping=damping)

        # Step 3 (Algorithm 1): Full-data eta updates using previous alpha_bar.
        for kappa in self.kappas[self.active]:
            target = self.alpha_bar / kappa + counts[kappa - 1]
            if damping >= 1.0:
                self.alpha_hat[kappa - 1] = target
            else:
                self.alpha_hat[kappa - 1] = (
                    (1.0 - damping) * self.alpha_hat[kappa - 1]
                    + damping * target
                )

        sort_flag = self.sort_atoms if do_sort is None else bool(do_sort)
        E_new = self._reorder_atoms() if (sort_flag and not elbo_gated_sort) else None

        # Step 4 (Algorithm 1): q(alpha_eta) update and linearization re-centering.
        self._update_q_alpha_eta()

        # Steps 5-6a (Algorithm 1): Atom expectations & single full-data local pass.
        if E_new is None:
            E_new = self._expected_log_lik(self.Y)
        out_new = self._local_step(E_new, keep_r=self._should_cache_r(), want_kplus=True)

        # Steps 6b-7 (Algorithm 1): q(K) update from stored log-sum-exp terms.
        if update_qK:
            self._update_qK_from_local(
                out_new["ell"], damping=damping, qk_temp=qk_temp
            )

        L_cur = self._elbo_from_ell(out_new["ell"])
        if sort_flag and elbo_gated_sort:
            _, E_new, out_new, L_cur = self._reorder_atoms(
                elbo_gated_sort=True, E_curr=E_new, out_curr=out_new,
                L_curr=L_cur, update_qK=update_qK, damping=damping, qk_temp=qk_temp,
            )

        kp, o_k = self._kplus_from_occ(out_new["occ"])
        self._cavi_cache = dict(
            E=E_new, r=out_new["r"], counts=out_new["counts"],
            ell=out_new["ell"], occ=out_new["occ"]
        )
        self._E_K_plus = kp
        self._o_k = o_k
        return L_cur, kp

    def fit(
        self,
        max_iter=500,
        tol=1e-6,
        damping=1.0,
        elbo_every=1,
        elbo_size=None,
        n_restarts=1,
        prune_after=None,
        prune_every=0,
        prune_margin=5,
        prune_pi_after=None,
        prune_pi_every=0,
        prune_pi_tol=1e-3,
        min_iter=1,
        qk_warmup=3,
        qk_warmup_mode="uniform",
        sort_every=1,
        sort_after=None,
        sort_until=5,
        elbo_gated_sort=True,
        shared_elbo_idx=True,
        use_k_schedule=False,
        verbose=False,
        callback=None,
        callback_every=0,
        tol_mode="abs",
    ):
        if tol_mode not in ("abs", "rel"):
            raise ValueError("tol_mode must be 'abs' or 'rel'.")
        qk_warmup, qk_warmup_mode, sort_every, sort_after, sort_until_it = (
            self._validate_schedule_args(
                qk_warmup, qk_warmup_mode, sort_every, sort_after, sort_until
            )
        )

        self._t0 = time.perf_counter()

        best = -np.inf
        best_state = None
        max_iter = int(max_iter)

        k_schedule_inits = ("multiscale_kmeans", "multiscale_wishart_kmeanspp", "multiscale_outer_kmeans")
        if use_k_schedule:
            k_schedule_inits = k_schedule_inits + ("multiscale_random",)
        k_schedule = (
            multiscale_k_schedule(self.T, self.N, n_restarts)
            if self.init in k_schedule_inits
            else None
        )
        qk_init_mode = self._qk_init_mode(qk_warmup, qk_warmup_mode)
        shared_idx = None
        if shared_elbo_idx and elbo_size is not None and elbo_size < self.N:
            shared_idx = np.random.default_rng(self.random_state).choice(
                self.N, elbo_size, replace=False
            )

        for restart in range(n_restarts):
            seed = self.random_state + 1000 * restart
            rng = np.random.default_rng(seed)

            if k_schedule is not None:
                self._full_initialize(seed, k_init=k_schedule[restart], qk_init=qk_init_mode)
            elif restart > 0 or qk_init_mode != "elbo":
                self._full_initialize(seed, qk_init=qk_init_mode)

            if shared_elbo_idx:
                elbo_idx = shared_idx
            else:
                elbo_idx = (
                    None
                    if elbo_size is None or elbo_size >= self.N
                    else rng.choice(self.N, elbo_size, replace=False)
                )

            L0, kp0 = self._init_local_cache()
            if elbo_idx is not None:
                L0, kp0 = self.compute_elbo(elbo_idx)
            if elbo_every:
                self.elbo_history.append((0, L0, time.perf_counter() - self._t0))

            prev_L = L0
            final_L = L0

            for it in range(1, max_iter + 1):
                update_qK, qk_temp, do_sort, can_sort = self._warmup_step_params(
                    it, qk_warmup, qk_warmup_mode, sort_every, sort_after, sort_until_it
                )
                if qk_warmup > 0 and it == qk_warmup and can_sort:
                    do_sort = True
                L, kp = self._cavi_iteration(
                    damping=damping, update_qK=update_qK, qk_temp=qk_temp,
                    do_sort=do_sort, elbo_gated_sort=elbo_gated_sort,
                )
                if qk_warmup > 0 and it == qk_warmup:
                    if self._finish_qk_warmup_qK(qk_warmup_mode):
                        kp, o_k = self._kplus_from_occ(self._cavi_cache["occ"])
                        self._E_K_plus = kp
                        self._o_k = o_k
                        L = self._elbo_from_ell(self._cavi_cache["ell"])

                pruned_this_iter = False

                if self._due(it, prune_after, prune_every):
                    if elbo_idx is not None:
                        _, kp_prune = self.compute_elbo(elbo_idx)
                    else:
                        kp_prune = kp
                    n_pruned = self._prune_by_kplus(kp_prune, prune_margin)
                    pruned_this_iter = pruned_this_iter or (n_pruned > 0)

                    if verbose and n_pruned:
                        print(f"iter {it}: K+ prune {n_pruned}, E[K+]={kp_prune:.2f}")

                if self._due(it, prune_pi_after, prune_pi_every):
                    n_pruned = self._prune_by_posterior(prune_pi_tol)
                    pruned_this_iter = pruned_this_iter or (n_pruned > 0)

                    if verbose and n_pruned:
                        print(
                            f"iter {it}: q(K) prune {n_pruned}, "
                            f"MAP K={self.kappas[np.argmax(self.pi)]}"
                        )

                if pruned_this_iter:
                    L, kp = self._init_local_cache()

                self.active_history.append((it, int(self.active.sum())))

                if (
                    callback is not None
                    and callback_every
                    and it % callback_every == 0
                ):
                    callback(self, it, time.perf_counter() - self._t0)

                need_elbo = (
                    tol is not None
                    or (elbo_every and it % elbo_every == 0)
                    or it == max_iter
                )

                if need_elbo:
                    if elbo_idx is not None:
                        L, kp = self.compute_elbo(elbo_idx)
                    final_L = L

                    should_store = (
                        it == max_iter
                        or (elbo_every and it % elbo_every == 0)
                    )

                    if should_store:
                        self.elbo_history.append(
                            (it, L, time.perf_counter() - self._t0)
                        )

                    if verbose and should_store:
                        print(
                            f"iter {it}: ELBO {L:.6f}  "
                            f"E[K+] {kp:.2f}  "
                            f"MAP K {self.kappas[np.argmax(self.pi)]}  "
                            f"E[alpha] {self.alpha_bar:.4f}  "
                            f"active {self.active.sum()}"
                        )

                    if (
                        damping >= 1.0
                        and not do_sort
                        and it > qk_warmup
                        and not pruned_this_iter
                        and elbo_idx is None
                        and L < prev_L - 1e-8 * max(1.0, abs(prev_L))
                    ):
                        warnings.warn(
                            f"surrogate ELBO decreased at iteration {it}: {prev_L:.6f} -> {L:.6f}"
                        )

                    if tol is not None and it >= min_iter and it > qk_warmup and not pruned_this_iter:
                        diff = abs(L - prev_L)
                        thresh = tol if tol_mode == "abs" else tol * max(1.0, abs(prev_L))
                        if diff < thresh:
                            if verbose:
                                print(
                                    f"restart {restart + 1}: converged at "
                                    f"iter {it}; |ΔELBO|={diff:.3e}"
                                )
                            break

                    prev_L = L

            if not np.isfinite(final_L):
                final_L, _ = self.compute_elbo(elbo_idx)
                self.elbo_history.append(
                    (it, final_L, time.perf_counter() - self._t0)
                )

            if best_state is None or final_L > best:
                best = final_L
                best_state = self._save_state()

        self._restore_state(best_state)
        self._finalize_responsibilities()

        return self


class _FixedK0DynMixin:
    """Restricts _MFMCore / _CAVIMFMCore to a single fixed cardinality K = k_0 = self.T.

    Keeps the dynamic prior eta_{k_0} | alpha_eta ~ Dir_{k_0}(alpha_eta / k_0)
    with learned alpha_eta ~ Gamma(a0, b0), while skipping unused candidates
    kappa < k_0, q(K) updates/warmup, and atom sorting.
    """

    def __init__(self, *args, **kwargs):
        kwargs["sort_atoms"] = False
        kwargs.setdefault("keep_r_tol", 0.0)
        super().__init__(*args, **kwargs)

    def _full_initialize(self, random_state, k_init=None, qk_init="elbo"):
        self.log_pT_K = np.full(self.T, -np.inf, dtype=float)
        self.log_pT_K[-1] = 0.0
        self.active = np.zeros(self.T, dtype=bool)
        self.active[-1] = True
        self.log_pi = np.full(self.T, -np.inf, dtype=float)
        self.log_pi[-1] = 0.0
        self.pi = np.zeros(self.T, dtype=float)
        self.pi[-1] = 1.0
        self.a_eta_hat, self.b_eta_hat = self.a0, self.b0
        self.alpha_bar = self.a_eta_hat / self.b_eta_hat

        Y0, scale = self._init_atoms(random_state, k_init=k_init)
        E = self._expected_log_lik(Y0)
        log_rho = E[:, :self.T] - np.log(self.T)
        lse = logsumexp(log_rho, axis=1)
        rk = np.exp(log_rho - lse[:, None])
        self.alpha_hat = [None] * self.T
        self.alpha_hat[-1] = self.alpha_bar / self.T + scale * rk.sum(axis=0)
        self._update_q_alpha_eta()

        self.elbo_history, self.active_history = [], []
        self.r, self._E_K_plus = None, float("nan")
        self._o_k = np.full(self.T, float("nan"))
        self._cavi_cache = None

    def _should_cache_r(self):
        return (self.N * self.T) * 8 <= 200_000_000

    def _update_qK_from_local(self, ell, damping=1.0, qk_temp=1.0):
        pass

    def _finish_qk_warmup_qK(self, qk_warmup_mode):
        return False

    @staticmethod
    def _validate_schedule_args(
        qk_warmup, qk_warmup_mode, sort_every, sort_after, sort_until
    ):
        return 0, "uniform", 1, 0, 0

    def _svi_iteration(
        self, idx, rho, update_qK=True, qk_temp=1.0, do_sort=None, elbo_gated_sort=True
    ):
        return super()._svi_iteration(
            idx, rho, update_qK=False, qk_temp=1.0, do_sort=False, elbo_gated_sort=False
        )

    def _cavi_iteration(
        self, damping=1.0, update_qK=True, qk_temp=1.0, do_sort=None, elbo_gated_sort=True
    ):
        return super()._cavi_iteration(
            damping=damping, update_qK=False, qk_temp=1.0, do_sort=False, elbo_gated_sort=False
        )


# ========================================================
# Composed models
# ========================================================
SVI_MFM_BetaBernoulli = type("SVI_MFM_BetaBernoulli", (BetaBernoulliAtoms, _MFMCore), {})
SVI_MFM_Multinomial = type("SVI_MFM_Multinomial", (DirichletMultinomialAtoms, _MFMCore), {})
SVI_MFM_Wishart = type("SVI_MFM_Wishart", (ZeroMeanWishartAtoms, _MFMCore), {})
SVI_MFM_Gaussian = type("SVI_MFM_Gaussian", (NormalWishartAtoms, _MFMCore), {})
SVI_MFM_GaussianIndep = type(
    "SVI_MFM_GaussianIndep",
    (IndependentNormalWishartAtoms, _MFMCore),
    {},
)
SVI_MFM_StudentT = type("SVI_MFM_StudentT", (StudentTAtoms, _MFMCore), {})
SVI_MFM_vMF = type("SVI_MFM_vMF", (VonMisesFisherAtoms, _MFMCore), {})
SVI_MFM_NegBin = type("SVI_MFM_NegBin", (NegativeBinomialAtoms, _MFMCore), {})

CAVI_MFM_BetaBernoulli = type(
    "CAVI_MFM_BetaBernoulli",
    (BetaBernoulliAtoms, _CAVIMFMCore),
    {},
)
CAVI_MFM_Multinomial = type(
    "CAVI_MFM_Multinomial",
    (DirichletMultinomialAtoms, _CAVIMFMCore),
    {},
)

CAVI_MFM_Wishart = type(
    "CAVI_MFM_Wishart",
    (ZeroMeanWishartAtoms, _CAVIMFMCore),
    {},
)

CAVI_MFM_Gaussian = type(
    "CAVI_MFM_Gaussian",
    (NormalWishartAtoms, _CAVIMFMCore),
    {},
)

CAVI_MFM_GaussianIndep = type(
    "CAVI_MFM_GaussianIndep",
    (IndependentNormalWishartAtoms, _CAVIMFMCore),
    {},
)

CAVI_MFM_StudentT = type(
    "CAVI_MFM_StudentT",
    (StudentTAtoms, _CAVIMFMCore),
    {},
)

CAVI_MFM_vMF = type(
    "CAVI_MFM_vMF",
    (VonMisesFisherAtoms, _CAVIMFMCore),
    {},
)

CAVI_MFM_NegBin = type(
    "CAVI_MFM_NegBin",
    (NegativeBinomialAtoms, _CAVIMFMCore),
    {},
)
CAVI_MFM_Categorical = type(
    "CAVI_MFM_Categorical",
    (DirichletCategoricalAtoms, _CAVIMFMCore),
    {},
)
CAVI_MFM_StudentTIndep = type(
    "CAVI_MFM_StudentTIndep",
    (IndependentStudentTAtoms, _CAVIMFMCore),
    {},
)

# Fixed-k0 dynamic finite mixtures (for FM-ELBO-Dyn)
FixedDynSVI_BetaBernoulli = type(
    "FixedDynSVI_BetaBernoulli", (BetaBernoulliAtoms, _FixedK0DynMixin, _MFMCore), {}
)
FixedDynSVI_Multinomial = type(
    "FixedDynSVI_Multinomial", (DirichletMultinomialAtoms, _FixedK0DynMixin, _MFMCore), {}
)
FixedDynSVI_Wishart = type(
    "FixedDynSVI_Wishart", (ZeroMeanWishartAtoms, _FixedK0DynMixin, _MFMCore), {}
)
FixedDynSVI_Gaussian = type(
    "FixedDynSVI_Gaussian", (NormalWishartAtoms, _FixedK0DynMixin, _MFMCore), {}
)
FixedDynSVI_GaussianIndep = type(
    "FixedDynSVI_GaussianIndep",
    (IndependentNormalWishartAtoms, _FixedK0DynMixin, _MFMCore),
    {},
)
FixedDynSVI_StudentT = type(
    "FixedDynSVI_StudentT", (StudentTAtoms, _FixedK0DynMixin, _MFMCore), {}
)
FixedDynSVI_vMF = type(
    "FixedDynSVI_vMF", (VonMisesFisherAtoms, _FixedK0DynMixin, _MFMCore), {}
)
FixedDynSVI_NegBin = type(
    "FixedDynSVI_NegBin", (NegativeBinomialAtoms, _FixedK0DynMixin, _MFMCore), {}
)

FixedDynCAVI_BetaBernoulli = type(
    "FixedDynCAVI_BetaBernoulli", (BetaBernoulliAtoms, _FixedK0DynMixin, _CAVIMFMCore), {}
)
FixedDynCAVI_Multinomial = type(
    "FixedDynCAVI_Multinomial", (DirichletMultinomialAtoms, _FixedK0DynMixin, _CAVIMFMCore), {}
)
FixedDynCAVI_Wishart = type(
    "FixedDynCAVI_Wishart", (ZeroMeanWishartAtoms, _FixedK0DynMixin, _CAVIMFMCore), {}
)
FixedDynCAVI_Gaussian = type(
    "FixedDynCAVI_Gaussian", (NormalWishartAtoms, _FixedK0DynMixin, _CAVIMFMCore), {}
)
FixedDynCAVI_GaussianIndep = type(
    "FixedDynCAVI_GaussianIndep",
    (IndependentNormalWishartAtoms, _FixedK0DynMixin, _CAVIMFMCore),
    {},
)
FixedDynCAVI_StudentT = type(
    "FixedDynCAVI_StudentT", (StudentTAtoms, _FixedK0DynMixin, _CAVIMFMCore), {}
)
FixedDynCAVI_StudentTIndep = type(
    "FixedDynCAVI_StudentTIndep",
    (IndependentStudentTAtoms, _FixedK0DynMixin, _CAVIMFMCore),
    {},
)
FixedDynCAVI_vMF = type(
    "FixedDynCAVI_vMF", (VonMisesFisherAtoms, _FixedK0DynMixin, _CAVIMFMCore), {}
)
FixedDynCAVI_NegBin = type(
    "FixedDynCAVI_NegBin", (NegativeBinomialAtoms, _FixedK0DynMixin, _CAVIMFMCore), {}
)
FixedDynCAVI_Categorical = type(
    "FixedDynCAVI_Categorical",
    (DirichletCategoricalAtoms, _FixedK0DynMixin, _CAVIMFMCore),
    {},
)

__all__ = [
    "_MFMCore",
    "_CAVIMFMCore",
    "_FixedK0DynMixin",
    "SVI_MFM_BetaBernoulli",
    "SVI_MFM_Multinomial",
    "SVI_MFM_Wishart",
    "SVI_MFM_Gaussian",
    "SVI_MFM_GaussianIndep",
    "SVI_MFM_StudentT",
    "SVI_MFM_vMF",
    "SVI_MFM_NegBin",
    "CAVI_MFM_BetaBernoulli",
    "CAVI_MFM_Multinomial",
    "CAVI_MFM_Wishart",
    "CAVI_MFM_Gaussian",
    "CAVI_MFM_GaussianIndep",
    "CAVI_MFM_StudentT",
    "CAVI_MFM_vMF",
    "CAVI_MFM_NegBin",
    "CAVI_MFM_Categorical",
    "CAVI_MFM_StudentTIndep",
    "FixedDynSVI_BetaBernoulli",
    "FixedDynSVI_Multinomial",
    "FixedDynSVI_Wishart",
    "FixedDynSVI_Gaussian",
    "FixedDynSVI_GaussianIndep",
    "FixedDynSVI_StudentT",
    "FixedDynSVI_vMF",
    "FixedDynSVI_NegBin",
    "FixedDynCAVI_BetaBernoulli",
    "FixedDynCAVI_Multinomial",
    "FixedDynCAVI_Wishart",
    "FixedDynCAVI_Gaussian",
    "FixedDynCAVI_GaussianIndep",
    "FixedDynCAVI_StudentT",
    "FixedDynCAVI_StudentTIndep",
    "FixedDynCAVI_vMF",
    "FixedDynCAVI_NegBin",
    "FixedDynCAVI_Categorical",
]