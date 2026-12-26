"""Dynamic mixture of finite mixtures (MFM) with a tied Dirichlet over
candidates: stochastic VI with an O(B*T) local step.

Model
-----
    K ~ p_K (BetaNegBinomial, truncated at T)      alpha ~ Gamma(a0, b0)
    eta_K | K, alpha ~ Dir(alpha/K, ..., alpha/K)
    z_i | eta_K ~ Cat(eta_K)       theta_k ~ G0       y_i | z_i ~ f(y | theta_{z_i})

Variational family
------------------
    q(K) = Cat(pi)      q(alpha) = Gamma(a_eta, b_eta)
    q(theta_k), k = 1..T      shared atoms, one family (see atoms/*.py)
    q(eta) = Dir(a_1, ..., a_T)   ONE Dirichlet over all atoms; candidate
        kappa uses the renormalised prefix, which by the Dirichlet
        aggregation property is exactly Dir(a_1, ..., a_kappa)
    q(z_i | K = kappa) = Cat(r_i^kappa)

Why tied
--------
The untied MFM keeps q(eta_kappa) = Dir(alpha_hat_kappa) for every kappa and
loops over candidates in the local step: O(B T^2) per iteration and a
(B, kappa) responsibility matrix per candidate.  With tying,

    E[log eta_{kappa,k}] = psi(a_k) - psi(A_kappa),    A_kappa = cumsum(a)_kappa

and the -psi(A_kappa) is constant in k, so it cancels inside
q(z | K = kappa).  With s_ik = psi(a_k) + E[log f(y_i | theta_k)]:

    L_ikappa   = logsumexp_{k <= kappa} s_ik      cumulative logsumexp  O(BT)
    ell_ikappa = L_ikappa - psi(A_kappa)
    r^kappa_ik = exp(s_ik - L_ikappa)             k <= kappa
    w_ik       = sum_{kappa >= k} pi_kappa r^kappa_ik
               = exp(s_ik) sum_{kappa >= k} pi_kappa exp(-L_ikappa)   reverse cumsum

Every term of the candidate score F~(kappa) is a prefix sum over k.  No loop
over candidates; the cost matches the DP / finite baselines.  Validated
against the untied version (MAP K, E[K_+], E[alpha] agree at T <= 40; 53x
faster at T = 200).

Two consequences: (1) sorting atoms by usage -- required to remove the
shared-atom ordering artefact, where candidate kappa sees a superset of
well-fitted atoms and q(K) pins to the truncation -- is *exact* under tying
(permute atoms and a_k jointly).  (2) The coordinate update for the tied a_k
has no closed form because each candidate's prior concentration alpha/kappa
differs; `_prior_a` uses the pi-weighted average of alpha_bar/kappa over the
candidates that contain atom k.  This is an approximation.

Known limitation in non-stationary streams
------------------------------------------
Atom updates are gated by w_ik = sum_{kappa>=k} pi_kappa r^kappa_ik.  Once
q(K) concentrates at kappa*, atoms beyond kappa* receive no data and cannot
be opened by data that arrives later, and q(K) cannot move first because
those atoms have nothing to offer.  Dense initialisation (every atom
receives data at init) avoids this; sparse init in a population-ordered
stream triggers it.  A principled exploration mechanism is future work.

Initialisation and streaming
----------------------------
Atoms are initialised from `init_data` if given (else a subsample of Y of
size `init_size`) with pseudo-counts scaled by `init_scale` (default
N / n_init, commensurate with the N/B-scaled minibatch updates -- an unscaled
init is overwritten by the first few batches).  `atom_kw` such as
`B0_mode="cov", prior_data=calibration_buffer` reach the atom family.
fit(..., batch_order=[idx_1, idx_2, ...]) processes batches in that order:
a single pass in arrival order is a stream.  See trust_region.py for the
Theis & Hoffman inner loop and stream_replay.py for reservoir replay.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import time
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.special import psi, gammaln, logsumexp, xlogy, polygamma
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


class _TiedMFMCore:

    _hyper_params = ()

    def _update_atom_hyperprior(self, damping=1.0):
        pass

    def _kl_hyperprior(self):
        return 0.0

    def __init__(self, Y, T, a0=1.0, b0=0.3,
                 alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0,
                 init="kmeans", init_size=None, init_data=None, init_scale=None,
                 sort_atoms=True, random_state=42, **atom_kw):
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
        self.sort_atoms = bool(sort_atoms)
        self.random_state = random_state
        self.a0, self.b0 = float(a0), float(b0)
        self._setup_atoms(**atom_kw)

        log_pK = betanbinom.logpmf(np.arange(self.T), alpha_lambda_prior,
                                   alpha_pi_prior, beta_pi_prior)
        self.log_pT_K = log_pK - logsumexp(log_pK)
        self._full_initialize(self.random_state)

    # =================================================================
    # Prefix-sum quantities of the tied Dirichlet
    # =================================================================
    def _prefix(self):
        a = self.a
        A = np.cumsum(a)
        psi_a, psi_A = psi(a), psi(A)
        k = self.kappas
        S = np.cumsum(psi_a) - k * psi_A                          # sum_k E log eta
        H = (np.cumsum(gammaln(a)) - gammaln(A) + (A - k) * psi_A
             - np.cumsum((a - 1.0) * psi_a))                      # Dirichlet entropy
        return psi_a, psi_A, S, H

    def _F_tilde(self, S, H):
        """E[log p(eta_kappa | kappa, alpha)] + H[q(eta_kappa)], log-Gamma
        terms at alpha_bar = E[alpha] (plug-in), vectorised over kappa."""
        k, ab = self.kappas, self.alpha_bar
        E_log_alpha = psi(self.a_eta_hat) - np.log(self.b_eta_hat)
        return ((k - 1) * E_log_alpha - k * np.log(k)
                + gammaln(ab + 1.0) - k * gammaln(ab / k + 1.0)
                + (ab / k - 1.0) * S + H)

    # =================================================================
    # Local step: all candidates at once
    # =================================================================
    def _local(self, E_log_lik, want_w=False, want_kplus=False, kplus_tol=1e-4):
        """s, L are (n, T); ell_sum is (T,).  w is the atom weight matrix
        sum_kappa pi_kappa r^kappa (n, T).  E_K_plus is pi-weighted over the
        candidates with pi > kplus_tol."""
        psi_a, psi_A, _, _ = self._prefix()
        s = E_log_lik + psi_a[None, :]
        L = np.logaddexp.accumulate(s, axis=1)
        out = dict(s=s, L=L, ell_sum=(L - psi_A[None, :]).sum(axis=0))
        if want_w:
            x = self.log_pi[None, :] - L                          # -inf where pruned
            Rlog = np.logaddexp.accumulate(x[:, ::-1], axis=1)[:, ::-1]
            out["w"] = np.exp(s + Rlog)
        if want_kplus:
            kp = 0.0
            o_k = np.zeros(self.T)
            for kappa in np.where(self.pi > kplus_tol)[0] + 1:
                r = self._resp_for(s, L, kappa)
                log_empty = np.sum(np.log1p(-np.minimum(r, 1.0 - 1e-16)), axis=0)
                occ_k = -np.expm1(log_empty)
                o_k[:kappa] += self.pi[kappa - 1] * occ_k
                kp += self.pi[kappa - 1] * float(np.sum(occ_k))
            out["E_K_plus"] = float(kp)
            out["o_k"] = o_k
        return out

    @staticmethod
    def _resp_for(s, L, kappa):
        return np.exp(s[:, :kappa] - L[:, kappa - 1][:, None])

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

        # q(K) from the local bound under uniform weights; a from w-counts
        E = self._expected_log_lik(Y0)
        L = np.logaddexp.accumulate(E, axis=1)
        if qk_init == "elbo":
            ell_sum = (L - np.log(self.kappas)[None, :]).sum(axis=0)
            log_pi = self.log_pT_K + scale * ell_sum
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
        x = self.log_pi[None, :] - L
        Rlog = np.logaddexp.accumulate(x[:, ::-1], axis=1)[:, ::-1]
        self.a = self._prior_a() + scale * np.exp(E + Rlog).sum(axis=0)
        self._update_q_alpha_eta()

        self.elbo_history, self.active_history = [], []
        self.r_map, self._E_K_plus = None, float("nan")
        self._o_k = np.full(self.T, float("nan"))
        self._cavi_cache = None

    def _prior_a(self):
        """pi-weighted average of alpha_bar / kappa over candidates that
        contain atom k (approximation; see module docstring)."""
        mass = np.cumsum(self.pi[::-1])[::-1]
        num = np.cumsum((self.pi / self.kappas)[::-1])[::-1]
        prior = np.where(mass > 1e-12,
                         self.alpha_bar * num / np.maximum(mass, 1e-300),
                         self.alpha_bar / self.T)
        return np.maximum(prior, 1e-6)

    def _save_state(self):
        st = dict(pi=self.pi.copy(), log_pi=self.log_pi.copy(),
                  active=self.active.copy(), a=self.a.copy(),
                  a_eta_hat=self.a_eta_hat, b_eta_hat=self.b_eta_hat,
                  alpha_bar=self.alpha_bar,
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

        out = self._local(self._expected_log_lik(Yb), want_w=True)
        if update_qK:
            _, _, S, H = self._prefix()
            phi = np.full(self.T, -np.inf)
            if qk_temp == 1.0:
                phi[act] = (self.log_pT_K + self._F_tilde(S, H) + scale * out["ell_sum"])[act]
            else:
                phi[act] = (
                    self.log_pT_K
                    + float(qk_temp) * (self._F_tilde(S, H) + scale * out["ell_sum"])
                )[act]

        self._blend_atoms(rho, Yb, out["w"], scale)
        self._update_atom_hyperprior(damping=rho)

        a_check = self._prior_a() + scale * out["w"].sum(axis=0)
        self.a = (1 - rho) * self.a + rho * a_check

        if update_qK:
            new = np.full(self.T, -np.inf)
            new[act] = (1 - rho) * self.log_pi[act] + rho * phi[act]
            self.log_pi = new - logsumexp(new)
            self.pi = np.exp(self.log_pi)

        sort_flag = self.sort_atoms if do_sort is None else bool(do_sort)
        if sort_flag and not elbo_gated_sort:
            self._reorder_atoms()
        self._update_q_alpha_eta()
        if sort_flag and elbo_gated_sort:
            self._reorder_atoms_elbo_gated_svi(Yb, scale, update_qK=update_qK, qk_temp=qk_temp)

    def _elbo_from_ell_sum_base(self, ell_sum, scale=1.0):
        _, _, S, H = self._prefix()
        act = self.active
        F = self._F_tilde(S, H) + scale * ell_sum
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
            a=self.a.copy(),
            a_eta_hat=self.a_eta_hat,
            b_eta_hat=self.b_eta_hat,
            alpha_bar=self.alpha_bar,
            _E_K_plus=getattr(self, "_E_K_plus", float("nan")),
            _o_k=self._o_k.copy() if hasattr(self, "_o_k") else None,
            _cavi_cache=getattr(self, "_cavi_cache", None),
        )
        for k in self._atom_params:
            snap[k] = np.copy(getattr(self, k))
        if hasattr(self, "_atom_id"):
            snap["_atom_id"] = self._atom_id.copy()
        return snap

    def _restore_sort_snapshot(self, snap):
        for k, v in snap.items():
            setattr(self, k, v)
        self._invalidate_atoms()

    def _reorder_atoms_elbo_gated_svi(self, Yb, scale, update_qK=True, qk_temp=1.0):
        order = np.argsort(-self.mixture_weights(), kind="stable")
        if np.array_equal(order, np.arange(self.T)):
            return False
        self._sort_proposals = getattr(self, "_sort_proposals", 0) + 1
        E_b = self._expected_log_lik(Yb)
        out_cur = self._local(E_b, want_w=False, want_kplus=False)
        L_curr = self._elbo_from_ell_sum_base(out_cur["ell_sum"], scale)
        snap = self._save_sort_snapshot()

        for name in self._atom_params:
            setattr(self, name, getattr(self, name)[order])
        self.a = self.a[order]
        if hasattr(self, "_atom_id"):
            self._atom_id = self._atom_id[order]
        self._invalidate_atoms()
        self._update_q_alpha_eta()
        E_sorted = E_b[:, order]
        out_prop = self._local(E_sorted, want_w=False, want_kplus=False)
        if update_qK:
            _, _, S, H = self._prefix()
            act = self.active
            phi = np.full(self.T, -np.inf)
            if qk_temp == 1.0:
                phi[act] = (self.log_pT_K + self._F_tilde(S, H) + scale * out_prop["ell_sum"])[act]
            else:
                phi[act] = (
                    self.log_pT_K
                    + float(qk_temp) * (self._F_tilde(S, H) + scale * out_prop["ell_sum"])
                )[act]
            self.log_pi = phi - logsumexp(phi[act])
            self.pi = np.exp(self.log_pi)
        L_prop = self._elbo_from_ell_sum_base(out_prop["ell_sum"], scale)
        if np.isfinite(L_prop) and L_prop >= L_curr:
            self._sort_accepts = getattr(self, "_sort_accepts", 0) + 1
            return True
        self._restore_sort_snapshot(snap)
        return False

    def mixture_weights(self):
        """Marginal weight of atom k: sum_{kappa>=k} pi_kappa E[eta_{kappa,k}]
        = a_k * sum_{kappa>=k} pi_kappa / A_kappa."""
        A = np.cumsum(self.a)
        return self.a * np.cumsum((self.pi / A)[::-1])[::-1]

    def _reorder_atoms(self):
        """Sort atoms by marginal weight; exact under the tied family."""
        order = np.argsort(-self.mixture_weights(), kind="stable")
        if np.array_equal(order, np.arange(self.T)):
            return
        for name in self._atom_params:
            setattr(self, name, getattr(self, name)[order])
        self.a = self.a[order]
        if hasattr(self, "_atom_id"):
            self._atom_id = self._atom_id[order]
        self._invalidate_atoms()

    def _update_q_alpha_eta(self):
        ab = self.a_eta_hat / self.b_eta_hat
        _, _, S, _ = self._prefix()
        k = self.kappas
        self.a_eta_hat = self.a0 + np.sum(self.pi * k) - 1.0
        s = np.sum(self.pi * (psi(ab + 1.0) - psi(ab / k + 1.0) + S / k))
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
        out = self._local(self._expected_log_lik(Yb), want_kplus=True)
        _, _, S, H = self._prefix()
        act = self.active
        F = self._F_tilde(S, H) + scale * out["ell_sum"]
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
            sort_every=1, sort_after=None, sort_until=25,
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
                              f"E[alpha] {self.alpha_bar:.2f}")
            L, kp = self.compute_elbo(elbo_idx)
            self.elbo_history.append((n_iter, L, time.perf_counter() - self._t0))
            if L > best:
                best, best_state = L, self._save_state()
        self._restore_state(best_state)
        self._finalize_responsibilities()
        return self

    def _finalize_responsibilities(self):
        out = self._local(self._expected_log_lik(self.Y), want_kplus=True)
        kmap = int(self.kappas[np.argmax(self.pi)])
        self.r_map = self._resp_for(out["s"], out["L"], kmap)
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
        out = self._local(self._expected_log_lik(Y_arr))
        kmap = int(self.kappas[np.argmax(self.pi)])
        return np.argmax(self._resp_for(out["s"], out["L"], kmap), axis=1)

    def posterior_summaries(self, n_samples=500, seed=None):
        """q_K is the posterior over K; K_plus_pmf is the MC pmf of the
        number of occupied components at the MAP K.  Compare methods on
        E_K_plus / K_plus_pmf; report q_K separately (it is MFM-only)."""
        if self.r_map is None:
            self._finalize_responsibilities()
        rng = np.random.default_rng(seed)
        kmap = int(self.kappas[np.argmax(self.pi)])
        draws = sample_kplus(self.r_map, n_samples, rng)
        pmf = np.bincount(draws, minlength=self.T + 1)[1:self.T + 1] / max(n_samples, 1)
        return dict(q_K=self.pi.copy(), active=self.active.copy(),
                    E_K=float(np.sum(self.pi * self.kappas)),
                    K_plus_pmf=pmf, E_K_plus=float(self._E_K_plus),
                    K_plus_mode=int(np.argmax(pmf)) + 1, K_map=kmap,
                    o_k=self._o_k.copy(),
                    E_alpha=float(self.a_eta_hat / self.b_eta_hat),
                    sd_alpha=float(np.sqrt(self.a_eta_hat) / self.b_eta_hat),
                    mixture_weights=self.mixture_weights(),
                    assignments=np.argmax(self.r_map, axis=1))


class _CAVITiedMFMCore(_TiedMFMCore):
    """Full-batch CAVI core for the tied-Dirichlet dynamic MFM."""

    def _kplus_from_sL(self, s, L, kplus_tol=1e-4):
        kp = 0.0
        o_k = np.zeros(self.T)
        for kappa in np.where(self.pi > kplus_tol)[0] + 1:
            r = self._resp_for(s, L, int(kappa))
            log_empty = np.sum(np.log1p(-np.minimum(r, 1.0 - 1e-16)), axis=0)
            occ_k = -np.expm1(log_empty)
            o_k[:kappa] += self.pi[kappa - 1] * occ_k
            kp += self.pi[kappa - 1] * float(np.sum(occ_k))
        return float(kp), o_k

    def _elbo_from_ell_sum(self, ell_sum, scale=1.0):
        _, _, S, H = self._prefix()
        act = self.active
        F = self._F_tilde(S, H) + scale * ell_sum
        pos = act & (self.pi > 0.0)
        elbo = np.sum(self.pi[pos] * (self.log_pT_K[pos] + F[pos]))
        elbo -= np.sum(xlogy(self.pi[act], self.pi[act]))
        elbo -= self._gamma_kl() + self._kl_atoms().sum() + self._kl_hyperprior()
        elbo += getattr(self, "_log_prior_kappa", lambda: 0.0)()
        return float(elbo)

    def _init_local_cache(self):
        E_cur = self._expected_log_lik(self.Y)
        out = self._local(E_cur, want_w=False, want_kplus=True)
        self._cavi_cache = dict(
            E=E_cur, s=out["s"], L=out["L"], ell_sum=out["ell_sum"]
        )
        self._E_K_plus = out["E_K_plus"]
        self._o_k = out["o_k"]
        return self._elbo_from_ell_sum(out["ell_sum"]), out["E_K_plus"]

    def _compute_w_from_cache(self, cache):
        s, L = cache["s"], cache["L"]
        x = self.log_pi[None, :] - L
        Rlog = np.logaddexp.accumulate(x[:, ::-1], axis=1)[:, ::-1]
        return np.exp(s + Rlog)

    def _update_qK_from_local(self, ell_sum, damping=1.0, qk_temp=1.0):
        _, _, S, H = self._prefix()
        act = self.active
        phi = np.full(self.T, -np.inf)
        if qk_temp == 1.0:
            phi[act] = (self.log_pT_K + self._F_tilde(S, H) + ell_sum)[act]
        else:
            phi[act] = (
                self.log_pT_K
                + float(qk_temp) * (self._F_tilde(S, H) + ell_sum)
            )[act]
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

    def _shared_dir_J_and_grad_u(self, u, P, Q, N_prime, N_tot, active_idx):
        """Evaluate J(a) and dJ/du (u = log a) on active indices in O(T) time."""
        a = self.a.copy()
        a_act = np.exp(np.clip(u, -30.0, 30.0))
        a[active_idx] = a_act
        A = np.cumsum(a)
        pi = self.pi
        ab = self.alpha_bar
        psi_a = psi(a)
        psi_A = psi(A)
        J = (
            np.sum(P * gammaln(a) + (ab * Q + N_prime - P * a) * psi_a)
            - np.sum(pi * (gammaln(A) + (ab + N_tot - A) * psi_A))
        )
        pg1_a = polygamma(1, a)
        pg1_A = polygamma(1, A)
        tail = np.cumsum((pi * (ab + N_tot - A) * pg1_A)[::-1])[::-1]
        dJ_da = (ab * Q + N_prime - P * a) * pg1_a - tail
        dJ_du = a_act * dJ_da[active_idx]
        return float(J), dJ_du

    def _solve_monotonic_a(self, N_prime, max_lbfgs_iter=5):
        """Monotonic O(T) solver for shared Dirichlet parameter a (Appendix D.1)."""
        pi = self.pi
        P = np.cumsum(pi[::-1])[::-1]
        Q = np.cumsum((pi / self.kappas)[::-1])[::-1]
        active_idx = np.flatnonzero(P > 1e-15)
        a_cf = self._prior_a() + N_prime
        if active_idx.size == 0:
            return a_cf
        N_tot = float(np.sum(N_prime))

        u_prev = np.log(np.maximum(self.a[active_idx], 1e-12))
        u_cf = np.log(np.maximum(a_cf[active_idx], 1e-12))
        J_prev, _ = self._shared_dir_J_and_grad_u(u_prev, P, Q, N_prime, N_tot, active_idx)
        J_cf, _ = self._shared_dir_J_and_grad_u(u_cf, P, Q, N_prime, N_tot, active_idx)

        if np.isfinite(J_cf) and J_cf >= J_prev:
            u0, J0 = u_cf, J_cf
        else:
            u0, J0 = u_prev, J_prev

        def neg_obj(u):
            val, grad = self._shared_dir_J_and_grad_u(u, P, Q, N_prime, N_tot, active_idx)
            if not np.isfinite(val) or not np.all(np.isfinite(grad)):
                return 1e300, np.zeros_like(u)
            return -val, -grad

        bounds = [(-20.0, 25.0)] * int(active_idx.size)
        res = minimize(
            neg_obj, u0, method="L-BFGS-B", jac=True,
            bounds=bounds, options={"maxiter": int(max_lbfgs_iter)},
        )
        u_opt = np.asarray(res.x, dtype=float)
        J_opt, _ = self._shared_dir_J_and_grad_u(u_opt, P, Q, N_prime, N_tot, active_idx)
        if np.isfinite(J_opt) and J_opt >= J0:
            u_best = u_opt
        else:
            u_best = u0

        a_out = a_cf.copy()
        a_out[active_idx] = np.exp(np.clip(u_best, -20.0, 25.0))
        return a_out

    def _reorder_atoms_elbo_gated_cavi(self, E_curr, out_curr, L_curr, update_qK=True, damping=1.0, qk_temp=1.0):
        order = np.argsort(-self.mixture_weights(), kind="stable")
        if np.array_equal(order, np.arange(self.T)):
            return False, E_curr, out_curr, L_curr
        self._sort_proposals = getattr(self, "_sort_proposals", 0) + 1
        snap = self._save_sort_snapshot()
        for name in self._atom_params:
            setattr(self, name, getattr(self, name)[order])
        self.a = self.a[order]
        if hasattr(self, "_atom_id"):
            self._atom_id = self._atom_id[order]
        self._invalidate_atoms()
        self._update_q_alpha_eta()
        E_sorted = E_curr[:, order]
        out_prop = self._local(E_sorted, want_w=False, want_kplus=False)
        if update_qK:
            self._update_qK_from_local(out_prop["ell_sum"], damping=damping, qk_temp=qk_temp)
        L_prop = self._elbo_from_ell_sum(out_prop["ell_sum"])
        if np.isfinite(L_prop) and L_prop >= L_curr:
            self._sort_accepts = getattr(self, "_sort_accepts", 0) + 1
            return True, E_sorted, out_prop, L_prop
        self._restore_sort_snapshot(snap)
        return False, E_curr, out_curr, L_curr

    def _cavi_iteration(self, damping=1.0, update_qK=True, qk_temp=1.0, do_sort=None, a_update="approx", elbo_gated_sort=True):
        damping = float(damping)
        if not (0.0 < damping <= 1.0):
            raise ValueError("damping must satisfy 0 < damping <= 1.")
        if a_update not in ("approx", "monotonic"):
            raise ValueError(f"a_update must be 'approx' or 'monotonic', got {a_update!r}.")

        if getattr(self, "_cavi_cache", None) is None:
            self._init_local_cache()

        cache = self._cavi_cache
        w = self._compute_w_from_cache(cache)

        # Full-data atom update
        self._blend_atoms(damping, self.Y, w, scale=1.0)
        self._update_atom_hyperprior(damping=damping)

        # Tied Dirichlet parameter update
        N_prime = w.sum(axis=0)
        if a_update == "monotonic":
            a_check = self._solve_monotonic_a(N_prime)
        else:
            a_check = self._prior_a() + N_prime
        if damping >= 1.0:
            self.a = a_check
        else:
            self.a = (1.0 - damping) * self.a + damping * a_check

        sort_flag = self.sort_atoms if do_sort is None else bool(do_sort)
        if sort_flag and not elbo_gated_sort:
            self._reorder_atoms()

        # Concentration parameter q(alpha_eta) update
        self._update_q_alpha_eta()

        # Single full-data local pass with updated atoms and weights
        E_new = self._expected_log_lik(self.Y)
        out_new = self._local(E_new, want_w=False, want_kplus=False)

        # q(K) update
        if update_qK:
            self._update_qK_from_local(out_new["ell_sum"], damping=damping, qk_temp=qk_temp)

        L_cur = self._elbo_from_ell_sum(out_new["ell_sum"])
        if sort_flag and elbo_gated_sort:
            _, E_new, out_new, L_cur = self._reorder_atoms_elbo_gated_cavi(
                E_new, out_new, L_cur, update_qK=update_qK, damping=damping, qk_temp=qk_temp,
            )

        kp, o_k = self._kplus_from_sL(out_new["s"], out_new["L"])
        self._cavi_cache = dict(
            E=E_new, s=out_new["s"], L=out_new["L"], ell_sum=out_new["ell_sum"]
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
        a_update="approx",
    ):
        if tol_mode not in ("abs", "rel"):
            raise ValueError("tol_mode must be 'abs' or 'rel'.")
        if a_update not in ("approx", "monotonic"):
            raise ValueError(f"a_update must be 'approx' or 'monotonic', got {a_update!r}.")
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
                    do_sort=do_sort, a_update=a_update, elbo_gated_sort=elbo_gated_sort,
                )
                if qk_warmup > 0 and it == qk_warmup:
                    if self._finish_qk_warmup_qK(qk_warmup_mode):
                        kp, o_k = self._kplus_from_sL(
                            self._cavi_cache["s"], self._cavi_cache["L"]
                        )
                        self._E_K_plus = kp
                        self._o_k = o_k
                        L = self._elbo_from_ell_sum(self._cavi_cache["ell_sum"])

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

                if callback is not None and callback_every and it % callback_every == 0:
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

    def posterior_summaries(self, n_samples=500, seed=None):
        """q_K is the posterior over K; K_plus_pmf is the MC pmf of occupied
        components marginalized over q(K)."""
        if self.r_map is None:
            self._finalize_responsibilities()
        rng = np.random.default_rng(seed)
        cache = getattr(self, "_cavi_cache", None)
        if cache is not None:
            s, L = cache["s"], cache["L"]
        else:
            out = self._local(self._expected_log_lik(self.Y))
            s, L = out["s"], out["L"]
        p = np.where(self.active, self.pi, 0.0)
        p = p / p.sum()
        draws = rng.choice(self.kappas, size=n_samples, p=p)
        Kplus = np.empty(n_samples, dtype=int)
        for kappa in np.unique(draws):
            sel = draws == kappa
            rk = self._resp_for(s, L, int(kappa))
            Kplus[sel] = sample_kplus(rk, int(sel.sum()), rng)
        pmf = np.bincount(Kplus, minlength=self.T + 1)[1:self.T + 1] / max(n_samples, 1)
        kmap = int(self.kappas[np.argmax(self.pi)])
        return dict(
            q_K=self.pi.copy(),
            active=self.active.copy(),
            E_K=float(np.sum(self.pi * self.kappas)),
            K_plus_pmf=pmf,
            E_K_plus=float(self._E_K_plus),
            K_plus_mode=int(np.argmax(pmf)) + 1,
            K_map=kmap,
            o_k=self._o_k.copy(),
            E_alpha=float(self.a_eta_hat / self.b_eta_hat),
            sd_alpha=float(np.sqrt(self.a_eta_hat) / self.b_eta_hat),
            mixture_weights=self.mixture_weights(),
            assignments=np.argmax(self.r_map, axis=1),
        )


# ========================================================
# Composed models
# ========================================================
TiedMFM_BetaBernoulli = type("TiedMFM_BetaBernoulli", (BetaBernoulliAtoms, _TiedMFMCore), {})
TiedMFM_Multinomial = type("TiedMFM_Multinomial", (DirichletMultinomialAtoms, _TiedMFMCore), {})
TiedMFM_Wishart = type("TiedMFM_Wishart", (ZeroMeanWishartAtoms, _TiedMFMCore), {})
TiedMFM_Gaussian = type("TiedMFM_Gaussian", (NormalWishartAtoms, _TiedMFMCore), {})
TiedMFM_GaussianIndep = type(
    "TiedMFM_GaussianIndep",
    (IndependentNormalWishartAtoms, _TiedMFMCore),
    {},
)
TiedMFM_StudentT = type("TiedMFM_StudentT", (StudentTAtoms, _TiedMFMCore), {})
TiedMFM_vMF = type("TiedMFM_vMF", (VonMisesFisherAtoms, _TiedMFMCore), {})
TiedMFM_NegBin = type("TiedMFM_NegBin", (NegativeBinomialAtoms, _TiedMFMCore), {})

CAVI_TiedMFM_BetaBernoulli = type(
    "CAVI_TiedMFM_BetaBernoulli", (BetaBernoulliAtoms, _CAVITiedMFMCore), {}
)
CAVI_TiedMFM_Multinomial = type(
    "CAVI_TiedMFM_Multinomial", (DirichletMultinomialAtoms, _CAVITiedMFMCore), {}
)
CAVI_TiedMFM_Wishart = type(
    "CAVI_TiedMFM_Wishart", (ZeroMeanWishartAtoms, _CAVITiedMFMCore), {}
)
CAVI_TiedMFM_Gaussian = type(
    "CAVI_TiedMFM_Gaussian", (NormalWishartAtoms, _CAVITiedMFMCore), {}
)
CAVI_TiedMFM_GaussianIndep = type(
    "CAVI_TiedMFM_GaussianIndep",
    (IndependentNormalWishartAtoms, _CAVITiedMFMCore),
    {},
)
CAVI_TiedMFM_StudentT = type(
    "CAVI_TiedMFM_StudentT", (StudentTAtoms, _CAVITiedMFMCore), {}
)
CAVI_TiedMFM_vMF = type(
    "CAVI_TiedMFM_vMF", (VonMisesFisherAtoms, _CAVITiedMFMCore), {}
)
CAVI_TiedMFM_NegBin = type(
    "CAVI_TiedMFM_NegBin", (NegativeBinomialAtoms, _CAVITiedMFMCore), {}
)
CAVI_TiedMFM_Categorical = type(
    "CAVI_TiedMFM_Categorical", (DirichletCategoricalAtoms, _CAVITiedMFMCore), {}
)
CAVI_TiedMFM_StudentTIndep = type(
    "CAVI_TiedMFM_StudentTIndep", (IndependentStudentTAtoms, _CAVITiedMFMCore), {}
)

__all__ = [
    "_TiedMFMCore",
    "_CAVITiedMFMCore",
    "TiedMFM_BetaBernoulli",
    "TiedMFM_Multinomial",
    "TiedMFM_Wishart",
    "TiedMFM_Gaussian",
    "TiedMFM_GaussianIndep",
    "TiedMFM_StudentT",
    "TiedMFM_vMF",
    "TiedMFM_NegBin",
    "CAVI_TiedMFM_BetaBernoulli",
    "CAVI_TiedMFM_Multinomial",
    "CAVI_TiedMFM_Wishart",
    "CAVI_TiedMFM_Gaussian",
    "CAVI_TiedMFM_GaussianIndep",
    "CAVI_TiedMFM_StudentT",
    "CAVI_TiedMFM_vMF",
    "CAVI_TiedMFM_NegBin",
    "CAVI_TiedMFM_Categorical",
    "CAVI_TiedMFM_StudentTIndep",
]
