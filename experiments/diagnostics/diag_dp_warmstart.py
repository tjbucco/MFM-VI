#!/usr/bin/env python
"""Phase 1 (Weakness 2): Audit & warm-start diagnostic for DP-CAVI / DP-SVI.

Runs built-in self-tests:
  1. DP-CAVI strict ELBO monotonicity across GaussianIndep, StudentTIndep,
     Categorical, Multinomial, and vMF on small synthetic inputs.
  2. DP-CAVI vs DP-SVI (B=N, tau0=0, kappa0=0, fixed full batch) exact parity (<1e-10).
  3. Exact ELBO decomposition parity across DP, MFM, and sMFM (atom KL, hyperprior KL,
     data base measure).

Runs 3-seed diagnostics (matching Table tab:app_hparams) on:
  - CAVI: Hetero8 (trials 1-3), Soil (trials 1-3)
  - SVI : Pendigits (seeds 0-2), CIFAR-10 centered vMF (seeds 42-44)

Compares four conditions per benchmark/seed:
  - default       : Current DPWeights init (gamma1=1, gamma2=1)
  - warm_smfm     : Warm-start DP from converged sMFM solution (sorted desc by count)
  - uniform_r0    : Override _full_initialize so r0 uses uniform weights on iter 0
  - uniform_stick : Initialize gamma1=1, gamma2=[T-1, T-2, ..., 1] (exact uniform E[log pi_k])

Outputs saved to experiments/diagnostics/dp_warmstart/:
  - raw_rows.csv
  - summary.csv
  - trajectories.json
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
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from dynmfm_vi.baselines import (
    DPWeights,
    DPMixtureCAVI_Categorical,
    DPMixtureCAVI_GaussianIndep,
    DPMixtureCAVI_Multinomial,
    DPMixtureCAVI_StudentTIndep,
    DPMixtureCAVI_vMF,
    DPMixtureSVI_GaussianIndep,
    DPMixtureSVI_vMF,
    compose,
    compose_cavi,
)
from dynmfm_vi.families.categorical import encode_categorical_onehot
from dynmfm_vi.families.gaussian import IndependentNormalWishartAtoms
from dynmfm_vi.families.studentt import IndependentStudentTAtoms
from dynmfm_vi.families.vmf import VonMisesFisherAtoms
from dynmfm_vi.mfm import CAVI_MFM_GaussianIndep
from dynmfm_vi.tied_mfm import (
    CAVI_TiedMFM_GaussianIndep,
    CAVI_TiedMFM_StudentTIndep,
    TiedMFM_GaussianIndep,
    TiedMFM_vMF,
)
from experiments.common import (
    DATA_DIR,
    build_indep_G0,
    generate_hetero8,
    load_pendigits,
    load_soil_split,
)
from experiments.svi.run_benchmarks import _indep_G0, _preprocess_cifar_vmf

OUT_DIR = Path(__file__).resolve().parent / "dp_warmstart"
MFM_PRIOR = dict(a0=1.0, b0=0.3, alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0)


# ---------------------------------------------------------------------
# Diagnostic DP weight mixins (keep src/dynmfm_vi/baselines.py untouched)
# ---------------------------------------------------------------------
class DPWeightsUniformR0(DPWeights):
    """Cond 3a: uniform weights for initial responsibility r0 (matches FiniteWeights & MFM)."""

    def _full_initialize(self, random_state, k_init=None):
        self._init_weights_prior()
        Y0, scale = self._init_atoms(random_state, k_init=k_init)
        # Uniform E[log pi_k] cancels in softmax -> responsibilities from likelihood alone
        r0 = self._responsibilities(self._expected_log_lik(Y0))
        self._set_weights_from_counts(scale * r0.sum(axis=0))
        self.r = None
        self.elbo_history = []


class DPWeightsUniformStick(DPWeights):
    """Cond 3b: gamma1=1, gamma2=[T-1, T-2, ..., 1] -> exact uniform E[log pi_k] = psi(1)-psi(T)."""

    def _init_weights_prior(self):
        self.gamma1_hat = np.ones(self.T - 1, dtype=float)
        self.gamma2_hat = np.arange(self.T - 1, 0, -1, dtype=float)
        self.s1_hat, self.s2_hat = self.s1, self.s2


DPCAVI_Gauss_UR0 = compose_cavi("DPCAVI_Gauss_UR0", IndependentNormalWishartAtoms, DPWeightsUniformR0, "DP-UR0")
DPCAVI_Gauss_UStick = compose_cavi("DPCAVI_Gauss_UStick", IndependentNormalWishartAtoms, DPWeightsUniformStick, "DP-US")
DPCAVI_StT_UR0 = compose_cavi("DPCAVI_StT_UR0", IndependentStudentTAtoms, DPWeightsUniformR0, "DP-UR0")
DPCAVI_StT_UStick = compose_cavi("DPCAVI_StT_UStick", IndependentStudentTAtoms, DPWeightsUniformStick, "DP-US")

DPSVI_Gauss_UR0 = compose("DPSVI_Gauss_UR0", IndependentNormalWishartAtoms, DPWeightsUniformR0, "DP-UR0")
DPSVI_Gauss_UStick = compose("DPSVI_Gauss_UStick", IndependentNormalWishartAtoms, DPWeightsUniformStick, "DP-US")
DPSVI_vMF_UR0 = compose("DPSVI_vMF_UR0", VonMisesFisherAtoms, DPWeightsUniformR0, "DP-UR0")
DPSVI_vMF_UStick = compose("DPSVI_vMF_UStick", VonMisesFisherAtoms, DPWeightsUniformStick, "DP-US")


# ---------------------------------------------------------------------
# Built-in self-tests
# ---------------------------------------------------------------------
def run_self_tests() -> None:
    rng = np.random.default_rng(0)

    # 1. DP-CAVI monotonicity across 5 families
    Y_g = np.vstack([rng.normal(0.0, 0.5, (40, 3)), rng.normal(4.0, 0.5, (40, 3))])
    G0_g = build_indep_G0(Y_g, 20.0)
    Y_int = rng.integers(1, 4, size=(50, 3))
    Y_oh, cat_sizes = encode_categorical_onehot(Y_int, cat_sizes=(3, 3, 3))
    Y_mult = rng.poisson(3.0, size=(50, 12)).astype(float) + 1.0
    X_vmf = rng.normal(size=(60, 8))
    X_vmf /= np.linalg.norm(X_vmf, axis=1, keepdims=True)

    fams = [
        ("GaussianIndep", lambda: DPMixtureCAVI_GaussianIndep(Y_g, T=8, s1=1.0, s2=0.3, G0=G0_g, use_hyperprior=True, n_inner=1, init="kmeans", random_state=0)),
        ("StudentTIndep", lambda: DPMixtureCAVI_StudentTIndep(Y_g, T=8, s1=1.0, s2=0.3, G0=G0_g, use_hyperprior=True, n_inner=1, df=6.0, init="kmeans", random_state=0)),
        ("Categorical", lambda: DPMixtureCAVI_Categorical(Y_oh, T=6, s1=1.0, s2=0.3, cat_sizes=cat_sizes, a_dir0=1.0, init="random", random_state=0)),
        ("Multinomial", lambda: DPMixtureCAVI_Multinomial(Y_mult, T=6, s1=1.0, s2=0.3, a_dir0=0.5, include_log_h=True, init="random", random_state=0)),
        ("vMF", lambda: DPMixtureCAVI_vMF(X_vmf, T=6, s1=1.0, s2=0.3, kappa=10.0, kappa0=0.0, init="random", random_state=0)),
    ]
    for name, ctor in fams:
        m = ctor()
        m.fit(max_iter=20, tol=None, n_restarts=1, elbo_every=1, verbose=False)
        elbos = np.array([x[1] for x in m.elbo_history], dtype=float)
        min_diff = float(np.min(np.diff(elbos)))
        assert np.all(np.isfinite(elbos)), f"Non-finite ELBO for DP-CAVI {name}"
        assert min_diff >= -1e-7, f"DP-CAVI {name} decreased: min_diff={min_diff:.3e}"
        print(f"  [Self-test] DP-CAVI {name:<14} min_dELBO={min_diff:+.3e} final={elbos[-1]:.4f}")

    # 2. DP-CAVI vs DP-SVI (B=N, rho=1) exact parity
    Y_h8, _, _, _, _ = generate_hetero8(N=200, p=4, spacing=5.5, seed=12345)
    G0_h8 = build_indep_G0(Y_h8, 20.0)
    m_cavi = DPMixtureCAVI_GaussianIndep(
        Y_h8, T=15, s1=1.0, s2=0.3, G0=G0_h8, use_hyperprior=True, n_inner=1, init="kmeans", random_state=42
    ).fit(max_iter=25, tol=None, n_restarts=1, elbo_every=1)
    m_svi = DPMixtureSVI_GaussianIndep(
        Y_h8, T=15, s1=1.0, s2=0.3, G0=G0_h8, use_hyperprior=True, n_inner=1, init="kmeans", random_state=42
    ).fit(
        n_iter=25,
        batch_size=len(Y_h8),
        tau0=0.0,
        kappa0=0.0,
        n_restarts=1,
        batch_order=[np.arange(len(Y_h8)) for _ in range(25)],
    )
    L_c = float(m_cavi.elbo()[0])
    L_s = float(m_svi.elbo()[0])
    assert abs(L_c - L_s) < 1e-10, f"DP-CAVI vs DP-SVI mismatch: {abs(L_c - L_s):.3e}"
    print(f"  [Self-test] DP-CAVI vs DP-SVI(B=N,rho=1) diff={abs(L_c - L_s):.3e}")

    # 3. ELBO decomposition parity across DP, MFM, sMFM (shared atom/hyperprior state)
    m_smfm = CAVI_TiedMFM_GaussianIndep(
        Y_h8, T=15, G0=G0_h8, use_hyperprior=True, n_inner=1, init="kmeans", random_state=42, **MFM_PRIOR
    ).fit(max_iter=15, tol=1e-6, n_restarts=1, qk_warmup=0)
    m_mfm = CAVI_MFM_GaussianIndep(
        Y_h8, T=15, keep_r_tol=0.0, G0=G0_h8, use_hyperprior=True, n_inner=1, init="kmeans", random_state=42, **MFM_PRIOR
    )
    m_dp = DPMixtureCAVI_GaussianIndep(
        Y_h8, T=15, s1=1.0, s2=0.3, G0=G0_h8, use_hyperprior=True, n_inner=1, init="kmeans", random_state=42
    )
    for dst in (m_mfm, m_dp):
        for name in m_smfm._atom_params:
            setattr(dst, name, getattr(m_smfm, name).copy())
        for name in m_smfm._hyper_params:
            v = getattr(m_smfm, name)
            setattr(dst, name, v.copy() if isinstance(v, np.ndarray) else v)
        dst._invalidate_atoms()
    kl_a_smfm = float(m_smfm._kl_atoms().sum())
    kl_a_mfm = float(m_mfm._kl_atoms().sum())
    kl_a_dp = float(m_dp._kl_atoms().sum())
    kl_h_smfm = float(m_smfm._kl_hyperprior())
    kl_h_mfm = float(m_mfm._kl_hyperprior())
    kl_h_dp = float(m_dp._kl_hyperprior())
    E_smfm = m_smfm._expected_log_lik(Y_h8)
    E_mfm = m_mfm._expected_log_lik(Y_h8)
    E_dp = m_dp._expected_log_lik(Y_h8)
    assert max(abs(kl_a_smfm - kl_a_dp), abs(kl_a_smfm - kl_a_mfm)) < 1e-10
    assert max(abs(kl_h_smfm - kl_h_dp), abs(kl_h_smfm - kl_h_mfm)) < 1e-10
    assert max(np.max(np.abs(E_smfm - E_dp)), np.max(np.abs(E_smfm - E_mfm))) < 1e-10
    # Verify DPWeightsUniformStick gives exact uniform E[log pi_k]
    m_us = DPCAVI_Gauss_UStick(Y_h8, T=15, s1=1.0, s2=0.3, G0=G0_h8, use_hyperprior=True, n_inner=1, init="kmeans", random_state=42)
    m_us._init_weights_prior()
    e_lp = m_us._E_log_weights()
    spread = float(np.max(e_lp) - np.min(e_lp))
    assert spread < 1e-12, f"UniformStick E[log pi_k] not uniform: spread={spread:.3e}"
    print(f"  [Self-test] ELBO atom/hyper/lik parity OK; UniformStick E[log pi] spread={spread:.3e}")


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def _warmstart_dp_from_smfm(dp_model, smfm_model) -> tuple[np.ndarray, float]:
    """Copy converged sMFM atoms/hyperparams into DP, sorted descending by marginal count."""
    Nk = dp_model.N * np.asarray(smfm_model.mixture_weights(), dtype=float)
    order = np.argsort(-Nk, kind="stable")
    for name in smfm_model._atom_params:
        setattr(dp_model, name, np.copy(getattr(smfm_model, name)[order]))
    for name in smfm_model._hyper_params:
        v = getattr(smfm_model, name)
        setattr(dp_model, name, v.copy() if isinstance(v, np.ndarray) else v)
    dp_model._invalidate_atoms()
    Nk_sorted = np.maximum(Nk[order], 0.0)
    dp_model.s1_hat = float(smfm_model.a_eta_hat)
    dp_model.s2_hat = float(smfm_model.b_eta_hat)
    dp_model.gamma1_hat, dp_model.gamma2_hat = dp_model._stick_params(Nk_sorted)
    dp_model._update_q_alpha()
    dp_model.r = None
    dp_model.elbo_history = []
    return Nk_sorted, float(dp_model.s1_hat / dp_model.s2_hat)


def _eval_ekp_train(model, kind: str, Y_eval: np.ndarray) -> float:
    if kind == "MFM":
        return float(model._local(model._expected_log_lik(Y_eval), want_kplus=True)["E_K_plus"])
    lr = model._log_rho(Y_eval)
    lse = np.logaddexp.reduce(lr, axis=1, keepdims=True)
    r = np.exp(lr - lse)
    log_empty = np.sum(np.log1p(-np.minimum(r, 1.0 - 1e-16)), axis=0)
    return float(np.sum(-np.expm1(log_empty)))


def _run_cavi_dp_tracked(builder, n_restarts, max_iter, tol, base_seed):
    t0 = time.perf_counter()
    best_L = -np.inf
    best_model = None
    best_traj = None
    init_L_best = float("nan")
    init_kp_best = float("nan")

    for r in range(n_restarts):
        seed_r = base_seed + 1000 * r
        m = builder(seed_r)
        L0, kp0 = m.elbo()
        traj = [(0, float(L0), float(kp0))]
        prev_L = float(L0)
        for it in range(1, max_iter + 1):
            m._cavi_iteration(damping=1.0, do_sort=False)
            L, kp = m.elbo()
            traj.append((it, float(L), float(kp)))
            if tol is not None and it >= 2 and abs(L - prev_L) < tol * max(1.0, abs(prev_L)):
                break
            prev_L = float(L)
        m._compute_full_responsibilities()
        L_final = traj[-1][1]
        if best_model is None or L_final > best_L:
            best_L = L_final
            best_model = m
            best_traj = traj
            init_L_best = float(L0)
            init_kp_best = float(kp0)
        else:
            del m

    return best_model, init_L_best, init_kp_best, best_traj, time.perf_counter() - t0


def _run_cavi_dp_warm(dp_model, max_iter, tol):
    t0 = time.perf_counter()
    L0, kp0 = dp_model.elbo()
    traj = [(0, float(L0), float(kp0))]
    prev_L = float(L0)
    for it in range(1, max_iter + 1):
        dp_model._cavi_iteration(damping=1.0, do_sort=False)
        L, kp = dp_model.elbo()
        traj.append((it, float(L), float(kp)))
        if tol is not None and it >= 2 and abs(L - prev_L) < tol * max(1.0, abs(prev_L)):
            break
        prev_L = float(L)
    dp_model._compute_full_responsibilities()
    return dp_model, float(L0), float(kp0), traj, time.perf_counter() - t0


def _run_svi_dp_tracked(builder, n_restarts, n_iter, batch_size, tau0, kappa0, elbo_idx, traj_every, base_seed):
    t0 = time.perf_counter()
    best_L = -np.inf
    best_model = None
    best_traj = None
    init_L_best = float("nan")
    init_kp_best = float("nan")

    for r in range(n_restarts):
        seed_r = base_seed + 1000 * r
        rng = np.random.default_rng(seed_r)
        m = builder(seed_r)
        B = min(int(batch_size), m.N)
        L0, kp0 = m.elbo(elbo_idx)
        traj = [(0, float(L0), float(kp0))]
        for it in range(1, n_iter + 1):
            rho = (tau0 + it) ** (-kappa0)
            idx = rng.choice(m.N, size=B, replace=False)
            m._svi_iteration(idx, rho, do_sort=False)
            if (it % traj_every == 0) or it == n_iter:
                L, kp = m.elbo(elbo_idx)
                traj.append((it, float(L), float(kp)))
        L_final = traj[-1][1]
        if best_model is None or L_final > best_L:
            best_L = L_final
            best_model = m
            best_traj = traj
            init_L_best = float(L0)
            init_kp_best = float(kp0)
        else:
            del m

    best_model._compute_full_responsibilities()
    return best_model, init_L_best, init_kp_best, best_traj, time.perf_counter() - t0


def _run_svi_dp_warm(dp_model, n_iter, batch_size, tau0, kappa0, elbo_idx, traj_every, seed):
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    B = min(int(batch_size), dp_model.N)
    L0, kp0 = dp_model.elbo(elbo_idx)
    traj = [(0, float(L0), float(kp0))]
    for it in range(1, n_iter + 1):
        rho = (tau0 + it) ** (-kappa0)
        idx = rng.choice(dp_model.N, size=B, replace=False)
        dp_model._svi_iteration(idx, rho, do_sort=False)
        if (it % traj_every == 0) or it == n_iter:
            L, kp = dp_model.elbo(elbo_idx)
            traj.append((it, float(L), float(kp)))
    dp_model._compute_full_responsibilities()
    return dp_model, float(L0), float(kp0), traj, time.perf_counter() - t0


# ---------------------------------------------------------------------
# Benchmark workers
# ---------------------------------------------------------------------
def _cavi_worker(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    bench, tr = args_tuple
    inf_seed = 42 + tr

    if bench == "Hetero8":
        Y, z_eval, _, _, _ = generate_hetero8(N=500, p=4, spacing=5.5, seed=12345 + 100 * tr)
        Y_eval = Y
        G0 = build_indep_G0(Y, 20.0)
        T, K_true, n_restarts, max_iter, tol = 25, 8, 5, 500, 1e-6
        init = "kmeans"
        smfm = CAVI_TiedMFM_GaussianIndep(
            Y, T=T, G0=G0, use_hyperprior=True, n_inner=1, init=init, sort_atoms=True, random_state=inf_seed, **MFM_PRIOR
        )
        t_s0 = time.perf_counter()
        smfm.fit(max_iter=max_iter, tol=tol, tol_mode="abs", n_restarts=n_restarts, qk_warmup=0, sort_until=25, verbose=False)
        t_smfm = time.perf_counter() - t_s0
        cls_map = {
            "default": DPMixtureCAVI_GaussianIndep,
            "warm_smfm": DPMixtureCAVI_GaussianIndep,
            "uniform_r0": DPCAVI_Gauss_UR0,
            "uniform_stick": DPCAVI_Gauss_UStick,
        }
        extra_kw = dict(T=T, s1=1.0, s2=0.3, G0=G0, use_hyperprior=True, n_inner=1, init=init)
    elif bench == "Soil":
        Y, z_eval, _, _ = load_soil_split("std")
        Y_eval = Y
        G0 = build_indep_G0(Y, 6.0)
        T, K_true, n_restarts, max_iter, tol = 20, 6, 15, 400, 1e-5
        init = "random"
        smfm = CAVI_TiedMFM_StudentTIndep(
            Y, T=T, G0=G0, use_hyperprior=True, n_inner=1, df=6.0, init=init, sort_atoms=True, random_state=inf_seed, **MFM_PRIOR
        )
        t_s0 = time.perf_counter()
        smfm.fit(max_iter=max_iter, tol=tol, tol_mode="abs", n_restarts=n_restarts, qk_warmup=0, sort_until=25, verbose=False)
        t_smfm = time.perf_counter() - t_s0
        cls_map = {
            "default": DPMixtureCAVI_StudentTIndep,
            "warm_smfm": DPMixtureCAVI_StudentTIndep,
            "uniform_r0": DPCAVI_StT_UR0,
            "uniform_stick": DPCAVI_StT_UStick,
        }
        extra_kw = dict(T=T, s1=1.0, s2=0.3, G0=G0, use_hyperprior=True, n_inner=1, df=6.0, init=init)
    else:
        raise ValueError(bench)

    smfm_ELBO, smfm_kp = smfm.compute_elbo()
    smfm_z = smfm.assign(Y_eval)
    smfm_ari = float(adjusted_rand_score(z_eval, smfm_z))
    smfm_ami = float(adjusted_mutual_info_score(z_eval, smfm_z))
    smfm_alpha = float(smfm.a_eta_hat / smfm.b_eta_hat)

    rows = [
        dict(
            benchmark=bench,
            trial=tr + 1,
            seed=inf_seed,
            condition="sMFM_ref",
            K_true=K_true,
            sMFM_ELBO=float(smfm_ELBO),
            init_ELBO=float("nan"),
            final_ELBO=float(smfm_ELBO),
            dELBO_vs_sMFM=0.0,
            init_E_K_plus=float("nan"),
            final_E_K_plus=float(smfm_kp),
            ARI=smfm_ari,
            AMI=smfm_ami,
            final_E_alpha=smfm_alpha,
            n_iters=int(smfm.elbo_history[-1][0]) if smfm.elbo_history else -1,
            wall_s=float(t_smfm),
        )
    ]
    trajs = {}

    for cond in ("default", "warm_smfm", "uniform_r0", "uniform_stick"):
        cls = cls_map[cond]
        if cond == "warm_smfm":
            m_dp = cls(Y, random_state=inf_seed, **extra_kw)
            _warmstart_dp_from_smfm(m_dp, smfm)
            m_dp, L0, kp0, traj, dt = _run_cavi_dp_warm(m_dp, max_iter=max_iter, tol=tol)
        else:
            m_dp, L0, kp0, traj, dt = _run_cavi_dp_tracked(
                lambda s, _c=cls: _c(Y, random_state=s, **extra_kw),
                n_restarts=n_restarts,
                max_iter=max_iter,
                tol=tol,
                base_seed=inf_seed,
            )
        Lf, kpf = m_dp.elbo()
        z_hat = m_dp.assign(Y_eval)
        rows.append(
            dict(
                benchmark=bench,
                trial=tr + 1,
                seed=inf_seed,
                condition=cond,
                K_true=K_true,
                sMFM_ELBO=float(smfm_ELBO),
                init_ELBO=float(L0),
                final_ELBO=float(Lf),
                dELBO_vs_sMFM=float(Lf - smfm_ELBO),
                init_E_K_plus=float(kp0),
                final_E_K_plus=float(kpf),
                ARI=float(adjusted_rand_score(z_eval, z_hat)),
                AMI=float(adjusted_mutual_info_score(z_eval, z_hat)),
                final_E_alpha=float(m_dp.s1_hat / m_dp.s2_hat),
                n_iters=int(traj[-1][0]),
                wall_s=float(dt),
            )
        )
        trajs[f"{bench}_t{tr+1}_{cond}"] = traj
        del m_dp
        gc.collect()

    del smfm
    gc.collect()
    return rows, trajs


def _svi_worker(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    bench, seed, trial_idx = args_tuple

    if bench == "Pendigits":
        X_all, y_all = load_pendigits(None)
        rng = np.random.default_rng(seed)
        held_idx = np.concatenate([rng.permutation(np.where(y_all == c)[0])[:150] for c in range(10)])
        mask = np.ones(len(y_all), bool)
        mask[held_idx] = False
        Y_tr, Y_eval, z_eval = X_all[mask], X_all[held_idx], y_all[held_idx]
        mu = Y_tr.mean(axis=0)
        sd = np.where(Y_tr.std(axis=0) > 0, Y_tr.std(axis=0), 1.0)
        Y_tr = (Y_tr - mu) / sd
        Y_eval = (Y_eval - mu) / sd
        pca = PCA(n_components=10, random_state=seed)
        Y_tr = pca.fit_transform(Y_tr)
        Y_eval = pca.transform(Y_eval)
        G0 = _indep_G0(Y_tr, 20.0)
        T, K_true = 35, 10
        batch_size, n_iter, n_restarts, tau0, kappa0 = 256, 300, 20, 2.0, 0.55
        elbo_idx = None
        traj_every = 10
        extra_kw = dict(T=T, s1=1.0, s2=0.3, G0=G0, use_hyperprior=True, init="random", init_size=None)
        t_s0 = time.perf_counter()
        smfm = TiedMFM_GaussianIndep(
            Y_tr, T=T, G0=G0, use_hyperprior=True, init="random", init_size=None,
            sort_atoms=True, random_state=seed, **MFM_PRIOR,
        ).fit(n_iter=n_iter, batch_size=batch_size, tau0=tau0, kappa0=kappa0,
              elbo_every=0, elbo_size=None, n_restarts=n_restarts, qk_warmup=3, sort_until=25, verbose=False)
        t_smfm = time.perf_counter() - t_s0
        cls_map = {
            "default": DPMixtureSVI_GaussianIndep,
            "warm_smfm": DPMixtureSVI_GaussianIndep,
            "uniform_r0": DPSVI_Gauss_UR0,
            "uniform_stick": DPSVI_Gauss_UStick,
        }
    elif bench == "CIFAR-10":
        d = np.load(DATA_DIR / "cifar_dinov2" / "cifar10_dinov2_cls.npz", allow_pickle=False)
        X_tr, X_te, y_te = d["X_tr"], d["X_te"], d["y_te"]
        d.close()
        Y_tr, Y_eval = _preprocess_cifar_vmf(X_tr, X_te, "center")
        z_eval = y_te
        T, K_true = 40, 10
        batch_size, n_iter, n_restarts, tau0, kappa0 = 1024, 150, 20, 2.0, 0.55
        elbo_idx = np.random.default_rng(12345).choice(len(Y_tr), size=10000, replace=False)
        traj_every = 10
        extra_kw = dict(T=T, s1=1.0, s2=0.3, init="random", init_size=4000,
                        kappa=12.0, learn_shared_kappa=False, normalize_input=True)
        t_s0 = time.perf_counter()
        smfm = TiedMFM_vMF(
            Y_tr, T=T, init="random", init_size=4000, kappa=12.0, learn_shared_kappa=False,
            normalize_input=True, sort_atoms=True, random_state=seed, **MFM_PRIOR,
        ).fit(n_iter=n_iter, batch_size=batch_size, tau0=tau0, kappa0=kappa0,
              elbo_every=0, elbo_size=10000, n_restarts=n_restarts, qk_warmup=3, sort_until=25, verbose=False)
        t_smfm = time.perf_counter() - t_s0
        cls_map = {
            "default": DPMixtureSVI_vMF,
            "warm_smfm": DPMixtureSVI_vMF,
            "uniform_r0": DPSVI_vMF_UR0,
            "uniform_stick": DPSVI_vMF_UStick,
        }
    else:
        raise ValueError(bench)

    # Consistent ELBO on exact same elbo_idx
    smfm_ELBO = float(smfm.compute_elbo(elbo_idx)[0])
    smfm_kp = _eval_ekp_train(smfm, "MFM", Y_eval)
    smfm_z = smfm.assign(Y_eval)
    smfm_ari = float(adjusted_rand_score(z_eval, smfm_z))
    smfm_ami = float(adjusted_mutual_info_score(z_eval, smfm_z))
    smfm_alpha = float(smfm.a_eta_hat / smfm.b_eta_hat)

    rows = [
        dict(
            benchmark=bench,
            trial=trial_idx,
            seed=seed,
            condition="sMFM_ref",
            K_true=K_true,
            sMFM_ELBO=smfm_ELBO,
            init_ELBO=float("nan"),
            final_ELBO=smfm_ELBO,
            dELBO_vs_sMFM=0.0,
            init_E_K_plus=float("nan"),
            final_E_K_plus=smfm_kp,
            ARI=smfm_ari,
            AMI=smfm_ami,
            final_E_alpha=smfm_alpha,
            n_iters=n_iter,
            wall_s=float(t_smfm),
        )
    ]
    trajs = {}

    for cond in ("default", "warm_smfm", "uniform_r0", "uniform_stick"):
        cls = cls_map[cond]
        if cond == "warm_smfm":
            m_dp = cls(Y_tr, random_state=seed, **extra_kw)
            _warmstart_dp_from_smfm(m_dp, smfm)
            m_dp, L0, kp0, traj, dt = _run_svi_dp_warm(
                m_dp, n_iter=n_iter, batch_size=batch_size, tau0=tau0, kappa0=kappa0,
                elbo_idx=elbo_idx, traj_every=5, seed=seed,
            )
        else:
            m_dp, L0, kp0, traj, dt = _run_svi_dp_tracked(
                lambda s, _c=cls: _c(Y_tr, random_state=s, **extra_kw),
                n_restarts=n_restarts, n_iter=n_iter, batch_size=batch_size,
                tau0=tau0, kappa0=kappa0, elbo_idx=elbo_idx, traj_every=traj_every, base_seed=seed,
            )
        Lf = float(m_dp.elbo(elbo_idx)[0])
        kpf = _eval_ekp_train(m_dp, "DP", Y_eval)
        z_hat = m_dp.assign(Y_eval)
        rows.append(
            dict(
                benchmark=bench,
                trial=trial_idx,
                seed=seed,
                condition=cond,
                K_true=K_true,
                sMFM_ELBO=smfm_ELBO,
                init_ELBO=float(L0),
                final_ELBO=Lf,
                dELBO_vs_sMFM=float(Lf - smfm_ELBO),
                init_E_K_plus=float(kp0),
                final_E_K_plus=kpf,
                ARI=float(adjusted_rand_score(z_eval, z_hat)),
                AMI=float(adjusted_mutual_info_score(z_eval, z_hat)),
                final_E_alpha=float(m_dp.s1_hat / m_dp.s2_hat),
                n_iters=n_iter,
                wall_s=float(dt),
            )
        )
        trajs[f"{bench}_t{trial_idx}_{cond}"] = traj
        del m_dp
        gc.collect()

    del smfm
    gc.collect()
    return rows, trajs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmarks", nargs="+", choices=["hetero8", "soil", "pendigits", "cifar10"],
                    default=["hetero8", "soil", "pendigits", "cifar10"])
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--skip-selftest", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    if not args.skip_selftest:
        print("[DP-Warmstart] Running built-in self-tests...", flush=True)
        run_self_tests()
        print("[DP-Warmstart] All self-tests PASSED.\n", flush=True)

    all_rows: list[dict] = []
    all_trajs: dict = {}

    cavi_tasks = []
    if "hetero8" in args.benchmarks:
        cavi_tasks.extend([("Hetero8", tr) for tr in range(args.n_seeds)])
    if "soil" in args.benchmarks:
        cavi_tasks.extend([("Soil", tr) for tr in range(args.n_seeds)])
    if cavi_tasks:
        print(f"[DP-Warmstart] Running {len(cavi_tasks)} CAVI tasks (workers={args.workers})...", flush=True)
        with ProcessPoolExecutor(max_workers=min(args.workers, len(cavi_tasks))) as ex:
            futs = [ex.submit(_cavi_worker, t) for t in cavi_tasks]
            for fut in as_completed(futs):
                rows, trajs = fut.result()
                all_rows.extend(rows)
                all_trajs.update(trajs)
                b, tr = rows[0]["benchmark"], rows[0]["trial"]
                msg = " | ".join(f"{r['condition']}: K+={r['final_E_K_plus']:.2f} ELBO={r['final_ELBO']:.1f} ARI={r['ARI']:.3f}" for r in rows)
                print(f"  [{b} t{tr}] {msg}", flush=True)

    svi_tasks = []
    if "pendigits" in args.benchmarks:
        svi_tasks.extend([("Pendigits", s, s + 1) for s in range(args.n_seeds)])
    if "cifar10" in args.benchmarks:
        svi_tasks.extend([("CIFAR-10", 42 + s, s + 1) for s in range(args.n_seeds)])
    if svi_tasks:
        print(f"[DP-Warmstart] Running {len(svi_tasks)} SVI tasks (workers={args.workers})...", flush=True)
        with ProcessPoolExecutor(max_workers=min(args.workers, len(svi_tasks))) as ex:
            futs = [ex.submit(_svi_worker, t) for t in svi_tasks]
            for fut in as_completed(futs):
                rows, trajs = fut.result()
                all_rows.extend(rows)
                all_trajs.update(trajs)
                b, tr = rows[0]["benchmark"], rows[0]["trial"]
                msg = " | ".join(f"{r['condition']}: K+={r['final_E_K_plus']:.2f} ELBO={r['final_ELBO']:.1f} ARI={r['ARI']:.3f}" for r in rows)
                print(f"  [{b} t{tr}] {msg}", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_DIR / "raw_rows.csv", index=False, float_format="%.6f")

    sum_rows = []
    for (bname, cond), grp in df.groupby(["benchmark", "condition"], sort=False):
        sum_rows.append(
            dict(
                benchmark=bname,
                condition=cond,
                n_runs=int(len(grp)),
                K_true=int(grp["K_true"].iloc[0]),
                init_ELBO=float(grp["init_ELBO"].mean()),
                final_ELBO=float(grp["final_ELBO"].mean()),
                final_ELBO_sd=float(grp["final_ELBO"].std(ddof=0)),
                dELBO_vs_sMFM=float(grp["dELBO_vs_sMFM"].mean()),
                init_E_K_plus=float(grp["init_E_K_plus"].mean()),
                final_E_K_plus=float(grp["final_E_K_plus"].mean()),
                final_E_K_plus_sd=float(grp["final_E_K_plus"].std(ddof=0)),
                ARI=float(grp["ARI"].mean()),
                ARI_sd=float(grp["ARI"].std(ddof=0)),
                AMI=float(grp["AMI"].mean()),
                final_E_alpha=float(grp["final_E_alpha"].mean()),
                wall_s=float(grp["wall_s"].mean()),
            )
        )
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(OUT_DIR / "summary.csv", index=False, float_format="%.6f")
    (OUT_DIR / "trajectories.json").write_text(json.dumps(all_trajs), encoding="utf-8")

    print("\n" + "=" * 125)
    print("DP-VI WARM-START & UNIFORM-INIT DIAGNOSTIC SUMMARY")
    print("=" * 125)
    for _, r in df_sum.iterrows():
        print(
            f"{r['benchmark']:<10} | {r['condition']:<13} | "
            f"initK+={r['init_E_K_plus']:5.2f} -> K+={r['final_E_K_plus']:5.2f}±{r['final_E_K_plus_sd']:.2f} | "
            f"ARI={r['ARI']:.3f}±{r['ARI_sd']:.3f} AMI={r['AMI']:.3f} | "
            f"ELBO={r['final_ELBO']:12.2f} (d={r['dELBO_vs_sMFM']:+9.1f}) | "
            f"alpha={r['final_E_alpha']:5.2f} | t={r['wall_s']:5.1f}s"
        )
    print(f"\nSaved to {OUT_DIR} (total {time.perf_counter() - t_start:.1f}s)")


if __name__ == "__main__":
    main()
