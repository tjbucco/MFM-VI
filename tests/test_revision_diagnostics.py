"""Regression unit tests for ICML 2027 revision diagnostics."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from dynmfm_vi.baselines import DPMixtureCAVI_GaussianIndep, DPMixtureSVI_GaussianIndep
from dynmfm_vi.families.categorical import encode_categorical_onehot
from dynmfm_vi.mfm import (
    CAVI_MFM_GaussianIndep,
    CAVI_MFM_StudentTIndep,
    FixedDynCAVI_Categorical,
    FixedDynCAVI_Gaussian,
    FixedDynCAVI_GaussianIndep,
    FixedDynCAVI_StudentTIndep,
    FixedDynSVI_GaussianIndep,
    FixedDynSVI_Multinomial,
    FixedDynSVI_vMF,
    SVI_MFM_GaussianIndep,
)
from dynmfm_vi.tied_mfm import CAVI_TiedMFM_GaussianIndep, CAVI_TiedMFM_StudentTIndep
from experiments.common import (
    build_indep_G0,
    extract_active_categorical_profiles,
    extract_cavi_params,
    fit_fmelbo_dyn_cavi,
    generate_hetero8,
    kplus,
)
from experiments.svi.run_benchmarks import _run_fmelbo_dyn_svi

MFM_PRIOR = dict(a0=1.0, b0=0.3, alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0)


def test_dp_uniform_stick_init():
    Y, _, _, _, _ = generate_hetero8(N=200, p=4, spacing=5.5, seed=12345)
    G0 = build_indep_G0(Y, 20.0)
    m = DPMixtureCAVI_GaussianIndep(
        Y, T=15, s1=1.0, s2=0.3, G0=G0, use_hyperprior=True, n_inner=1, init="kmeans", random_state=42
    )
    m._init_weights_prior()
    e_lp = m._E_log_weights()
    assert float(np.ptp(e_lp)) < 1e-12, f"Expected uniform E[log pi_k], got spread={np.ptp(e_lp)}"


def test_dp_cavi_monotonic_and_svi_parity():
    Y, _, _, _, _ = generate_hetero8(N=200, p=4, spacing=5.5, seed=12345)
    G0 = build_indep_G0(Y, 20.0)
    m_cavi = DPMixtureCAVI_GaussianIndep(
        Y, T=15, s1=1.0, s2=0.3, G0=G0, use_hyperprior=True, n_inner=1, init="kmeans", random_state=42
    ).fit(max_iter=20, tol=None, n_restarts=1, elbo_every=1)
    elbos = np.array([x[1] for x in m_cavi.elbo_history], dtype=float)
    assert np.min(np.diff(elbos)) >= -1e-7, f"DP-CAVI decreased: {np.min(np.diff(elbos))}"

    m_svi = DPMixtureSVI_GaussianIndep(
        Y, T=15, s1=1.0, s2=0.3, G0=G0, use_hyperprior=True, n_inner=1, init="kmeans", random_state=42
    ).fit(
        n_iter=20, batch_size=len(Y), tau0=0.0, kappa0=0.0, n_restarts=1,
        batch_order=[np.arange(len(Y)) for _ in range(20)],
    )
    assert abs(float(m_cavi.elbo()[0]) - float(m_svi.elbo()[0])) < 1e-10


def test_studentt_elbo_parity():
    rng = np.random.default_rng(7)
    Y = np.vstack([rng.normal(0.0, 1.0, (60, 4)), rng.normal(3.5, 1.0, (60, 4))])
    G0 = build_indep_G0(Y, 6.0)
    kw = dict(T=8, G0=G0, use_hyperprior=True, n_inner=1, df=6.0, init="random", random_state=42, **MFM_PRIOR)
    m_tied = CAVI_TiedMFM_StudentTIndep(Y, **kw).fit(max_iter=15, tol=1e-6, n_restarts=1, qk_warmup=0)
    m_untied = CAVI_MFM_StudentTIndep(Y, keep_r_tol=0.0, **kw)
    for name in m_tied._atom_params:
        setattr(m_untied, name, np.copy(getattr(m_tied, name)))
    for name in m_tied._hyper_params:
        v = getattr(m_tied, name)
        setattr(m_untied, name, v.copy() if isinstance(v, np.ndarray) else v)
    m_untied.pi = m_tied.pi.copy()
    m_untied.log_pi = m_tied.log_pi.copy()
    m_untied.active = m_tied.active.copy()
    m_untied.a_eta_hat = float(m_tied.a_eta_hat)
    m_untied.b_eta_hat = float(m_tied.b_eta_hat)
    m_untied.alpha_bar = float(m_tied.alpha_bar)
    m_untied.alpha_hat = [m_tied.a[:k].copy() for k in range(1, m_tied.T + 1)]
    m_untied._invalidate_atoms()
    assert abs(float(m_tied.compute_elbo()[0]) - float(m_untied.compute_elbo()[0])) < 1e-10


def test_fmelbo_dyn_consistency():
    Y, _, _, _, _ = generate_hetero8(N=120, p=4, spacing=5.5, seed=99)
    G0 = build_indep_G0(Y, 20.0)
    kw = dict(G0=G0, use_hyperprior=True, n_inner=1, init="kmeans", random_state=42)
    m1 = FixedDynCAVI_GaussianIndep(Y, T=1, sort_atoms=False, keep_r_tol=0.0, **MFM_PRIOR, **kw)
    m1.fit(max_iter=15, tol=1e-6, n_restarts=1, qk_warmup=0, sort_until=0)
    assert np.isfinite(m1.compute_elbo()[0]) and abs(float(m1._gamma_kl())) < 1e-12

    m4 = FixedDynCAVI_GaussianIndep(Y, T=4, sort_atoms=False, keep_r_tol=0.0, **MFM_PRIOR, **kw)
    m4.fit(max_iter=20, tol=None, n_restarts=1, qk_warmup=0, sort_until=0, elbo_every=1)
    h4 = np.array([x[1] for x in m4.elbo_history], dtype=float)
    assert np.min(np.diff(h4)) >= -1e-7

    m_ref = CAVI_MFM_GaussianIndep(Y, T=4, sort_atoms=False, keep_r_tol=0.0, **MFM_PRIOR, **kw)
    m_ref.log_pT_K = np.array([-np.inf, -np.inf, -np.inf, 0.0])
    m_ref.active = np.array([False, False, False, True])
    m_ref.log_pi = np.array([-np.inf, -np.inf, -np.inf, 0.0])
    m_ref.pi = np.array([0.0, 0.0, 0.0, 1.0])
    m_ref.a_eta_hat, m_ref.b_eta_hat = m_ref.a0, m_ref.b0
    m_ref.alpha_bar = m_ref.a_eta_hat / m_ref.b_eta_hat
    m_ref._update_q_alpha_eta()
    m_ref._cavi_cache = None
    m_ref.fit(max_iter=20, tol=None, n_restarts=1, qk_warmup=0, sort_until=0)
    assert abs(float(m_ref.compute_elbo()[0]) - float(m4.compute_elbo()[0])) < 1e-10


def test_fmelbo_dyn_svi_parity():
    Y, _, _, _, _ = generate_hetero8(N=120, p=4, spacing=5.5, seed=101)
    G0 = build_indep_G0(Y, 20.0)
    kw = dict(G0=G0, use_hyperprior=True, init="kmeans", init_size=None, random_state=42)
    rng = np.random.default_rng(7)
    batches = [rng.choice(len(Y), size=40, replace=False) for _ in range(15)]

    m1 = FixedDynSVI_GaussianIndep(Y, T=1, **MFM_PRIOR, **kw)
    m1.fit(n_iter=10, batch_size=40, tau0=2.0, kappa0=0.55, n_restarts=1, batch_order=batches[:10])
    L1, kp1 = m1.compute_elbo(None)
    assert np.isfinite(L1) and np.isfinite(kp1) and abs(float(m1._gamma_kl())) < 1e-12

    m4 = FixedDynSVI_GaussianIndep(Y, T=4, **MFM_PRIOR, **kw)
    m4.fit(n_iter=15, batch_size=40, tau0=2.0, kappa0=0.55, n_restarts=1, batch_order=batches)

    m_ref = SVI_MFM_GaussianIndep(Y, T=4, sort_atoms=False, keep_r_tol=0.0, **MFM_PRIOR, **kw)
    m_ref.log_pT_K = np.array([-np.inf, -np.inf, -np.inf, 0.0])
    m_ref.active = np.array([False, False, False, True])
    m_ref.log_pi = np.array([-np.inf, -np.inf, -np.inf, 0.0])
    m_ref.pi = np.array([0.0, 0.0, 0.0, 1.0])
    m_ref.a_eta_hat, m_ref.b_eta_hat = m_ref.a0, m_ref.b0
    m_ref.alpha_bar = m_ref.a_eta_hat / m_ref.b_eta_hat
    m_ref._update_q_alpha_eta()
    m_ref._cavi_cache = None
    m_ref.fit(
        n_iter=15, batch_size=40, tau0=2.0, kappa0=0.55, n_restarts=1,
        qk_warmup=0, sort_until=0, batch_order=batches,
    )
    L_fix = float(m4.compute_elbo(None)[0])
    L_ref = float(m_ref.compute_elbo(None)[0])
    assert abs(L_ref - L_fix) < 1e-10, f"FixedDynSVI parity mismatch: {abs(L_ref - L_fix):.3e}"


def test_fmelbo_dyn_families_smoke():
    rng = np.random.default_rng(123)
    Y_g = np.vstack([rng.normal(0.0, 0.5, (40, 3)), rng.normal(3.5, 0.5, (40, 3))])
    G0 = build_indep_G0(Y_g, 15.0)
    Y_int = rng.integers(1, 4, size=(50, 3))
    Y_oh, cat_sizes = encode_categorical_onehot(Y_int, cat_sizes=(3, 3, 3))
    Y_mult_dense = rng.poisson(3.0, size=(60, 10)).astype(float) + 1.0
    Y_mult_csr = sp.csr_matrix(Y_mult_dense)
    X_vmf = rng.normal(size=(60, 8))
    X_vmf /= np.linalg.norm(X_vmf, axis=1, keepdims=True)
    y_dummy = np.zeros(len(Y_g), dtype=int)
    y_dummy[40:] = 1

    for k0 in (1, 3):
        # NIW Gaussian CAVI
        m_niw = FixedDynCAVI_Gaussian(
            Y_g, T=k0, beta0=0.1, nu0=5.0, m0=Y_g.mean(axis=0), B0=np.eye(3),
            init="kmeans", random_state=0, **MFM_PRIOR,
        ).fit(max_iter=5, tol=1e-6, n_restarts=1)
        assert np.isfinite(m_niw.compute_elbo()[0])
        assert m_niw.assign(Y_g).shape == (80,)
        assert np.isfinite(m_niw.predictive_log_lik(Y_g))
        ps = m_niw.posterior_summaries(n_samples=100, seed=0)
        assert np.isfinite(ps["E_K_plus"])
        mu, cov, eta = extract_cavi_params(m_niw)
        assert mu.shape[1] == 3 and cov.shape[1:] == (3, 3) and abs(eta.sum() - 1.0) < 1e-6

        # Student-t Indep CAVI
        m_st = FixedDynCAVI_StudentTIndep(
            Y_g, T=k0, G0=G0, use_hyperprior=True, n_inner=1, df=6.0,
            init="random", random_state=0, **MFM_PRIOR,
        ).fit(max_iter=5, tol=1e-6, n_restarts=1)
        assert np.isfinite(m_st.compute_elbo()[0])
        assert np.isfinite(m_st.predictive_log_lik(Y_g))
        assert np.isfinite(m_st.posterior_summaries(n_samples=100, seed=0)["E_K_plus"])

        # Categorical CAVI
        m_cat = FixedDynCAVI_Categorical(
            Y_oh, T=k0, cat_sizes=cat_sizes, a_dir0=1.0,
            init="random", random_state=0, **MFM_PRIOR,
        ).fit(max_iter=5, tol=1e-6, n_restarts=1)
        assert np.isfinite(m_cat.compute_elbo()[0])
        pi_m, pi_s, eta_m = extract_active_categorical_profiles(m_cat)
        assert pi_m.shape[1] == Y_oh.shape[1] and pi_s.shape == pi_m.shape and abs(eta_m.sum() - 1.0) < 1e-6

        # Multinomial SVI (dense + sparse CSR)
        for Y_m in (Y_mult_dense, Y_mult_csr):
            m_mu = FixedDynSVI_Multinomial(
                Y_m, T=k0, a_dir0=1.0, include_log_h=True, init="random", random_state=0, **MFM_PRIOR,
            ).fit(n_iter=5, batch_size=30, n_restarts=1)
            assert np.isfinite(m_mu.compute_elbo(None)[0])
            kp_m, _ = kplus(m_mu, "FMELBO", Y_m)
            assert np.isfinite(kp_m)
            assert m_mu._resp_for(m_mu._expected_log_lik(Y_m), k0).shape == (60, k0)
            assert np.isfinite(m_mu.predictive_log_lik(Y_m))

        # vMF SVI (fixed + learned shared kappa)
        for learn_k in (False, True):
            m_v = FixedDynSVI_vMF(
                X_vmf, T=k0, kappa=10.0, learn_shared_kappa=learn_k,
                normalize_input=True, init="random", random_state=0, **MFM_PRIOR,
            ).fit(n_iter=5, batch_size=30, n_restarts=1)
            assert np.isfinite(m_v.compute_elbo(None)[0])
            kp_v, _ = kplus(m_v, "FMELBO", X_vmf)
            assert np.isfinite(kp_v)
            assert np.isfinite(m_v.predictive_log_lik(X_vmf))
            assert m_v._resp_for(m_v._expected_log_lik(X_vmf), k0).shape == (60, k0)

    # Sweep helper smoke tests
    best_m, best_k, best_score, dt, elbos, q_K = fit_fmelbo_dyn_cavi(
        FixedDynCAVI_GaussianIndep, Y_g, 4,
        dict(G0=G0, use_hyperprior=True, n_inner=1, init="kmeans", random_state=0),
        dict(max_iter=5, tol=1e-6, n_restarts=1),
    )
    assert 1 <= best_k <= 4 and np.isfinite(best_score) and elbos.shape == (4,)
    assert abs(float(q_K.sum()) - 1.0) < 1e-10 and dt >= 0.0

    fields, qK_list, qKp_list = _run_fmelbo_dyn_svi(
        FixedDynSVI_GaussianIndep, Y_g, 4, 1.0, 0.3,
        dict(G0=G0, use_hyperprior=True, init="kmeans", init_size=None, random_state=0),
        dict(n_iter=5, batch_size=40, tau0=2.0, kappa0=0.55, elbo_every=0, elbo_size=None, n_restarts=1, verbose=False),
        elbo_idx=None, H_eval=Y_g, assign_X=Y_g, y_eval=y_dummy,
        K_true=2, seed=0, compute_pll=True, chunk_assign=False,
    )
    assert 1 <= fields["FMELBO_mode"] <= 4 and np.isfinite(fields["FMELBO_PLL"])
    assert abs(float(sum(qK_list)) - 1.0) < 1e-10 and abs(float(sum(qKp_list)) - 1.0) < 1e-6


def test_elbo_gated_sort_monotonic_from_iter1():
    Y, _, _, _, _ = generate_hetero8(N=160, p=4, spacing=5.5, seed=12345)
    G0 = build_indep_G0(Y, 20.0)
    m_sep = CAVI_MFM_GaussianIndep(
        Y, T=15, G0=G0, use_hyperprior=True, n_inner=1, init="kmeans",
        keep_r_tol=0.0, sort_atoms=True, random_state=42, **MFM_PRIOR
    ).fit(max_iter=50, tol=1e-6, n_restarts=1, elbo_every=1, qk_warmup=0, sort_until=10, elbo_gated_sort=True)
    h_sep = np.array([x[1] for x in m_sep.elbo_history], dtype=float)
    assert np.min(np.diff(h_sep)) >= -1e-8, f"MFM-CAVI gated decreased: {np.min(np.diff(h_sep))}"

    m_tie = CAVI_TiedMFM_GaussianIndep(
        Y, T=15, G0=G0, use_hyperprior=True, n_inner=1, init="kmeans",
        sort_atoms=True, random_state=42, **MFM_PRIOR
    ).fit(max_iter=50, tol=1e-6, n_restarts=1, elbo_every=1, qk_warmup=0, sort_until=10,
          elbo_gated_sort=True, a_update="monotonic")
    h_tie = np.array([x[1] for x in m_tie.elbo_history], dtype=float)
    assert np.min(np.diff(h_tie)) >= -1e-8, f"sMFM-CAVI gated+mono decreased: {np.min(np.diff(h_tie))}"


if __name__ == "__main__":
    test_dp_uniform_stick_init()
    test_dp_cavi_monotonic_and_svi_parity()
    test_studentt_elbo_parity()
    test_fmelbo_dyn_consistency()
    test_fmelbo_dyn_svi_parity()
    test_fmelbo_dyn_families_smoke()
    test_elbo_gated_sort_monotonic_from_iter1()
    print("ALL REVISION DIAGNOSTIC TESTS PASSED.")
