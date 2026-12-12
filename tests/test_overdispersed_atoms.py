"""Unit tests for VonMisesFisherAtoms and NegativeBinomialAtoms."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["LOKY_MAX_CPU_COUNT"] = "1"

import numpy as np
import scipy.sparse as sp
from scipy.special import gammaln, logsumexp, psi
from scipy.stats import vonmises_fisher
from sklearn.metrics import adjusted_rand_score

from dynmfm_vi.families.vmf import VonMisesFisherAtoms, _A_p, _inv_A_p, _log_Cp, _log_iv
from dynmfm_vi.tied_mfm import (
    CAVI_TiedMFM_vMF,
    TiedMFM_vMF,
    CAVI_TiedMFM_NegBin,
    TiedMFM_NegBin,
)
from dynmfm_vi.mfm import CAVI_MFM_vMF, SVI_MFM_vMF, CAVI_MFM_NegBin
from dynmfm_vi.baselines import (
    DPMixtureCAVI_vMF,
    DPMixtureSVI_vMF,
    FiniteMixtureCAVI_vMF,
    FiniteMixtureSVI_vMF,
    DPMixtureSVI_NegBin,
    FiniteMixtureSVI_NegBin,
)


def make_vmf_synthetic(n_per_cluster=120, p=32, K=4, kappa_true=80.0, seed=42):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(p, K)))
    mus = Q.T
    sig = 1.0 / np.sqrt(kappa_true)
    Xs, ys = [], []
    for k in range(K):
        # Tangent Gaussian approximation + normalization approximates high-kappa vMF cleanly
        Z = rng.normal(size=(n_per_cluster, p))
        Z -= (Z @ mus[k])[:, None] * mus[k][None, :]
        X_k = mus[k][None, :] + sig * Z
        X_k /= np.linalg.norm(X_k, axis=1, keepdims=True)
        Xs.append(X_k)
        ys.append(np.full(n_per_cluster, k, dtype=int))
    X = np.vstack(Xs)
    y = np.concatenate(ys)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def make_nb_synthetic(n_per_cluster=120, V=80, K=4, r_true=1.5, seed=42):
    rng = np.random.default_rng(seed)
    rates = np.full((K, V), 0.15, dtype=float)
    block = V // K
    for k in range(K):
        rates[k, k * block : (k + 1) * block] = 4.5
    Xs, ys = [], []
    for k in range(K):
        # 10x library-size variation across observations in the SAME cluster!
        s_i = rng.lognormal(mean=0.0, sigma=0.75, size=n_per_cluster)
        u_iv = rng.gamma(shape=r_true, scale=1.0 / r_true, size=(n_per_cluster, V))
        lam_iv = s_i[:, None] * u_iv * rates[k][None, :]
        X_k = rng.poisson(lam_iv)
        Xs.append(X_k)
        ys.append(np.full(n_per_cluster, k, dtype=int))
    X = np.vstack(Xs).astype(float)
    y = np.concatenate(ys)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def test_vmf_bessel():
    print("1. Testing vMF Bessel helpers (_log_iv, _log_Cp, _A_p, _inv_A_p)...")
    for v_test in (383.0,):
        vals = _log_iv(v_test, np.array([0.01, 1.0, 100.0, 1000.0, 1e6]))
        assert np.all(np.isfinite(vals)), f"Non-finite _log_iv at v={v_test}: {vals}"

    for p in (3, 16, 100, 768):
        for kappa in (0.5, 10.0, 500.0, 5000.0, 1e5):
            eps = max(1e-5, 1e-5 * kappa)
            fd = (_log_Cp(p, kappa + eps) - _log_Cp(p, kappa - eps)) / (2.0 * eps)
            ap = _A_p(p, kappa)
            assert np.isfinite(ap) and 0.0 < ap < 1.0, f"Invalid A_p({p}, {kappa})={ap}"
            assert np.isclose(-fd, ap, rtol=1e-5, atol=1e-6), (
                f"d/dk log C_p mismatch for p={p}, k={kappa}: -fd={-fd}, A_p={ap}"
            )
            k_rec = _inv_A_p(p, ap)
            ap_rec = _A_p(p, k_rec)
            assert np.isclose(ap_rec, ap, atol=1e-9), (
                f"Inverse A_p mismatch for p={p}, k={kappa}: ap={ap}, ap_rec={ap_rec}"
            )
    print("   PASS: Bessel derivatives and A_p inversions accurate across p=3..768.")


def test_vmf_models():
    print("2. Testing VonMisesFisherAtoms (KL=0, monotone CAVI ELBO, recovery p=32 & p=768)...")
    X32, y32 = make_vmf_synthetic(n_per_cluster=100, p=32, K=4, kappa_true=45.0, seed=7)
    m_prior = CAVI_MFM_vMF(X32, T=8, kappa=40.0, kappa0=0.0, init="random", sort_atoms=False, random_state=1)
    m_prior.Nk_hat[:] = 0.0
    m_prior.s_hat[:] = 0.0
    m_prior._invalidate_atoms()
    kl0 = m_prior._kl_atoms()
    assert np.allclose(kl0, 0.0, atol=1e-10), f"vMF prior KL non-zero: {kl0}"

    # Monotone untied CAVI ELBO with fixed kappa
    m_sep = CAVI_MFM_vMF(
        X32, T=10, a0=1.0, b0=0.3, kappa=40.0, learn_shared_kappa=False,
        init="random", sort_atoms=False, random_state=7,
    )
    m_sep.fit(max_iter=30, tol=1e-9, elbo_every=1, n_restarts=1)
    elbos = np.array([e[1] for e in m_sep.elbo_history])
    diffs = np.diff(elbos)
    assert np.all(diffs >= -1e-6), f"Untied vMF CAVI ELBO decreased: min diff = {diffs.min()}"
    ari_sep = adjusted_rand_score(y32, m_sep.posterior_summaries()["assignments"])
    kp_sep = m_sep.posterior_summaries()["E_K_plus"]
    assert ari_sep >= 0.99 and abs(kp_sep - 4.0) < 0.05, f"p=32 sep failed: ARI={ari_sep}, K+={kp_sep}"

    # Shared CAVI & SVI on p=768 float16 (including baseline classes + learn_shared_kappa=True)
    X768, y768 = make_vmf_synthetic(n_per_cluster=100, p=768, K=4, kappa_true=300.0, seed=11)
    X768_f16 = X768.astype(np.float16)
    m_shr = CAVI_TiedMFM_vMF(
        X768_f16, T=10, a0=1.0, b0=0.3, kappa=250.0, learn_shared_kappa=False,
        init="kmeans", sort_atoms=True, random_state=11,
    ).fit(max_iter=40, tol=1e-6, n_restarts=2)
    assert m_shr.Y.dtype == np.float16, "Expected float16 input to stay float16 without copy!"
    s_shr = m_shr.posterior_summaries()
    ari_shr = adjusted_rand_score(y768, s_shr["assignments"])
    assert ari_shr >= 0.99 and abs(s_shr["E_K_plus"] - 4.0) < 0.05, f"p=768 shared CAVI failed: ARI={ari_shr}, K+={s_shr['E_K_plus']}"

    m_svi = TiedMFM_vMF(
        X768_f16, T=10, a0=1.0, b0=0.3, kappa=250.0, learn_shared_kappa=True,
        init="multiscale_random", init_size=200, sort_atoms=True, random_state=11,
    ).fit(n_iter=60, batch_size=128, tau0=2.0, kappa0=0.55, n_restarts=4)
    assert np.allclose(m_svi.kappa_hat, m_svi.kappa_hat[0])
    assert np.isfinite(m_svi._log_Z_kappa) and np.isfinite(m_svi._log_prior_kappa())
    assert np.isfinite(m_svi.compute_elbo()[0])
    s_svi = m_svi.posterior_summaries()
    ari_svi = adjusted_rand_score(y768, m_svi.assign(X768_f16))
    assert ari_svi >= 0.99 and abs(s_svi["E_K_plus"] - 4.0) < 0.05, f"p=768 SVI failed: ARI={ari_svi}, K+={s_svi['E_K_plus']}"

    dp = DPMixtureSVI_vMF(X768_f16, T=10, kappa=250.0, init="multiscale_random", init_size=200, random_state=11).fit(n_iter=30, batch_size=128)
    sfm = FiniteMixtureSVI_vMF(X768_f16, T=10, alpha0=10.0, kappa=250.0, init="multiscale_random", init_size=200, random_state=11).fit(n_iter=30, batch_size=128)
    assert np.isfinite(dp.predictive_log_lik(X768_f16[:50])) and np.isfinite(sfm.predictive_log_lik(X768_f16[:50]))
    print(f"   PASS: sep p=32 ARI={ari_sep:.4f} (K+={kp_sep:.2f}), shared p=768 ARI={ari_shr:.4f}, SVI p=768 ARI={ari_svi:.4f}.")


def test_vmf_shared_kappa():
    print("2b. Testing shared vMF kappa learning (monotone ELBO, recovery, uniformity, p=768 stability, baseline parity)...")
    rng = np.random.default_rng(123)
    p, K_true, kappa_true = 16, 4, 25.0
    Q, _ = np.linalg.qr(rng.normal(size=(p, K_true)))
    mus = Q.T
    X = np.vstack([vonmises_fisher(mus[k], kappa_true).rvs(100, random_state=rng) for k in range(K_true)])
    y = np.repeat(np.arange(K_true), 100)
    perm = rng.permutation(len(y))
    X, y = X[perm], y[perm]

    # Full-batch CAVI ELBO monotonicity (separate Dirichlet, sort_atoms=False) + recovery from kappa_init=10
    m_cavi = CAVI_MFM_vMF(
        X, T=8, a0=1.0, b0=0.3, kappa=10.0, learn_shared_kappa=True,
        init="random", sort_atoms=False, random_state=7,
    ).fit(max_iter=40, tol=1e-9, elbo_every=1, n_restarts=1)
    elbos = np.array([e[1] for e in m_cavi.elbo_history])
    diffs = np.diff(elbos)
    assert np.all(diffs >= -1e-6), f"Shared-kappa CAVI ELBO decreased: min diff = {diffs.min()}"
    assert np.allclose(m_cavi.kappa_hat, m_cavi.kappa_hat[0]), "kappa_hat not uniform after CAVI"
    assert abs(m_cavi.kappa_hat[0] - kappa_true) <= 0.15 * kappa_true, (
        f"CAVI kappa recovery failed: got {m_cavi.kappa_hat[0]:.2f}, expected ~{kappa_true}"
    )

    # Mini-batch SVI uniformity + recovery from kappa_init=10
    m_svi = TiedMFM_vMF(
        X, T=8, a0=1.0, b0=0.3, kappa=10.0, learn_shared_kappa=True,
        init="multiscale_random", init_size=200, sort_atoms=True, random_state=7,
    ).fit(n_iter=60, batch_size=128, tau0=2.0, kappa0=0.55, n_restarts=3)
    assert np.allclose(m_svi.kappa_hat, m_svi.kappa_hat[0]), "kappa_hat not uniform after SVI"
    assert abs(m_svi.kappa_hat[0] - kappa_true) <= 0.15 * kappa_true, (
        f"SVI kappa recovery failed: got {m_svi.kappa_hat[0]:.2f}, expected ~{kappa_true}"
    )
    assert adjusted_rand_score(y, m_svi.assign(X)) >= 0.95

    # Baseline parity across MFM, DP, SFM, and FM-ELBO
    models = [
        CAVI_MFM_vMF(X, T=6, kappa=10.0, learn_shared_kappa=True, init="kmeans", sort_atoms=False, random_state=3).fit(max_iter=15, tol=1e-6),
        CAVI_TiedMFM_vMF(X, T=6, kappa=10.0, learn_shared_kappa=True, init="kmeans", sort_atoms=True, random_state=3).fit(max_iter=15, tol=1e-6),
        SVI_MFM_vMF(X, T=6, kappa=10.0, learn_shared_kappa=True, init="random", sort_atoms=False, random_state=3).fit(n_iter=20, batch_size=128),
        TiedMFM_vMF(X, T=6, kappa=10.0, learn_shared_kappa=True, init="random", sort_atoms=True, random_state=3).fit(n_iter=20, batch_size=128),
        DPMixtureCAVI_vMF(X, T=6, kappa=10.0, learn_shared_kappa=True, init="kmeans", random_state=3).fit(max_iter=15, tol=1e-6),
        DPMixtureSVI_vMF(X, T=6, kappa=10.0, learn_shared_kappa=True, init="random", random_state=3).fit(n_iter=20, batch_size=128),
        FiniteMixtureCAVI_vMF(X, T=6, alpha0=6.0, kappa=10.0, learn_shared_kappa=True, init="kmeans", random_state=3).fit(max_iter=15, tol=1e-6),
        FiniteMixtureSVI_vMF(X, T=6, alpha0=6.0, kappa=10.0, learn_shared_kappa=True, init="random", random_state=3).fit(n_iter=20, batch_size=128),
    ]
    for m in models:
        assert isinstance(m, VonMisesFisherAtoms)
        assert np.allclose(m.kappa_hat, m.kappa_hat[0])
        assert np.isfinite(m._log_Z_kappa) and np.isfinite(m._log_prior_kappa())
        elbo_fn = m.compute_elbo if hasattr(m, "compute_elbo") else m.elbo
        elbo_with_prior = float(elbo_fn()[0])
        # Verify ELBO includes _log_prior_kappa() exactly once
        lp = m._log_prior_kappa()
        m.learn_shared_kappa = False
        elbo_without_prior = float(elbo_fn()[0])
        m.learn_shared_kappa = True
        assert np.isclose(elbo_with_prior - elbo_without_prior, lp, atol=1e-8), (
            f"{type(m).__name__} ELBO prior mismatch: diff={elbo_with_prior - elbo_without_prior}, lp={lp}"
        )

    # High-dimensional p=768 stability check with learn_shared_kappa=True
    X768, _ = make_vmf_synthetic(n_per_cluster=60, p=768, K=4, kappa_true=300.0, seed=19)
    m768 = CAVI_TiedMFM_vMF(
        X768.astype(np.float16), T=8, kappa=100.0, learn_shared_kappa=True,
        init="kmeans", sort_atoms=True, random_state=19,
    ).fit(max_iter=20, tol=1e-6)
    assert np.all(np.isfinite(m768.kappa_hat)) and np.allclose(m768.kappa_hat, m768.kappa_hat[0])
    assert np.isfinite(m768._log_Z_kappa) and np.isfinite(m768._log_prior_kappa())
    assert np.isfinite(m768.compute_elbo()[0])
    print(f"   PASS: monotone ELBO (min diff={diffs.min():.2e}), CAVI khat={m_cavi.kappa_hat[0]:.2f}, SVI khat={m_svi.kappa_hat[0]:.2f}, p=768 khat={m768.kappa_hat[0]:.1f}.")


def test_negbin_models():
    print("3. Testing NegativeBinomialAtoms (Poisson limit, KL=0, monotone ELBO, CSR match, size_factor recovery)...")
    X_nb, y_nb = make_nb_synthetic(n_per_cluster=120, V=60, K=4, r_true=1.5, seed=21)
    X_sp = sp.csr_matrix(X_nb)

    # 3a. KL = 0 at prior
    m0 = CAVI_MFM_NegBin(X_nb, T=8, r=2.0, gamma_a0=1.0, gamma_b0=1.0, exposure="none", init="random", sort_atoms=False, random_state=1)
    m0.a_nb_hat[:] = m0.nb_a0[None, :]
    m0.b_nb_hat[:] = m0.nb_b0
    m0._invalidate_atoms()
    assert np.allclose(m0._kl_atoms(), 0.0, atol=1e-10)

    # 3b. Poisson limit as r -> 1e6
    m_poi = CAVI_TiedMFM_NegBin(X_nb[:40], T=3, r=1e6, gamma_a0=1.0, gamma_b0=1.0, exposure="size_factor", init="random", random_state=5)
    m_poi._compute_atom_expectations()
    ll_nb = m_poi._expected_log_lik(X_nb[:40])
    _, s_n = m_poi._size_factors(X_nb[:40])
    ll_exact_poi = (
        X_nb[:40] @ m_poi.E_log_lam.T
        + (X_nb[:40].sum(axis=1) * np.log(s_n))[:, None]
        - s_n[:, None] * np.sum(m_poi.E_lam, axis=1)[None, :]
        - gammaln(X_nb[:40] + 1.0).sum(axis=1)[:, None]
    )
    assert np.allclose(ll_nb, ll_exact_poi, atol=1e-3), f"Poisson limit max diff={np.max(np.abs(ll_nb - ll_exact_poi))}"

    # 3c. Monotone untied CAVI ELBO for exposure='none' and 'size_factor'
    for exp_mode in ("none", "size_factor"):
        m_c = CAVI_MFM_NegBin(
            X_nb, T=8, a0=1.0, b0=0.3, r=1.5, gamma_a0=None, gamma_b0=1.0,
            exposure=exp_mode, init="random", sort_atoms=False, random_state=21,
        )
        m_c.fit(max_iter=30, tol=1e-9, elbo_every=1, n_restarts=1)
        elbos = np.array([e[1] for e in m_c.elbo_history])
        diffs = np.diff(elbos)
        assert np.all(diffs >= -1e-6), f"Untied NegBin ({exp_mode}) ELBO decreased: min diff = {diffs.min()}"

    # 3d. Exact dense vs CSR match
    m_dense = CAVI_TiedMFM_NegBin(
        X_nb, T=8, r=1.5, gamma_a0=None, gamma_b0=1.0, exposure="size_factor",
        init="kmeans", sort_atoms=True, random_state=21,
    ).fit(max_iter=40, tol=1e-7, n_restarts=1)
    m_csr = CAVI_TiedMFM_NegBin(
        X_sp, T=8, r=1.5, gamma_a0=None, gamma_b0=1.0, exposure="size_factor",
        init="kmeans", sort_atoms=True, random_state=21,
    ).fit(max_iter=40, tol=1e-7, n_restarts=1)
    assert np.isclose(m_dense.elbo_history[-1][1], m_csr.elbo_history[-1][1], atol=1e-8)
    assert np.isclose(m_dense.posterior_summaries()["E_K_plus"], m_csr.posterior_summaries()["E_K_plus"], atol=1e-8)
    assert np.isclose(m_dense.predictive_log_lik(X_nb[:40]), m_csr.predictive_log_lik(X_sp[:40]), atol=1e-8)

    # 3e. Recovery on 10x library-size overdispersed counts (CAVI + SVI + baselines)
    m_svi_nb = TiedMFM_NegBin(
        X_sp, T=10, a0=1.0, b0=0.3, r=1.5, gamma_a0=None, gamma_b0=1.0,
        exposure="size_factor", init="multiscale_random", init_size=240,
        sort_atoms=True, random_state=21,
    ).fit(n_iter=120, batch_size=128, tau0=2.0, kappa0=0.55, n_restarts=3)
    s_nb = m_svi_nb.posterior_summaries()
    ari_nb = adjusted_rand_score(y_nb, m_svi_nb.assign(X_sp))
    assert ari_nb >= 0.98 and abs(s_nb["E_K_plus"] - 4.0) < 0.05, (
        f"NegBin SVI recovery failed: ARI={ari_nb:.4f}, E[K+]={s_nb['E_K_plus']:.3f}"
    )

    dp_nb = DPMixtureSVI_NegBin(X_sp, T=10, r=1.5, exposure="size_factor", init="multiscale_random", init_size=240, random_state=21).fit(n_iter=50, batch_size=128)
    sfm_nb = FiniteMixtureSVI_NegBin(X_sp, T=10, alpha0=10.0, r=1.5, exposure="size_factor", init="multiscale_random", init_size=240, random_state=21).fit(n_iter=50, batch_size=128)
    assert np.isfinite(dp_nb.predictive_log_lik(X_sp[:40])) and np.isfinite(sfm_nb.predictive_log_lik(X_sp[:40]))
    print(f"   PASS: Dense/CSR exact match, monotone ELBO, NegBin SVI recovery ARI={ari_nb:.4f}, E[K+]={s_nb['E_K_plus']:.3f}.")


if __name__ == "__main__":
    test_vmf_bessel()
    test_vmf_models()
    test_vmf_shared_kappa()
    test_negbin_models()
    print("\nALL OVERDISPERSED ATOM UNIT TESTS PASSED!")
