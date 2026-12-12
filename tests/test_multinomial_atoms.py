"""Unit tests for DirichletMultinomialAtoms across CAVI and SVI models."""
import numpy as np
import scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score

from dynmfm_vi.mfm import CAVI_MFM_Multinomial, SVI_MFM_Multinomial
from dynmfm_vi.tied_mfm import CAVI_TiedMFM_Multinomial, TiedMFM_Multinomial
from dynmfm_vi.baselines import (
    DPMixtureCAVI_Multinomial,
    DPMixtureSVI_Multinomial,
    FiniteMixtureCAVI_Multinomial,
    FiniteMixtureSVI_Multinomial,
)


def make_synthetic_multinomial(N=400, V=50, K_true=4, seed=123):
    rng = np.random.default_rng(seed)
    # Well-separated topics (sparse Dirichlet with block structure)
    topics = np.full((K_true, V), 0.02)
    block = V // K_true
    for k in range(K_true):
        topics[k, k * block : (k + 1) * block] = 1.0
    topics /= topics.sum(axis=1, keepdims=True)
    z = rng.integers(0, K_true, size=N)
    L = rng.poisson(40, size=N) + 10
    Y = np.empty((N, V), dtype=float)
    for i in range(N):
        Y[i] = rng.multinomial(int(L[i]), topics[z[i]])
    return Y, z


def test_multinomial_suite():
    Y, z_true = make_synthetic_multinomial(N=400, V=50, K_true=4, seed=123)
    Y_tr, z_tr = Y[:320], z_true[:320]
    Y_te, z_te = Y[320:], z_true[320:]
    T = 12

    # 1. KL non-negativity and zero at prior
    m0 = CAVI_MFM_Multinomial(Y_tr, T=T, a_dir0=0.5, init="random", sort_atoms=False, random_state=42)
    m0.a_hat[:] = m0.a_dir0[None, :]
    m0._invalidate_atoms()
    kl_prior = m0._kl_atoms()
    assert np.allclose(kl_prior, 0.0, atol=1e-10), f"Expected 0 KL at prior, got {kl_prior}"

    # 2. Untied CAVI (sort_atoms=False) has nondecreasing surrogate ELBO
    m_unsort = CAVI_MFM_Multinomial(
        Y_tr, T=T, a0=1.0, b0=0.3, a_dir0=0.5, init="kmeans", sort_atoms=False, random_state=42
    )
    m_unsort.fit(max_iter=150, tol=1e-6, elbo_every=1, n_restarts=1)
    elbos = [e[1] for e in m_unsort.elbo_history]
    diffs = np.diff(elbos)
    assert np.all(diffs >= -1e-7), f"ELBO decreased: min diff = {diffs.min()}"
    assert np.all(m_unsort._kl_atoms() >= -1e-10)

    # 3. CAVI_MFM_Multinomial, CAVI_TiedMFM_Multinomial, TiedMFM_Multinomial recover K+=4 & ARI > 0.95
    cavi_sep = CAVI_MFM_Multinomial(
        Y_tr, T=T, a0=1.0, b0=0.3, a_dir0=0.5, init="multiscale_kmeans", sort_atoms=True, random_state=42
    ).fit(max_iter=150, tol=1e-6, n_restarts=5)
    ps_sep = cavi_sep.posterior_summaries(n_samples=1000, seed=42)
    ari_sep = adjusted_rand_score(z_tr, ps_sep["assignments"])
    assert ps_sep["K_plus_mode"] == 4, f"Expected K+=4 for sep CAVI, got {ps_sep['K_plus_mode']}"
    assert ari_sep > 0.95, f"Expected ARI > 0.95 for sep CAVI, got {ari_sep}"

    cavi_sh = CAVI_TiedMFM_Multinomial(
        Y_tr, T=T, a0=1.0, b0=0.3, a_dir0=0.5, init="multiscale_kmeans", sort_atoms=True, random_state=42
    ).fit(max_iter=150, tol=1e-6, n_restarts=5)
    ps_sh = cavi_sh.posterior_summaries(n_samples=1000, seed=42)
    ari_sh = adjusted_rand_score(z_tr, ps_sh["assignments"])
    assert ps_sh["K_plus_mode"] == 4, f"Expected K+=4 for shared CAVI, got {ps_sh['K_plus_mode']}"
    assert ari_sh > 0.95, f"Expected ARI > 0.95 for shared CAVI, got {ari_sh}"

    svi_sh = TiedMFM_Multinomial(
        Y_tr, T=T, a0=1.0, b0=0.3, a_dir0=0.5, init="multiscale_random", sort_atoms=True, random_state=42
    ).fit(n_iter=150, batch_size=64, tau0=2.0, kappa0=0.55, n_restarts=5)
    ps_svi = svi_sh.posterior_summaries(n_samples=1000, seed=42)
    ari_svi_tr = adjusted_rand_score(z_tr, ps_svi["assignments"])
    ari_svi_te = adjusted_rand_score(z_te, svi_sh.assign(Y_te))
    assert round(ps_svi["E_K_plus"]) == 4, f"Expected E[K+]~4 for TiedMFM SVI, got {ps_svi['E_K_plus']}"
    assert ari_svi_tr > 0.95 and ari_svi_te > 0.95, f"SVI ARI too low: {ari_svi_tr}, {ari_svi_te}"
    pll_svi = svi_sh.predictive_log_lik(Y_te)
    assert np.isfinite(pll_svi), f"Non-finite PLL: {pll_svi}"

    # 4. Baselines fit and produce finite ELBO / PLL
    for cls, kw in (
        (DPMixtureSVI_Multinomial, dict(s1=1.0, s2=0.3)),
        (FiniteMixtureSVI_Multinomial, dict(alpha0=0.01 * T)),
        (FiniteMixtureSVI_Multinomial, dict(alpha0=1.0 * T)),
    ):
        m = cls(Y_tr, T=T, a_dir0=0.5, init="multiscale_random", random_state=42, **kw).fit(
            n_iter=100, batch_size=64, tau0=2.0, kappa0=0.55, n_restarts=3
        )
        elbo, kp = m.elbo(None)
        pll = m.predictive_log_lik(Y_te)
        assert np.isfinite(elbo) and np.isfinite(kp) and np.isfinite(pll)

    for cls, kw in (
        (DPMixtureCAVI_Multinomial, dict(s1=1.0, s2=0.3)),
        (FiniteMixtureCAVI_Multinomial, dict(alpha0=0.01 * T)),
    ):
        m = cls(Y_tr, T=T, a_dir0=0.5, init="kmeans", random_state=42, **kw).fit(
            max_iter=100, tol=1e-6, n_restarts=2
        )
        elbo, kp = m.elbo(None)
        assert np.isfinite(elbo) and np.isfinite(kp)

    # 5. CSR sparse equivalence with dense
    Y_tr_sp = sp.csr_matrix(Y_tr)
    Y_te_sp = sp.csr_matrix(Y_te)
    for cls, fit_kw, extra in (
        (
            TiedMFM_Multinomial,
            dict(n_iter=80, batch_size=64, tau0=2.0, kappa0=0.55, n_restarts=3),
            dict(a0=1.0, b0=0.3, a_dir0=0.5, init="multiscale_random", sort_atoms=True),
        ),
        (
            DPMixtureSVI_Multinomial,
            dict(n_iter=80, batch_size=64, tau0=2.0, kappa0=0.55, n_restarts=3),
            dict(s1=1.0, s2=0.3, a_dir0=0.5, init="multiscale_random"),
        ),
    ):
        m_den = cls(Y_tr, T=T, random_state=42, **extra).fit(**fit_kw)
        m_csr = cls(Y_tr_sp, T=T, random_state=42, **extra).fit(**fit_kw)
        e_den = m_den.compute_elbo() if hasattr(m_den, "compute_elbo") else m_den.elbo()
        e_csr = m_csr.compute_elbo() if hasattr(m_csr, "compute_elbo") else m_csr.elbo()
        assert np.allclose(e_den[0], e_csr[0], atol=1e-9), f"ELBO mismatch: {e_den} vs {e_csr}"
        assert np.allclose(e_den[1], e_csr[1], atol=1e-9), f"E[K+] mismatch: {e_den} vs {e_csr}"
        assert np.allclose(m_den.predictive_log_lik(Y_te), m_csr.predictive_log_lik(Y_te_sp), atol=1e-9)
        assert np.array_equal(m_den.assign(Y_te), m_csr.assign(Y_te_sp))

    print(
        f"ALL MULTINOMIAL TESTS PASSED | sep_ARI={ari_sep:.4f} (K+={ps_sep['K_plus_mode']}), "
        f"shared_ARI={ari_sh:.4f} (K+={ps_sh['K_plus_mode']}), "
        f"svi_ARI_te={ari_svi_te:.4f} (E[K+]={ps_svi['E_K_plus']:.2f}), CSR sparse exact match"
    )


if __name__ == "__main__":
    test_multinomial_suite()
