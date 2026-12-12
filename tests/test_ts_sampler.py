"""
test_ts_sampler.py

Unit and statistical validation tests for `ts_sampler_dynmfm.py` and
`postprocessing_ts.py` (Python translation and CAVI-matched adaptation of the
Telescoping Sampler for Dynamic MFMs).
"""

import os
import tempfile

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import numpy as np
from scipy.special import digamma, gammaln, logsumexp
from scipy.stats import betanbinom, f as f_dist, invwishart, wishart

from dynmfm_vi.samplers.ts_python import (
    TelescopingSamplerDynMFM,
    generate_simulated_8,
    log_bnb_pmf,
    log_f_pdf,
    mvn_logpdf_batch,
    sample_dirichlet_robust,
    sample_invwishart_bartlett,
    sample_wishart_bartlett,
)
from dynmfm_vi.samplers.postprocess import postprocess_ts


def test_wishart_and_invwishart_bartlett():
    rng = np.random.default_rng(101)
    p = 3
    V = np.array([[1.4, 0.3, -0.2], [0.3, 0.9, 0.15], [-0.2, 0.15, 1.1]])
    V_chol = np.linalg.cholesky(V)
    df = 7.5  # non-integer df > p + 1

    # Check Wishart mean & variance
    n_draws = 15000
    W_draws = np.array([sample_wishart_bartlett(df, V_chol, rng) for _ in range(n_draws)])
    mean_emp = W_draws.mean(axis=0)
    mean_true = df * V
    assert np.max(np.abs(mean_emp - mean_true)) < 0.25, f"Wishart mean error: {mean_emp} vs {mean_true}"

    var_emp = W_draws.var(axis=0)
    var_true = df * (V ** 2 + np.outer(np.diag(V), np.diag(V)))
    rel_err_var = np.max(np.abs(var_emp - var_true) / var_true)
    assert rel_err_var < 0.08, f"Wishart variance rel error {rel_err_var}"

    # Check InvWishart identities (Sigma @ Sigma_inv == I, U @ U.T == Sigma) and moments
    Psi = V * 4.0
    Psi_chol = np.linalg.cholesky(Psi)
    df_iw = 9.5
    IW_draws = np.empty((n_draws, p, p))
    logdets = np.empty(n_draws)
    for m in range(n_draws):
        Sig, Sig_inv, U = sample_invwishart_bartlett(df_iw, Psi_chol, rng)
        if m < 25:
            assert np.max(np.abs(Sig @ Sig_inv - np.eye(p))) < 1e-11
            assert np.max(np.abs(U @ U.T - Sig)) < 1e-11
        IW_draws[m] = Sig
        logdets[m] = np.linalg.slogdet(Sig)[1]

    iw_mean_emp = IW_draws.mean(axis=0)
    iw_mean_true = Psi / (df_iw - p - 1.0)
    assert np.max(np.abs(iw_mean_emp - iw_mean_true)) < 0.08, f"IW mean mismatch: {iw_mean_emp} vs {iw_mean_true}"

    # E[log |Sigma|] = log |Psi| - p log 2 - sum_{i=1..p} psi((df - p + i)/2) ... i.e. psi((df + 1 - i)/2)
    elogdet_true = (
        np.linalg.slogdet(Psi)[1]
        - p * np.log(2.0)
        - float(np.sum(digamma(0.5 * (df_iw + 1.0 - np.arange(1, p + 1)))))
    )
    assert abs(float(logdets.mean()) - elogdet_true) < 0.03

    # Compare directly with scipy.stats.wishart & invwishart CDF/mean sanity at integer df=10
    sc_w = wishart(df=10, scale=V).mean()
    assert np.max(np.abs(sc_w - 10.0 * V)) < 1e-12
    sc_iw = invwishart(df=10, scale=Psi).mean()
    assert np.max(np.abs(sc_iw - Psi / (10 - p - 1))) < 1e-12
    print("[PASS] Wishart & InvWishart Bartlett moments and identities verified (incl. non-integer df)")


def test_dirichlet_robust():
    rng = np.random.default_rng(202)
    for alpha_vec in [np.array([2.0, 1.5, 3.0, 0.8]), np.array([1e-4, 1e-4, 1.0, 1e-4])]:
        n_draws = 15000
        draws = np.empty((n_draws, alpha_vec.size))
        for m in range(n_draws):
            eta, log_eta = sample_dirichlet_robust(alpha_vec, rng)
            assert abs(eta.sum() - 1.0) < 1e-12
            assert np.all(np.isfinite(log_eta))
            assert np.all(eta >= 0.0)
            draws[m] = eta
        a0 = alpha_vec.sum()
        mean_true = alpha_vec / a0
        var_true = (alpha_vec * (a0 - alpha_vec)) / (a0 ** 2 * (a0 + 1.0))
        assert np.max(np.abs(draws.mean(axis=0) - mean_true)) < 0.015
        assert np.max(np.abs(draws.var(axis=0) - var_true)) < 0.015
    print("[PASS] Robust log-space Dirichlet sampler moments verified (including alpha=1e-4)")


def test_priors_and_eppf_steps():
    k_vals = np.arange(1, 51)
    ours = log_bnb_pmf(k_vals, 1.0, 4.0, 3.0)
    ref = betanbinom.logpmf(k_vals - 1, 1.0, 4.0, 3.0)
    assert np.max(np.abs(ours - ref)) < 1e-13

    for x in (0.05, 0.5, 1.0, 3.7, 12.0):
        assert abs(log_f_pdf(x, 6.0, 3.0) - float(f_dist.logpdf(x, 6.0, 3.0))) < 1e-12

    # Verify Step 3(a) p(K|C,alpha) and Step 3(b) p(alpha|C,K) match EPPF Eq. (2.4)/(5.1)/(5.3) directly
    N_occ = np.array([20.0, 35.0, 15.0, 30.0])
    N = int(N_occ.sum())
    k_plus = len(N_occ)
    alpha = 1.8
    K_vals = np.arange(k_plus, 31)

    # Direct Eq. (5.1) of SFS 2021:
    # p(K) * K!/(K-K+)! * Gamma(alpha) / (Gamma(N + alpha) * Gamma(alpha/K)^K+) * prod_j Gamma(N_j + alpha/K)
    direct_K = (
        betanbinom.logpmf(K_vals - 1, 1.0, 4.0, 3.0)
        + gammaln(K_vals + 1.0)
        - gammaln(K_vals - k_plus + 1.0)
        + gammaln(alpha)
        - gammaln(N + alpha)
        - k_plus * gammaln(alpha / K_vals)
        + np.sum(gammaln(N_occ[:, None] + alpha / K_vals[None, :]), axis=0)
    )
    direct_K -= logsumexp(direct_K)

    # Stabilized Step 3(a) Eq. (5.3) as implemented in ts_sampler_dynmfm.py
    stab_K = (
        log_bnb_pmf(K_vals, 1.0, 4.0, 3.0)
        + k_plus * np.log(alpha)
        + gammaln(K_vals + 1.0)
        - k_plus * np.log(K_vals)
        - gammaln(K_vals - k_plus + 1.0)
        + np.sum(gammaln(N_occ[:, None] + alpha / K_vals[None, :]) - gammaln(1.0 + alpha / K_vals[None, :]), axis=0)
    )
    stab_K -= logsumexp(stab_K)
    assert np.max(np.abs(direct_K - stab_K)) < 1e-12

    # Check Step 3(b) ratio against direct Eq. (5.1) for alpha1 vs alpha2
    K_fix = 7
    a1, a2 = 0.9, 2.4
    direct_a1 = (
        f_dist.logpdf(a1, 6.0, 3.0)
        + gammaln(a1) - gammaln(N + a1) - k_plus * gammaln(a1 / K_fix)
        + float(np.sum(gammaln(N_occ + a1 / K_fix)))
    )
    direct_a2 = (
        f_dist.logpdf(a2, 6.0, 3.0)
        + gammaln(a2) - gammaln(N + a2) - k_plus * gammaln(a2 / K_fix)
        + float(np.sum(gammaln(N_occ + a2 / K_fix)))
    )
    stab_a1 = (
        log_f_pdf(a1, 6.0, 3.0)
        + gammaln(a1) - gammaln(N + a1) + k_plus * np.log(a1)
        + float(np.sum(gammaln(N_occ + a1 / K_fix) - gammaln(1.0 + a1 / K_fix)))
    )
    stab_a2 = (
        log_f_pdf(a2, 6.0, 3.0)
        + gammaln(a2) - gammaln(N + a2) + k_plus * np.log(a2)
        + float(np.sum(gammaln(N_occ + a2 / K_fix) - gammaln(1.0 + a2 / K_fix)))
    )
    assert abs((direct_a2 - direct_a1) - (stab_a2 - stab_a1)) < 1e-12
    print("[PASS] BNB/F log-priors and Step 3(a)-(b) EPPF conditionals match exact SFS 2021 formulas (<1e-12)")


def test_mvn_logpdf_batch():
    from scipy.stats import multivariate_normal
    rng = np.random.default_rng(303)
    Y = rng.standard_normal((25, 4))
    means = rng.normal(0.0, 2.0, size=(5, 4))
    covs = np.empty((5, 4, 4))
    for k in range(5):
        A = rng.standard_normal((4, 4))
        covs[k] = A @ A.T + np.eye(4)
    ll = mvn_logpdf_batch(Y, means, covs)
    for k in range(5):
        ref = multivariate_normal.logpdf(Y, mean=means[k], cov=covs[k])
        assert np.max(np.abs(ll[:, k] - ref)) < 1e-11
    print("[PASS] Vectorized batched MVN logpdf verified (<1e-11)")


def test_smoke_both_modes_on_simulated_8():
    Y, z_true, _, _, _ = generate_simulated_8(N=400, p=2, seed=12345)
    Y_test, _, _, _, _ = generate_simulated_8(N=200, p=2, seed=999)

    # 1a. Verify exact R prior-init path runs cleanly without error
    ts_hf_prior = TelescopingSamplerDynMFM(
        Y, model="hierarchical_f", trunc=50, k0=15, init_means="prior", random_state=12345
    )
    res_hf_prior = ts_hf_prior.run(n_sim=500, burnin_frac=0.2, store_burnin=False, verbose=False)
    assert res_hf_prior.k.shape == (500,) and np.all(res_hf_prior.k_plus >= 1)

    # 1b. hierarchical_f mode with SFS Appendix C kmeans-center init
    ts_hf = TelescopingSamplerDynMFM(
        Y, model="hierarchical_f", trunc=50, k0=15, init_means="kmeans", random_state=12345
    )
    res_hf = ts_hf.run(n_sim=4000, burnin_frac=0.2, store_burnin=False, verbose=False)
    pp_hf = postprocess_ts(res_hf, Y, burnin_frac=0.2, S_true=z_true, fallback_hungarian=True)
    assert pp_hf.K_plus_mode in (6, 7, 8, 9), f"Unexpected K+_mode={pp_hf.K_plus_mode} on sim8 (hf)"
    assert pp_hf.ari > 0.65, f"Low ARI={pp_hf.ari:.3f} on sim8 (hf)"
    assert 0.10 < pp_hf.mh_accept_rate < 0.90, f"Unexpected MH accept rate={pp_hf.mh_accept_rate:.3f}"
    pll_hf = res_hf.predictive_log_lik(Y_test, burnin_frac=0.2, thin=10)
    assert np.isfinite(pll_hf)

    # 2. niw_gamma mode (CAVI-matched dynamic MFM with mode-calibrated B0 = (nu0 + p + 1) * I_2 = 9 I_2)
    p = Y.shape[1]
    nu0 = float(p + 4)
    B0 = (nu0 + p + 1.0) * np.eye(p)
    m0 = Y.mean(axis=0)
    ts_niw = TelescopingSamplerDynMFM(
        Y, model="niw_gamma", trunc=20, k0=15,
        a0=1.0, b0=0.3, beta0=0.05, nu0=nu0, m0=m0, B0=B0,
        init_means="kmeans", random_state=12345,
    )
    res_niw = ts_niw.run(n_sim=4000, burnin_frac=0.2, store_burnin=True, verbose=False)
    pp_niw = postprocess_ts(res_niw, Y, burnin_frac=0.2, S_true=z_true, fallback_hungarian=True)
    assert pp_niw.K_plus_mode in (7, 8, 9), f"Unexpected K+_mode={pp_niw.K_plus_mode} on sim8 (niw)"
    assert pp_niw.ari > 0.80, f"Low ARI={pp_niw.ari:.3f} on sim8 (niw)"
    assert 0.15 < pp_niw.mh_accept_rate < 0.80, f"Unexpected MH accept rate={pp_niw.mh_accept_rate:.3f}"
    pll_niw = res_niw.predictive_log_lik(Y_test, burnin_frac=0.2, thin=10)
    assert np.isfinite(pll_niw)
    print(
        f"[PASS] Smoke runs on simulated_8: "
        f"hierarchical_f (K+={pp_hf.K_plus_mode}, ARI={pp_hf.ari:.3f}, acc={pp_hf.mh_accept_rate:.2f}) | "
        f"niw_gamma (K+={pp_niw.K_plus_mode}, ARI={pp_niw.ari:.3f}, acc={pp_niw.mh_accept_rate:.2f})"
    )


def main():
    print("Running Telescoping Sampler Unit & Smoke Tests...")
    test_wishart_and_invwishart_bartlett()
    test_dirichlet_robust()
    test_priors_and_eppf_steps()
    test_mvn_logpdf_batch()
    test_smoke_both_modes_on_simulated_8()
    print("\nALL TELESCOPING SAMPLER TESTS PASSED.")


if __name__ == "__main__":
    main()
