"""Tests for warmup stage in mfm.py and sort_until schedule in mfm.py and tied_mfm.py."""
from __future__ import annotations

import numpy as np

from dynmfm_vi.mfm import CAVI_MFM_GaussianIndep, SVI_MFM_GaussianIndep
from dynmfm_vi.tied_mfm import CAVI_TiedMFM_GaussianIndep, TiedMFM_GaussianIndep


def _make_data(seed=0):
    rng = np.random.default_rng(seed)
    return np.vstack(
        [
            rng.normal(0.0, 0.4, (40, 3)),
            rng.normal(4.0, 0.4, (40, 3)),
            rng.normal(-4.0, 0.4, (40, 3)),
        ]
    )


def _trace_sort_and_pi(cls, Y, fit_kwargs, sort_atoms=True, init="random"):
    model = cls(Y, T=8, init=init, sort_atoms=sort_atoms, random_state=7)
    sort_iters = []
    pi_snapshots = {}
    orig_reorder = model._reorder_atoms

    current_it = [0]

    def tracked_reorder():
        sort_iters.append(current_it[0])
        return orig_reorder()

    def cb(m, it, _t):
        pi_snapshots[it] = m.pi.copy()

    model._reorder_atoms = tracked_reorder

    # Track the iteration number right before _cavi_iteration / _svi_iteration runs.
    if hasattr(model, "_cavi_iteration"):
        orig_step = model._cavi_iteration

        def wrapped_step(*args, **kwargs):
            current_it[0] += 1
            return orig_step(*args, **kwargs)

        model._cavi_iteration = wrapped_step
    else:
        orig_step = model._svi_iteration

        def wrapped_step(*args, **kwargs):
            current_it[0] += 1
            return orig_step(*args, **kwargs)

        model._svi_iteration = wrapped_step

    model.fit(callback=cb, callback_every=1, **fit_kwargs)
    return model, sort_iters, pi_snapshots


def test_sort_until_schedules():
    Y = _make_data()
    for cls, base_fit in (
        (SVI_MFM_GaussianIndep, dict(n_iter=12, batch_size=60, n_restarts=1)),
        (TiedMFM_GaussianIndep, dict(n_iter=12, batch_size=60, n_restarts=1)),
        (CAVI_MFM_GaussianIndep, dict(max_iter=12, tol=None, n_restarts=1)),
        (CAVI_TiedMFM_GaussianIndep, dict(max_iter=12, tol=None, n_restarts=1)),
    ):
        # 1. Stop after specified number of iterations (sort_until=5)
        _, iters_5, _ = _trace_sort_and_pi(
            cls,
            Y,
            dict(**base_fit, qk_warmup=2, sort_after=1, sort_every=2, sort_until=5),
        )
        assert iters_5 == [1, 2, 3, 5], f"{cls.__name__} sort_until=5 got {iters_5}"

        # 2. Stop immediately after warmup stage (sort_until="warmup")
        _, iters_w, _ = _trace_sort_and_pi(
            cls,
            Y,
            dict(**base_fit, qk_warmup=3, sort_after=1, sort_every=5, sort_until="warmup"),
        )
        assert iters_w == [1, 3], f"{cls.__name__} sort_until='warmup' got {iters_w}"

        # 3. sort_until=0 disables sorting even during/at end of warmup
        _, iters_0, _ = _trace_sort_and_pi(
            cls,
            Y,
            dict(**base_fit, qk_warmup=3, sort_after=1, sort_every=1, sort_until=0),
        )
        assert iters_0 == [], f"{cls.__name__} sort_until=0 got {iters_0}"

        # 4. sort_until="warmup" with qk_warmup=0 disables sorting
        _, iters_w0, _ = _trace_sort_and_pi(
            cls,
            Y,
            dict(**base_fit, qk_warmup=0, sort_after=1, sort_every=1, sort_until="warmup"),
        )
        assert iters_w0 == [], f"{cls.__name__} sort_until='warmup' qk_warmup=0 got {iters_w0}"

        # 5. Default sort_until=None keeps sorting past warmup
        _, iters_inf, _ = _trace_sort_and_pi(
            cls,
            Y,
            dict(**base_fit, qk_warmup=3, sort_after=None, sort_every=3, sort_until=None),
        )
        assert iters_inf == [3, 6, 9, 12], f"{cls.__name__} sort_until=None got {iters_inf}"


def test_warmup_modes_and_cavi_monotonicity():
    Y = _make_data(seed=1)
    for cls, is_svi in (
        (SVI_MFM_GaussianIndep, True),
        (TiedMFM_GaussianIndep, True),
        (CAVI_MFM_GaussianIndep, False),
        (CAVI_TiedMFM_GaussianIndep, False),
    ):
        base = (
            dict(n_iter=10, batch_size=60, n_restarts=1)
            if is_svi
            else dict(max_iter=12, tol=None, elbo_every=1, n_restarts=1)
        )

        # Uniform warmup freezes q(K) at uniform for it=1..3, then updates at it=4
        m_u, _, pis_u = _trace_sort_and_pi(
            cls, Y, dict(**base, qk_warmup=3, qk_warmup_mode="uniform", sort_until="warmup")
        )
        assert np.allclose(pis_u[1], 1.0 / m_u.T)
        assert np.allclose(pis_u[3], 1.0 / m_u.T)
        assert not np.allclose(pis_u[4], 1.0 / m_u.T)

        # Full / n_active / uniform_tail freeze during warmup and reset to uniform at it == qk_warmup
        for mode in ("full", "n_active", "uniform_tail"):
            m_m, _, pis_m = _trace_sort_and_pi(
                cls,
                Y,
                dict(**base, qk_warmup=3, qk_warmup_mode=mode, sort_until="warmup"),
                init="kmeans",
            )
            assert np.allclose(pis_m[1], pis_m[2]), f"{cls.__name__} {mode} changed pi during warmup"
            assert np.allclose(pis_m[3], 1.0 / m_m.T), f"{cls.__name__} {mode} did not reset pi at warmup end"
            assert not np.allclose(pis_m[4], 1.0 / m_m.T), f"{cls.__name__} {mode} did not update pi after warmup"

        # Tempered warmup updates q(K) during warmup
        _, _, pis_t = _trace_sort_and_pi(
            cls, Y, dict(**base, qk_warmup=3, qk_warmup_mode="tempered", sort_until="warmup")
        )
        assert not np.allclose(pis_t[1], 1.0 / 8.0)

        # CAVI ELBO is monotone after sort_until="warmup"
        if not is_svi:
            elbos = [e[1] for e in m_u.elbo_history]
            post_diffs = np.diff(elbos[3:])  # indices >= 3 correspond to it >= 3 -> it >= 4
            assert np.all(post_diffs >= -1e-7), (
                f"{cls.__name__} post-warmup ELBO decreased with sort_until='warmup': {post_diffs.min()}"
            )


def test_validation_errors():
    Y = _make_data(seed=2)
    for cls, fit_base in (
        (SVI_MFM_GaussianIndep, dict(n_iter=2, batch_size=32)),
        (TiedMFM_GaussianIndep, dict(n_iter=2, batch_size=32)),
        (CAVI_MFM_GaussianIndep, dict(max_iter=2)),
        (CAVI_TiedMFM_GaussianIndep, dict(max_iter=2)),
    ):
        m = cls(Y, T=5, random_state=0)
        for bad_kw in (
            dict(sort_until=-1),
            dict(sort_until=True),
            dict(sort_until=False),
            dict(sort_until="bad"),
            dict(sort_until=1.5),
            dict(qk_warmup=-1),
            dict(qk_warmup=True),
            dict(sort_every=0),
            dict(sort_after=-1),
            dict(qk_warmup_mode="invalid"),
        ):
            kw = dict(**fit_base, **bad_kw)
            try:
                m.fit(**kw)
            except ValueError:
                pass
            else:
                raise AssertionError(f"{cls.__name__}.fit({bad_kw}) did not raise ValueError")


def test_cavi_reorder_symmetric_alpha_hat_and_default_protocol():
    import warnings
    from scipy.special import logsumexp, psi

    rng = np.random.default_rng(12)
    Y = np.vstack(
        [
            rng.normal(-6.0, 0.4, (40, 3)),
            rng.normal(0.0, 0.4, (40, 3)),
            rng.normal(6.0, 0.4, (40, 3)),
        ]
    )
    T = 12
    # Place an active cluster at high index 10 (beyond kappa < 11) and verify
    # promotion to a low index yields symmetric alpha_hat and synced alpha_bar.
    m2 = CAVI_MFM_GaussianIndep(Y, T=T, init="kmeans", sort_atoms=True, random_state=3)
    m2._init_local_cache()
    # Swap atom 0 and atom 10, and give atom 10 the largest marginal weight in alpha_hat[10..11]
    perm = np.arange(T)
    perm[0], perm[10] = 10, 0
    for name in m2._atom_params:
        setattr(m2, name, getattr(m2, name)[perm])
    m2._invalidate_atoms()
    for kappa in range(1, T + 1):
        a = np.full(kappa, 0.1)
        if kappa <= 10:
            a[0] = 0.1
            if kappa > 1:
                a[1] = 20.0
        else:
            a[10] = 80.0
            a[0] = 0.1
            a[1] = 20.0
        m2.alpha_hat[kappa - 1] = a
    m2.pi = np.full(T, 1.0 / T)
    m2.log_pi = np.full(T, -np.log(T))
    m2._update_q_alpha_eta()
    m2._init_local_cache()

    ab_pre = m2.a_eta_hat / m2.b_eta_hat
    m2._cavi_iteration(damping=1.0, update_qK=False, do_sort=True)
    # Atom with mean near cluster 0 (now promoted back to slot 0) must not be
    # penalized to ~alpha_bar/kappa in small kappas like kappa=3.
    E_after = m2._expected_log_lik(Y)
    for kappa in (2, 3, 5):
        log_rho = E_after[:, :kappa] - np.log(kappa)
        rk = np.exp(log_rho - logsumexp(log_rho, axis=1, keepdims=True))
        assert rk[:, 0].sum() > 25.0
        assert m2.alpha_hat[kappa - 1][0] > 25.0, (
            f"Promoted atom penalized at kappa={kappa}: {m2.alpha_hat[kappa - 1]}"
        )
    # Verify q(alpha_eta) was updated AFTER sorting using post-sort alpha_hat
    s_expected = sum(
        m2.pi[k - 1] * (psi(ab_pre + 1.0) - psi(ab_pre / k + 1.0) + m2._E_log_eta(k).sum() / k)
        for k in m2.kappas[m2.active]
    )
    b_expected = max(1e-6, m2.b0 - s_expected)
    assert np.isclose(m2.b_eta_hat, b_expected)
    assert np.isclose(m2.alpha_bar, m2.a_eta_hat / b_expected)

    # Also verify Tied CAVI updates q(alpha_eta) AFTER sorting self.a
    mt = CAVI_TiedMFM_GaussianIndep(Y, T=T, init="kmeans", sort_atoms=True, random_state=3)
    for name in mt._atom_params:
        setattr(mt, name, getattr(mt, name)[perm])
    mt.a = mt.a[perm]
    mt._invalidate_atoms()
    mt.pi = np.full(T, 1.0 / T)
    mt.log_pi = np.full(T, -np.log(T))
    mt._update_q_alpha_eta()
    mt._init_local_cache()
    ab_t_pre = mt.a_eta_hat / mt.b_eta_hat
    mt._cavi_iteration(damping=1.0, update_qK=False, do_sort=True)
    _, _, S_post, _ = mt._prefix()
    k = mt.kappas
    b_t_expected = max(
        1e-6,
        mt.b0 - float(np.sum(mt.pi * (psi(ab_t_pre + 1.0) - psi(ab_t_pre / k + 1.0) + S_post / k))),
    )
    assert np.isclose(mt.b_eta_hat, b_t_expected)

    # Verify warmup-then-sort-once protocol on both CAVI classes runs warmup=5,
    # sorts once at it=5, and is monotone with no warnings afterward.
    for cls in (CAVI_MFM_GaussianIndep, CAVI_TiedMFM_GaussianIndep):
        with warnings.catch_warnings(record=True) as wrec:
            warnings.simplefilter("always")
            model, sort_iters, pis = _trace_sort_and_pi(
                cls,
                Y,
                dict(
                    max_iter=15,
                    tol=None,
                    elbo_every=1,
                    n_restarts=1,
                    qk_warmup=5,
                    qk_warmup_mode="uniform",
                    sort_every=5,
                    sort_until="warmup",
                ),
                sort_atoms=True,
            )
        assert sort_iters == [5], f"{cls.__name__} warmup-once sort_iters={sort_iters}"
        assert np.allclose(pis[1], 1.0 / model.T) and np.allclose(pis[5], 1.0 / model.T)
        assert not np.allclose(pis[6], 1.0 / model.T)
        elbos = [e[1] for e in model.elbo_history]
        assert np.all(np.diff(elbos[5:]) >= -1e-7)
        assert not any("surrogate ELBO decreased" in str(w.message) for w in wrec)


if __name__ == "__main__":
    test_sort_until_schedules()
    test_warmup_modes_and_cavi_monotonicity()
    test_validation_errors()
    test_cavi_reorder_symmetric_alpha_hat_and_default_protocol()
    print("ALL WARMUP AND SORT SCHEDULE TESTS PASSED.")
