"""Import checks and lightweight 5-iteration synthetic smoke tests."""
from __future__ import annotations

import importlib
import numpy as np

import dynmfm_vi
from dynmfm_vi.families.categorical import encode_categorical_onehot


def test_all_exports_and_modules_import():
    for name in dynmfm_vi.__all__:
        assert hasattr(dynmfm_vi, name), f"Missing export {name} in dynmfm_vi"

    modules = [
        "dynmfm_vi",
        "dynmfm_vi.init_utils",
        "dynmfm_vi.mfm",
        "dynmfm_vi.tied_mfm",
        "dynmfm_vi.baselines",
        "dynmfm_vi.families",
        "dynmfm_vi.samplers",
        "dynmfm_vi.samplers.ts_python",
        "dynmfm_vi.samplers.postprocess",
        "dynmfm_vi.samplers.r_bridge",
        "experiments.common",
        "experiments.cavi.export_latex",
        "experiments.cavi.run_benchmarks",
        "experiments.cavi.run_soil",
        "experiments.cavi.run_zoo",
        "experiments.cavi.run_sep_vs_shared",
        "experiments.cavi.run_hetero8_scaling",
        "experiments.cavi.make_figures",
        "experiments.cavi.make_soil_figures",
        "experiments.svi.export_latex",
        "experiments.svi.run_benchmarks",
        "experiments.svi.make_figures",
        "experiments.data_prep.prepare_newsgroups20",
        "experiments.data_prep.prepare_zoo",
    ]
    for mod in modules:
        importlib.import_module(mod)


def test_smoke_fits():
    rng = np.random.default_rng(0)
    # 1. GaussianIndep & StudentTIndep (CAVI sep + tied)
    Y = np.vstack([rng.normal(0.0, 0.5, (30, 3)), rng.normal(4.0, 0.5, (30, 3))])
    for cls in (
        dynmfm_vi.CAVI_MFM_GaussianIndep,
        dynmfm_vi.CAVI_TiedMFM_GaussianIndep,
        dynmfm_vi.CAVI_TiedMFM_StudentTIndep,
    ):
        m = cls(Y, T=6, init="kmeans", sort_atoms=True, random_state=0)
        m.fit(max_iter=5, tol=1e-4, n_restarts=1, verbose=False)
        ps = m.posterior_summaries(n_samples=100, seed=0)
        assert np.isfinite(ps["E_K_plus"]) and ps["assignments"].shape == (60,)

    # 2. Categorical (CAVI sep)
    Y_int = rng.integers(1, 4, size=(40, 3))
    Y_oh, cat_sizes = encode_categorical_onehot(Y_int, cat_sizes=(3, 3, 3))
    mc = dynmfm_vi.CAVI_MFM_Categorical(Y_oh, T=5, cat_sizes=cat_sizes, init="random", random_state=0)
    mc.fit(max_iter=5, tol=1e-4, n_restarts=1, verbose=False)
    ps_c = mc.posterior_summaries(n_samples=100, seed=0)
    assert np.isfinite(ps_c["E_K_plus"]) and ps_c["assignments"].shape == (40,)

    # 3. vMF (SVI tied)
    X_vmf = rng.normal(size=(60, 8))
    X_vmf /= np.linalg.norm(X_vmf, axis=1, keepdims=True)
    mv = dynmfm_vi.TiedMFM_vMF(X_vmf, T=6, kappa=10.0, kappa0=0.0, init="random", random_state=0)
    mv.fit(n_iter=5, batch_size=30, n_restarts=1, verbose=False)
    ps_v = mv.posterior_summaries(n_samples=100, seed=0)
    assert np.isfinite(ps_v["E_K_plus"]) and ps_v["assignments"].shape == (60,)

    # 4. Multinomial (SVI tied)
    Y_mult = rng.poisson(3.0, size=(60, 12)).astype(float) + 1.0
    mm = dynmfm_vi.TiedMFM_Multinomial(Y_mult, T=6, a_dir0=1.0, init="random", random_state=0)
    mm.fit(n_iter=5, batch_size=30, n_restarts=1, verbose=False)
    ps_m = mm.posterior_summaries(n_samples=100, seed=0)
    assert np.isfinite(ps_m["E_K_plus"]) and ps_m["assignments"].shape == (60,)


if __name__ == "__main__":
    test_all_exports_and_modules_import()
    test_smoke_fits()
    print("ALL SMOKE CHECKS PASSED.")
