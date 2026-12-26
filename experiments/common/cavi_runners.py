"""High-level CAVI single-run and multi-method runners for paper benchmarks."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np
from scipy.special import logsumexp
from scipy.stats import betanbinom

from dynmfm_vi.baselines import (
    DPMixtureCAVI_Categorical,
    DPMixtureCAVI_Gaussian,
    DPMixtureCAVI_GaussianIndep,
    FiniteMixtureCAVI_Categorical,
    FiniteMixtureCAVI_Gaussian,
    FiniteMixtureCAVI_GaussianIndep,
)
from dynmfm_vi.mfm import (
    CAVI_MFM_Categorical,
    CAVI_MFM_Gaussian,
    CAVI_MFM_GaussianIndep,
)
from dynmfm_vi.samplers.r_bridge import pmf_quantiles
from dynmfm_vi.tied_mfm import (
    CAVI_TiedMFM_Categorical,
    CAVI_TiedMFM_Gaussian,
    CAVI_TiedMFM_GaussianIndep,
)
from .datasets import FEAR_CAT_SIZES
from .metrics import extract_active_categorical_profiles, extract_cavi_baseline_dict

CAVI_ALGO_CHOICES = ("mfm", "mfm_sorted", "dpm", "fmm")
CAVI_INIT_CHOICES = (
    "kmeans_mixgen_example",
    "kmeans",
    "multiscale_kmeans",
    "random",
    "multiscale_random",
)

_ALGO_BASE_LABELS = {
    "mfm": "MFM-CAVI",
    "mfm_sorted": "MFM-CAVI (sorted)",
    "dpm": "DPM-CAVI",
    "fmm": "FMM-CAVI (sparse)",
}


def format_gaussian_method_name(
    algo_key: str,
    atom_class: str,
    include_atom_tag: bool,
    mfm_variant: str = "untied",
    include_variant_tag: bool = False,
) -> str:
    base = _ALGO_BASE_LABELS[algo_key]
    tags: List[str] = []
    if include_variant_tag and algo_key in ("mfm", "mfm_sorted"):
        tags.append(mfm_variant)
    if include_atom_tag:
        tags.append(atom_class)
    return f"{base} [{', '.join(tags)}]" if tags else base


def format_categorical_method_name(
    algo_key: str,
    mfm_variant: str = "untied",
    include_variant_tag: bool = False,
) -> str:
    base = _ALGO_BASE_LABELS[algo_key]
    if include_variant_tag and algo_key in ("mfm", "mfm_sorted"):
        return f"{base} [{mfm_variant}]"
    return base


def run_cavi_once(
    Y: np.ndarray,
    cfg: Dict[str, Any],
    n_restarts: int = 1,
    sort_atoms: bool = False,
    max_iter: int = 300,
    tol: float = 1e-6,
    n_mc_samples: int = 5000,
    seed: int = 42,
    init: str = "kmeans_mixgen_example",
    mfm_variant: str = "untied",
    qk_warmup: Optional[int] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    common_kw = dict(
        T=cfg["T"],
        a0=cfg["a0"],
        b0=cfg["b0"],
        beta0=cfg["beta0"],
        nu0=cfg["nu0"],
        m0=cfg["m0"],
        B0=cfg["B0"],
        alpha_lambda_prior=cfg["a_l"],
        alpha_pi_prior=cfg["a_pi"],
        beta_pi_prior=cfg["b_pi"],
        init=init,
        sort_atoms=sort_atoms,
        random_state=seed,
    )
    if mfm_variant == "untied":
        model = CAVI_MFM_Gaussian(Y, keep_r_tol=0.0, **common_kw)
    elif mfm_variant == "tied":
        model = CAVI_TiedMFM_Gaussian(Y, **common_kw)
    else:
        raise ValueError(f"Unknown mfm_variant: {mfm_variant!r}")
    fit_kw: Dict[str, Any] = dict(
        max_iter=max_iter, tol=tol, tol_mode="abs", n_restarts=n_restarts, verbose=False
    )
    if qk_warmup is not None:
        fit_kw["qk_warmup"] = int(qk_warmup)
    model.fit(**fit_kw)
    elapsed = time.perf_counter() - t0
    ps = model.posterior_summaries(n_samples=n_mc_samples, seed=seed)
    n_iters = max(1, len(model.elbo_history) - 1) if model.elbo_history else 1

    kappas = np.arange(1, cfg["T"] + 1, dtype=float)
    sd_K = float(np.sqrt(np.sum(ps["q_K"] * (kappas - ps["E_K"]) ** 2)))
    E_kp_mc = float(np.sum(kappas * ps["K_plus_pmf"]))
    sd_K_plus = float(np.sqrt(np.sum(ps["K_plus_pmf"] * (kappas - E_kp_mc) ** 2)))

    return dict(
        model=model,
        ps=ps,
        elapsed_sec=elapsed,
        n_iters=n_iters,
        ms_per_iter=1000.0 * elapsed / max(1, n_iters * n_restarts),
        K_mode=int(ps["K_map"]),
        E_K=float(ps["E_K"]),
        sd_K=sd_K,
        p_K=ps["q_K"],
        K_plus_mode=int(ps["K_plus_mode"]),
        E_K_plus=float(ps["E_K_plus"]),
        sd_K_plus=sd_K_plus,
        p_Kplus=ps["K_plus_pmf"],
        E_alpha=float(ps["E_alpha"]),
        sd_alpha=float(ps["sd_alpha"]),
        assignments=ps["assignments"],
        elbo=float(model.compute_elbo()[0]),
    )


def run_mfm_cavi_once(
    Y: np.ndarray,
    cfg: Dict[str, Any],
    atom_class: str = "niw",
    n_restarts: int = 1,
    sort_atoms: bool = False,
    max_iter: int = 300,
    tol: float = 1e-6,
    n_mc_samples: int = 5000,
    seed: int = 42,
    init: str = "kmeans_mixgen_example",
    indep_n_inner: int = 1,
    mfm_variant: str = "untied",
    qk_warmup: Optional[int] = None,
) -> Dict[str, Any]:
    """Fit MFM-CAVI with either NIW ('niw') or Independent Normal-Wishart ('indep'/'indep_fixed') atoms."""
    if atom_class == "niw":
        return run_cavi_once(
            Y,
            cfg,
            n_restarts=n_restarts,
            sort_atoms=sort_atoms,
            max_iter=max_iter,
            tol=tol,
            n_mc_samples=n_mc_samples,
            seed=seed,
            init=init,
            mfm_variant=mfm_variant,
            qk_warmup=qk_warmup,
        )
    if atom_class not in ("indep", "indep_fixed"):
        raise ValueError(f"Unknown atom_class: {atom_class!r}")

    t0 = time.perf_counter()
    common_kw = dict(
        T=cfg["T"],
        a0=cfg["a0"],
        b0=cfg["b0"],
        alpha_lambda_prior=cfg["a_l"],
        alpha_pi_prior=cfg["a_pi"],
        beta_pi_prior=cfg["b_pi"],
        use_hyperprior=(atom_class == "indep"),
        n_inner=indep_n_inner,
        init=init,
        sort_atoms=sort_atoms,
        random_state=seed,
    )
    if mfm_variant == "untied":
        model = CAVI_MFM_GaussianIndep(Y, keep_r_tol=0.0, **common_kw)
    elif mfm_variant == "tied":
        model = CAVI_TiedMFM_GaussianIndep(Y, **common_kw)
    else:
        raise ValueError(f"Unknown mfm_variant: {mfm_variant!r}")
    fit_kw: Dict[str, Any] = dict(
        max_iter=max_iter, tol=tol, tol_mode="abs", n_restarts=n_restarts, verbose=False
    )
    if qk_warmup is not None:
        fit_kw["qk_warmup"] = int(qk_warmup)
    model.fit(**fit_kw)
    elapsed = time.perf_counter() - t0
    ps = model.posterior_summaries(n_samples=n_mc_samples, seed=seed)
    n_iters = max(1, len(model.elbo_history) - 1) if model.elbo_history else 1

    kappas = np.arange(1, cfg["T"] + 1, dtype=float)
    sd_K = float(np.sqrt(np.sum(ps["q_K"] * (kappas - ps["E_K"]) ** 2)))
    E_kp_mc = float(np.sum(kappas * ps["K_plus_pmf"]))
    sd_K_plus = float(np.sqrt(np.sum(ps["K_plus_pmf"] * (kappas - E_kp_mc) ** 2)))

    return dict(
        model=model,
        ps=ps,
        elapsed_sec=float(elapsed),
        n_iters=n_iters,
        ms_per_iter=1000.0 * elapsed / max(1, n_iters * n_restarts),
        K_mode=int(ps["K_map"]),
        E_K=float(ps["E_K"]),
        sd_K=sd_K,
        p_K=ps["q_K"],
        K_plus_mode=int(ps["K_plus_mode"]),
        E_K_plus=float(ps["E_K_plus"]),
        sd_K_plus=sd_K_plus,
        p_Kplus=ps["K_plus_pmf"],
        E_alpha=float(ps["E_alpha"]),
        sd_alpha=float(ps["sd_alpha"]),
        assignments=ps["assignments"],
        elbo=float(model.compute_elbo()[0]),
    )


def run_gaussian_cavi_methods(
    Y: np.ndarray,
    cfg: Dict[str, Any],
    n_restarts: int,
    max_iter: int,
    tol: float,
    n_mc_samples: int,
    seed: int,
    atom_classes: Optional[List[str]] = None,
    cavi_algos: Optional[List[str]] = None,
    cavi_init: str = "kmeans_mixgen_example",
    indep_n_inner: int = 1,
    nu0_override: Optional[float] = None,
    mfm_variants: Optional[List[str]] = None,
    sF: Optional[float] = None,
    qk_warmup: Optional[int] = None,
) -> Dict[str, Dict[str, Any]]:
    atoms = list(atom_classes) if atom_classes else ["niw"]
    algos = list(cavi_algos) if cavi_algos else list(CAVI_ALGO_CHOICES)
    variants = list(mfm_variants) if mfm_variants else ["untied"]
    include_atom_tag = (len(atoms) > 1) or (atoms[0] != "niw")
    include_variant_tag = (len(variants) > 1) or (variants[0] != "untied")
    out: Dict[str, Dict[str, Any]] = {}
    kappas = np.arange(1, cfg["T"] + 1, dtype=float)

    for atom_class in atoms:
        for algo_key in algos:
            if algo_key in ("mfm", "mfm_sorted"):
                sort_atoms = algo_key == "mfm_sorted"
                for mfm_variant in variants:
                    label = format_gaussian_method_name(
                        algo_key,
                        atom_class,
                        include_atom_tag,
                        mfm_variant=mfm_variant,
                        include_variant_tag=include_variant_tag,
                    )
                    if atom_class == "niw":
                        r = run_cavi_once(
                            Y,
                            cfg,
                            n_restarts=n_restarts,
                            sort_atoms=sort_atoms,
                            max_iter=max_iter,
                            tol=tol,
                            n_mc_samples=n_mc_samples,
                            seed=seed,
                            init=cavi_init,
                            mfm_variant=mfm_variant,
                            qk_warmup=qk_warmup,
                        )
                        r["K_quantiles"] = pmf_quantiles(r["p_K"])
                        r["K_plus_quantiles"] = pmf_quantiles(r["p_Kplus"])
                        out[label] = r
                    else:
                        t0 = time.perf_counter()
                        extra_kw: Dict[str, Any] = {}
                        if nu0_override is not None:
                            extra_kw["nu0"] = float(nu0_override)
                        if sF is not None:
                            p_dim = Y.shape[1]
                            R0 = np.ptp(Y, axis=0)
                            c0 = 2.5 + 0.5 * (p_dim - 1.0)
                            g0 = 0.5 + 0.5 * (p_dim - 1.0)
                            extra_kw["G0"] = (float(sF) * g0 / c0) * np.diag(1.0 / (R0 ** 2))
                        common_kw = dict(
                            T=cfg["T"],
                            a0=cfg["a0"],
                            b0=cfg["b0"],
                            alpha_lambda_prior=cfg["a_l"],
                            alpha_pi_prior=cfg["a_pi"],
                            beta_pi_prior=cfg["b_pi"],
                            use_hyperprior=(atom_class == "indep"),
                            n_inner=indep_n_inner,
                            init=cavi_init,
                            sort_atoms=sort_atoms,
                            random_state=seed,
                            **extra_kw,
                        )
                        if mfm_variant == "untied":
                            model = CAVI_MFM_GaussianIndep(Y, keep_r_tol=0.0, **common_kw)
                        elif mfm_variant == "tied":
                            model = CAVI_TiedMFM_GaussianIndep(Y, **common_kw)
                        else:
                            raise ValueError(f"Unknown mfm_variant: {mfm_variant!r}")
                        fit_kw: Dict[str, Any] = dict(
                            max_iter=max_iter,
                            tol=tol,
                            tol_mode="abs",
                            n_restarts=n_restarts,
                            verbose=False,
                        )
                        if qk_warmup is not None:
                            fit_kw["qk_warmup"] = int(qk_warmup)
                        model.fit(**fit_kw)
                        elapsed = time.perf_counter() - t0
                        ps = model.posterior_summaries(n_samples=n_mc_samples, seed=seed)
                        p_K = np.asarray(ps["q_K"], dtype=float)
                        p_kp = np.asarray(ps["K_plus_pmf"], dtype=float)
                        sd_K = float(np.sqrt(np.sum(p_K * (kappas - ps["E_K"]) ** 2)))
                        e_kp_mc = float(np.sum(kappas * p_kp))
                        sd_kp = float(np.sqrt(np.sum(p_kp * (kappas - e_kp_mc) ** 2)))
                        out[label] = dict(
                            model=model,
                            ps=ps,
                            elapsed_sec=float(elapsed),
                            K_mode=int(ps["K_map"]),
                            E_K=float(ps["E_K"]),
                            sd_K=sd_K,
                            K_quantiles=pmf_quantiles(p_K),
                            p_K=p_K,
                            K_plus_mode=int(ps["K_plus_mode"]),
                            E_K_plus=float(ps["E_K_plus"]),
                            sd_K_plus=sd_kp,
                            K_plus_quantiles=pmf_quantiles(p_kp),
                            p_Kplus=p_kp,
                            E_alpha=float(ps["E_alpha"]),
                            assignments=np.asarray(ps["assignments"], dtype=int),
                            elbo=float(model.compute_elbo()[0]),
                        )
            elif algo_key == "dpm":
                label = format_gaussian_method_name(algo_key, atom_class, include_atom_tag)
                t0 = time.perf_counter()
                if atom_class == "niw":
                    dp_model = DPMixtureCAVI_Gaussian(
                        Y,
                        T=cfg["T"],
                        s1=1.0,
                        s2=1.0,
                        beta0=cfg["beta0"],
                        nu0=cfg["nu0"],
                        m0=cfg["m0"],
                        B0=cfg["B0"],
                        init=cavi_init,
                        random_state=seed,
                    )
                else:
                    extra_kw = {"nu0": float(nu0_override)} if nu0_override is not None else {}
                    dp_model = DPMixtureCAVI_GaussianIndep(
                        Y,
                        T=cfg["T"],
                        s1=1.0,
                        s2=1.0,
                        use_hyperprior=(atom_class == "indep"),
                        n_inner=indep_n_inner,
                        init=cavi_init,
                        random_state=seed,
                        **extra_kw,
                    )
                dp_model.fit(max_iter=max_iter, tol=tol, n_restarts=n_restarts, verbose=False)
                out[label] = extract_cavi_baseline_dict(
                    dp_model, time.perf_counter() - t0, cfg["T"], n_mc_samples, seed
                )
            elif algo_key == "fmm":
                label = format_gaussian_method_name(algo_key, atom_class, include_atom_tag)
                t0 = time.perf_counter()
                if atom_class == "niw":
                    fmm_model = FiniteMixtureCAVI_Gaussian(
                        Y,
                        T=cfg["T"],
                        alpha0=0.01 * cfg["T"],
                        beta0=cfg["beta0"],
                        nu0=cfg["nu0"],
                        m0=cfg["m0"],
                        B0=cfg["B0"],
                        init=cavi_init,
                        random_state=seed,
                    )
                else:
                    extra_kw = {"nu0": float(nu0_override)} if nu0_override is not None else {}
                    fmm_model = FiniteMixtureCAVI_GaussianIndep(
                        Y,
                        T=cfg["T"],
                        alpha0=0.01 * cfg["T"],
                        use_hyperprior=(atom_class == "indep"),
                        n_inner=indep_n_inner,
                        init=cavi_init,
                        random_state=seed,
                        **extra_kw,
                    )
                fmm_model.fit(max_iter=max_iter, tol=tol, n_restarts=n_restarts, verbose=False)
                out[label] = extract_cavi_baseline_dict(
                    fmm_model, time.perf_counter() - t0, cfg["T"], n_mc_samples, seed
                )
            else:
                raise ValueError(f"Unknown CAVI algorithm: {algo_key!r}")
    return out


def run_categorical_cavi_methods(
    Y_oh: np.ndarray,
    T: int,
    a0: float,
    b0: float,
    a_dir0: float,
    n_restarts: int,
    max_iter: int,
    tol: float,
    n_mc_samples: int,
    seed: int,
    cavi_algos: Optional[List[str]] = None,
    cavi_init: str = "kmeans",
    mfm_variants: Optional[List[str]] = None,
    qk_warmup: Optional[int] = None,
) -> Dict[str, Dict[str, Any]]:
    algos = list(cavi_algos) if cavi_algos else list(CAVI_ALGO_CHOICES)
    variants = list(mfm_variants) if mfm_variants else ["untied"]
    include_variant_tag = (len(variants) > 1) or (variants[0] != "untied")
    cat_init = "kmeans" if cavi_init == "kmeans_mixgen_example" else cavi_init
    out: Dict[str, Dict[str, Any]] = {}
    kappas = np.arange(1, T + 1, dtype=float)

    for algo_key in algos:
        if algo_key in ("mfm", "mfm_sorted"):
            sort_atoms = algo_key == "mfm_sorted"
            for mfm_variant in variants:
                label = format_categorical_method_name(
                    algo_key,
                    mfm_variant=mfm_variant,
                    include_variant_tag=include_variant_tag,
                )
                t0 = time.perf_counter()
                common_kw = dict(
                    T=T,
                    a0=a0,
                    b0=b0,
                    alpha_lambda_prior=1.0,
                    alpha_pi_prior=4.0,
                    beta_pi_prior=3.0,
                    cat_sizes=FEAR_CAT_SIZES,
                    a_dir0=a_dir0,
                    init=cat_init,
                    sort_atoms=sort_atoms,
                    random_state=seed,
                )
                if mfm_variant == "untied":
                    model = CAVI_MFM_Categorical(Y_oh, keep_r_tol=0.0, **common_kw)
                elif mfm_variant == "tied":
                    model = CAVI_TiedMFM_Categorical(Y_oh, **common_kw)
                else:
                    raise ValueError(f"Unknown mfm_variant: {mfm_variant!r}")
                fit_kw: Dict[str, Any] = dict(
                    max_iter=max_iter, tol=tol, tol_mode="abs", n_restarts=n_restarts, verbose=False
                )
                if qk_warmup is not None:
                    fit_kw["qk_warmup"] = int(qk_warmup)
                model.fit(**fit_kw)
                elapsed = time.perf_counter() - t0
                ps = model.posterior_summaries(n_samples=n_mc_samples, seed=seed)
                p_K = np.asarray(ps["q_K"], dtype=float)
                p_kp = np.asarray(ps["K_plus_pmf"], dtype=float)
                sd_K = float(np.sqrt(np.sum(p_K * (kappas - ps["E_K"]) ** 2)))
                e_kp_mc = float(np.sum(kappas * p_kp))
                sd_kp = float(np.sqrt(np.sum(p_kp * (kappas - e_kp_mc) ** 2)))
                pi_m, pi_s, eta_m = extract_active_categorical_profiles(model)
                out[label] = dict(
                    model=model,
                    elapsed_sec=float(elapsed),
                    K_mode=int(ps["K_map"]),
                    E_K=float(ps["E_K"]),
                    sd_K=sd_K,
                    K_quantiles=pmf_quantiles(p_K),
                    p_K=p_K,
                    K_plus_mode=int(ps["K_plus_mode"]),
                    E_K_plus=float(ps["E_K_plus"]),
                    sd_K_plus=sd_kp,
                    K_plus_quantiles=pmf_quantiles(p_kp),
                    p_Kplus=p_kp,
                    E_alpha=float(ps["E_alpha"]),
                    assignments=np.asarray(ps["assignments"], dtype=int),
                    pi_mean=pi_m,
                    pi_sd=pi_s,
                    eta_mean=eta_m,
                    elbo=float(model.compute_elbo()[0]),
                )
        elif algo_key == "dpm":
            label = format_categorical_method_name(algo_key)
            t0 = time.perf_counter()
            dp_model = DPMixtureCAVI_Categorical(
                Y_oh,
                T=T,
                s1=1.0,
                s2=1.0,
                cat_sizes=FEAR_CAT_SIZES,
                a_dir0=a_dir0,
                init=cat_init,
                random_state=seed,
            )
            dp_model.fit(max_iter=max_iter, tol=tol, n_restarts=n_restarts, verbose=False)
            dp_res = extract_cavi_baseline_dict(dp_model, time.perf_counter() - t0, T, n_mc_samples, seed)
            dp_res["pi_mean"], dp_res["pi_sd"], dp_res["eta_mean"] = extract_active_categorical_profiles(dp_model)
            out[label] = dp_res
        elif algo_key == "fmm":
            label = format_categorical_method_name(algo_key)
            t0 = time.perf_counter()
            fmm_model = FiniteMixtureCAVI_Categorical(
                Y_oh,
                T=T,
                alpha0=0.01 * T,
                cat_sizes=FEAR_CAT_SIZES,
                a_dir0=a_dir0,
                init=cat_init,
                random_state=seed,
            )
            fmm_model.fit(max_iter=max_iter, tol=tol, n_restarts=n_restarts, verbose=False)
            fmm_res = extract_cavi_baseline_dict(fmm_model, time.perf_counter() - t0, T, n_mc_samples, seed)
            fmm_res["pi_mean"], fmm_res["pi_sd"], fmm_res["eta_mean"] = extract_active_categorical_profiles(fmm_model)
            out[label] = fmm_res
        else:
            raise ValueError(f"Unknown CAVI algorithm: {algo_key!r}")
    return out


def fit_fmelbo_dyn_cavi(
    cls: Any,
    Y: np.ndarray,
    T_max: int,
    model_kw: Dict[str, Any],
    fit_kw: Dict[str, Any],
    a0: float = 1.0,
    b0: float = 0.3,
    alpha_lambda_prior: float = 1.0,
    alpha_pi_prior: float = 4.0,
    beta_pi_prior: float = 3.0,
):
    """Fit fixed-k0 dynamic finite mixtures for k0 = 1..T_max and select via BNB + ELBO.

    Returns ``(best_model, best_k, best_score, t_total, elbos, q_K)``.
    """
    T_max = int(T_max)
    raw_lp = betanbinom.logpmf(
        np.arange(T_max, dtype=int),
        alpha_lambda_prior,
        alpha_pi_prior,
        beta_pi_prior,
    )
    bnb_lp = raw_lp - logsumexp(raw_lp)
    elbos = np.empty(T_max, dtype=float)
    best_score = -np.inf
    best_model = None
    best_k = -1
    t_total = 0.0
    for k0 in range(1, T_max + 1):
        t0 = time.perf_counter()
        m = cls(
            Y,
            T=k0,
            a0=a0,
            b0=b0,
            alpha_lambda_prior=alpha_lambda_prior,
            alpha_pi_prior=alpha_pi_prior,
            beta_pi_prior=beta_pi_prior,
            sort_atoms=False,
            keep_r_tol=0.0,
            **model_kw,
        )
        m.fit(qk_warmup=0, sort_until=0, tol_mode="abs", verbose=False, **fit_kw)
        t_total += time.perf_counter() - t0
        Lk = float(m.compute_elbo()[0])
        elbos[k0 - 1] = Lk
        score = float(bnb_lp[k0 - 1] + Lk)
        if score > best_score:
            best_score = score
            best_model = m
            best_k = k0
        else:
            del m
    lpost = bnb_lp + elbos
    q_K = np.exp(lpost - logsumexp(lpost))
    return best_model, best_k, best_score, t_total, elbos, q_K
