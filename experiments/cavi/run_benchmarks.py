"""Unified CAVI benchmark driver: MFM-CAVI vs. DP-CAVI, SFM-CAVI, FM-ELBO-Dyn, and TS (R)."""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "6")

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal, multivariate_t
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from dynmfm_vi.baselines import (
    DPMixtureCAVI_Categorical,
    DPMixtureCAVI_Gaussian,
    DPMixtureCAVI_GaussianIndep,
    DPMixtureCAVI_StudentTIndep,
    FiniteMixtureCAVI_Categorical,
    FiniteMixtureCAVI_Gaussian,
    FiniteMixtureCAVI_GaussianIndep,
    FiniteMixtureCAVI_StudentTIndep,
)
from dynmfm_vi.mfm import (
    CAVI_MFM_GaussianIndep,
    CAVI_MFM_StudentTIndep,
    FixedDynCAVI_Categorical,
    FixedDynCAVI_Gaussian,
    FixedDynCAVI_GaussianIndep,
    FixedDynCAVI_StudentTIndep,
)
from dynmfm_vi.samplers.r_bridge import (
    find_rscript,
    run_r_gaussian_ts,
    run_r_lca_ts,
    run_r_studentt_ts,
    run_r_ts_once,
)
from dynmfm_vi.tied_mfm import CAVI_TiedMFM_GaussianIndep, CAVI_TiedMFM_StudentTIndep
from experiments.common import (
    CAVI_INIT_CHOICES,
    DATA_DIR,
    FEAR_CAT_SIZES,
    OUTPUTS_DIR,
    assign_observations as _assign_observations,
    build_experiment_config,
    build_indep_G0,
    build_thyroid_cavi_config,
    extract_active_categorical_profiles as _extract_active_categorical_profiles,
    extract_baseline_cavi_params,
    extract_cavi_baseline_dict as _extract_cavi_baseline_dict,
    extract_cavi_params,
    extract_elbo_history,
    fit_fmelbo_dyn_cavi,
    generate_hetero8,
    generate_sim4_data,
    load_fear_data,
    load_soil_split,
    load_thyroid_data,
    match_and_score_params,
    match_profiles_to_stern,
    pad_pmf as _pad_pmf,
    run_categorical_cavi_methods,
    run_gaussian_cavi_methods,
    run_mfm_cavi_once,
)
from experiments.cavi.export_latex import export_all_artifacts

# =====================================================================
# CAVI baseline helper (supports both e0=0.01 and e0=1.0)
# =====================================================================
def _fit_baseline_gaussian(kind: str, Y: np.ndarray, cfg: dict, alpha0: float,
                           atom_class: str, init: str, n_restarts: int,
                           max_iter: int, tol: float, n_mc_samples: int,
                           seed: int, s2: float = 0.3, sF: float | None = None) -> dict:
    t0 = time.perf_counter()
    if atom_class == "niw":
        common = dict(
            T=cfg["T"], beta0=cfg["beta0"], nu0=cfg["nu0"],
            m0=cfg["m0"], B0=cfg["B0"], init=init, random_state=seed,
        )
        if kind == "DP":
            model = DPMixtureCAVI_Gaussian(Y, s1=1.0, s2=s2, **common)
        else:
            model = FiniteMixtureCAVI_Gaussian(Y, alpha0=alpha0, **common)
    else:
        common = dict(
            T=cfg["T"], use_hyperprior=(atom_class == "indep"),
            n_inner=1, init=init, random_state=seed,
        )
        G0 = build_indep_G0(Y, sF)
        if G0 is not None:
            common["G0"] = G0
        if kind == "DP":
            model = DPMixtureCAVI_GaussianIndep(Y, s1=1.0, s2=s2, **common)
        else:
            model = FiniteMixtureCAVI_GaussianIndep(Y, alpha0=alpha0, **common)

    model.fit(max_iter=max_iter, tol=tol, n_restarts=n_restarts, verbose=False)
    elapsed = time.perf_counter() - t0
    ps = model.posterior_summaries(n_samples=n_mc_samples, seed=seed)
    p_kp = np.asarray(ps["K_plus_pmf"], dtype=float)
    mode = int(ps.get("K_plus_mode", int(np.argmax(p_kp)) + 1))
    return dict(
        model=model,
        elapsed_sec=float(elapsed),
        E_K_plus=float(ps["E_K_plus"]),
        K_plus_mode=mode,
        p_Kplus=p_kp,
        assignments=np.asarray(ps["assignments"], dtype=int),
    )


def _fit_baseline_categorical(kind: str, Y_oh: np.ndarray, T: int, alpha0: float,
                              init: str, n_restarts: int, max_iter: int,
                              tol: float, n_mc_samples: int, seed: int,
                              s2: float = 0.3, a_dir0: float = 1.0) -> dict:
    t0 = time.perf_counter()
    cat_init = "kmeans" if init == "kmeans_mixgen_example" else init
    common = dict(
        T=T, cat_sizes=FEAR_CAT_SIZES, a_dir0=a_dir0,
        init=cat_init, random_state=seed,
    )
    if kind == "DP":
        model = DPMixtureCAVI_Categorical(Y_oh, s1=1.0, s2=s2, **common)
    else:
        model = FiniteMixtureCAVI_Categorical(Y_oh, alpha0=alpha0, **common)
    model.fit(max_iter=max_iter, tol=tol, n_restarts=n_restarts, verbose=False)
    elapsed = time.perf_counter() - t0
    res = _extract_cavi_baseline_dict(model, elapsed, T, n_mc_samples, seed)
    res["pi_mean"], res["pi_sd"], res["eta_mean"] = _extract_active_categorical_profiles(model)
    return res


def _fit_fmelbo_dyn_gaussian(Y: np.ndarray, cfg: dict, atom_class: str, init: str,
                             n_restarts: int, max_iter: int, tol: float,
                             n_mc_samples: int, seed: int, sF: float | None = None) -> dict:
    if atom_class == "niw":
        cls = FixedDynCAVI_Gaussian
        model_kw = dict(
            beta0=cfg["beta0"], nu0=cfg["nu0"],
            m0=cfg["m0"], B0=cfg["B0"], init=init, random_state=seed,
        )
    else:
        cls = FixedDynCAVI_GaussianIndep
        model_kw = dict(
            use_hyperprior=(atom_class == "indep"),
            n_inner=1, init=init, random_state=seed,
        )
        G0 = build_indep_G0(Y, sF)
        if G0 is not None:
            model_kw["G0"] = G0
    best_m, _, _, elapsed, _, q_K = fit_fmelbo_dyn_cavi(
        cls,
        Y,
        cfg["T"],
        model_kw,
        dict(max_iter=max_iter, tol=tol, n_restarts=n_restarts),
        a0=cfg.get("a0", 1.0),
        b0=cfg.get("b0", 0.3),
    )
    ps = best_m.posterior_summaries(n_samples=n_mc_samples, seed=seed)
    p_kp = np.asarray(ps["K_plus_pmf"], dtype=float)
    mode = int(ps.get("K_plus_mode", int(np.argmax(p_kp)) + 1))
    return dict(
        model=best_m,
        elapsed_sec=float(elapsed),
        E_K_plus=float(ps["E_K_plus"]),
        K_plus_mode=mode,
        p_Kplus=p_kp,
        p_K=q_K,
        assignments=np.asarray(ps["assignments"], dtype=int),
    )


def _mfm_variant_entries(cfg: dict, default_variant: str = "untied") -> list[tuple[str, str]]:
    if cfg.get("both_mfm_variants", False):
        return [("MFM_tied", "tied"), ("MFM_untied", "untied")]
    return [("MFM", cfg.get("mfm_variant", default_variant))]


def _format_cavi_progress_line(row: dict, ari_method: str | None = None) -> str:
    parts = []
    for m in ("MFM", "MFM_tied", "MFM_untied", "DP", "SFM01", "SFM1", "FMELBO", "TS"):
        kp_k = f"{m}_Kplus"
        if kp_k not in row or pd.isna(row[kp_k]):
            continue
        disp = "FM-ELBO-Dyn" if m == "FMELBO" else m
        seg = f"{disp} K+={row[kp_k]:.2f}"
        if f"{m}_ARI" in row and pd.notna(row[f"{m}_ARI"]):
            seg += f" ARI={row[f'{m}_ARI']:.3f}"
        if m == ari_method and f"{m}_ARI_heldout" in row and pd.notna(row[f"{m}_ARI_heldout"]):
            seg += f" (held={row[f'{m}_ARI_heldout']:.3f})"
        if f"{m}_stern_mae" in row and pd.notna(row[f"{m}_stern_mae"]) and m in ("MFM", "MFM_tied", "MFM_untied"):
            seg += f" MAE={row[f'{m}_stern_mae']:.3f}"
        parts.append(seg)
    return " | ".join(parts)


# =====================================================================
# Single-trial workers
# =====================================================================
def _sim4_one_task(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "1"
    N, tr, run_ts, rscript_str, cfg = args_tuple
    t0 = time.perf_counter()

    data_seed = cfg["data_seed"] if cfg["fix_data"] else cfg["data_seed"] + 100 * tr
    inf_seed = cfg["seed"] + tr
    if cfg["dataset"] == "hetero8":
        Y, z_true, true_eta, true_mu, true_cov = generate_hetero8(
            N=N, p=cfg["p"], spacing=cfg.get("spacing", 5.5), seed=data_seed,
        )
        Y_te = generate_hetero8(
            N=1000, p=cfg["p"], spacing=cfg.get("spacing", 5.5), seed=912345 + tr,
        )[0]
        mcfg = build_experiment_config(Y, dataset="simulated_4", T=cfg["T"], prior_mode="default")
    else:
        Y, z_true, true_eta, true_mu, true_cov = generate_sim4_data(
            dataset=cfg["dataset"], N=N, p=cfg["p"], seed=data_seed, sep_scale=cfg["sep_scale"],
        )
        Y_te = generate_sim4_data(
            dataset=cfg["dataset"], N=1000, p=cfg["p"], seed=912345 + tr, sep_scale=cfg["sep_scale"],
        )[0]
        mcfg = build_experiment_config(Y, dataset=cfg["dataset"], T=cfg["T"], prior_mode="default")
    occ = np.unique(z_true)
    K_true = int(occ.size)
    occ_mu, occ_cov = true_mu[occ], true_cov[occ]
    occ_eta = true_eta[occ] / np.maximum(true_eta[occ].sum(), 1e-12)

    T = cfg["T"]
    sF = cfg.get("sF", None)

    row = dict(N=N, trial=tr + 1, K_true=K_true)
    pmfs = {}
    elbo_histories = {}

    # 1. MFM-CAVI
    qk_warmup = int(cfg.get("qk_warmup", 0))
    for mkey, mfm_variant in _mfm_variant_entries(cfg, "tied"):
        if cfg["atom_class"] in ("indep", "indep_fixed"):
            mfm_out = next(iter(run_gaussian_cavi_methods(
                Y, mcfg, n_restarts=cfg["restarts"], max_iter=cfg["max_iter"], tol=cfg["tol"],
                n_mc_samples=cfg["n_mc_samples"], seed=inf_seed,
                atom_classes=[cfg["atom_class"]],
                cavi_algos=["mfm_sorted"] if cfg["sort_atoms"] else ["mfm"],
                cavi_init=cfg["init"],
                mfm_variants=[mfm_variant],
                sF=sF,
                qk_warmup=qk_warmup,
            ).values()))
        else:
            mfm_out = run_mfm_cavi_once(
                Y, mcfg, atom_class=cfg["atom_class"], n_restarts=cfg["restarts"],
                sort_atoms=cfg["sort_atoms"], max_iter=cfg["max_iter"], tol=cfg["tol"],
                n_mc_samples=cfg["n_mc_samples"], seed=inf_seed, init=cfg["init"],
                mfm_variant=mfm_variant,
                qk_warmup=qk_warmup,
            )
        e_mu, e_cov, e_eta = extract_cavi_params(mfm_out["model"])
        rec = match_and_score_params(occ_mu, occ_cov, occ_eta, e_mu, e_cov, e_eta)
        row[f"{mkey}_Kplus"] = float(mfm_out["E_K_plus"])
        row[f"{mkey}_mode"] = int(mfm_out["K_plus_mode"])
        row[f"{mkey}_exact"] = int(mfm_out["K_plus_mode"] == K_true)
        row[f"{mkey}_ARI"] = float(adjusted_rand_score(z_true, mfm_out["assignments"]))
        row[f"{mkey}_mu_rmse"] = float(rec["rmse_mu"])
        row[f"{mkey}_pll"] = float(mfm_out["model"].predictive_log_lik(Y_te))
        row[f"{mkey}_time"] = float(mfm_out["elapsed_sec"])
        pmfs[mkey] = np.asarray(mfm_out["p_Kplus"], dtype=float).tolist()
        pmfs[f"{mkey}_qK"] = np.asarray(mfm_out["p_K"], dtype=float).tolist()
        eh = extract_elbo_history(mfm_out["model"])
        if eh:
            elbo_histories[mkey] = eh

    # 2. CAVI baselines: DP, SFM01, SFM1 (strictly matched atom prior & s2=b0=0.3)
    if cfg.get("run_baselines", True):
        for key, bkind, alpha0 in (
            ("DP", "DP", 0.0),
            ("SFM01", "SFM", 0.01 * T),
            ("SFM1", "SFM", 1.0 * T),
        ):
            bout = _fit_baseline_gaussian(
                bkind, Y, mcfg, alpha0=alpha0, atom_class=cfg["atom_class"],
                init=cfg["init"], n_restarts=cfg["restarts"], max_iter=cfg["max_iter"],
                tol=cfg["tol"], n_mc_samples=cfg["n_mc_samples"], seed=inf_seed, s2=0.3, sF=sF,
            )
            e_mu_b, e_cov_b, e_eta_b = extract_baseline_cavi_params(bout["model"])
            rec_b = match_and_score_params(occ_mu, occ_cov, occ_eta, e_mu_b, e_cov_b, e_eta_b)
            row[f"{key}_Kplus"] = float(bout["E_K_plus"])
            row[f"{key}_mode"] = int(bout["K_plus_mode"])
            row[f"{key}_exact"] = int(bout["K_plus_mode"] == K_true)
            row[f"{key}_ARI"] = float(adjusted_rand_score(z_true, bout["assignments"]))
            row[f"{key}_mu_rmse"] = float(rec_b["rmse_mu"])
            row[f"{key}_pll"] = float(bout["model"].predictive_log_lik(Y_te))
            row[f"{key}_time"] = float(bout["elapsed_sec"])
            pmfs[key] = np.asarray(bout["p_Kplus"], dtype=float).tolist()
            eh = extract_elbo_history(bout["model"])
            if eh:
                elbo_histories[key] = eh

        # 2b. Dynamic-prior Finite-Mixture VI + ELBO model selection (FM-ELBO-Dyn, k=1..T)
        if cfg.get("run_fmelbo", True):
            _best_f = _fit_fmelbo_dyn_gaussian(
                Y, mcfg, atom_class=cfg["atom_class"], init=cfg["init"],
                n_restarts=cfg["restarts"], max_iter=cfg["max_iter"], tol=cfg["tol"],
                n_mc_samples=cfg["n_mc_samples"], seed=inf_seed, sF=sF,
            )
            _e_mu_f, _e_cov_f, _e_eta_f = extract_cavi_params(_best_f["model"])
            _rec_f = match_and_score_params(occ_mu, occ_cov, occ_eta, _e_mu_f, _e_cov_f, _e_eta_f)
            row["FMELBO_Kplus"] = float(_best_f["E_K_plus"])
            row["FMELBO_mode"] = int(_best_f["K_plus_mode"])
            row["FMELBO_exact"] = int(_best_f["K_plus_mode"] == K_true)
            row["FMELBO_ARI"] = float(adjusted_rand_score(z_true, _best_f["assignments"]))
            row["FMELBO_mu_rmse"] = float(_rec_f["rmse_mu"])
            row["FMELBO_pll"] = float(_best_f["model"].predictive_log_lik(Y_te))
            row["FMELBO_time"] = float(_best_f["elapsed_sec"])
            pmfs["FMELBO"] = _pad_pmf(_best_f["p_Kplus"], T).tolist()
            pmfs["FMELBO_qK"] = _pad_pmf(_best_f["p_K"], T).tolist()

    # 3. Optional R Telescoping Sampler (matched sF)
    if run_ts and rscript_str:
        r_work = Path(cfg["r_work_dir"])
        if cfg["dataset"] == "hetero8":
            ts_out = run_r_gaussian_ts(
                Y_tr=Y, Y_te=Y_te, rscript_exe=Path(rscript_str), work_dir=r_work,
                tag=f"hetero8_N{N}_t{tr + 1}", n_sim=cfg["ts_nsim"],
                burnin_frac=cfg["burnin_frac"], ts_trunc=cfg["ts_trunc"],
                k0=cfg["k0"], seed=inf_seed, keep_files=False,
                sF=float(sF) if sF is not None else 100.0,
                init_kmeans_means=True,
            )
            row["TS_mu_rmse"] = float("nan")
        else:
            ts_out = run_r_ts_once(
                Y=Y, Y_te=Y_te, rscript_exe=Path(rscript_str), work_dir=r_work,
                tag=f"{cfg['dataset']}_N{N}_t{tr + 1}", n_sim=cfg["ts_nsim"],
                burnin_frac=cfg["burnin_frac"], ts_trunc=cfg["ts_trunc"],
                k0=cfg["k0"], seed=inf_seed, keep_files=False,
            )
            rec_r = match_and_score_params(
                occ_mu, occ_cov, occ_eta, ts_out["mu_mean"], ts_out["sig_mean"], ts_out["eta_mean"]
            )
            row["TS_mu_rmse"] = float(rec_r["rmse_mu"])
        row["TS_Kplus"] = float(ts_out["E_K_plus"])
        row["TS_mode"] = int(ts_out["K_plus_mode"])
        row["TS_exact"] = int(ts_out["K_plus_mode"] == K_true)
        row["TS_ARI"] = float(adjusted_rand_score(z_true, ts_out["assignments"]))
        row["TS_pll"] = float(ts_out["pred_log_lik"])
        row["TS_time"] = float(ts_out["elapsed_sec"])
        pmfs["TS"] = _pad_pmf(ts_out["p_Kplus"], T).tolist()
        pmfs["TS_pK"] = _pad_pmf(ts_out["p_K"], T).tolist()

    row["wall_s"] = time.perf_counter() - t0
    return row, pmfs, elbo_histories


def _thyroid_one_trial(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "6"
    tr, run_ts, rscript_str, cfg = args_tuple
    t0 = time.perf_counter()

    trial_seed = cfg["seed"] + tr
    rscript_exe = Path(rscript_str) if rscript_str else None
    Y, z_true, _, _ = load_thyroid_data(rscript_exe, Path(cfg["data_cache_dir"]))
    K_true = 3
    T = cfg["T"]
    sF = cfg.get("sF", 12.0)
    restarts = cfg["restarts"]
    mfm_entries = _mfm_variant_entries(cfg, "untied")

    class _NS:
        pass
    ns = _NS()
    ns.thyroid_prior = cfg["thyroid_prior"]
    ns.nu0 = None
    ns.B0_scale = None
    ns.a0 = None
    ns.b0 = None
    ns.beta0 = None
    mcfg = build_thyroid_cavi_config(Y, T, ns)

    # Full-dataset fits
    qk_warmup = int(cfg.get("qk_warmup", 0))
    cavi_res = {}
    for mkey, mfm_variant in mfm_entries:
        mfm_out = run_gaussian_cavi_methods(
            Y, mcfg, n_restarts=restarts, max_iter=cfg["max_iter"],
            tol=cfg["tol"], n_mc_samples=cfg["n_mc_samples"], seed=trial_seed,
            atom_classes=[cfg["atom_class"]],
            cavi_algos=["mfm_sorted"] if cfg["sort_atoms"] else ["mfm"],
            cavi_init=cfg["init"],
            mfm_variants=[mfm_variant],
            sF=sF,
            qk_warmup=qk_warmup,
        )
        cavi_res[mkey] = next(iter(mfm_out.values()))
    if cfg.get("run_baselines", True):
        for key, bkind, alpha0 in (("DP", "DP", 0.0), ("SFM01", "SFM", 0.01 * T), ("SFM1", "SFM", 1.0 * T)):
            cavi_res[key] = _fit_baseline_gaussian(
                bkind, Y, mcfg, alpha0=alpha0, atom_class=cfg["atom_class"],
                init=cfg["init"], n_restarts=restarts, max_iter=cfg["max_iter"],
                tol=cfg["tol"], n_mc_samples=cfg["n_mc_samples"], seed=trial_seed, s2=0.3, sF=sF,
            )
        if cfg.get("run_fmelbo", True):
            cavi_res["FMELBO"] = _fit_fmelbo_dyn_gaussian(
                Y, mcfg, atom_class=cfg["atom_class"], init=cfg["init"],
                n_restarts=restarts, max_iter=cfg["max_iter"], tol=cfg["tol"],
                n_mc_samples=cfg["n_mc_samples"], seed=trial_seed, sF=sF,
            )

    ts_res = None
    if run_ts and rscript_exe is not None:
        ts_res = run_r_gaussian_ts(
            Y_tr=Y, Y_te=None, rscript_exe=rscript_exe, work_dir=Path(cfg["r_work_dir"]),
            tag=f"thyroid_t{tr + 1}", n_sim=cfg["ts_nsim"], burnin_frac=cfg["burnin_frac"],
            ts_trunc=cfg["ts_trunc"], k0=15, seed=trial_seed, keep_files=False,
            sF=float(sF) if sF is not None else 100.0,
        )
        cavi_res["TS"] = ts_res

    # Optional held-out PLL (skipped if cv_folds == 0)
    pll_accum = {k: [] for k in cavi_res}
    if cfg["cv_folds"] > 0:
        if cfg["cv_folds"] == 1:
            idx_tr, idx_te = train_test_split(np.arange(len(Y)), test_size=0.2, stratify=z_true, random_state=trial_seed)
            splits = [(idx_tr, idx_te)]
        else:
            splits = list(StratifiedKFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=trial_seed).split(Y, z_true))
        for fold_i, (tr_idx, te_idx) in enumerate(splits):
            Y_tr, Y_te = Y[tr_idx], Y[te_idx]
            cfg_tr = build_thyroid_cavi_config(Y_tr, T, ns)
            for mkey, mfm_variant in mfm_entries:
                mfm_tr = next(iter(run_gaussian_cavi_methods(
                    Y_tr, cfg_tr, n_restarts=restarts, max_iter=cfg["max_iter"],
                    tol=cfg["tol"], n_mc_samples=1000, seed=trial_seed + fold_i,
                    atom_classes=[cfg["atom_class"]],
                    cavi_algos=["mfm_sorted"] if cfg["sort_atoms"] else ["mfm"],
                    cavi_init=cfg["init"], mfm_variants=[mfm_variant], sF=sF,
                    qk_warmup=qk_warmup,
                ).values()))
                pll_accum[mkey].append(float(mfm_tr["model"].predictive_log_lik(Y_te)))
            if cfg.get("run_baselines", True):
                for key, bkind, alpha0 in (("DP", "DP", 0.0), ("SFM01", "SFM", 0.01 * T), ("SFM1", "SFM", 1.0 * T)):
                    b_tr = _fit_baseline_gaussian(
                        bkind, Y_tr, cfg_tr, alpha0=alpha0, atom_class=cfg["atom_class"],
                        init=cfg["init"], n_restarts=restarts, max_iter=cfg["max_iter"],
                        tol=cfg["tol"], n_mc_samples=1000, seed=trial_seed + fold_i, s2=0.3, sF=sF,
                    )
                    pll_accum[key].append(float(b_tr["model"].predictive_log_lik(Y_te)))
            if run_ts and rscript_exe is not None:
                ts_tr = run_r_gaussian_ts(
                    Y_tr=Y_tr, Y_te=Y_te, rscript_exe=rscript_exe, work_dir=Path(cfg["r_work_dir"]),
                    tag=f"thyroid_t{tr + 1}_f{fold_i + 1}", n_sim=cfg["ts_nsim"],
                    burnin_frac=cfg["burnin_frac"], ts_trunc=cfg["ts_trunc"],
                    k0=15, seed=trial_seed + fold_i, keep_files=False,
                    sF=float(sF) if sF is not None else 100.0,
                )
                pll_accum["TS"].append(float(ts_tr["pred_log_lik"]))

    row = dict(trial=tr + 1, seed=trial_seed, K_true=K_true)
    pmfs = {}
    elbo_histories = {}
    ts_assign = ts_res["assignments"] if ts_res is not None else None
    for key, res in cavi_res.items():
        z = np.asarray(res["assignments"]).astype(int).ravel()
        pmf = _pad_pmf(res["p_Kplus"], T)
        mode = int(res["K_plus_mode"])
        row[f"{key}_Kplus"] = float(res["E_K_plus"])
        row[f"{key}_mode"] = mode
        row[f"{key}_exact"] = int(mode == K_true)
        row[f"{key}_ARI"] = float(adjusted_rand_score(z_true, z))
        row[f"{key}_NMI"] = float(normalized_mutual_info_score(z_true, z))
        if ts_assign is not None:
            row[f"{key}_ARI_vs_TS"] = float(adjusted_rand_score(ts_assign, z))
        row[f"{key}_pll"] = float(np.mean(pll_accum[key])) if pll_accum[key] else float("nan")
        row[f"{key}_time"] = float(res["elapsed_sec"])
        pmfs[key] = pmf.tolist()
        if key in ("MFM", "MFM_tied", "MFM_untied") or (key == "FMELBO" and res.get("p_K") is not None):
            pmfs[f"{key}_qK"] = _pad_pmf(res["p_K"], T).tolist()
        if key == "TS":
            pmfs["TS_pK"] = _pad_pmf(res["p_K"], T).tolist()
        if key not in ("FMELBO", "FMELBO_Dyn", "TS") and "model" in res:
            eh = extract_elbo_history(res["model"])
            if eh:
                elbo_histories[key] = eh
    row["wall_s"] = time.perf_counter() - t0
    return row, pmfs, elbo_histories


def _fear_one_trial(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "6"
    tr, run_ts, rscript_str, cfg = args_tuple
    t0 = time.perf_counter()

    trial_seed = cfg["seed"] + tr
    rscript_exe = Path(rscript_str) if rscript_str else None
    Y_int, Y_oh = load_fear_data(Path(cfg["data_cache_dir"]))
    K_true = 2
    T = cfg["T"]
    a_dir0 = cfg.get("a_dir0", 1.0)
    restarts = cfg["restarts"]
    mfm_entries = _mfm_variant_entries(cfg, "untied")

    qk_warmup = int(cfg.get("qk_warmup", 0))
    cavi_res = {}
    for mkey, mfm_variant in mfm_entries:
        mfm_out = run_categorical_cavi_methods(
            Y_oh, T=T, a0=1.0, b0=0.30, a_dir0=a_dir0,
            n_restarts=restarts, max_iter=cfg["max_iter"], tol=cfg["tol"],
            n_mc_samples=cfg["n_mc_samples"], seed=trial_seed,
            cavi_algos=["mfm_sorted"] if cfg["sort_atoms"] else ["mfm"],
            cavi_init=cfg["init"],
            mfm_variants=[mfm_variant],
            qk_warmup=qk_warmup,
        )
        cavi_res[mkey] = next(iter(mfm_out.values()))
    if cfg.get("run_baselines", True):
        for key, bkind, alpha0 in (("DP", "DP", 0.0), ("SFM01", "SFM", 0.01 * T), ("SFM1", "SFM", 1.0 * T)):
            cavi_res[key] = _fit_baseline_categorical(
                bkind, Y_oh, T=T, alpha0=alpha0, init=cfg["init"],
                n_restarts=restarts, max_iter=cfg["max_iter"],
                tol=cfg["tol"], n_mc_samples=cfg["n_mc_samples"], seed=trial_seed,
                s2=0.3, a_dir0=a_dir0,
            )
        if cfg.get("run_fmelbo", True):
            _cat_init = "kmeans" if cfg["init"] == "kmeans_mixgen_example" else cfg["init"]
            _fd_kw = dict(cat_sizes=FEAR_CAT_SIZES, a_dir0=a_dir0, init=_cat_init, random_state=trial_seed)
            _fd_m, _, _, _fd_t, _, _fd_qK = fit_fmelbo_dyn_cavi(
                FixedDynCAVI_Categorical, Y_oh, T, _fd_kw,
                dict(max_iter=cfg["max_iter"], tol=cfg["tol"], n_restarts=restarts),
                a0=1.0, b0=0.30,
            )
            _fd_ps = _fd_m.posterior_summaries(n_samples=cfg["n_mc_samples"], seed=trial_seed)
            _pi_m, _pi_s, _eta_m = _extract_active_categorical_profiles(_fd_m)
            cavi_res["FMELBO"] = dict(
                model=_fd_m,
                elapsed_sec=float(_fd_t),
                E_K_plus=float(_fd_ps["E_K_plus"]),
                K_plus_mode=int(_fd_ps["K_plus_mode"]),
                p_Kplus=np.asarray(_fd_ps["K_plus_pmf"], dtype=float),
                p_K=_fd_qK,
                assignments=np.asarray(_fd_ps["assignments"], dtype=int),
                pi_mean=_pi_m, pi_sd=_pi_s, eta_mean=_eta_m,
            )

    ts_res = None
    if run_ts and rscript_exe is not None:
        ts_res = run_r_lca_ts(
            Y_int_tr=Y_int, Y_int_te=None, rscript_exe=rscript_exe,
            work_dir=Path(cfg["r_work_dir"]), tag=f"fear_t{tr + 1}",
            n_sim=cfg["ts_nsim"], burnin_frac=cfg["burnin_frac"],
            thin=cfg["lca_thin"], ts_trunc=cfg["ts_trunc"], k0=10,
            seed=trial_seed, keep_files=False,
        )
        cavi_res["TS"] = ts_res

    # Optional held-out PLL
    pll_accum = {k: [] for k in cavi_res}
    if cfg["cv_folds"] > 0:
        if cfg["cv_folds"] == 1:
            idx_tr, idx_te = train_test_split(np.arange(len(Y_int)), test_size=0.2, random_state=trial_seed)
            splits = [(idx_tr, idx_te)]
        else:
            splits = list(KFold(n_splits=cfg["cv_folds"], shuffle=True, random_state=trial_seed).split(Y_int))
        for fold_i, (tr_idx, te_idx) in enumerate(splits):
            for mkey, mfm_variant in mfm_entries:
                mfm_tr = next(iter(run_categorical_cavi_methods(
                    Y_oh[tr_idx], T=T, a0=1.0, b0=0.30, a_dir0=a_dir0,
                    n_restarts=restarts, max_iter=cfg["max_iter"], tol=cfg["tol"],
                    n_mc_samples=1000, seed=trial_seed + fold_i,
                    cavi_algos=["mfm_sorted"] if cfg["sort_atoms"] else ["mfm"],
                    cavi_init=cfg["init"],
                    mfm_variants=[mfm_variant],
                    qk_warmup=qk_warmup,
                ).values()))
                pll_accum[mkey].append(float(mfm_tr["model"].predictive_log_lik(Y_oh[te_idx])))
            if cfg.get("run_baselines", True):
                for key, bkind, alpha0 in (("DP", "DP", 0.0), ("SFM01", "SFM", 0.01 * T), ("SFM1", "SFM", 1.0 * T)):
                    b_tr = _fit_baseline_categorical(
                        bkind, Y_oh[tr_idx], T=T, alpha0=alpha0, init=cfg["init"],
                        n_restarts=restarts, max_iter=cfg["max_iter"],
                        tol=cfg["tol"], n_mc_samples=1000, seed=trial_seed + fold_i,
                        s2=0.3, a_dir0=a_dir0,
                    )
                    pll_accum[key].append(float(b_tr["model"].predictive_log_lik(Y_oh[te_idx])))
            if run_ts and rscript_exe is not None:
                ts_tr = run_r_lca_ts(
                    Y_int_tr=Y_int[tr_idx], Y_int_te=Y_int[te_idx], rscript_exe=rscript_exe,
                    work_dir=Path(cfg["r_work_dir"]), tag=f"fear_t{tr + 1}_f{fold_i + 1}",
                    n_sim=cfg["ts_nsim"], burnin_frac=cfg["burnin_frac"],
                    thin=cfg["lca_thin"], ts_trunc=cfg["ts_trunc"], k0=10,
                    seed=trial_seed + fold_i, keep_files=False,
                )
                pll_accum["TS"].append(float(ts_tr["pred_log_lik"]))

    row = dict(trial=tr + 1, seed=trial_seed, K_true=K_true)
    pmfs = {}
    profiles = {}
    elbo_histories = {}
    ts_assign = ts_res["assignments"] if ts_res is not None else None
    for key, res in cavi_res.items():
        z = np.asarray(res["assignments"]).astype(int).ravel()
        pmf = _pad_pmf(res["p_Kplus"], T)
        mode = int(res["K_plus_mode"])
        m_pi, _, m_eta, mae_stern = match_profiles_to_stern(res["pi_mean"], res["pi_sd"], res["eta_mean"])
        row[f"{key}_Kplus"] = float(res["E_K_plus"])
        row[f"{key}_mode"] = mode
        row[f"{key}_exact"] = int(mode == K_true)
        if ts_assign is not None:
            row[f"{key}_ARI_vs_TS"] = float(adjusted_rand_score(ts_assign, z))
            row[f"{key}_NMI_vs_TS"] = float(normalized_mutual_info_score(ts_assign, z))
        row[f"{key}_stern_mae"] = float(mae_stern)
        row[f"{key}_pll"] = float(np.mean(pll_accum[key])) if pll_accum[key] else float("nan")
        row[f"{key}_time"] = float(res["elapsed_sec"])
        pmfs[key] = pmf.tolist()
        profiles[key] = dict(pi=m_pi.tolist(), eta=m_eta.tolist())
        if key in ("MFM", "MFM_tied", "MFM_untied") or (key == "FMELBO" and res.get("p_K") is not None):
            pmfs[f"{key}_qK"] = _pad_pmf(res["p_K"], T).tolist()
        if key == "TS":
            pmfs["TS_pK"] = _pad_pmf(res["p_K"], T).tolist()
        if key not in ("FMELBO", "FMELBO_Dyn", "TS") and "model" in res:
            eh = extract_elbo_history(res["model"])
            if eh:
                elbo_histories[key] = eh
    row["wall_s"] = time.perf_counter() - t0
    return row, pmfs, profiles, elbo_histories


def _soil_one_trial(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "6"
    tr, run_ts, rscript_str, cfg = args_tuple
    t0 = time.perf_counter()

    trial_seed = cfg["seed"] + tr
    Y_fit, y_fit, Y_held, y_held = load_soil_split(cfg["transform"])
    K_true = 6
    T = int(cfg["T"])
    G0 = build_indep_G0(Y_fit, cfg["sF"])

    if cfg["atom_class"] == "studentt_indep":
        cls_tied, cls_untied = CAVI_TiedMFM_StudentTIndep, CAVI_MFM_StudentTIndep
        cls_dp = DPMixtureCAVI_StudentTIndep
        cls_sfm = FiniteMixtureCAVI_StudentTIndep
        fam_kw = dict(df=float(cfg["df"]))
    elif cfg["atom_class"] == "indep":
        cls_tied, cls_untied = CAVI_TiedMFM_GaussianIndep, CAVI_MFM_GaussianIndep
        cls_dp = DPMixtureCAVI_GaussianIndep
        cls_sfm = FiniteMixtureCAVI_GaussianIndep
        fam_kw = {}
    else:
        raise ValueError(f"Unsupported soil atom_class: {cfg['atom_class']!r}")

    common = dict(
        T=T, G0=G0, use_hyperprior=True, n_inner=1,
        init=cfg["init"], random_state=trial_seed, **fam_kw,
    )
    mfm_prior = dict(
        a0=1.0, b0=0.3, alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0,
    )

    def _record(key: str, model, elapsed: float, row_d: dict, pmf_d: dict):
        ps = model.posterior_summaries(n_samples=cfg["n_mc_samples"], seed=trial_seed)
        z_fit = np.asarray(ps["assignments"], dtype=int).ravel()
        z_held = _assign_observations(model, Y_held)
        ekp = float(ps["E_K_plus"])
        mode = int(ps["K_plus_mode"])
        row_d[f"{key}_Kplus"] = ekp
        row_d[f"{key}_mode"] = mode
        row_d[f"{key}_exact"] = int(mode == K_true)
        row_d[f"{key}_ARI"] = float(adjusted_rand_score(y_fit, z_fit))
        row_d[f"{key}_AMI"] = float(adjusted_mutual_info_score(y_fit, z_fit))
        row_d[f"{key}_NMI"] = float(normalized_mutual_info_score(y_fit, z_fit))
        row_d[f"{key}_pll"] = float(model.predictive_log_lik(Y_held))
        row_d[f"{key}_ARI_heldout"] = float(adjusted_rand_score(y_held, z_held))
        row_d[f"{key}_NMI_heldout"] = float(normalized_mutual_info_score(y_held, z_held))
        row_d[f"{key}_time"] = float(elapsed)
        pmf_d[key] = _pad_pmf(ps["K_plus_pmf"], T).tolist()
        if key in ("MFM", "MFM_tied", "MFM_untied") and "q_K" in ps:
            pmf_d[f"{key}_qK"] = _pad_pmf(ps["q_K"], T).tolist()

    row = dict(trial=tr + 1, seed=trial_seed, K_true=K_true)
    pmfs = {}
    elbo_histories = {}

    qk_warmup = int(cfg.get("qk_warmup", 0))
    jobs = []
    for mkey, mfm_variant in _mfm_variant_entries(cfg, "untied"):
        if mfm_variant == "tied":
            jobs.append((mkey, cls_tied, dict(**mfm_prior, sort_atoms=cfg["sort_atoms"]), dict(qk_warmup=qk_warmup)))
        else:
            jobs.append((mkey, cls_untied, dict(**mfm_prior, sort_atoms=cfg["sort_atoms"], keep_r_tol=0.0), dict(qk_warmup=qk_warmup)))
    if cfg.get("run_baselines", True):
        jobs.extend([
            ("DP", cls_dp, dict(s1=1.0, s2=0.3), {}),
            ("SFM01", cls_sfm, dict(alpha0=0.01 * T), {}),
            ("SFM1", cls_sfm, dict(alpha0=1.0 * T), {}),
        ])

    for key, cls, extra, fit_extra in jobs:
        t1 = time.perf_counter()
        m = cls(Y_fit, **common, **extra).fit(
            max_iter=cfg["max_iter"], tol=cfg["tol"], n_restarts=cfg["restarts"], verbose=False, **fit_extra
        )
        _record(key, m, time.perf_counter() - t1, row, pmfs)
        eh = extract_elbo_history(m)
        if eh:
            elbo_histories[key] = eh

    # Dynamic-prior Finite-Mixture VI + ELBO model selection (FM-ELBO-Dyn, k=1..T)
    if cfg.get("run_baselines", True) and cfg.get("run_fmelbo", True):
        _fd_cls = FixedDynCAVI_StudentTIndep if cfg["atom_class"] == "studentt_indep" else FixedDynCAVI_GaussianIndep
        _fd_kw = {k: v for k, v in common.items() if k != "T"}
        _fd_m, _, _, _fd_t, _, _fd_qK = fit_fmelbo_dyn_cavi(
            _fd_cls, Y_fit, T, _fd_kw,
            dict(max_iter=cfg["max_iter"], tol=cfg["tol"], n_restarts=cfg["restarts"]),
            a0=1.0, b0=0.3,
        )
        _record("FMELBO", _fd_m, _fd_t, row, pmfs)
        pmfs["FMELBO_qK"] = _pad_pmf(_fd_qK, T).tolist()

    # Optional R Telescoping Sampler (Student-t or Gaussian depending on soil atom_class)
    if run_ts and rscript_str:
        if cfg["atom_class"] == "studentt_indep":
            ts_res = run_r_studentt_ts(
                Y_tr=Y_fit,
                Y_te=Y_held,
                rscript_exe=Path(rscript_str),
                work_dir=Path(cfg["r_work_dir"]),
                tag=f"soil_t{tr + 1}",
                n_sim=cfg["ts_nsim"],
                burnin_frac=cfg["burnin_frac"],
                ts_trunc=cfg["ts_trunc"],
                k0=cfg["k0"],
                seed=trial_seed,
                keep_files=False,
                sG=float(cfg["sF"]),
                df=float(cfg["df"]),
                init_kmeans_means=False,
            )
        else:
            ts_res = run_r_gaussian_ts(
                Y_tr=Y_fit,
                Y_te=Y_held,
                rscript_exe=Path(rscript_str),
                work_dir=Path(cfg["r_work_dir"]),
                tag=f"soil_t{tr + 1}",
                n_sim=cfg["ts_nsim"],
                burnin_frac=cfg["burnin_frac"],
                ts_trunc=cfg["ts_trunc"],
                k0=cfg["k0"],
                seed=trial_seed,
                keep_files=False,
                sF=float(cfg["sF"]),
                init_kmeans_means=True,
            )
        z_fit_ts = np.asarray(ts_res["assignments"], dtype=int).ravel()
        mu_ts = ts_res["mu_mean"]
        sig_ts = ts_res["sig_mean"]
        eta_ts = np.maximum(ts_res["eta_mean"], 1e-12)
        eta_ts = eta_ts / eta_ts.sum()
        K_occ = mu_ts.shape[0]
        p_dim = Y_held.shape[1]
        lp = np.empty((len(Y_held), K_occ), dtype=float)
        for k_i in range(K_occ):
            sig_k = 0.5 * (sig_ts[k_i] + sig_ts[k_i].T) + 1e-8 * np.eye(p_dim)
            if cfg["atom_class"] == "studentt_indep":
                lp[:, k_i] = np.log(eta_ts[k_i]) + multivariate_t.logpdf(
                    Y_held, loc=mu_ts[k_i], shape=sig_k, df=float(cfg["df"])
                )
            else:
                lp[:, k_i] = np.log(eta_ts[k_i]) + multivariate_normal.logpdf(
                    Y_held, mean=mu_ts[k_i], cov=sig_k
                )
        z_held_ts = np.argmax(lp, axis=1)
        ekp_ts = float(ts_res["E_K_plus"])
        mode_ts = int(ts_res["K_plus_mode"])
        row["TS_Kplus"] = ekp_ts
        row["TS_mode"] = mode_ts
        row["TS_exact"] = int(mode_ts == K_true)
        row["TS_ARI"] = float(adjusted_rand_score(y_fit, z_fit_ts))
        row["TS_AMI"] = float(adjusted_mutual_info_score(y_fit, z_fit_ts))
        row["TS_NMI"] = float(normalized_mutual_info_score(y_fit, z_fit_ts))
        row["TS_pll"] = float(ts_res["pred_log_lik"])
        row["TS_ARI_heldout"] = float(adjusted_rand_score(y_held, z_held_ts))
        row["TS_NMI_heldout"] = float(normalized_mutual_info_score(y_held, z_held_ts))
        row["TS_time"] = float(ts_res["elapsed_sec"])
        pmfs["TS"] = _pad_pmf(ts_res["p_Kplus"], T).tolist()
        pmfs["TS_pK"] = _pad_pmf(ts_res["p_K"], T).tolist()

    row["wall_s"] = time.perf_counter() - t0
    return row, pmfs, elbo_histories


# =====================================================================
# Benchmark runners
# =====================================================================
def _mean_pmf_dict(pmf_list: list[dict], T: int, has_ts: bool) -> dict:
    keys = [
        "DP", "SFM01", "SFM1", "FMELBO", "FMELBO_qK",
        "MFM", "MFM_qK", "MFM_tied", "MFM_tied_qK", "MFM_untied", "MFM_untied_qK",
    ]
    if has_ts:
        keys.extend(["TS", "TS_pK"])
    out = {}
    for k in keys:
        arrs = [_pad_pmf(p[k], T) for p in pmf_list if k in p]
        if arrs:
            out[k] = np.mean(np.vstack(arrs), axis=0).tolist()
    return out


def run_sim4_benchmark(args, rscript_exe, out_dir: Path) -> dict:
    N_grid = [int(x.strip()) for x in args.sim4_N_grid.split(",") if x.strip()]
    post_Ns = [int(x.strip()) for x in args.sim4_posterior_N_list.split(",") if x.strip()]
    summary_N = int(args.sim4_summary_N)
    all_Ns = list(dict.fromkeys(N_grid + post_Ns + [summary_N]))

    both_mfm = bool(getattr(args, "both_mfm_variants", False) or getattr(args, "mfm_ablation", False))
    run_baselines = not bool(getattr(args, "mfm_ablation", False))
    r_work = out_dir / "r_work"
    ts_trials = 0 if (args.skip_ts or not run_baselines) else (args.trials if args.ts_trials is None else args.ts_trials)
    has_ts = ts_trials > 0 and rscript_exe is not None
    if has_ts:
        r_work.mkdir(parents=True, exist_ok=True)
    rscript_str = str(rscript_exe) if has_ts else ""

    cfg = dict(
        dataset=args.sim4_dataset, N_grid=N_grid, posterior_N_list=post_Ns,
        summary_N=summary_N, p=args.sim4_p, sep_scale=args.sim4_sep_scale,
        spacing=args.sim4_spacing,
        T=args.sim4_T, atom_class=args.sim4_atom_class, sF=args.sim4_sF,
        mfm_variant=args.sim4_mfm_variant, both_mfm_variants=both_mfm,
        run_baselines=run_baselines, sort_atoms=args.sort_atoms,
        restarts=args.sim4_restarts, init=args.sim4_init, max_iter=args.cavi_max_iter,
        tol=args.cavi_tol, qk_warmup=args.cavi_qk_warmup, n_mc_samples=args.n_mc_samples,
        ts_nsim=args.ts_nsim, burnin_frac=args.burnin_frac, ts_trunc=args.ts_trunc, k0=15,
        run_fmelbo=(not args.skip_fmelbo) and run_baselines,
        data_seed=12345, seed=args.seed, fix_data=args.fix_data,
        r_work_dir=str(r_work),
    )

    tasks = [(N, tr, tr < ts_trials and has_ts, rscript_str, cfg)
             for N in all_Ns for tr in range(args.trials)]

    K_disp = 8 if args.sim4_dataset == "hetero8" else 4
    var_disp = "tied+untied" if both_mfm else cfg["mfm_variant"]
    mode_disp = " [MFM ablation]" if not run_baselines else ""
    print(f"\n[1/4] Simulated ({args.sim4_dataset}, K_true={K_disp}, p={cfg['p']}, N={all_Ns}, "
          f"atom={cfg['atom_class']}, sF={cfg['sF']}, T={cfg['T']}, {var_disp}{mode_disp}, "
          f"trials={args.trials}, ts_trials={ts_trials if has_ts else 0}, workers={args.workers}) ...", flush=True)

    rows_by_N = {N: [] for N in all_Ns}
    pmfs_by_N = {N: [] for N in all_Ns}
    elbos_by_N = {N: [] for N in all_Ns}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_sim4_one_task, t) for t in tasks]
        for fut in as_completed(futs):
            row, pmf, ehs = fut.result()
            N = int(row["N"])
            rows_by_N[N].append(row)
            pmfs_by_N[N].append(pmf)
            elbos_by_N[N].append((int(row["trial"]), ehs))
            print(f"  N={N:3d} trial {row['trial']:2d}/{args.trials} ({row['wall_s']:.1f}s): "
                  f"{_format_cavi_progress_line(row)}", flush=True)

    all_rows = []
    mean_pmfs = {}
    elbo_histories = {}
    for N in all_Ns:
        rows_by_N[N].sort(key=lambda r: r["trial"])
        all_rows.extend(rows_by_N[N])
        mean_pmfs[str(N)] = _mean_pmf_dict(pmfs_by_N[N], cfg["T"], has_ts=has_ts)
        elbos_by_N[N].sort(key=lambda item: item[0])
        elbo_histories[str(N)] = [eh for _, eh in elbos_by_N[N]]

    return dict(config=cfg, has_ts=has_ts, rows=all_rows, mean_pmfs=mean_pmfs, elbo_histories=elbo_histories)


def run_thyroid_benchmark(args, rscript_exe, out_dir: Path) -> dict:
    both_mfm = bool(getattr(args, "both_mfm_variants", False) or getattr(args, "mfm_ablation", False))
    run_baselines = not bool(getattr(args, "mfm_ablation", False))
    r_work = out_dir / "r_work"
    ts_trials = 0 if (args.skip_ts or not run_baselines) else (args.trials if args.ts_trials is None else args.ts_trials)
    has_ts = ts_trials > 0 and rscript_exe is not None
    if has_ts:
        r_work.mkdir(parents=True, exist_ok=True)
    data_cache_dir = out_dir / "raw_data"
    data_cache_dir.mkdir(parents=True, exist_ok=True)

    cfg = dict(
        T=args.thyroid_T, atom_class=args.thyroid_atom_class, sF=args.thyroid_sF,
        mfm_variant=args.thyroid_mfm_variant, both_mfm_variants=both_mfm,
        run_baselines=run_baselines, init=args.thyroid_init,
        sort_atoms=args.sort_atoms, restarts=args.thyroid_restarts,
        max_iter=args.cavi_max_iter, tol=args.cavi_tol, qk_warmup=args.cavi_qk_warmup, n_mc_samples=args.n_mc_samples,
        thyroid_prior=args.thyroid_prior, cv_folds=args.cv_folds,
        ts_nsim=args.ts_nsim, burnin_frac=args.burnin_frac, ts_trunc=args.ts_trunc,
        run_fmelbo=(not args.skip_fmelbo) and run_baselines,
        seed=args.seed, r_work_dir=str(r_work), data_cache_dir=str(data_cache_dir),
    )
    rscript_str = str(rscript_exe) if (rscript_exe is not None) else ""

    # Pre-cache thyroid.csv once before launching parallel workers
    load_thyroid_data(rscript_exe, data_cache_dir)

    tasks = [(tr, tr < ts_trials and has_ts, rscript_str, cfg) for tr in range(args.trials)]
    var_disp = "tied+untied" if both_mfm else cfg["mfm_variant"]
    mode_disp = " [MFM ablation]" if not run_baselines else ""
    print(f"\n[2/4] Thyroid (K_true=3, atom={cfg['atom_class']}, sF={cfg['sF']}, T={cfg['T']}, "
          f"{var_disp}{mode_disp}, init={cfg['init']}, restarts={cfg['restarts']}, "
          f"trials={args.trials}, ts_trials={ts_trials if has_ts else 0}, workers={args.workers}) ...", flush=True)

    rows, pmf_list, elbo_items = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_thyroid_one_trial, t) for t in tasks]
        for fut in as_completed(futs):
            row, pmf, ehs = fut.result()
            rows.append(row)
            pmf_list.append(pmf)
            elbo_items.append((int(row["trial"]), ehs))
            print(f"  trial {row['trial']:2d}/{args.trials} ({row['wall_s']:.1f}s): "
                  f"{_format_cavi_progress_line(row)}", flush=True)
    rows.sort(key=lambda r: r["trial"])
    elbo_items.sort(key=lambda item: item[0])
    return dict(
        config=cfg, has_ts=has_ts, rows=rows,
        mean_pmf=_mean_pmf_dict(pmf_list, cfg["T"], has_ts=has_ts),
        elbo_histories=[eh for _, eh in elbo_items],
    )


def run_fear_benchmark(args, rscript_exe, out_dir: Path) -> dict:
    both_mfm = bool(getattr(args, "both_mfm_variants", False) or getattr(args, "mfm_ablation", False))
    run_baselines = not bool(getattr(args, "mfm_ablation", False))
    r_work = out_dir / "r_work"
    ts_trials = 0 if (args.skip_ts or not run_baselines) else (args.trials if args.ts_trials is None else args.ts_trials)
    has_ts = ts_trials > 0 and rscript_exe is not None
    if has_ts:
        r_work.mkdir(parents=True, exist_ok=True)
    data_cache_dir = out_dir / "raw_data"
    data_cache_dir.mkdir(parents=True, exist_ok=True)

    cfg = dict(
        T=args.fear_T, a_dir0=args.fear_a_dir0,
        mfm_variant=args.fear_mfm_variant, both_mfm_variants=both_mfm,
        run_baselines=run_baselines, init=args.fear_init, sort_atoms=args.sort_atoms,
        restarts=args.fear_restarts, max_iter=args.cavi_max_iter, tol=args.cavi_tol,
        qk_warmup=args.cavi_qk_warmup, n_mc_samples=args.n_mc_samples, cv_folds=args.cv_folds, lca_thin=args.lca_thin,
        ts_nsim=args.ts_nsim, burnin_frac=args.burnin_frac, ts_trunc=args.ts_trunc,
        run_fmelbo=(not args.skip_fmelbo) and run_baselines,
        seed=args.seed, r_work_dir=str(r_work), data_cache_dir=str(data_cache_dir),
    )
    rscript_str = str(rscript_exe) if has_ts else ""

    tasks = [(tr, tr < ts_trials and has_ts, rscript_str, cfg) for tr in range(args.trials)]
    var_disp = "tied+untied" if both_mfm else cfg["mfm_variant"]
    mode_disp = " [MFM ablation]" if not run_baselines else ""
    print(f"\n[3/4] Fear LCA (K_true=2, T={cfg['T']}, a_dir0={cfg['a_dir0']}, {var_disp}{mode_disp}, "
          f"init={cfg['init']}, restarts={cfg['restarts']}, trials={args.trials}, "
          f"ts_trials={ts_trials if has_ts else 0}, workers={args.workers}) ...", flush=True)

    rows, pmf_list, prof_list, elbo_items = [], [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_fear_one_trial, t) for t in tasks]
        for fut in as_completed(futs):
            row, pmf, prof, ehs = fut.result()
            rows.append(row)
            pmf_list.append(pmf)
            prof_list.append(prof)
            elbo_items.append((int(row["trial"]), ehs))
            print(f"  trial {row['trial']:2d}/{args.trials} ({row['wall_s']:.1f}s): "
                  f"{_format_cavi_progress_line(row)}", flush=True)
    rows.sort(key=lambda r: r["trial"])
    elbo_items.sort(key=lambda item: item[0])

    mean_profiles = {}
    for mkey in ("DP", "SFM01", "SFM1", "MFM", "MFM_tied", "MFM_untied", "TS"):
        pis = [np.asarray(p[mkey]["pi"], dtype=float) for p in prof_list if mkey in p]
        etas = [np.asarray(p[mkey]["eta"], dtype=float) for p in prof_list if mkey in p]
        if pis:
            mean_profiles[mkey] = dict(
                pi=np.nanmean(np.stack(pis, axis=0), axis=0).tolist(),
                eta=np.nanmean(np.stack(etas, axis=0), axis=0).tolist(),
            )

    return dict(
        config=cfg, has_ts=has_ts, rows=rows,
        mean_pmf=_mean_pmf_dict(pmf_list, cfg["T"], has_ts=has_ts),
        mean_profiles=mean_profiles,
        elbo_histories=[eh for _, eh in elbo_items],
    )


def run_soil_benchmark(args, rscript_exe, out_dir: Path) -> dict:
    both_mfm = bool(getattr(args, "both_mfm_variants", False) or getattr(args, "mfm_ablation", False))
    run_baselines = not bool(getattr(args, "mfm_ablation", False))
    r_work = out_dir / "r_work"
    soil_ts_eligible = args.soil_atom_class in ("studentt_indep", "indep")
    ts_trials = (
        0
        if (args.skip_ts or not run_baselines or not soil_ts_eligible)
        else (args.trials if args.ts_trials is None else args.ts_trials)
    )
    has_ts = ts_trials > 0 and rscript_exe is not None
    if has_ts:
        r_work.mkdir(parents=True, exist_ok=True)
    rscript_str = str(rscript_exe) if has_ts else ""

    cfg = dict(
        T=args.soil_T,
        atom_class=args.soil_atom_class,
        df=args.soil_df,
        sF=args.soil_sF,
        transform=args.soil_transform,
        mfm_variant=args.soil_mfm_variant,
        both_mfm_variants=both_mfm,
        run_baselines=run_baselines,
        init=args.soil_init,
        sort_atoms=args.sort_atoms,
        restarts=args.soil_restarts,
        max_iter=args.soil_max_iter,
        tol=args.soil_tol,
        qk_warmup=args.cavi_qk_warmup,
        n_mc_samples=args.n_mc_samples,
        ts_nsim=args.ts_nsim,
        burnin_frac=args.burnin_frac,
        ts_trunc=args.ts_trunc,
        k0=15,
        run_fmelbo=(not args.skip_fmelbo) and run_baselines,
        seed=args.seed,
        r_work_dir=str(r_work),
    )
    # Preload dataset once before spawning worker processes
    load_soil_split(cfg["transform"])
    tasks = [(tr, tr < ts_trials and has_ts, rscript_str, cfg) for tr in range(args.trials)]
    df_str = f", df={cfg['df']:g}" if cfg["atom_class"] == "studentt_indep" else ""
    var_disp = "tied+untied" if both_mfm else cfg["mfm_variant"]
    mode_disp = " [MFM ablation]" if not run_baselines else ""
    print(f"\n[4/4] Soil (K_true=6, center4_{cfg['transform']}, atom={cfg['atom_class']}{df_str}, "
          f"sF={cfg['sF']:g}, T={cfg['T']}, {var_disp}{mode_disp}, init={cfg['init']}, "
          f"restarts={cfg['restarts']}, trials={args.trials}, ts_trials={ts_trials if has_ts else 0}, workers={args.workers}) ...", flush=True)

    rows, pmf_list, elbo_items = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_soil_one_trial, t) for t in tasks]
        for fut in as_completed(futs):
            row, pmf, ehs = fut.result()
            rows.append(row)
            pmf_list.append(pmf)
            elbo_items.append((int(row["trial"]), ehs))
            print(f"  trial {row['trial']:2d}/{args.trials} ({row['wall_s']:.1f}s): "
                  f"{_format_cavi_progress_line(row, ari_method='MFM')}", flush=True)
    rows.sort(key=lambda r: r["trial"])
    elbo_items.sort(key=lambda item: item[0])
    return dict(
        config=cfg, has_ts=has_ts, rows=rows,
        mean_pmf=_mean_pmf_dict(pmf_list, cfg["T"], has_ts=has_ts),
        elbo_histories=[eh for _, eh in elbo_items],
    )


# =====================================================================
# Summary aggregation & LaTeX figure builders
# =====================================================================


# =====================================================================
# CLI
# =====================================================================
def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--benchmarks", nargs="+", choices=["sim4", "thyroid", "fear", "soil"],
                    default=["sim4", "thyroid", "fear", "soil"],
                    help="Which benchmarks to run (default: sim4 thyroid fear soil)")
    ap.add_argument("--trials", type=int, default=10,
                    help="Number of Monte Carlo trials per benchmark (default: 10)")
    ap.add_argument("--ts-trials", type=int, default=5,
                    help="Optional trial count for R Telescoping Sampler (default: 5)")
    ap.add_argument("--skip-ts", action="store_true",
                    help="Skip the R Telescoping Sampler (CAVI-only run without Rscript)")
    ap.add_argument("--skip-fmelbo", action="store_true",
                    help="Skip the FM-ELBO-Dyn (k=1..T) model-selection sweep")
    ap.add_argument("--run-fmelbo-dyn", action="store_true",
                    help="(Deprecated no-op: FM-ELBO-Dyn is now the default FM-ELBO sweep; use --skip-fmelbo to disable)")
    ap.add_argument("--workers", type=int, default=5,
                    help="Parallel worker processes across trials (default: 5)")
    ap.add_argument("--both-mfm-variants", action="store_true",
                    help="Run both tied (shared-Dirichlet) and untied (separate-Dirichlet) MFM variants alongside all methods")
    ap.add_argument("--mfm-ablation", action="store_true",
                    help="Run ONLY tied and untied MFM variants as an ablation and save output to the ablation directory")
    ap.add_argument("--out-dir", default=None,
                    help="Output directory for Data/*.dat, Data/*.csv, and *.tex figures "
                         "(default: outputs/cavi_benchmarks, or outputs/ablations/cavi_tied_vs_untied with --mfm-ablation)")
    ap.add_argument("--regen-latex", action="store_true",
                    help="Regenerate .dat/.csv/.tex from existing all_cavi_results.json without refitting")

    # Simulated benchmark options (winning default: Hetero8, K_true=8, p=4, N=500, indep sF=20, T=25, tied)
    ap.add_argument("--sim4-dataset", choices=["hetero8", "simulated_4", "sim4_grid"], default="hetero8")
    ap.add_argument("--sim4-N-grid", type=str, default="500")
    ap.add_argument("--sim4-posterior-N-list", type=str, default="500")
    ap.add_argument("--sim4-summary-N", type=int, default=500)
    ap.add_argument("--sim4-p", type=int, default=4)
    ap.add_argument("--sim4-spacing", type=float, default=5.5)
    ap.add_argument("--sim4-sep-scale", type=float, default=1.0)
    ap.add_argument("--sim4-T", type=int, default=25)
    ap.add_argument("--sim4-atom-class", choices=["indep", "niw", "indep_fixed"], default="indep")
    ap.add_argument("--sim4-sF", type=float, default=20.0)
    ap.add_argument("--sim4-mfm-variant", choices=["tied", "untied"], default="untied")
    ap.add_argument("--sim4-init", default="kmeans", choices=list(CAVI_INIT_CHOICES))
    ap.add_argument("--sim4-restarts", type=int, default=5)
    ap.add_argument("--fix-data", action="store_true", help="Keep simulated dataset fixed across trials")

    # Thyroid options (winning default: raw mclust::thyroid, indep sF=12, T=20, untied, kmeans, restarts=10)
    ap.add_argument("--thyroid-T", type=int, default=20)
    ap.add_argument("--thyroid-atom-class", choices=["indep", "niw", "indep_fixed"], default="indep")
    ap.add_argument("--thyroid-sF", type=float, default=12.0)
    ap.add_argument("--thyroid-mfm-variant", choices=["untied", "tied"], default="untied")
    ap.add_argument("--thyroid-prior", choices=["empirical", "sfs_matched", "diag_var"], default="empirical")
    ap.add_argument("--thyroid-init", default="kmeans", choices=list(CAVI_INIT_CHOICES))
    ap.add_argument("--thyroid-restarts", type=int, default=10)

    # Fear LCA options (winning default: a_dir0=1.0, T=20, untied, random, restarts=3)
    ap.add_argument("--fear-T", type=int, default=20)
    ap.add_argument("--fear-a-dir0", type=float, default=1.0)
    ap.add_argument("--fear-mfm-variant", choices=["untied", "tied"], default="untied")
    ap.add_argument("--fear-init", default="random", choices=list(CAVI_INIT_CHOICES))
    ap.add_argument("--fear-restarts", type=int, default=3)

    # Soil options (winning default: center4_std, independent Student-t df=6, sF=6, T=20, untied, random, restarts=15)
    ap.add_argument("--soil-T", type=int, default=20)
    ap.add_argument("--soil-atom-class", choices=["studentt_indep", "indep"], default="studentt_indep",
                    help="Atom family for Soil (R Telescoping Sampler supported for studentt_indep via "
                         "TS_sampler_dynMFM_mult_Studentt_Gamma.R and indep via TS_sampler_dynMFM_mult.R)")
    ap.add_argument("--soil-df", type=float, default=6.0)
    ap.add_argument("--soil-sF", type=float, default=6.0)
    ap.add_argument("--soil-transform", choices=["std", "yj"], default="std")
    ap.add_argument("--soil-mfm-variant", choices=["tied", "untied"], default="untied")
    ap.add_argument("--soil-init", default="random",
                    choices=["multiscale_random", "kmeans", "random", "multiscale_kmeans"])
    ap.add_argument("--soil-restarts", type=int, default=15)
    ap.add_argument("--soil-max-iter", type=int, default=400)
    ap.add_argument("--soil-tol", type=float, default=1e-5)

    ap.add_argument("--cv-folds", type=int, default=0,
                    help="Held-out CV folds for Thyroid/Fear PLL (0 disables CV folds, default: 0)")

    # Shared CAVI / TS solver options
    ap.add_argument("--no-sort-atoms", dest="sort_atoms", action="store_false",
                    help="Disable atom sorting in MFM-CAVI (enabled by default)")
    ap.set_defaults(sort_atoms=True)
    ap.add_argument("--cavi-max-iter", type=int, default=500)
    ap.add_argument("--cavi-tol", type=float, default=1e-6)
    ap.add_argument("--cavi-qk-warmup", type=int, default=0,
                    help="q(K) warmup iterations for tied and untied MFM-CAVI (default: 0)")
    ap.add_argument("--n-mc-samples", type=int, default=10000)
    ap.add_argument("--ts-nsim", type=int, default=15000)
    ap.add_argument("--burnin-frac", type=float, default=0.2)
    ap.add_argument("--lca-thin", type=int, default=5)
    ap.add_argument("--ts-trunc", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rscript", type=str, default=None)
    return ap.parse_args()


def main():
    args = parse_args()
    if args.out_dir is None:
        out_dir = (
            OUTPUTS_DIR / "ablations" / "cavi_tied_vs_untied"
            if args.mfm_ablation
            else OUTPUTS_DIR / "cavi_benchmarks"
        )
    else:
        out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "all_cavi_results.json"

    archive = {}
    if json_path.exists():
        archive = json.loads(json_path.read_text(encoding="utf-8"))

    if not args.regen_latex:
        t_start = time.perf_counter()
        has_ts_eligible_bench = bool(args.benchmarks)
        ts_needed = (
            (not args.skip_ts)
            and (not args.mfm_ablation)
            and has_ts_eligible_bench
            and (args.ts_trials is None or args.ts_trials > 0)
        )
        rscript_exe = find_rscript(args.rscript) if ts_needed else None
        if rscript_exe is not None:
            print(f"Using Rscript: {rscript_exe}", flush=True)

        if "sim4" in args.benchmarks:
            archive["sim4"] = run_sim4_benchmark(args, rscript_exe, out_dir)
        if "thyroid" in args.benchmarks:
            archive["thyroid"] = run_thyroid_benchmark(args, rscript_exe, out_dir)
        if "fear" in args.benchmarks:
            archive["fear"] = run_fear_benchmark(args, rscript_exe, out_dir)
        if "soil" in args.benchmarks:
            archive["soil"] = run_soil_benchmark(args, rscript_exe, out_dir)

        json_path.write_text(json.dumps(archive, indent=2), encoding="utf-8")
        print(f"\nSaved raw archive to {json_path} (total {time.perf_counter() - t_start:.1f}s)", flush=True)

    export_all_artifacts(archive, out_dir)

    print("\n" + "=" * 85)
    print("EXPORTED CAVI DATA & LATEX ARTIFACTS")
    print("=" * 85)
    sum_csv = out_dir / "Data" / "cavi_summary.csv"
    if sum_csv.exists():
        df_sum = pd.read_csv(sum_csv)
        for _, r in df_sum.iterrows():
            parts = [f"{r['benchmark']:<10} (K={int(r['K_true']):2d})"]
            for m in ("MFM", "MFM_tied", "MFM_untied", "DP", "SFM01", "SFM1", "FMELBO", "TS"):
                if f"{m}_Kplus" in r and pd.notna(r[f"{m}_Kplus"]):
                    disp = "FM-ELBO-Dyn" if m == "FMELBO" else m
                    ari_s = f" ARI={r[f'{m}_ARI']:.3f}" if pd.notna(r.get(f"{m}_ARI")) else ""
                    parts.append(f"{disp} {r[f'{m}_Kplus']:4.2f}±{r[f'{m}_Kplus_sd']:.2f}{ari_s}")
            print("  " + " | ".join(parts))
    print(f"\nData files : {(out_dir / 'Data').resolve()}")
    print(f"TeX figures: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
