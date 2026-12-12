"""Zero-leakage UCI Pendigits (GaussianIndep) hyperparameter sweep & clustering diagnostic."""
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
from scipy.special import digamma, logsumexp
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)

from dynmfm_vi.baselines import (
    DPMixtureSVI_GaussianIndep,
    FiniteMixtureSVI_GaussianIndep,
)
from dynmfm_vi.tied_mfm import TiedMFM_GaussianIndep
from experiments.common import OUTPUTS_DIR, kplus, load_pendigits
from experiments.svi.run_benchmarks import _indep_G0

ALL_METHODS = ("MFM", "DP", "SFM01", "SFM1")


def _fmt(val: float, spec: str) -> str:
    return format(val, spec) if np.isfinite(val) else "nan"


def _nanmean_std(vals: np.ndarray) -> tuple[float, float]:
    valid = vals[np.isfinite(vals)]
    if valid.size == 0:
        return float("nan"), float("nan")
    return float(np.mean(valid)), float(np.std(valid))


def _to_finite_float(val) -> float | None:
    if val is None or isinstance(val, (bool, str, bytes)):
        return None
    if isinstance(val, (tuple, list)) and len(val) > 0:
        val = val[0]
    try:
        arr = np.asarray(val)
        if arr.ndim != 0:
            return None
        f = float(arr)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _extract_elbo(model) -> float:
    """Evaluate or retrieve full-training ELBO (handles tuple returns like mk.elbo(None))."""
    elbo_fn = getattr(model, "elbo", None)
    if callable(elbo_fn):
        for args in ((None,), ()):
            try:
                f = _to_finite_float(elbo_fn(*args))
                if f is not None:
                    return f
            except TypeError:
                continue
            except Exception:
                break

    hist = getattr(model, "elbo_history", None) or []
    if hist:
        last = hist[-1]
        val = last[1] if isinstance(last, (tuple, list)) and len(last) >= 2 else last
        f = _to_finite_float(val)
        if f is not None:
            return f

    for attr in ("best_elbo_", "best_elbo", "final_elbo_", "final_elbo", "elbo_"):
        val = getattr(model, attr, None)
        if not callable(val):
            f = _to_finite_float(val)
            if f is not None:
                return f
    return float("nan")


def _extract_pll(model, X_held: np.ndarray) -> float:
    """Evaluate held-out predictive log-likelihood if supported by the model."""
    fn = getattr(model, "predictive_log_lik", None)
    if callable(fn):
        try:
            f = _to_finite_float(fn(X_held))
            if f is not None:
                return f
        except Exception:
            pass
    return float("nan")


def _get_responsibilities(model, kind: str, X_sub: np.ndarray) -> np.ndarray | None:
    """Extract (n_sub, T) responsibility matrix cleanly for MFM, DP, and SFM GaussianIndep models."""
    n_sub = int(X_sub.shape[0])
    T = int(model.T)

    # 1. DP / SFM: exact _log_rho(X) used by _eval_kplus
    if kind in ("DP", "SFM") and callable(getattr(model, "_log_rho", None)):
        try:
            lr = np.asarray(model._log_rho(X_sub), dtype=np.float64)
            if lr.shape == (n_sub, T) and np.all(np.isfinite(lr)):
                r = np.exp(lr - logsumexp(lr, axis=1, keepdims=True))
                return r
        except Exception:
            pass

    # 2. MFM: exact marginalized responsibilities w_{n,k} from _local(_expected_log_lik(X))
    if kind == "MFM" and callable(getattr(model, "_expected_log_lik", None)):
        try:
            E = np.asarray(model._expected_log_lik(X_sub), dtype=np.float64)
            if E.shape == (n_sub, T) and np.all(np.isfinite(E)):
                if callable(getattr(model, "_local", None)):
                    o = model._local(E, want_kplus=False)
                    if isinstance(o, dict):
                        for k_name in ("w", "W", "resp", "r", "responsibilities"):
                            cand = o.get(k_name, None)
                            if cand is None:
                                continue
                            arr = np.asarray(cand, dtype=np.float64)
                            if arr.shape == (n_sub, T) and np.all(np.isfinite(arr)) and np.all(arr >= -1e-9):
                                arr = np.maximum(arr, 0.0)
                                rs = arr.sum(axis=1, keepdims=True)
                                if np.all(rs > 0):
                                    return arr / rs
                # Fallback: exact shared-Dirichlet cumulative log-sum-exp marginalization (Section 4.1)
                a_hat = getattr(model, "a_hat", None)
                pi = getattr(model, "pi", None)
                if a_hat is not None and pi is not None:
                    a_arr = np.asarray(a_hat, dtype=np.float64).ravel()
                    pi_arr = np.asarray(pi, dtype=np.float64).ravel()
                    if a_arr.size == T and pi_arr.size == T:
                        s = digamma(np.maximum(a_arr, 1e-12))[None, :] + E
                        # Forward cumulative log-sum-exp across k=1..T
                        L = np.empty_like(s)
                        L[:, 0] = s[:, 0]
                        for k in range(1, T):
                            L[:, k] = np.logaddexp(L[:, k - 1], s[:, k])
                        # Reverse cumulative sum of pi_kappa * exp(-L_{n,kappa})
                        term = np.where(pi_arr[None, :] > 0, np.log(np.maximum(pi_arr[None, :], 1e-300)) - L, -np.inf)
                        rev = np.empty_like(term)
                        rev[:, T - 1] = term[:, T - 1]
                        for k in range(T - 2, -1, -1):
                            rev[:, k] = np.logaddexp(rev[:, k + 1], term[:, k])
                        log_w = s + rev
                        w = np.exp(log_w - logsumexp(log_w, axis=1, keepdims=True))
                        return w
        except Exception:
            pass

    # 3. Generic public method fallback (strictly guarded by shape (n_sub, T))
    for mname in ("predict_proba", "responsibilities", "posterior_responsibilities"):
        fn = getattr(model, mname, None)
        if not callable(fn):
            continue
        try:
            arr = np.asarray(fn(X_sub), dtype=np.float64)
            if arr.shape == (n_sub, T) and np.all(np.isfinite(arr)) and np.all(arr >= -1e-9):
                arr = np.maximum(arr, 0.0)
                rs = arr.sum(axis=1, keepdims=True)
                if np.all(rs > 0):
                    return arr / rs
        except Exception:
            continue

    return None


def _compute_unsupervised_diagnostics(
    model,
    kind: str,
    X_tr_sub: np.ndarray,
    final_elbo: float,
    n_train: int,
) -> dict[str, float]:
    """Compute zero-leakage Euclidean clustering & variational diagnostics on a training subsample."""
    z_tr = np.asarray(model.assign(X_tr_sub), dtype=np.int32)
    _, counts = np.unique(z_tr, return_counts=True)
    k_act = int(len(counts))
    probs = counts.astype(np.float64) / float(len(z_tr))
    k_eff = float(np.exp(-np.sum(probs * np.log(np.maximum(probs, 1e-300)))))
    min_frac = float(probs.min()) if probs.size > 0 else float("nan")

    if 2 <= k_act < len(z_tr):
        sil = float(silhouette_score(X_tr_sub, z_tr, metric="euclidean"))
        dbi = float(davies_bouldin_score(X_tr_sub, z_tr))
        ch = float(calinski_harabasz_score(X_tr_sub, z_tr))
    else:
        sil = float("nan")
        dbi = float("nan")
        ch = float("nan")

    resp = _get_responsibilities(model, kind, X_tr_sub)
    if resp is not None:
        h_obs = -np.sum(resp * np.log(np.maximum(resp, 1e-300)), axis=1)
        h_alloc = float(np.mean(h_obs))
    else:
        h_alloc = float("nan")

    elbo_per_obs = float(final_elbo / float(n_train)) if np.isfinite(final_elbo) else float("nan")
    if np.isfinite(final_elbo) and np.isfinite(h_alloc):
        icl = float(final_elbo - float(n_train) * h_alloc)
        icl_per_obs = float(icl / float(n_train))
    else:
        icl = float("nan")
        icl_per_obs = float("nan")

    return dict(
        Sil=sil,
        DBI=dbi,
        CH=ch,
        K_act_tr=float(k_act),
        K_eff=k_eff,
        MinFrac=min_frac,
        H_alloc=h_alloc,
        ELBO=float(final_elbo),
        ELBO_per_obs=elbo_per_obs,
        ICL=icl,
        ICL_per_obs=icl_per_obs,
    )


def _mean_pairwise_ari(partitions: list[np.ndarray]) -> float:
    m = len(partitions)
    if m < 2:
        return float("nan")
    scores = []
    for i in range(m):
        for j in range(i + 1, m):
            scores.append(float(adjusted_rand_score(partitions[i], partitions[j])))
    return float(np.mean(scores))


def _pendigits_diag_one_seed(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "6"

    idx, seed, cfg = args_tuple
    t0 = time.perf_counter()

    X_all, y_all = load_pendigits(None)
    rng = np.random.default_rng(int(seed))
    held_idx = np.concatenate(
        [rng.permutation(np.where(y_all == c)[0])[: int(cfg["held"])] for c in range(10)]
    )
    mask = np.ones(len(y_all), dtype=bool)
    mask[held_idx] = False
    Xp_raw, held_raw, y_held = X_all[mask], X_all[held_idx], y_all[held_idx]

    # Fit standardization and PCA strictly on training split (zero leakage)
    mu = Xp_raw.mean(axis=0)
    sd = np.where(Xp_raw.std(axis=0) > 0, Xp_raw.std(axis=0), 1.0)
    Xp = (Xp_raw - mu) / sd
    held = (held_raw - mu) / sd
    pca = PCA(n_components=int(cfg["pca"]), random_state=int(seed))
    Xp = pca.fit_transform(Xp)
    held = pca.transform(held)

    # Fixed training subsample for Sil / DBI / CH / H_alloc / ICL (zero leakage)
    n_train = int(Xp.shape[0])
    diag_n = min(int(cfg["diag_size"]), n_train)
    tr_rng = np.random.default_rng(12345 + int(seed))
    tr_sub_idx = np.sort(tr_rng.choice(n_train, size=diag_n, replace=False))
    X_tr_sub = Xp[tr_sub_idx]

    # Fixed unlabeled reference indices across all seeds for cross-seed StabARI
    ref_n = min(int(cfg["diag_size"]), len(X_all))
    ref_idx = np.sort(np.random.default_rng(99999).choice(len(X_all), size=ref_n, replace=False))
    X_ref = pca.transform((X_all[ref_idx] - mu) / sd)

    sG = float(cfg["sG"])
    sF = 100.0 / sG
    G0 = _indep_G0(Xp, sF)
    T = int(cfg["T"])
    a0, b0 = float(cfg["a0"]), float(cfg["b0"])
    K_true = int(cfg["K_true"])

    common = dict(
        G0=G0,
        use_hyperprior=True,
        init=cfg["init"],
        init_size=None,
        random_state=int(seed),
    )
    fit_kw = dict(
        n_iter=int(cfg["n_iter"]),
        batch_size=int(cfg["batch_size"]),
        tau0=float(cfg["tau0"]),
        kappa0=float(cfg["kappa0"]),
        elbo_every=0,
        elbo_size=None,
        n_restarts=int(cfg["restarts"]),
        verbose=False,
    )

    all_builders = {
        "DP": ("DP", lambda: DPMixtureSVI_GaussianIndep(Xp, T=T, s1=a0, s2=b0, **common)),
        "SFM01": ("SFM", lambda: FiniteMixtureSVI_GaussianIndep(Xp, T=T, alpha0=0.01 * T, **common)),
        "SFM1": ("SFM", lambda: FiniteMixtureSVI_GaussianIndep(Xp, T=T, alpha0=1.0 * T, **common)),
        "MFM": ("MFM", lambda: TiedMFM_GaussianIndep(Xp, T=T, a0=a0, b0=b0, sort_atoms=True, **common)),
    }

    out = dict(
        cond_label=cfg["cond_label"],
        sG=sG,
        sF=sF,
        pca=int(cfg["pca"]),
        T=T,
        init=cfg["init"],
        seed_idx=idx + 1,
        seed=int(seed),
        K_true=K_true,
        var_explained=float(pca.explained_variance_ratio_.sum()),
    )
    ref_partitions: dict[str, np.ndarray] = {}

    for key in cfg["methods"]:
        kind, fn = all_builders[key]
        mt0 = time.perf_counter()
        m = fn().fit(**fit_kw)
        dt = time.perf_counter() - mt0

        kp, km = kplus(m, kind, held)
        z_held = np.asarray(m.assign(held), dtype=np.int32)
        final_elbo = _extract_elbo(m)
        diag = _compute_unsupervised_diagnostics(m, kind, X_tr_sub, final_elbo=final_elbo, n_train=n_train)
        ref_partitions[key] = np.asarray(m.assign(X_ref), dtype=np.int32)

        out[f"{key}_Kplus"] = float(kp)
        out[f"{key}_MAE"] = float(abs(kp - K_true))
        out[f"{key}_mode"] = int(km) if key == "MFM" else int(round(kp))
        out[f"{key}_exact"] = int(int(round(kp)) == K_true)
        out[f"{key}_ARI"] = float(adjusted_rand_score(y_held, z_held))
        out[f"{key}_AMI"] = float(adjusted_mutual_info_score(y_held, z_held))
        out[f"{key}_NMI"] = float(normalized_mutual_info_score(y_held, z_held))
        out[f"{key}_PLL"] = float(_extract_pll(m, held))
        for d_name, d_val in diag.items():
            out[f"{key}_{d_name}"] = float(d_val)
        out[f"{key}_time"] = float(dt)
        del m
        gc.collect()

    out["time_s"] = time.perf_counter() - t0
    return out, ref_partitions


def _summarize_condition(
    cfg: dict,
    rows: list[dict],
    parts_by_method: dict[str, list[np.ndarray]],
) -> dict:
    df = pd.DataFrame(rows)
    rec = dict(
        cond_label=cfg["cond_label"],
        sG=float(cfg["sG"]),
        sF=float(100.0 / float(cfg["sG"])),
        pca=int(cfg["pca"]),
        T=int(cfg["T"]),
        init=cfg["init"],
        n_seeds=len(df),
        var_explained=float(df["var_explained"].mean()),
    )
    for m in cfg["methods"]:
        kp = df[f"{m}_Kplus"].to_numpy(float)
        mae = df[f"{m}_MAE"].to_numpy(float)
        ari = df[f"{m}_ARI"].to_numpy(float)
        ami = df[f"{m}_AMI"].to_numpy(float)
        nmi = df[f"{m}_NMI"].to_numpy(float)
        ex = df[f"{m}_exact"].to_numpy(float)
        tm = df[f"{m}_time"].to_numpy(float)
        pll_m, _ = _nanmean_std(df[f"{m}_PLL"].to_numpy(float))
        elbo_m, elbo_s = _nanmean_std(df[f"{m}_ELBO"].to_numpy(float))
        elbo_po_m, _ = _nanmean_std(df[f"{m}_ELBO_per_obs"].to_numpy(float))
        icl_m, icl_s = _nanmean_std(df[f"{m}_ICL"].to_numpy(float))
        icl_po_m, _ = _nanmean_std(df[f"{m}_ICL_per_obs"].to_numpy(float))
        h_m, _ = _nanmean_std(df[f"{m}_H_alloc"].to_numpy(float))
        sil_m, sil_s = _nanmean_std(df[f"{m}_Sil"].to_numpy(float))
        dbi_m, dbi_s = _nanmean_std(df[f"{m}_DBI"].to_numpy(float))
        ch_m, _ = _nanmean_std(df[f"{m}_CH"].to_numpy(float))
        keff_m, _ = _nanmean_std(df[f"{m}_K_eff"].to_numpy(float))
        minf_m, _ = _nanmean_std(df[f"{m}_MinFrac"].to_numpy(float))

        rec[f"{m}_Kplus"] = float(np.mean(kp))
        rec[f"{m}_Kplus_sd"] = float(np.std(kp))
        rec[f"{m}_MAE"] = float(np.mean(mae))
        rec[f"{m}_ARI"] = float(np.mean(ari))
        rec[f"{m}_ARI_sd"] = float(np.std(ari))
        rec[f"{m}_AMI"] = float(np.mean(ami))
        rec[f"{m}_NMI"] = float(np.mean(nmi))
        rec[f"{m}_PLL"] = pll_m
        rec[f"{m}_ELBO"] = elbo_m
        rec[f"{m}_ELBO_sd"] = elbo_s
        rec[f"{m}_ELBO_per_obs"] = elbo_po_m
        rec[f"{m}_ICL"] = icl_m
        rec[f"{m}_ICL_sd"] = icl_s
        rec[f"{m}_ICL_per_obs"] = icl_po_m
        rec[f"{m}_H_alloc"] = h_m
        rec[f"{m}_Sil"] = sil_m
        rec[f"{m}_Sil_sd"] = sil_s
        rec[f"{m}_DBI"] = dbi_m
        rec[f"{m}_DBI_sd"] = dbi_s
        rec[f"{m}_CH"] = ch_m
        rec[f"{m}_K_eff"] = keff_m
        rec[f"{m}_MinFrac"] = minf_m
        rec[f"{m}_StabARI"] = _mean_pairwise_ari(parts_by_method.get(m, []))
        rec[f"{m}_exact"] = float(np.mean(ex))
        rec[f"{m}_time"] = float(np.mean(tm))

    if "MFM" in cfg["methods"] and "SFM01" in cfg["methods"]:
        rec["MFM_vs_SFM01_Kdiff"] = rec["MFM_Kplus"] - rec["SFM01_Kplus"]
    if "MFM" in cfg["methods"] and "DP" in cfg["methods"]:
        rec["MFM_vs_DP_ARIdiff"] = rec["MFM_ARI"] - rec["DP_ARI"]
    return rec


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--sG",
        nargs="+",
        type=float,
        default=[2.0, 5.0, 12.0, 20.0, 50.0, 100.0],
        help="Precision hyperprior scale s_G (paper Eq. I.2; sF = 100/s_G; default paper Pendigits = 5.0, FS21 default = 100.0)",
    )
    ap.add_argument(
        "--pcas",
        nargs="+",
        type=int,
        default=[10],
        help="PCA dimensions to sweep (default: [10])",
    )
    ap.add_argument(
        "--Ts",
        nargs="+",
        type=int,
        default=[35],
        help="Truncation levels T to sweep (default: [35])",
    )
    ap.add_argument(
        "--inits",
        nargs="+",
        default=["random"],
        help="Initialization modes to sweep (e.g. random multiscale_random kmeans)",
    )
    ap.add_argument(
        "--methods",
        nargs="+",
        choices=list(ALL_METHODS),
        default=["MFM", "DP", "SFM01"],
        help="Methods to evaluate (default: MFM DP SFM01)",
    )
    ap.add_argument("--seeds", type=int, default=5, help="Number of seeds 0..seeds-1 (default: 5)")
    ap.add_argument("--workers", type=int, default=5, help="Parallel worker processes (default: 5)")
    ap.add_argument("--held", type=int, default=150, help="Held-out examples per digit (default: 150)")
    ap.add_argument("--n-iter", type=int, default=500, help="SVI iterations (default: 500)")
    ap.add_argument("--batch-size", type=int, default=256, help="SVI mini-batch size (default: 256)")
    ap.add_argument("--restarts", type=int, default=8, help="Random restarts per seed (default: 8)")
    ap.add_argument("--tau0", type=float, default=2.0)
    ap.add_argument("--kappa0", type=float, default=0.55)
    ap.add_argument("--a0", type=float, default=1.0)
    ap.add_argument("--b0", type=float, default=0.3)
    ap.add_argument(
        "--diag-size",
        type=int,
        default=3000,
        help="Training subsample size for Sil/DBI/CH/H_alloc/ICL and reference size for StabARI (default: 3000)",
    )
    ap.add_argument("--out-dir", default=str(OUTPUTS_DIR / "svi_benchmarks" / "pendigits_diag"))
    return ap.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = list(range(int(args.seeds)))
    eff_workers = min(int(args.workers), len(seeds))

    grid = [
        (float(sG), int(pca_d), int(T_val), str(init_mode))
        for pca_d in args.pcas
        for T_val in args.Ts
        for init_mode in args.inits
        for sG in args.sG
    ]

    all_rows = []
    summary_rows = []

    with ProcessPoolExecutor(max_workers=eff_workers) as ex:
        for sG, pca_d, T_val, init_mode in grid:
            cond_label = f"sG={sG:g},pca={pca_d},T={T_val},{init_mode}"
            cfg = dict(
                cond_label=cond_label,
                sG=sG,
                pca=pca_d,
                T=T_val,
                init=init_mode,
                methods=list(args.methods),
                K_true=10,
                held=int(args.held),
                a0=float(args.a0),
                b0=float(args.b0),
                restarts=int(args.restarts),
                n_iter=int(args.n_iter),
                batch_size=int(args.batch_size),
                tau0=float(args.tau0),
                kappa0=float(args.kappa0),
                diag_size=int(args.diag_size),
            )
            tasks = [(i, s, cfg) for i, s in enumerate(seeds)]
            cond_items: list[tuple[dict, dict[str, np.ndarray]]] = []
            print(
                f"[Pendigits] {cond_label} (sF={100.0/sG:g}), seeds={len(seeds)}, workers={eff_workers}...",
                flush=True,
            )
            for fut in as_completed([ex.submit(_pendigits_diag_one_seed, t) for t in tasks]):
                row, ref_parts = fut.result()
                cond_items.append((row, ref_parts))
                pieces = []
                for m in args.methods:
                    pieces.append(
                        f"{m} K+={row[f'{m}_Kplus']:.2f} ARI={row[f'{m}_ARI']:.3f} "
                        f"Sil={_fmt(row[f'{m}_Sil'], '.3f')} ICL/N={_fmt(row[f'{m}_ICL_per_obs'], '.2f')}"
                    )
                print(
                    f"  seed {row['seed_idx']}/{len(seeds)} ({row['time_s']:.1f}s): " + " | ".join(pieces),
                    flush=True,
                )

            cond_items.sort(key=lambda item: item[0]["seed_idx"])
            cond_rows = [item[0] for item in cond_items]
            parts_by_method = {
                m: [item[1][m] for item in cond_items]
                for m in args.methods
            }
            all_rows.extend(cond_rows)
            summary_rows.append(_summarize_condition(cfg, cond_rows, parts_by_method))

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(out_dir / "summary.csv", index=False, float_format="%.6f")
    (out_dir / "results.json").write_text(
        json.dumps(dict(summary=summary_rows, rows=all_rows), indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 140)
    print("UCI PENDIGITS DIAGNOSTIC SUMMARY (K_true = 10)")
    print("=" * 140)
    for _, r in df_sum.iterrows():
        print(f"{r['cond_label']:<30} (var={100.0 * r['var_explained']:.1f}%)")
        for m in args.methods:
            print(
                f"  {m:<5} K+={r[f'{m}_Kplus']:5.2f}±{r[f'{m}_Kplus_sd']:.2f} (MAE={r[f'{m}_MAE']:5.2f}) "
                f"ARI={r[f'{m}_ARI']:.3f}±{r[f'{m}_ARI_sd']:.3f} AMI={r[f'{m}_AMI']:.3f} | "
                f"Sil={_fmt(r[f'{m}_Sil'], '.3f')} DBI={_fmt(r[f'{m}_DBI'], '.2f')} CH={_fmt(r[f'{m}_CH'], '.0f')} "
                f"ELBO/N={_fmt(r[f'{m}_ELBO_per_obs'], '.2f')} ICL/N={_fmt(r[f'{m}_ICL_per_obs'], '.2f')} "
                f"H={_fmt(r[f'{m}_H_alloc'], '.3f')} Stab={_fmt(r[f'{m}_StabARI'], '.3f')}"
            )
    print(f"\nSaved summary: {(out_dir / 'summary.csv').resolve()}")
    print(f"Saved results: {(out_dir / 'results.json').resolve()}")


if __name__ == "__main__":
    main()