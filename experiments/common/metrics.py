"""Shared evaluation metrics, label alignment, and data/table IO helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp

from dynmfm_vi.samplers.r_bridge import _safe_float, pmf_quantiles
from .datasets import PI_STERN

__all__ = [
    "ELBO_TRACE_EXCLUDED_METHODS",
    "_safe_float",
    "aggregate_elbo_traces",
    "align_labels",
    "assign_observations",
    "extract_active_categorical_profiles",
    "extract_baseline_cavi_params",
    "extract_cavi_baseline_dict",
    "extract_cavi_params",
    "extract_elbo_history",
    "kplus",
    "match_and_score_params",
    "match_profiles_to_stern",
    "pad_pmf",
    "pmf_quantiles",
    "stratified_indices",
    "total_variation",
    "write_dat_and_csv",
]

ELBO_TRACE_EXCLUDED_METHODS = frozenset({"FMELBO", "FMELBO_Dyn", "TS"})


def total_variation(p: np.ndarray, q: np.ndarray) -> float:
    L = max(p.size, q.size)
    pp = np.zeros(L, dtype=float)
    qq = np.zeros(L, dtype=float)
    pp[: p.size] = p
    qq[: q.size] = q
    return 0.5 * float(np.sum(np.abs(pp - qq)))


def pad_pmf(pmf, length: int) -> np.ndarray:
    out = np.zeros(length, dtype=float)
    arr = np.asarray(pmf, dtype=float)
    n = min(length, arr.size)
    out[:n] = arr[:n]
    return out


def write_dat_and_csv(df: pd.DataFrame, data_dir: Path, stem: str):
    """Write whitespace-delimited .dat (for pgfplots) and .csv tables."""
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / f"{stem}.csv"
    dat_path = data_dir / f"{stem}.dat"
    try:
        df.to_csv(csv_path, index=False, float_format="%.6f")
    except PermissionError:
        alt_csv = data_dir / f"{stem}_updated.csv"
        print(
            f"[warn] {csv_path} is locked by another process; writing CSV to {alt_csv} instead.",
            flush=True,
        )
        csv_path = alt_csv
        df.to_csv(csv_path, index=False, float_format="%.6f")
    with open(dat_path, "w", encoding="utf-8") as f:
        f.write(" ".join(df.columns) + "\n")
        for _, row in df.iterrows():
            vals = []
            for col in df.columns:
                v = row[col]
                if pd.isna(v):
                    vals.append("nan")
                elif isinstance(v, (int, np.integer)):
                    vals.append(str(int(v)))
                elif isinstance(v, (float, np.floating)):
                    vals.append(f"{float(v):.6f}")
                else:
                    vals.append(str(v).replace(" ", "_"))
            f.write(" ".join(vals) + "\n")
    return csv_path, dat_path


def kplus(m: Any, kind: str, H: np.ndarray) -> Tuple[float, int]:
    """Expected occupied clusters E[K_+] and MAP K (or -1 for non-MFM baselines)."""
    E = m._expected_log_lik(H)
    if kind == "MFM" or hasattr(m, "_local_step") or hasattr(m, "_local"):
        if hasattr(m, "a"):
            o = m._local(E, want_kplus=True)
        else:
            o = m._local_step(E, want_kplus=True)
        return float(o["E_K_plus"]), int(m.kappas[np.argmax(m.pi)])
    lr = m._log_rho(H)
    r = np.exp(lr - logsumexp(lr, axis=1, keepdims=True))
    log_empty = np.sum(np.log1p(-np.minimum(r, 1.0 - 1e-16)), axis=0)
    return float(np.sum(-np.expm1(log_empty))), -1


def assign_observations(model: Any, Y_obs: np.ndarray) -> np.ndarray:
    E = model._expected_log_lik(Y_obs)
    if hasattr(model, "_E_log_eta"):
        kmap = int(np.argmax(model.pi)) + 1
        lp = model._E_log_eta(kmap)[None, :] + E[:, :kmap]
        return np.argmax(lp, axis=1)
    if hasattr(model, "_prefix"):
        psi_a, _, _, _ = model._prefix()
        kmap = int(np.argmax(model.pi)) + 1
        lp = psi_a[:kmap][None, :] + E[:, :kmap]
        return np.argmax(lp, axis=1)
    lp = model._E_log_weights()[None, :] + E
    return np.argmax(lp, axis=1)


def match_and_score_params(
    true_mus: np.ndarray,
    true_covs: np.ndarray,
    true_eta: np.ndarray,
    est_mus: np.ndarray,
    est_covs: np.ndarray,
    est_eta: np.ndarray,
) -> Dict[str, Any]:
    cost = np.linalg.norm(true_mus[:, None, :] - est_mus[None, :, :], axis=-1)
    row_idx, col_idx = linear_sum_assignment(cost)
    mu_errs, cov_errs, eta_errs = [], [], []
    for i, j in zip(row_idx, col_idx):
        mu_errs.append(float(np.linalg.norm(true_mus[i] - est_mus[j])))
        cov_errs.append(float(np.linalg.norm(true_covs[i] - est_covs[j], ord="fro")))
        eta_errs.append(float(abs(true_eta[i] - est_eta[j])))
    n_matched = int(len(row_idx))
    return dict(
        n_matched=n_matched,
        n_missing=int(true_mus.shape[0] - n_matched),
        n_spurious=int(est_mus.shape[0] - n_matched),
        mean_mu_error=float(np.mean(mu_errs)) if mu_errs else float("nan"),
        rmse_mu=float(np.sqrt(np.mean(np.square(mu_errs)))) if mu_errs else float("nan"),
        mean_cov_error=float(np.mean(cov_errs)) if cov_errs else float("nan"),
        mean_eta_error=float(np.mean(eta_errs)) if eta_errs else float("nan"),
    )


def extract_cavi_params(model: Any, min_eta: float = 1e-3):
    model._compute_atom_expectations()
    mus_full = np.atleast_2d(model.component_means())
    covs_full = np.atleast_3d(model.component_covariances())
    if hasattr(model, "r") and isinstance(model.r, list):
        w_nk = np.zeros((model.N, model.T), dtype=float)
        for kappa in model.kappas[model.active]:
            rk = model.r[kappa - 1]
            if rk is not None:
                w_nk[:, :kappa] += model.pi[kappa - 1] * rk
    else:
        w_nk = model._local(model._expected_log_lik(model.Y), want_w=True)["w"]
    eff = w_nk.sum(axis=0)
    eta_full = eff / eff.sum() if eff.sum() > 0 else model.mixture_weights()
    active = np.flatnonzero(eta_full >= min_eta)
    if active.size == 0:
        active = np.unique(np.argmax(w_nk, axis=1))
    eta = eta_full[active]
    eta = eta / eta.sum()
    return mus_full[active], covs_full[active], eta


def extract_baseline_cavi_params(
    model: Any, min_eta: float = 1e-3
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract active component means, covariances, and weights from a baseline CAVI model."""
    mus_full = np.atleast_2d(model.component_means())
    covs_full = np.atleast_3d(model.component_covariances())
    if model.r is None:
        model._compute_full_responsibilities()
    eff = model.r.sum(axis=0)
    eta_full = eff / eff.sum() if eff.sum() > 0 else model.mixture_weights()
    active = np.flatnonzero(eta_full >= min_eta)
    if active.size == 0:
        active = np.unique(np.argmax(model.r, axis=1))
    eta = eta_full[active]
    eta = eta / np.maximum(eta.sum(), 1e-12)
    return mus_full[active], covs_full[active], eta


def extract_cavi_baseline_dict(
    model: Any, elapsed: float, T: int, n_mc_samples: int, seed: int
) -> Dict[str, Any]:
    ps = model.posterior_summaries(n_samples=n_mc_samples, seed=seed)
    p_kp = np.asarray(ps["K_plus_pmf"], dtype=float)
    kappas = np.arange(1, T + 1, dtype=float)
    e_kp_mc = float(np.sum(kappas * p_kp))
    sd_kp = float(np.sqrt(np.sum(p_kp * (kappas - e_kp_mc) ** 2)))
    return dict(
        model=model,
        elapsed_sec=float(elapsed),
        K_mode=None,
        E_K=float("nan"),
        sd_K=float("nan"),
        K_quantiles=None,
        p_K=None,
        K_plus_mode=int(ps["K_plus_mode"]),
        E_K_plus=float(ps["E_K_plus"]),
        sd_K_plus=sd_kp,
        K_plus_quantiles=pmf_quantiles(p_kp),
        p_Kplus=p_kp,
        E_alpha=float(ps.get("E_alpha", float("nan"))),
        assignments=np.asarray(ps["assignments"], dtype=int),
        elbo=float(model.elbo()[0]),
    )


def extract_active_categorical_profiles(
    model: Any, min_eta: float = 1e-2
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(pi_mean, pi_sd, eta)` for occupied/active components."""
    probs_full = model.category_probs()
    sds_full = model.category_sds()
    if hasattr(model, "pi"):
        if hasattr(model, "r") and isinstance(model.r, list):
            w_nk = np.zeros((model.N, model.T), dtype=float)
            for kappa in model.kappas[model.active]:
                rk = model.r[kappa - 1]
                if rk is not None:
                    w_nk[:, :kappa] += model.pi[kappa - 1] * rk
            assign = np.argmax(model.r[int(model.kappas[np.argmax(model.pi)]) - 1], axis=1)
        else:
            w_nk = model._local(model._expected_log_lik(model.Y), want_w=True)["w"]
            if model.r_map is None:
                model._finalize_responsibilities()
            assign = np.argmax(model.r_map, axis=1)
        eff = w_nk.sum(axis=0)
        eta_full = eff / eff.sum() if eff.sum() > 0 else model.mixture_weights()
    else:
        if model.r is None:
            model._compute_full_responsibilities()
        eff = model.r.sum(axis=0)
        eta_full = eff / eff.sum() if eff.sum() > 0 else model.mixture_weights()
        assign = np.argmax(model.r, axis=1)

    occ = np.unique(assign)
    active = occ if occ.size > 0 else np.flatnonzero(eta_full >= min_eta)
    if active.size == 0:
        active = np.array([int(np.argmax(eta_full))])
    eta = eta_full[active]
    eta = eta / np.maximum(eta.sum(), 1e-12)
    return probs_full[active], sds_full[active], eta


def match_profiles_to_stern(
    pi_est: np.ndarray, pi_sd: np.ndarray, eta_est: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Match estimated profiles `(K_hat, 10)` against the 2 Stern et al. (1994) classes."""
    K_hat, D = pi_est.shape
    cost = np.mean(np.abs(PI_STERN[:, None, :] - pi_est[None, :, :]), axis=-1)
    row_idx, col_idx = linear_sum_assignment(cost)
    matched_pi = np.full((2, D), np.nan, dtype=float)
    matched_sd = np.full((2, D), np.nan, dtype=float)
    matched_eta = np.full(2, np.nan, dtype=float)
    errs = []
    for r_i, c_j in zip(row_idx, col_idx):
        matched_pi[r_i] = pi_est[c_j]
        matched_sd[r_i] = pi_sd[c_j]
        matched_eta[r_i] = eta_est[c_j]
        errs.append(float(np.mean(np.abs(PI_STERN[r_i] - pi_est[c_j]))))
    mae = float(np.mean(errs)) if errs else float("nan")
    return matched_pi, matched_sd, matched_eta, mae


def align_labels(y_true: np.ndarray, z_pred: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Relabel z_pred so clusters matched to true classes share IDs 0..K_true-1."""
    y_vals = np.unique(y_true)
    y_map = {v: i for i, v in enumerate(y_vals)}
    y_int = np.array([y_map[v] for v in y_true], dtype=int)
    K_t = len(y_vals)

    z_vals, z_counts = np.unique(z_pred, return_counts=True)
    K_p = len(z_vals)
    C = np.zeros((K_p, K_t), dtype=int)
    for i, zv in enumerate(z_vals):
        mask = z_pred == zv
        for j in range(K_t):
            C[i, j] = int(np.sum(mask & (y_int == j)))

    row_ind, col_ind = linear_sum_assignment(-C)
    mapping = {}
    matched_rows = set()
    for r, c in zip(row_ind, col_ind):
        if C[r, c] > 0:
            mapping[z_vals[r]] = int(c)
            matched_rows.add(r)

    next_id = K_t
    unmatched = [r for r in range(K_p) if r not in matched_rows]
    unmatched.sort(key=lambda r: -z_counts[r])
    for r in unmatched:
        mapping[z_vals[r]] = next_id
        next_id += 1

    z_aligned = np.array([mapping[v] for v in z_pred], dtype=int)
    return y_int, z_aligned


def stratified_indices(y_int: np.ndarray, n_total: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y_int, return_counts=True)
    if len(y_int) <= n_total:
        return np.arange(len(y_int))
    props = counts / counts.sum()
    alloc = np.maximum(10, np.round(props * n_total).astype(int))
    while alloc.sum() > n_total:
        alloc[np.argmax(alloc)] -= 1
    while alloc.sum() < n_total:
        alloc[np.argmin(alloc)] += 1
    idx_list = []
    for c, n_c in zip(classes, alloc):
        c_idx = np.where(y_int == c)[0]
        take = min(int(n_c), len(c_idx))
        idx_list.append(rng.choice(c_idx, size=take, replace=False))
    idx = np.concatenate(idx_list)
    rng.shuffle(idx)
    return idx


def extract_elbo_history(model: Any) -> list[list[float]]:
    """Return deduplicated ``[[iter, elbo, elapsed_s], ...]`` from ``model.elbo_history``."""
    hist = getattr(model, "elbo_history", None) or []
    by_iter: Dict[int, list[float]] = {}
    for idx_h, entry in enumerate(hist):
        if isinstance(entry, (tuple, list)):
            if len(entry) >= 3:
                it, L, t = entry[0], entry[1], entry[2]
            elif len(entry) == 2:
                it, L, t = entry[0], entry[1], 0.0
            else:
                continue
        elif isinstance(entry, dict):
            it = entry.get("iter", idx_h + 1)
            L = entry.get("elbo", float("nan"))
            t = entry.get("elapsed_s", 0.0)
        else:
            it, L, t = idx_h + 1, entry, 0.0
        L_f = float(L)
        if not np.isfinite(L_f):
            continue
        t_f = float(t) if (t is not None and np.isfinite(float(t))) else 0.0
        by_iter[int(it)] = [int(it), L_f, t_f]
    return [by_iter[k] for k in sorted(by_iter)]


def aggregate_elbo_traces(
    histories: list[dict[str, list]],
    method_keys: list[str] | None = None,
) -> pd.DataFrame:
    """Aggregate per-trial ELBO histories into mean/sd columns aligned by iteration.

    Excludes FM-ELBO-Dyn and TS. Within each method's observed iteration span
    ``[min_iter, max_iter]``, early-converged trials carry forward their final
    converged ELBO so the trial sample size remains constant until ``max_iter``.
    """
    if not histories:
        return pd.DataFrame()
    present = []
    seen = set()
    for h in histories:
        if not h:
            continue
        for k, v in h.items():
            if k in ELBO_TRACE_EXCLUDED_METHODS or not v or k in seen:
                continue
            seen.add(k)
            present.append(k)
    if method_keys is not None:
        methods = [k for k in method_keys if k not in ELBO_TRACE_EXCLUDED_METHODS and k in seen]
        for k in present:
            if k not in methods:
                methods.append(k)
    else:
        methods = present
    if not methods:
        return pd.DataFrame()

    parsed: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    all_iters_set: set[int] = set()
    for m in methods:
        traces_m: list[tuple[np.ndarray, np.ndarray]] = []
        for h in histories:
            raw = h.get(m) if h else None
            if not raw:
                continue
            pts: list[tuple[int, float]] = []
            for entry in raw:
                if isinstance(entry, dict):
                    it_v = int(entry["iter"])
                    L_v = float(entry["elbo"])
                else:
                    it_v = int(entry[0])
                    L_v = float(entry[1])
                if np.isfinite(L_v):
                    pts.append((it_v, L_v))
            if not pts:
                continue
            pts.sort(key=lambda p: p[0])
            its = np.asarray([p[0] for p in pts], dtype=int)
            els = np.asarray([p[1] for p in pts], dtype=float)
            traces_m.append((its, els))
            all_iters_set.update(its.tolist())
        if traces_m:
            parsed[m] = traces_m

    if not all_iters_set or not parsed:
        return pd.DataFrame()

    all_iters = np.asarray(sorted(all_iters_set), dtype=int)
    cols: dict[str, Any] = {"iter": all_iters}
    for m, traces_m in parsed.items():
        min_it = min(int(its[0]) for its, _ in traces_m)
        max_it = max(int(its[-1]) for its, _ in traces_m)
        mat = np.full((len(traces_m), len(all_iters)), np.nan, dtype=float)
        for r_idx, (its, els) in enumerate(traces_m):
            for j, it_val in enumerate(all_iters):
                if it_val < min_it or it_val > max_it or it_val < its[0]:
                    continue
                pos = int(np.searchsorted(its, it_val, side="right")) - 1
                if pos >= 0:
                    mat[r_idx, j] = els[pos]
        mean_col = np.full(len(all_iters), np.nan, dtype=float)
        sd_col = np.full(len(all_iters), np.nan, dtype=float)
        valid_cols = np.any(np.isfinite(mat), axis=0)
        if np.any(valid_cols):
            mean_col[valid_cols] = np.nanmean(mat[:, valid_cols], axis=0)
            sd_col[valid_cols] = np.nanstd(mat[:, valid_cols], axis=0)
        cols[f"{m}_elbo"] = mean_col
        cols[f"{m}_elbo_sd"] = sd_col
    return pd.DataFrame(cols)
