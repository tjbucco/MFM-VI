"""Subprocess bridge to the R Telescoping Sampler reference scripts."""

from __future__ import annotations

import glob
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

R_SCRIPTS_DIR = Path(__file__).resolve().parent / "r_scripts"
R_GAUSS_RUNNER = R_SCRIPTS_DIR / "run_original_ts_r.R"
R_STUDENTT_RUNNER = R_SCRIPTS_DIR / "run_studentt_ts_r.R"
R_LCA_RUNNER = R_SCRIPTS_DIR / "run_lca_ts_r.R"

FEAR_CAT_SIZES = (3, 3, 4)
FEAR_COL_NAMES = ["F", "C", "M"]


def _safe_float(val: Any) -> float:
    if val is None or val in ("NA", "NaN", ""):
        return float("nan")
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def pmf_quantiles(pmf: np.ndarray, probs=(0.25, 0.50, 0.75)) -> List[int]:
    """Compute integer quantiles (1-indexed support) from a discrete PMF."""
    p = np.asarray(pmf, dtype=float)
    total = float(p.sum())
    if total <= 0.0:
        return [1 for _ in probs]
    cdf = np.cumsum(p / total)
    out = []
    for q in probs:
        idx = int(np.searchsorted(cdf, q, side="left"))
        idx = min(idx, p.size - 1)
        out.append(idx + 1)
    return out


def find_rscript(explicit_path: Optional[str] = None) -> Path:
    """Locate the `Rscript` executable on PATH or standard install locations."""
    if explicit_path:
        p = Path(explicit_path)
        if not p.exists():
            raise FileNotFoundError(f"Specified --rscript not found: {p}")
        return p

    which_r = shutil.which("Rscript")
    if which_r:
        return Path(which_r)

    candidates: List[str] = []
    for pattern in (
        r"C:\Program Files\R\R-*\bin\x64\Rscript.exe",
        r"C:\Program Files\R\R-*\bin\Rscript.exe",
        "/usr/bin/Rscript",
        "/usr/local/bin/Rscript",
    ):
        candidates.extend(glob.glob(pattern))
    if candidates:
        candidates.sort(reverse=True)
        return Path(candidates[0])

    raise FileNotFoundError(
        "Could not locate `Rscript`. Pass `--rscript /path/to/Rscript.exe` or add R to PATH."
    )


def run_r_ts_once(
    Y: np.ndarray,
    Y_te: np.ndarray,
    rscript_exe: Path,
    work_dir: Path,
    tag: str,
    n_sim: int = 30000,
    burnin_frac: float = 0.1,
    ts_trunc: int = 100,
    k0: int = 15,
    seed: int = 42,
    keep_files: bool = False,
) -> Dict[str, Any]:
    """Invoke `run_original_ts_r.R` on `(Y, Y_te)` and parse posterior summaries."""
    if not R_GAUSS_RUNNER.exists():
        raise FileNotFoundError(f"Missing R runner script: {R_GAUSS_RUNNER}")

    work_dir.mkdir(parents=True, exist_ok=True)
    train_csv = work_dir / f"{tag}_train.csv"
    test_csv = work_dir / f"{tag}_test.csv"
    out_json = work_dir / f"{tag}_result.json"

    cols = [f"V{j + 1}" for j in range(Y.shape[1])]
    pd.DataFrame(Y, columns=cols).to_csv(train_csv, index=False)
    pd.DataFrame(Y_te, columns=cols).to_csv(test_csv, index=False)

    n_post = max(1, int(n_sim) - int(np.floor(burnin_frac * n_sim)))
    thin_pll = max(1, n_post // 250)

    cmd = [
        str(rscript_exe),
        str(R_GAUSS_RUNNER),
        "--train", str(train_csv),
        "--test", str(test_csv),
        "--out", str(out_json),
        "--nsim", str(int(n_sim)),
        "--burnin-frac", str(float(burnin_frac)),
        "--trunc", str(int(ts_trunc)),
        "--k0", str(min(int(k0), Y.shape[0], int(ts_trunc))),
        "--seed", str(int(seed)),
        "--thin-pll", str(int(thin_pll)),
    ]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"R Telescoping Sampler failed (exit {proc.returncode}) for {tag}:\n"
            f"CMD: {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    with open(out_json, "r", encoding="utf-8") as f:
        res = json.load(f)

    if not keep_files:
        for fp in (train_csv, test_csv, out_json):
            try:
                fp.unlink()
            except OSError:
                pass

    p = Y.shape[1]
    k_plus_mode = int(res["K_plus_mode"])
    mu_mean = np.asarray(res["mu_mean"], dtype=float).reshape(k_plus_mode, p)
    sig_mean = np.asarray(res["sig_mean"], dtype=float).reshape(k_plus_mode, p, p)
    eta_raw = np.asarray(res["eta_mean"], dtype=float).reshape(k_plus_mode)
    eta_mean = eta_raw / np.maximum(eta_raw.sum(), 1e-12)
    S_mode = np.asarray(res["S_mode"], dtype=int)

    return dict(
        elapsed_sec=float(res["elapsed_sec"]),
        K_mode=int(res["K_mode"]),
        E_K=float(res["E_K"]),
        sd_K=float(res["sd_K"]),
        p_K=np.asarray(res["p_K"], dtype=float),
        K_plus_mode=k_plus_mode,
        E_K_plus=float(res["E_K_plus"]),
        sd_K_plus=float(res["sd_K_plus"]),
        p_Kplus=np.asarray(res["p_Kplus"], dtype=float),
        E_alpha=_safe_float(res.get("E_alpha")),
        sd_alpha=_safe_float(res.get("sd_alpha")),
        ess_K=float(res["ess_K"]),
        ess_K_plus=float(res["ess_K_plus"]),
        mh_accept_rate=float(res["mh_accept_rate"]),
        mu_mean=mu_mean,
        sig_mean=sig_mean,
        eta_mean=eta_mean,
        assignments=S_mode,
        pred_log_lik=float(res["pred_log_lik"]),
        used_fallback=bool(res.get("used_fallback", False)),
    )


def run_r_gaussian_ts(
    Y_tr: np.ndarray,
    Y_te: Optional[np.ndarray],
    rscript_exe: Path,
    work_dir: Path,
    tag: str,
    n_sim: int,
    burnin_frac: float,
    ts_trunc: int,
    k0: int,
    seed: int,
    keep_files: bool = False,
    sF: float = 100.0,
    init_kmeans_means: bool = False,
    return_posterior_draws: bool = False,
) -> Dict[str, Any]:
    """Invoke `run_original_ts_r.R` on Gaussian train/optional-test matrices."""
    if not R_GAUSS_RUNNER.exists():
        raise FileNotFoundError(f"Missing R runner script: {R_GAUSS_RUNNER}")

    work_dir.mkdir(parents=True, exist_ok=True)
    train_csv = work_dir / f"{tag}_train.csv"
    out_json = work_dir / f"{tag}_result.json"
    cols = [f"V{j + 1}" for j in range(Y_tr.shape[1])]
    pd.DataFrame(Y_tr, columns=cols).to_csv(train_csv, index=False)

    n_post = max(1, int(n_sim) - int(np.floor(burnin_frac * n_sim)))
    thin_pll = max(1, n_post // 250)

    cmd = [
        str(rscript_exe),
        str(R_GAUSS_RUNNER),
        "--train", str(train_csv),
        "--out", str(out_json),
        "--nsim", str(int(n_sim)),
        "--burnin-frac", str(float(burnin_frac)),
        "--trunc", str(int(ts_trunc)),
        "--k0", str(min(int(k0), Y_tr.shape[0], int(ts_trunc))),
        "--seed", str(int(seed)),
        "--thin-pll", str(int(thin_pll)),
        "--sF", str(float(sF)),
    ]
    if init_kmeans_means:
        cmd.append("--init-kmeans-means")
    test_csv = None
    if Y_te is not None:
        test_csv = work_dir / f"{tag}_test.csv"
        pd.DataFrame(Y_te, columns=cols).to_csv(test_csv, index=False)
        cmd.extend(["--test", str(test_csv)])
    psm_csv = None
    alpha_txt = None
    if return_posterior_draws:
        psm_csv = work_dir / f"{tag}_psm.csv"
        alpha_txt = work_dir / f"{tag}_alpha.txt"
        cmd.extend(["--psm-out", str(psm_csv), "--alpha-draws-out", str(alpha_txt)])

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"R Gaussian TS failed (exit {proc.returncode}) for {tag}:\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    with open(out_json, "r", encoding="utf-8") as f:
        res = json.load(f)

    psm = None
    alpha_draws = None
    if return_posterior_draws:
        psm = np.loadtxt(psm_csv, delimiter=",", dtype=float)
        alpha_draws = np.loadtxt(alpha_txt, dtype=float)

    if not keep_files:
        for fp in (train_csv, test_csv, out_json, psm_csv, alpha_txt):
            if fp is not None:
                try:
                    fp.unlink()
                except OSError:
                    pass

    p = Y_tr.shape[1]
    k_plus_mode = int(res["K_plus_mode"])
    mu_mean = np.asarray(res["mu_mean"], dtype=float).reshape(k_plus_mode, p)
    sig_mean = np.asarray(res["sig_mean"], dtype=float).reshape(k_plus_mode, p, p)
    eta_raw = np.asarray(res["eta_mean"], dtype=float).reshape(k_plus_mode)
    eta_mean = eta_raw / np.maximum(eta_raw.sum(), 1e-12)
    p_K = np.asarray(res["p_K"], dtype=float)
    p_Kplus = np.asarray(res["p_Kplus"], dtype=float)
    out = dict(
        elapsed_sec=float(res["elapsed_sec"]),
        K_mode=int(res["K_mode"]),
        E_K=float(res["E_K"]),
        sd_K=float(res["sd_K"]),
        K_quantiles=pmf_quantiles(p_K),
        p_K=p_K,
        K_plus_mode=k_plus_mode,
        E_K_plus=float(res["E_K_plus"]),
        sd_K_plus=float(res["sd_K_plus"]),
        K_plus_quantiles=pmf_quantiles(p_Kplus),
        p_Kplus=p_Kplus,
        E_alpha=float(res["E_alpha"]),
        sd_alpha=_safe_float(res.get("sd_alpha")),
        ess_K=float(res["ess_K"]),
        ess_K_plus=float(res["ess_K_plus"]),
        mh_accept_rate=float(res["mh_accept_rate"]),
        mu_mean=mu_mean,
        sig_mean=sig_mean,
        eta_mean=eta_mean,
        assignments=np.asarray(res["S_mode"], dtype=int),
        pred_log_lik=_safe_float(res.get("pred_log_lik")),
        used_fallback=bool(res.get("used_fallback", False)),
    )
    if return_posterior_draws:
        out["psm"] = psm
        out["alpha_draws"] = alpha_draws
    return out


def run_r_studentt_ts(
    Y_tr: np.ndarray,
    Y_te: Optional[np.ndarray],
    rscript_exe: Path,
    work_dir: Path,
    tag: str,
    n_sim: int,
    burnin_frac: float,
    ts_trunc: int,
    k0: int,
    seed: int,
    keep_files: bool = False,
    sG: float = 100.0 / 6.0,
    df: float = 6.0,
    init_kmeans_means: bool = False,
    return_posterior_draws: bool = False,
) -> Dict[str, Any]:
    """Invoke `run_studentt_ts_r.R` on Student-t train/optional-test matrices."""
    if not R_STUDENTT_RUNNER.exists():
        raise FileNotFoundError(f"Missing R runner script: {R_STUDENTT_RUNNER}")

    work_dir.mkdir(parents=True, exist_ok=True)
    train_csv = work_dir / f"{tag}_train.csv"
    out_json = work_dir / f"{tag}_result.json"
    cols = [f"V{j + 1}" for j in range(Y_tr.shape[1])]
    pd.DataFrame(Y_tr, columns=cols).to_csv(train_csv, index=False)

    n_post = max(1, int(n_sim) - int(np.floor(burnin_frac * n_sim)))
    thin_pll = max(1, n_post // 250)

    cmd = [
        str(rscript_exe),
        str(R_STUDENTT_RUNNER),
        "--train", str(train_csv),
        "--out", str(out_json),
        "--nsim", str(int(n_sim)),
        "--burnin-frac", str(float(burnin_frac)),
        "--trunc", str(int(ts_trunc)),
        "--k0", str(min(int(k0), Y_tr.shape[0], int(ts_trunc))),
        "--seed", str(int(seed)),
        "--thin-pll", str(int(thin_pll)),
        "--sG", str(float(sG)),
        "--df", str(float(df)),
    ]
    if init_kmeans_means:
        cmd.append("--init-kmeans-means")
    test_csv = None
    if Y_te is not None:
        test_csv = work_dir / f"{tag}_test.csv"
        pd.DataFrame(Y_te, columns=cols).to_csv(test_csv, index=False)
        cmd.extend(["--test", str(test_csv)])
    psm_csv = None
    alpha_txt = None
    if return_posterior_draws:
        psm_csv = work_dir / f"{tag}_psm.csv"
        alpha_txt = work_dir / f"{tag}_alpha.txt"
        cmd.extend(["--psm-out", str(psm_csv), "--alpha-draws-out", str(alpha_txt)])

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"R Student-t TS failed (exit {proc.returncode}) for {tag}:\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    with open(out_json, "r", encoding="utf-8") as f:
        res = json.load(f)

    psm = None
    alpha_draws = None
    if return_posterior_draws:
        psm = np.loadtxt(psm_csv, delimiter=",", dtype=float)
        alpha_draws = np.loadtxt(alpha_txt, dtype=float)

    if not keep_files:
        for fp in (train_csv, test_csv, out_json, psm_csv, alpha_txt):
            if fp is not None:
                try:
                    fp.unlink()
                except OSError:
                    pass

    p = Y_tr.shape[1]
    k_plus_mode = int(res["K_plus_mode"])
    mu_mean = np.asarray(res["mu_mean"], dtype=float).reshape(k_plus_mode, p)
    sig_mean = np.asarray(res["sig_mean"], dtype=float).reshape(k_plus_mode, p, p)
    cov_raw = np.asarray(
        [[[_safe_float(v) for v in row] for row in mat] for mat in res["cov_mean"]],
        dtype=float,
    ).reshape(k_plus_mode, p, p)
    eta_raw = np.asarray(res["eta_mean"], dtype=float).reshape(k_plus_mode)
    eta_mean = eta_raw / np.maximum(eta_raw.sum(), 1e-12)
    p_K = np.asarray(res["p_K"], dtype=float)
    p_Kplus = np.asarray(res["p_Kplus"], dtype=float)
    out = dict(
        elapsed_sec=float(res["elapsed_sec"]),
        nu=float(res["nu"]),
        K_mode=int(res["K_mode"]),
        E_K=float(res["E_K"]),
        sd_K=float(res["sd_K"]),
        K_quantiles=pmf_quantiles(p_K),
        p_K=p_K,
        K_plus_mode=k_plus_mode,
        E_K_plus=float(res["E_K_plus"]),
        sd_K_plus=float(res["sd_K_plus"]),
        K_plus_quantiles=pmf_quantiles(p_Kplus),
        p_Kplus=p_Kplus,
        E_alpha=float(res["E_alpha"]),
        sd_alpha=_safe_float(res.get("sd_alpha")),
        ess_K=float(res["ess_K"]),
        ess_K_plus=float(res["ess_K_plus"]),
        mh_accept_rate=float(res["mh_accept_rate"]),
        non_perm_rate=float(res["non_perm_rate"]),
        mu_mean=mu_mean,
        sig_mean=sig_mean,
        cov_mean=cov_raw,
        eta_mean=eta_mean,
        assignments=np.asarray(res["S_mode"], dtype=int),
        pred_log_lik=_safe_float(res.get("pred_log_lik")),
        used_fallback=bool(res.get("used_fallback", False)),
    )
    if return_posterior_draws:
        out["psm"] = psm
        out["alpha_draws"] = alpha_draws
    return out


def run_r_lca_ts(
    Y_int_tr: np.ndarray,
    Y_int_te: Optional[np.ndarray],
    rscript_exe: Path,
    work_dir: Path,
    tag: str,
    n_sim: int,
    burnin_frac: float,
    thin: int,
    ts_trunc: int,
    k0: int,
    seed: int,
    keep_files: bool = False,
    cat_sizes: Sequence[int] = FEAR_CAT_SIZES,
    col_names: Optional[Sequence[str]] = None,
    return_posterior_draws: bool = False,
) -> Dict[str, Any]:
    """Invoke `run_lca_ts_r.R` (telescope::sampleLCA) on 1-indexed categorical data."""
    if not R_LCA_RUNNER.exists():
        raise FileNotFoundError(f"Missing R runner script: {R_LCA_RUNNER}")

    work_dir.mkdir(parents=True, exist_ok=True)
    train_csv = work_dir / f"{tag}_train.csv"
    out_json = work_dir / f"{tag}_result.json"
    cols = list(col_names) if col_names is not None else [f"F{j + 1}" for j in range(Y_int_tr.shape[1])]
    if cat_sizes == FEAR_CAT_SIZES and col_names is None and Y_int_tr.shape[1] == len(FEAR_COL_NAMES):
        cols = FEAR_COL_NAMES
    pd.DataFrame(Y_int_tr, columns=cols).to_csv(train_csv, index=False)

    n_post = max(1, int(n_sim) - int(np.floor(burnin_frac * n_sim)))
    m_stored = max(1, n_post // max(1, int(thin)))
    thin_pll = max(1, m_stored // 250)

    cmd = [
        str(rscript_exe),
        str(R_LCA_RUNNER),
        "--train", str(train_csv),
        "--out", str(out_json),
        "--cat-sizes", ",".join(str(c) for c in cat_sizes),
        "--nsim", str(int(n_sim)),
        "--burnin-frac", str(float(burnin_frac)),
        "--thin", str(int(thin)),
        "--trunc", str(int(ts_trunc)),
        "--k0", str(min(int(k0), Y_int_tr.shape[0], int(ts_trunc))),
        "--seed", str(int(seed)),
        "--thin-pll", str(int(thin_pll)),
    ]
    test_csv = None
    if Y_int_te is not None:
        test_csv = work_dir / f"{tag}_test.csv"
        pd.DataFrame(Y_int_te, columns=cols).to_csv(test_csv, index=False)
        cmd.extend(["--test", str(test_csv)])
    psm_csv = None
    alpha_txt = None
    if return_posterior_draws:
        psm_csv = work_dir / f"{tag}_psm.csv"
        alpha_txt = work_dir / f"{tag}_alpha.txt"
        cmd.extend(["--psm-out", str(psm_csv), "--alpha-draws-out", str(alpha_txt)])

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"R LCA TS failed (exit {proc.returncode}) for {tag}:\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    with open(out_json, "r", encoding="utf-8") as f:
        res = json.load(f)

    psm = None
    alpha_draws = None
    if return_posterior_draws:
        psm = np.loadtxt(psm_csv, delimiter=",", dtype=float)
        alpha_draws = np.loadtxt(alpha_txt, dtype=float)

    if not keep_files:
        for fp in (train_csv, test_csv, out_json, psm_csv, alpha_txt):
            if fp is not None:
                try:
                    fp.unlink()
                except OSError:
                    pass

    k_plus_mode = int(res["K_plus_mode"])
    D = sum(cat_sizes)
    p_K = np.asarray(res["p_K"], dtype=float)
    p_Kplus = np.asarray(res["p_Kplus"], dtype=float)
    pi_mean = np.asarray(res["pi_mean"], dtype=float).reshape(k_plus_mode, D)
    pi_sd = np.asarray(res["pi_sd"], dtype=float).reshape(k_plus_mode, D)
    eta_mean = np.asarray(res["eta_mean"], dtype=float).reshape(k_plus_mode)
    out = dict(
        elapsed_sec=float(res["elapsed_sec"]),
        K_mode=int(res["K_mode"]),
        E_K=float(res["E_K"]),
        sd_K=float(res["sd_K"]),
        K_quantiles=[int(round(res["K_q25"])), int(round(res["K_q50"])), int(round(res["K_q75"]))],
        p_K=p_K,
        K_plus_mode=k_plus_mode,
        E_K_plus=float(res["E_K_plus"]),
        sd_K_plus=float(res["sd_K_plus"]),
        K_plus_quantiles=[
            int(round(res["K_plus_q25"])),
            int(round(res["K_plus_q50"])),
            int(round(res["K_plus_q75"])),
        ],
        p_Kplus=p_Kplus,
        E_alpha=float(res["E_alpha"]),
        sd_alpha=_safe_float(res.get("sd_alpha")),
        ess_K=float(res["ess_K"]),
        ess_K_plus=float(res["ess_K_plus"]),
        mh_accept_rate=float(res["mh_accept_rate"]),
        non_perm_rate=float(res["non_perm_rate"]),
        used_fallback=bool(res.get("used_fallback", False)),
        pi_mean=pi_mean,
        pi_sd=pi_sd,
        eta_mean=eta_mean / np.maximum(eta_mean.sum(), 1e-12),
        assignments=np.asarray(res["S_mode"], dtype=int),
        pred_log_lik=_safe_float(res.get("pred_log_lik")),
    )
    if return_posterior_draws:
        out["psm"] = psm
        out["alpha_draws"] = alpha_draws
    return out


__all__ = [
    "R_GAUSS_RUNNER",
    "R_LCA_RUNNER",
    "R_SCRIPTS_DIR",
    "R_STUDENTT_RUNNER",
    "find_rscript",
    "pmf_quantiles",
    "run_r_gaussian_ts",
    "run_r_lca_ts",
    "run_r_studentt_ts",
    "run_r_ts_once",
]
