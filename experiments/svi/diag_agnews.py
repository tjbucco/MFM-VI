"""AG News Dirichlet-Multinomial SVI diagnostic & benchmark driver."""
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
import scipy.sparse as sp
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

from dynmfm_vi.baselines import DPMixtureSVI_Multinomial, FiniteMixtureSVI_Multinomial
from dynmfm_vi.tied_mfm import TiedMFM_Multinomial
from experiments.common.paths import DATA_DIR, OUTPUTS_DIR
from experiments.svi.run_benchmarks import _eval_kplus, _stratified_subset

METHODS = ("MFM", "DP", "SFM01", "SFM1")


def _load_agnews_csr(vocab: int) -> tuple[sp.csr_matrix, np.ndarray, sp.csr_matrix, np.ndarray]:
    data_path = DATA_DIR / "agnews" / f"agnews_v{int(vocab)}.npz"
    if not data_path.exists():
        raise FileNotFoundError(
            f"Missing {data_path}. Run `python -m experiments.data_prep.prepare_agnews --vocabs {vocab}` first."
        )
    d = np.load(data_path, allow_pickle=False)
    Y_tr = sp.csr_matrix(
        (d["X_tr_data"], d["X_tr_indices"], d["X_tr_indptr"]),
        shape=tuple(d["X_tr_shape"]),
        dtype=np.float64,
    )
    y_tr = np.asarray(d["y_tr"], dtype=np.int32)
    Y_te = sp.csr_matrix(
        (d["X_te_data"], d["X_te_indices"], d["X_te_indptr"]),
        shape=tuple(d["X_te_shape"]),
        dtype=np.float64,
    )
    y_te = np.asarray(d["y_te"], dtype=np.int32)
    d.close()
    return Y_tr, y_tr, Y_te, y_te


def _transform_counts(X_csr: sp.csr_matrix, mode: str) -> sp.csr_matrix:
    """Apply count transformation ('raw', 'log1p_L<L>', or 'norm_L<L>') to a CSR matrix."""
    if mode == "raw":
        return X_csr.astype(np.float64, copy=False)

    if mode.startswith("log1p_L"):
        target_L = float(mode[len("log1p_L"):])
        X_t = X_csr.astype(np.float64, copy=True)
        X_t.data = np.log1p(X_t.data)
    elif mode.startswith("norm_L"):
        target_L = float(mode[len("norm_L"):])
        X_t = X_csr.astype(np.float64, copy=True)
    else:
        raise ValueError(
            f"Unknown transform mode {mode!r}; expected 'raw', 'log1p_L<num>', or 'norm_L<num>'."
        )

    row_sums = np.asarray(X_t.sum(axis=1)).ravel()
    inv = np.where(row_sums > 0.0, target_L / np.maximum(row_sums, 1e-12), 0.0)
    return (sp.diags(inv) @ X_t).tocsr()


def _agnews_one_seed(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "6"

    idx, seed, cfg = args_tuple
    t0 = time.perf_counter()

    Y_tr, y_tr, Y_te, y_te = _load_agnews_csr(cfg["vocab"])
    if cfg["train_size"] > 0 and cfg["train_size"] < Y_tr.shape[0]:
        sub = _stratified_subset(y_tr, cfg["train_size"], seed=42)
        Y_tr = Y_tr[sub].tocsr()
        y_tr = y_tr[sub]

    Y_tr = _transform_counts(Y_tr, cfg["transform"])
    Y_te = _transform_counts(Y_te, cfg["transform"])

    T = cfg["T"]
    K_true = int(len(np.unique(y_tr)))
    a0, b0 = cfg["a0"], cfg["b0"]
    elbo_size = None if (cfg["elbo_size"] <= 0 or cfg["elbo_size"] >= Y_tr.shape[0]) else int(cfg["elbo_size"])

    common = dict(
        a_dir0=float(cfg["a_dir0"]),
        include_log_h=True,
        init=cfg["init"],
        init_size=min(int(cfg["init_size"]), Y_tr.shape[0]),
        random_state=seed,
    )
    fit_kw = dict(
        n_iter=int(cfg["n_iter"]),
        batch_size=int(cfg["batch_size"]),
        tau0=float(cfg["tau0"]),
        kappa0=float(cfg["kappa0"]),
        elbo_every=0,
        elbo_size=elbo_size,
        n_restarts=int(cfg["restarts"]),
        verbose=False,
    )

    builders = {
        "DP": ("DP", lambda: DPMixtureSVI_Multinomial(Y_tr, T=T, s1=a0, s2=b0, **common)),
        "SFM01": ("SFM", lambda: FiniteMixtureSVI_Multinomial(Y_tr, T=T, alpha0=0.01 * T, **common)),
        "SFM1": ("SFM", lambda: FiniteMixtureSVI_Multinomial(Y_tr, T=T, alpha0=1.0 * T, **common)),
        "MFM": ("MFM", lambda: TiedMFM_Multinomial(Y_tr, T=T, a0=a0, b0=b0, sort_atoms=True, **common)),
    }

    out = dict(
        transform=cfg["transform"],
        a_dir0=float(cfg["a_dir0"]),
        train_n=int(Y_tr.shape[0]),
        seed_idx=idx + 1,
        seed=seed,
        K_true=K_true,
    )
    for key, (kind, fn) in builders.items():
        mt0 = time.perf_counter()
        m = fn().fit(**fit_kw)
        dt = time.perf_counter() - mt0
        kp, km = _eval_kplus(m, kind, Y_te)
        z = m.assign(Y_te)
        out[f"{key}_Kplus"] = float(kp)
        out[f"{key}_mode"] = int(km)
        out[f"{key}_exact"] = int(int(round(kp)) == K_true)
        out[f"{key}_ARI"] = float(adjusted_rand_score(y_te, z))
        out[f"{key}_AMI"] = float(adjusted_mutual_info_score(y_te, z))
        out[f"{key}_NMI"] = float(normalized_mutual_info_score(y_te, z))
        out[f"{key}_PLL"] = float(m.predictive_log_lik(Y_te))
        out[f"{key}_time"] = float(dt)
        del m
        gc.collect()

    out["time_s"] = time.perf_counter() - t0
    return out


def _summarize_condition(transform: str, a_dir0: float, rows: list[dict]) -> dict:
    df = pd.DataFrame(rows)
    rec = dict(
        transform=transform,
        a_dir0=float(a_dir0),
        train_n=int(df["train_n"].iloc[0]),
        K_true=int(df["K_true"].iloc[0]),
        n_seeds=len(df),
    )
    for m in METHODS:
        kp = df[f"{m}_Kplus"].to_numpy(float)
        ari = df[f"{m}_ARI"].to_numpy(float)
        ami = df[f"{m}_AMI"].to_numpy(float)
        nmi = df[f"{m}_NMI"].to_numpy(float)
        ex = df[f"{m}_exact"].to_numpy(float)
        tm = df[f"{m}_time"].to_numpy(float)
        rec[f"{m}_Kplus"] = float(np.mean(kp))
        rec[f"{m}_Kplus_sd"] = float(np.std(kp))
        rec[f"{m}_ARI"] = float(np.mean(ari))
        rec[f"{m}_ARI_sd"] = float(np.std(ari))
        rec[f"{m}_AMI"] = float(np.mean(ami))
        rec[f"{m}_NMI"] = float(np.mean(nmi))
        rec[f"{m}_exact"] = float(np.mean(ex))
        rec[f"{m}_time"] = float(np.mean(tm))
    return rec


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vocab", type=int, default=5000)
    ap.add_argument("--transforms", nargs="+", default=["raw", "log1p_L30"])
    ap.add_argument("--a-dir0", nargs="+", type=float, default=[0.1, 0.5, 1.0])
    ap.add_argument("--train-size", type=int, default=0,
                    help="if > 0, stratified train subsample size for fast diagnostics (0 = full 120k)")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--T", type=int, default=30)
    ap.add_argument("--n-iter", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--restarts", type=int, default=8)
    ap.add_argument("--init-size", type=int, default=4000)
    ap.add_argument("--elbo-size", type=int, default=10000)
    ap.add_argument("--out-dir", default=str(OUTPUTS_DIR / "svi_benchmarks" / "agnews_diag"))
    return ap.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Validate dataset exists before spawning workers
    Y_tr_chk, y_tr_chk, Y_te_chk, _ = _load_agnews_csr(args.vocab)
    n_tr_eff = args.train_size if (args.train_size > 0 and args.train_size < Y_tr_chk.shape[0]) else Y_tr_chk.shape[0]
    print(
        f"[AG News] V={args.vocab}, train={n_tr_eff}/{Y_tr_chk.shape[0]}, test={Y_te_chk.shape[0]}, "
        f"K_true={len(np.unique(y_tr_chk))}, seeds={args.seeds}, workers={args.workers}",
        flush=True,
    )
    del Y_tr_chk, y_tr_chk, Y_te_chk
    gc.collect()

    seeds = list(range(42, 42 + int(args.seeds)))
    all_rows = []
    summary_rows = []

    for transform in args.transforms:
        for a_dir0 in args.a_dir0:
            cfg = dict(
                vocab=int(args.vocab),
                transform=transform,
                a_dir0=float(a_dir0),
                train_size=int(args.train_size),
                T=int(args.T),
                a0=1.0,
                b0=0.3,
                init="multiscale_random",
                init_size=int(args.init_size),
                restarts=int(args.restarts),
                n_iter=int(args.n_iter),
                batch_size=int(args.batch_size),
                elbo_size=int(args.elbo_size),
                tau0=2.0,
                kappa0=0.55,
            )
            tasks = [(i, s, cfg) for i, s in enumerate(seeds)]
            cond_rows = []
            print(f"[AG News] transform={transform}, a_dir0={a_dir0:g}...", flush=True)
            with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
                for fut in as_completed([ex.submit(_agnews_one_seed, t) for t in tasks]):
                    row = fut.result()
                    cond_rows.append(row)
                    print(
                        f"  seed {row['seed_idx']}/{len(seeds)} ({row['time_s']:.0f}s): "
                        f"MFM K+={row['MFM_Kplus']:.2f} ARI={row['MFM_ARI']:.3f} AMI={row['MFM_AMI']:.3f} | "
                        f"DP K+={row['DP_Kplus']:.2f} ARI={row['DP_ARI']:.3f} | "
                        f"SFM01 K+={row['SFM01_Kplus']:.2f} ARI={row['SFM01_ARI']:.3f} | "
                        f"SFM1 K+={row['SFM1_Kplus']:.2f} ARI={row['SFM1_ARI']:.3f}",
                        flush=True,
                    )
            cond_rows.sort(key=lambda r: r["seed_idx"])
            all_rows.extend(cond_rows)
            summary_rows.append(_summarize_condition(transform, a_dir0, cond_rows))

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(out_dir / "summary.csv", index=False, float_format="%.6f")
    (out_dir / "results.json").write_text(
        json.dumps(dict(summary=summary_rows, rows=all_rows), indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 116)
    print("AG NEWS MULTINOMIAL DIAGNOSTIC SUMMARY (K_true = 4)")
    print("=" * 116)
    for _, r in df_sum.iterrows():
        print(
            f"{r['transform']:<12} a_dir0={r['a_dir0']:<5g} | "
            f"MFM {r['MFM_Kplus']:5.2f}±{r['MFM_Kplus_sd']:.2f} ARI={r['MFM_ARI']:.3f} AMI={r['MFM_AMI']:.3f} | "
            f"DP {r['DP_Kplus']:5.2f} ARI={r['DP_ARI']:.3f} | "
            f"SFM01 {r['SFM01_Kplus']:5.2f} ARI={r['SFM01_ARI']:.3f} | "
            f"SFM1 {r['SFM1_Kplus']:5.2f} ARI={r['SFM1_ARI']:.3f}"
        )
    print(f"\nSaved summary: {(out_dir / 'summary.csv').resolve()}")
    print(f"Saved results: {(out_dir / 'results.json').resolve()}")


if __name__ == "__main__":
    main()
