"""Fast 3-seed diagnostic pilot for Zhengmix8eq Dirichlet-Multinomial SVI."""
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
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

from dynmfm_vi.baselines import DPMixtureSVI_Multinomial, FiniteMixtureSVI_Multinomial
from dynmfm_vi.tied_mfm import TiedMFM_Multinomial
from experiments.common.paths import OUTPUTS_DIR
from experiments.data_prep.prepare_zhengmix8eq import prepare_zhengmix8eq_split
from experiments.svi.run_benchmarks import _eval_kplus

METHODS = ("MFM", "DP", "SFM01", "SFM1")


def _pilot_one_task(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "6"

    idx, seed, cfg = args_tuple
    t0 = time.perf_counter()

    X_tr, y_tr, X_te, y_te = prepare_zhengmix8eq_split(
        V=cfg["V"], seed=seed, count_mode=cfg["count_mode"]
    )
    T = cfg["T"]
    K_true = int(len(np.unique(y_tr)))
    a0, b0 = cfg["a0"], cfg["b0"]

    common = dict(
        a_dir0=float(cfg["a_dir0"]),
        include_log_h=True,
        init=cfg["init"],
        init_size=min(int(cfg["init_size"]), X_tr.shape[0]),
        random_state=seed,
    )
    fit_kw = dict(
        n_iter=int(cfg["n_iter"]),
        batch_size=int(cfg["batch_size"]),
        tau0=float(cfg["tau0"]),
        kappa0=float(cfg["kappa0"]),
        elbo_every=0,
        elbo_size=cfg["elbo_size"],
        n_restarts=int(cfg["restarts"]),
        verbose=False,
    )

    builders = {
        "DP": ("DP", lambda: DPMixtureSVI_Multinomial(X_tr, T=T, s1=a0, s2=b0, **common)),
        "SFM01": ("SFM", lambda: FiniteMixtureSVI_Multinomial(X_tr, T=T, alpha0=0.01 * T, **common)),
        "SFM1": ("SFM", lambda: FiniteMixtureSVI_Multinomial(X_tr, T=T, alpha0=1.0 * T, **common)),
        "MFM": ("MFM", lambda: TiedMFM_Multinomial(X_tr, T=T, a0=a0, b0=b0, sort_atoms=True, **common)),
    }

    out = dict(
        V=int(cfg["V"]),
        count_mode=cfg["count_mode"],
        a_dir0=float(cfg["a_dir0"]),
        seed_idx=idx + 1,
        seed=int(seed),
        K_true=K_true,
    )
    for key, (kind, fn) in builders.items():
        mt0 = time.perf_counter()
        m = fn().fit(**fit_kw)
        dt = time.perf_counter() - mt0
        kp, km = _eval_kplus(m, kind, X_te)
        z = m.assign(X_te)
        out[f"{key}_Kplus"] = float(kp)
        out[f"{key}_mode"] = int(km)
        out[f"{key}_ARI"] = float(adjusted_rand_score(y_te, z))
        out[f"{key}_AMI"] = float(adjusted_mutual_info_score(y_te, z))
        out[f"{key}_NMI"] = float(normalized_mutual_info_score(y_te, z))
        out[f"{key}_PLL"] = float(m.predictive_log_lik(X_te))
        out[f"{key}_time"] = float(dt)
        del m
        gc.collect()

    out["time_s"] = time.perf_counter() - t0
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out-dir", default=str(OUTPUTS_DIR / "svi_benchmarks" / "zhengmix8eq_pilot"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = [42, 43, 44]
    grid = []
    for V in (1000, 2000):
        for count_mode in ("raw", "median_norm"):
            for a_dir0 in (0.1, 0.2, 1.0):
                cfg = dict(
                    V=V,
                    count_mode=count_mode,
                    a_dir0=a_dir0,
                    T=25,
                    a0=1.0,
                    b0=0.3,
                    init="multiscale_random",
                    init_size=2000,
                    restarts=8,
                    n_iter=400,
                    batch_size=256,
                    tau0=2.0,
                    kappa0=0.55,
                    elbo_size=None,
                )
                for idx, s in enumerate(seeds):
                    grid.append((idx, s, cfg))

    print(f"Running Zhengmix8eq pilot: {len(grid)} tasks across {args.workers} workers...", flush=True)
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
        for fut in as_completed([ex.submit(_pilot_one_task, t) for t in grid]):
            r = fut.result()
            rows.append(r)
            print(
                f"  V={r['V']} {r['count_mode']:<11} a={r['a_dir0']:<4g} seed={r['seed']} ({r['time_s']:.1f}s) | "
                f"MFM K+={r['MFM_Kplus']:.2f}(mode={r['MFM_mode']}) ARI={r['MFM_ARI']:.3f} | "
                f"DP K+={r['DP_Kplus']:.2f} ARI={r['DP_ARI']:.3f} | "
                f"SFM01 K+={r['SFM01_Kplus']:.2f} ARI={r['SFM01_ARI']:.3f}",
                flush=True,
            )

    rows.sort(key=lambda r: (r["V"], r["count_mode"], r["a_dir0"], r["seed"]))
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "pilot_seeds.csv", index=False, float_format="%.6f")

    summary_rows = []
    for (V, cm, ad), g in df.groupby(["V", "count_mode", "a_dir0"], sort=True):
        rec = dict(V=int(V), count_mode=cm, a_dir0=float(ad), K_true=8)
        for m in METHODS:
            kp = g[f"{m}_Kplus"].to_numpy(float)
            km = g[f"{m}_mode"].to_numpy(float)
            ari = g[f"{m}_ARI"].to_numpy(float)
            ami = g[f"{m}_AMI"].to_numpy(float)
            nmi = g[f"{m}_NMI"].to_numpy(float)
            pll = g[f"{m}_PLL"].to_numpy(float)
            tm = g[f"{m}_time"].to_numpy(float)
            rec[f"{m}_Kplus_mean"] = float(kp.mean())
            rec[f"{m}_Kplus_sd"] = float(kp.std())
            rec[f"{m}_MAE"] = float(np.mean(np.abs(kp - 8.0)))
            rec[f"{m}_mode_mean"] = float(km.mean())
            rec[f"{m}_mode_sd"] = float(km.std())
            rec[f"{m}_ARI_mean"] = float(ari.mean())
            rec[f"{m}_ARI_sd"] = float(ari.std())
            rec[f"{m}_AMI_mean"] = float(ami.mean())
            rec[f"{m}_AMI_sd"] = float(ami.std())
            rec[f"{m}_NMI_mean"] = float(nmi.mean())
            rec[f"{m}_NMI_sd"] = float(nmi.std())
            rec[f"{m}_PLL_mean"] = float(pll.mean())
            rec[f"{m}_PLL_sd"] = float(pll.std())
            rec[f"{m}_time_mean"] = float(tm.mean())
            rec[f"{m}_time_sd"] = float(tm.std())
        summary_rows.append(rec)

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(out_dir / "pilot_summary.csv", index=False, float_format="%.6f")
    (out_dir / "pilot_results.json").write_text(
        json.dumps(dict(rows=rows, summary=summary_rows), indent=2),
        encoding="utf-8",
    )

    print(f"\nPilot completed in {time.perf_counter() - t0:.1f}s")
    print("=" * 128)
    print("ZHENGMIX8EQ 3-SEED PILOT SUMMARY (K_true = 8)")
    print("=" * 128)
    for r in summary_rows:
        print(f"\n--- V={r['V']}, count_mode={r['count_mode']}, a_dir0={r['a_dir0']} ---")
        for m in METHODS:
            print(
                f"  {m:<5} | K+={r[f'{m}_Kplus_mean']:5.2f}+-{r[f'{m}_Kplus_sd']:.2f} "
                f"(MAE={r[f'{m}_MAE']:.2f}, mode={r[f'{m}_mode_mean']:4.1f}+-{r[f'{m}_mode_sd']:.1f}) | "
                f"ARI={r[f'{m}_ARI_mean']:.3f}+-{r[f'{m}_ARI_sd']:.3f} | "
                f"AMI={r[f'{m}_AMI_mean']:.3f}+-{r[f'{m}_AMI_sd']:.3f} | "
                f"NMI={r[f'{m}_NMI_mean']:.3f}+-{r[f'{m}_NMI_sd']:.3f} | "
                f"PLL={r[f'{m}_PLL_mean']:8.1f}+-{r[f'{m}_PLL_sd']:.1f} | "
                f"t={r[f'{m}_time_mean']:.1f}+-{r[f'{m}_time_sd']:.1f}s"
            )


if __name__ == "__main__":
    main()
