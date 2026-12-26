#!/usr/bin/env python
"""Compute exact 10-seed Pendigits held-out PLL (and full metrics) without overwriting outputs/."""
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

from experiments.svi.run_benchmarks import _pendigits_one_seed

OUT_DIR = Path(__file__).resolve().parent / "pendigits_pll"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = dict(
        T=35,
        K_true=10,
        a0=1.0,
        b0=0.3,
        sF=20.0,
        pca=10,
        held=150,
        init="random",
        n_iter=300,
        batch_size=256,
        tau0=2.0,
        kappa0=0.55,
        elbo_every=0,
        elbo_size=None,
        restarts=20,
        mfm_mode="both",
        run_baselines=True,
        run_fmelbo=True,
        qk_warmup=3,
    )

    t0 = time.perf_counter()
    tasks = [(i, i, cfg) for i in range(args.n_seeds)]
    rows = []
    with ProcessPoolExecutor(max_workers=min(args.workers, args.n_seeds)) as ex:
        futs = [ex.submit(_pendigits_one_seed, t) for t in tasks]
        for done, fut in enumerate(as_completed(futs), 1):
            out, _, _ = fut.result()
            rows.append(out)
            print(
                f"  [Pendigits {done}/{args.n_seeds}] seed={out['seed']} "
                f"MFM_u PLL={out['MFM_untied_PLL']:.4f} MFM_t PLL={out['MFM_tied_PLL']:.4f} "
                f"DP PLL={out['DP_PLL']:.4f} FM-Dyn PLL={out['FMELBO_PLL']:.4f}",
                flush=True,
            )

    rows.sort(key=lambda r: r["seed"])
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "raw_rows.csv", index=False, float_format="%.6f")

    methods = ["MFM_untied", "MFM_tied", "DP", "SFM01", "SFM1", "FMELBO"]
    summary = []
    for m in methods:
        summary.append(
            dict(
                method=m,
                E_K_plus=float(df[f"{m}_Kplus"].mean()),
                E_K_plus_sd=float(df[f"{m}_Kplus"].std(ddof=0)),
                MAE=float((df[f"{m}_Kplus"] - 10.0).abs().mean()),
                ARI=float(df[f"{m}_ARI"].mean()),
                ARI_sd=float(df[f"{m}_ARI"].std(ddof=0)),
                AMI=float(df[f"{m}_AMI"].mean()),
                PLL=float(df[f"{m}_PLL"].mean()),
                PLL_sd=float(df[f"{m}_PLL"].std(ddof=0)),
                time_s=float(df[f"{m}_time"].mean()),
            )
        )
    df_sum = pd.DataFrame(summary)
    df_sum.to_csv(OUT_DIR / "summary.csv", index=False, float_format="%.6f")
    (OUT_DIR / "results.json").write_text(
        json.dumps(dict(summary=summary, rows=rows, total_wall_s=time.perf_counter() - t0), indent=2),
        encoding="utf-8",
    )
    print("\n--- Pendigits 10-Seed PLL Summary ---")
    print(df_sum.to_string(index=False))
    print(f"Saved to {OUT_DIR} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
