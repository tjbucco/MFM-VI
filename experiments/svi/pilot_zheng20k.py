"""3-seed diagnostic pilot for balanced N=20,000 Zheng FACS PBMC pool (zheng20k)."""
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
from experiments.data_prep.prepare_zheng20k import prepare_zheng20k_split
from experiments.svi.run_benchmarks import _eval_kplus

METHODS = ("MFM", "DP", "SFM01", "SFM1")


def _pilot_one_seed(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "6"

    idx, seed, cfg = args_tuple
    t0 = time.perf_counter()

    X_tr, y_tr, X_te, y_te = prepare_zheng20k_split(
        V=int(cfg["V"]), seed=int(seed), count_mode=cfg["count_mode"]
    )
    T = int(cfg["T"])
    K_true = int(len(np.unique(y_tr)))
    a0, b0 = float(cfg["a0"]), float(cfg["b0"])

    common = dict(
        a_dir0=float(cfg["a_dir0"]),
        include_log_h=True,
        init=cfg["init"],
        init_size=min(int(cfg["init_size"]), X_tr.shape[0]),
        random_state=int(seed),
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
        n_train=int(X_tr.shape[0]),
        n_test=int(X_te.shape[0]),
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
        out[f"{key}_MAE"] = float(abs(kp - K_true))
        out[f"{key}_mode"] = int(km)
        out[f"{key}_exact"] = int(int(round(kp)) == K_true)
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
    ap.add_argument("--V-list", nargs="+", type=int, default=[1000])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out-dir", default=str(OUTPUTS_DIR / "svi_benchmarks" / "zheng20k_pilot"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = list(range(42, 42 + int(args.seeds)))
    eff_workers = min(int(args.workers), len(seeds))

    all_rows = []
    summary_rows = []
    t_start = time.perf_counter()

    for V in args.V_list:
        cfg = dict(
            V=int(V),
            count_mode="median_norm",
            a_dir0=0.1,
            T=25,
            a0=1.0,
            b0=0.3,
            init="multiscale_random",
            init_size=4000,
            restarts=8,
            n_iter=400,
            batch_size=512,
            tau0=2.0,
            kappa0=0.55,
            elbo_size=None,
        )
        tasks = [(i, s, cfg) for i, s in enumerate(seeds)]
        cond_rows = []
        print(
            f"[Zheng-20k pilot] V={V}, count_mode=median_norm, a_dir0=0.1, "
            f"seeds={len(seeds)}, workers={eff_workers}...",
            flush=True,
        )
        with ProcessPoolExecutor(max_workers=eff_workers) as ex:
            for fut in as_completed([ex.submit(_pilot_one_seed, t) for t in tasks]):
                r = fut.result()
                cond_rows.append(r)
                print(
                    f"  seed {r['seed_idx']}/{len(seeds)} ({r['time_s']:.1f}s) | "
                    f"MFM K+={r['MFM_Kplus']:.2f}(qK={r['MFM_mode']}) ARI={r['MFM_ARI']:.3f} | "
                    f"DP K+={r['DP_Kplus']:.2f} ARI={r['DP_ARI']:.3f} | "
                    f"SFM01 K+={r['SFM01_Kplus']:.2f} ARI={r['SFM01_ARI']:.3f} | "
                    f"SFM1 K+={r['SFM1_Kplus']:.2f} ARI={r['SFM1_ARI']:.3f}",
                    flush=True,
                )
        cond_rows.sort(key=lambda r: r["seed_idx"])
        all_rows.extend(cond_rows)

        df_c = pd.DataFrame(cond_rows)
        rec = dict(
            V=int(V),
            count_mode="median_norm",
            a_dir0=0.1,
            K_true=8,
            n_train=int(cond_rows[0]["n_train"]),
            n_test=int(cond_rows[0]["n_test"]),
            n_seeds=len(cond_rows),
        )
        for m in METHODS:
            kp = df_c[f"{m}_Kplus"].to_numpy(float)
            mae = df_c[f"{m}_MAE"].to_numpy(float)
            km = df_c[f"{m}_mode"].to_numpy(float)
            ari = df_c[f"{m}_ARI"].to_numpy(float)
            ami = df_c[f"{m}_AMI"].to_numpy(float)
            nmi = df_c[f"{m}_NMI"].to_numpy(float)
            pll = df_c[f"{m}_PLL"].to_numpy(float)
            ex_v = df_c[f"{m}_exact"].to_numpy(float)
            tm = df_c[f"{m}_time"].to_numpy(float)
            rec[f"{m}_Kplus"] = float(kp.mean())
            rec[f"{m}_Kplus_sd"] = float(kp.std())
            rec[f"{m}_MAE"] = float(mae.mean())
            rec[f"{m}_mode"] = float(km.mean())
            rec[f"{m}_exact"] = float(ex_v.mean())
            rec[f"{m}_ARI"] = float(ari.mean())
            rec[f"{m}_ARI_sd"] = float(ari.std())
            rec[f"{m}_AMI"] = float(ami.mean())
            rec[f"{m}_NMI"] = float(nmi.mean())
            rec[f"{m}_PLL"] = float(pll.mean())
            rec[f"{m}_time"] = float(tm.mean())
        summary_rows.append(rec)

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(out_dir / "summary.csv", index=False, float_format="%.6f")
    (out_dir / "results.json").write_text(
        json.dumps(dict(summary=summary_rows, rows=all_rows, elapsed_s=time.perf_counter() - t_start), indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 116)
    print(f"ZHENG-20K 3-SEED PILOT SUMMARY (K_true = 8, elapsed={time.perf_counter() - t_start:.1f}s)")
    print("=" * 116)
    for r in summary_rows:
        print(f"--- V={r['V']}, N_tr={r['n_train']}, N_te={r['n_test']} ---")
        for m in METHODS:
            print(
                f"  {m:<5} | E[K+]={r[f'{m}_Kplus']:5.2f}±{r[f'{m}_Kplus_sd']:.2f} "
                f"(MAE={r[f'{m}_MAE']:.2f}) | ARI={r[f'{m}_ARI']:.3f}±{r[f'{m}_ARI_sd']:.3f} | "
                f"AMI={r[f'{m}_AMI']:.3f} | PLL={r[f'{m}_PLL']:8.1f} | t={r[f'{m}_time']:.1f}s"
            )
    print(f"\nSaved summary: {(out_dir / 'summary.csv').resolve()}")
    print(f"Saved results: {(out_dir / 'results.json').resolve()}")


if __name__ == "__main__":
    main()
