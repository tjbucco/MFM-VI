#!/usr/bin/env python
"""Phase 3.3 (Weakness 3): ELBO-gated and unified atom reordering diagnostic.

Compares:
  - Current defaults: MFM (sort_until=5, ungated), sMFM (sort_until=25, ungated)
  - Unified sort_until=10 (ungated)
  - Unified sort_until=10 (elbo_gated_sort=True)
    * For sMFM-CAVI, tests both a_update='approx' and a_update='monotonic'.

Monitors ALL iterations i = 1..max_iter across ALL restarts on CAVI benchmarks
(Hetero8 10 trials, Soil 10 trials), and runs Pendigits SVI (5 seeds, 20 restarts x 300 iters).

Outputs saved to experiments/diagnostics/elbo_gated_sorting/.
"""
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
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from dynmfm_vi.mfm import CAVI_MFM_GaussianIndep, CAVI_MFM_StudentTIndep, SVI_MFM_GaussianIndep
from dynmfm_vi.tied_mfm import (
    CAVI_TiedMFM_GaussianIndep,
    CAVI_TiedMFM_StudentTIndep,
    TiedMFM_GaussianIndep,
)
from experiments.common import build_indep_G0, generate_hetero8, kplus, load_pendigits, load_soil_split
from experiments.svi.run_benchmarks import _indep_G0

OUT_DIR = Path(__file__).resolve().parent / "elbo_gated_sorting"
MFM_PRIOR = dict(a0=1.0, b0=0.3, alpha_lambda_prior=1.0, alpha_pi_prior=4.0, beta_pi_prior=3.0)


def _fit_cavi_tracked(builder, n_restarts, max_iter, tol, sort_until, gated, a_update, is_tied, base_seed):
    t0 = time.perf_counter()
    best_L = -np.inf
    best_model = None
    total_steps = 0
    neg_1e8 = 0
    neg_1e6 = 0
    neg_1e3 = 0
    worst_drop = 0.0
    sort_proposals = 0
    sort_accepts = 0

    for r in range(n_restarts):
        seed_r = base_seed + 1000 * r
        m = builder(seed_r)
        fit_kw = dict(
            max_iter=max_iter,
            tol=tol,
            tol_mode="abs",
            elbo_every=1,
            n_restarts=1,
            qk_warmup=0,
            sort_until=sort_until,
            elbo_gated_sort=gated,
            verbose=False,
        )
        if is_tied:
            fit_kw["a_update"] = a_update
        m.fit(**fit_kw)
        hist = m.elbo_history
        for j in range(1, len(hist)):
            diff = float(hist[j][1] - hist[j - 1][1])
            total_steps += 1
            if diff < -1e-8:
                neg_1e8 += 1
            if diff < -1e-6:
                neg_1e6 += 1
            if diff < -1e-3:
                neg_1e3 += 1
            if diff < worst_drop:
                worst_drop = diff
        sort_proposals += int(getattr(m, "_sort_proposals", 0))
        sort_accepts += int(getattr(m, "_sort_accepts", 0))
        Lf = float(hist[-1][1])
        if best_model is None or Lf > best_L:
            best_L = Lf
            best_model = m
        else:
            del m

    return best_model, dict(
        elapsed_sec=float(time.perf_counter() - t0),
        final_ELBO=float(best_L),
        total_steps=int(total_steps),
        neg_1e8=int(neg_1e8),
        neg_1e6=int(neg_1e6),
        neg_1e3=int(neg_1e3),
        worst_drop=float(worst_drop),
        sort_proposals=int(sort_proposals),
        sort_accepts=int(sort_accepts),
    )


def run_self_test() -> None:
    Y, _, _, _, _ = generate_hetero8(N=200, p=4, spacing=5.5, seed=12345)
    G0 = build_indep_G0(Y, 20.0)
    # 1. MFM-CAVI with elbo_gated_sort=True, sort_until=10
    _, st_m = _fit_cavi_tracked(
        lambda s: CAVI_MFM_GaussianIndep(
            Y, T=20, G0=G0, use_hyperprior=True, n_inner=1, init="kmeans",
            keep_r_tol=0.0, sort_atoms=True, random_state=s, **MFM_PRIOR
        ),
        n_restarts=3, max_iter=80, tol=1e-6, sort_until=10, gated=True,
        a_update="approx", is_tied=False, base_seed=42,
    )
    assert st_m["neg_1e8"] == 0, f"MFM-CAVI gated had negative steps: {st_m}"
    # 2. sMFM-CAVI with elbo_gated_sort=True, a_update='monotonic', sort_until=10
    _, st_s = _fit_cavi_tracked(
        lambda s: CAVI_TiedMFM_GaussianIndep(
            Y, T=20, G0=G0, use_hyperprior=True, n_inner=1, init="kmeans",
            sort_atoms=True, random_state=s, **MFM_PRIOR
        ),
        n_restarts=3, max_iter=80, tol=1e-6, sort_until=10, gated=True,
        a_update="monotonic", is_tied=True, base_seed=42,
    )
    assert st_s["neg_1e8"] == 0, f"sMFM-CAVI monotonic+gated had negative steps: {st_s}"
    print(
        f"  [Self-test] MFM-CAVI(su=10,gated): {st_m['total_steps']} steps, neg={st_m['neg_1e8']}, "
        f"worst={st_m['worst_drop']:+.3e}, acc={st_m['sort_accepts']}/{st_m['sort_proposals']}"
    )
    print(
        f"  [Self-test] sMFM-CAVI(su=10,gated,mono): {st_s['total_steps']} steps, neg={st_s['neg_1e8']}, "
        f"worst={st_s['worst_drop']:+.3e}, acc={st_s['sort_accepts']}/{st_s['sort_proposals']}"
    )


def _cavi_worker(args_tuple):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    bname, tr = args_tuple
    inf_seed = 42 + tr

    if bname == "Hetero8":
        Y, z_true, _, _, _ = generate_hetero8(N=500, p=4, spacing=5.5, seed=12345 + 100 * tr)
        G0 = build_indep_G0(Y, 20.0)
        T, K_true, n_restarts, max_iter, tol = 25, 8, 5, 500, 1e-6
        b_mfm = lambda s: CAVI_MFM_GaussianIndep(
            Y, T=T, G0=G0, use_hyperprior=True, n_inner=1, init="kmeans",
            keep_r_tol=0.0, sort_atoms=True, random_state=s, **MFM_PRIOR
        )
        b_smfm = lambda s: CAVI_TiedMFM_GaussianIndep(
            Y, T=T, G0=G0, use_hyperprior=True, n_inner=1, init="kmeans",
            sort_atoms=True, random_state=s, **MFM_PRIOR
        )
    elif bname == "Soil":
        Y, z_true, _, _ = load_soil_split("std")
        G0 = build_indep_G0(Y, 6.0)
        T, K_true, n_restarts, max_iter, tol = 20, 6, 15, 400, 1e-5
        b_mfm = lambda s: CAVI_MFM_StudentTIndep(
            Y, T=T, G0=G0, use_hyperprior=True, n_inner=1, df=6.0, init="random",
            keep_r_tol=0.0, sort_atoms=True, random_state=s, **MFM_PRIOR
        )
        b_smfm = lambda s: CAVI_TiedMFM_StudentTIndep(
            Y, T=T, G0=G0, use_hyperprior=True, n_inner=1, df=6.0, init="random",
            sort_atoms=True, random_state=s, **MFM_PRIOR
        )
    else:
        raise ValueError(bname)

    configs = [
        ("MFM-CAVI", "default_su5_ungated", b_mfm, 5, False, "approx", False),
        ("MFM-CAVI", "unified_su10_ungated", b_mfm, 10, False, "approx", False),
        ("MFM-CAVI", "unified_su10_gated", b_mfm, 10, True, "approx", False),
        ("sMFM-CAVI", "default_su25_ungated", b_smfm, 25, False, "approx", True),
        ("sMFM-CAVI", "unified_su10_ungated", b_smfm, 10, False, "approx", True),
        ("sMFM-CAVI", "unified_su10_gated_approx", b_smfm, 10, True, "approx", True),
        ("sMFM-CAVI", "unified_su10_gated_mono", b_smfm, 10, True, "monotonic", True),
    ]
    rows = []
    for method, cfg_name, builder, su, gated, a_upd, is_tied in configs:
        m, st = _fit_cavi_tracked(builder, n_restarts, max_iter, tol, su, gated, a_upd, is_tied, inf_seed)
        ps = m.posterior_summaries(n_samples=2000, seed=inf_seed)
        z_hat = np.asarray(ps["assignments"], dtype=int)
        ekp = float(ps["E_K_plus"])
        rows.append(
            dict(
                benchmark=bname,
                trial=tr + 1,
                seed=inf_seed,
                method=method,
                config=cfg_name,
                sort_until=su,
                gated=int(gated),
                a_update=a_upd,
                K_true=K_true,
                E_K_plus=ekp,
                MAE=float(abs(ekp - K_true)),
                exact=int(int(ps["K_plus_mode"]) == K_true),
                ARI=float(adjusted_rand_score(z_true, z_hat)),
                AMI=float(adjusted_mutual_info_score(z_true, z_hat)),
                ELBO=float(st["final_ELBO"]),
                total_steps=st["total_steps"],
                neg_1e8=st["neg_1e8"],
                neg_1e6=st["neg_1e6"],
                neg_1e3=st["neg_1e3"],
                worst_drop=st["worst_drop"],
                sort_proposals=st["sort_proposals"],
                sort_accepts=st["sort_accepts"],
                time_s=st["elapsed_sec"],
            )
        )
        del m
        gc.collect()
    return rows


def _pendigits_worker(seed: int):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    X_all, y_all = load_pendigits(None)
    rng = np.random.default_rng(seed)
    held_idx = np.concatenate([rng.permutation(np.where(y_all == c)[0])[:150] for c in range(10)])
    mask = np.ones(len(y_all), bool)
    mask[held_idx] = False
    Y_tr, Y_te, y_te = X_all[mask], X_all[held_idx], y_all[held_idx]
    mu = Y_tr.mean(axis=0)
    sd = np.where(Y_tr.std(axis=0) > 0, Y_tr.std(axis=0), 1.0)
    Y_tr = (Y_tr - mu) / sd
    Y_te = (Y_te - mu) / sd
    pca = PCA(n_components=10, random_state=seed)
    Y_tr = pca.fit_transform(Y_tr)
    Y_te = pca.transform(Y_te)
    G0 = _indep_G0(Y_tr, 20.0)
    T, K_true = 35, 10
    common = dict(T=T, G0=G0, use_hyperprior=True, init="random", init_size=None, sort_atoms=True, random_state=seed, **MFM_PRIOR)
    fit_kw = dict(n_iter=300, batch_size=256, tau0=2.0, kappa0=0.55, elbo_every=0, elbo_size=None, n_restarts=20, qk_warmup=3, verbose=False)

    configs = [
        ("MFM-SVI", "default_su5_ungated", SVI_MFM_GaussianIndep, 5, False),
        ("MFM-SVI", "unified_su10_ungated", SVI_MFM_GaussianIndep, 10, False),
        ("MFM-SVI", "unified_su10_gated", SVI_MFM_GaussianIndep, 10, True),
        ("sMFM-SVI", "default_su25_ungated", TiedMFM_GaussianIndep, 25, False),
        ("sMFM-SVI", "unified_su10_ungated", TiedMFM_GaussianIndep, 10, False),
        ("sMFM-SVI", "unified_su10_gated", TiedMFM_GaussianIndep, 10, True),
    ]
    rows = []
    for method, cfg_name, cls, su, gated in configs:
        t0 = time.perf_counter()
        m = cls(Y_tr, **common).fit(**fit_kw, sort_until=su, elbo_gated_sort=gated)
        dt = time.perf_counter() - t0
        ekp, _ = kplus(m, "MFM", Y_te)
        z_te = m.assign(Y_te)
        elbo_val = float(m.compute_elbo(None)[0])
        rows.append(
            dict(
                benchmark="Pendigits",
                trial=seed + 1,
                seed=seed,
                method=method,
                config=cfg_name,
                sort_until=su,
                gated=int(gated),
                a_update="approx",
                K_true=K_true,
                E_K_plus=float(ekp),
                MAE=float(abs(ekp - K_true)),
                exact=int(round(ekp) == K_true),
                ARI=float(adjusted_rand_score(y_te, z_te)),
                AMI=float(adjusted_mutual_info_score(y_te, z_te)),
                ELBO=elbo_val,
                total_steps=0,
                neg_1e8=0,
                neg_1e6=0,
                neg_1e3=0,
                worst_drop=0.0,
                sort_proposals=int(getattr(m, "_sort_proposals", 0)),
                sort_accepts=int(getattr(m, "_sort_accepts", 0)),
                time_s=float(dt),
            )
        )
        del m
        gc.collect()
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmarks", nargs="+", choices=["Hetero8", "Soil", "Pendigits"],
                    default=["Hetero8", "Soil", "Pendigits"])
    ap.add_argument("--cavi-trials", type=int, default=10)
    ap.add_argument("--svi-seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--skip-selftest", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    if not args.skip_selftest:
        print("[ELBO-Gated-Sort] Running self-test...", flush=True)
        run_self_test()
        print("[ELBO-Gated-Sort] Self-test PASSED.\n", flush=True)

    all_rows = []
    cavi_tasks = [(b, tr) for b in args.benchmarks if b in ("Hetero8", "Soil") for tr in range(args.cavi_trials)]
    if cavi_tasks:
        print(f"[ELBO-Gated-Sort] Running {len(cavi_tasks)} CAVI tasks...", flush=True)
        with ProcessPoolExecutor(max_workers=min(args.workers, len(cavi_tasks))) as ex:
            futs = [ex.submit(_cavi_worker, t) for t in cavi_tasks]
            for done, fut in enumerate(as_completed(futs), 1):
                all_rows.extend(fut.result())
                if done % 5 == 0 or done == len(cavi_tasks):
                    print(f"  [CAVI {done}/{len(cavi_tasks)}] done", flush=True)

    if "Pendigits" in args.benchmarks:
        print(f"[ELBO-Gated-Sort] Running {args.svi_seeds} Pendigits SVI seeds...", flush=True)
        with ProcessPoolExecutor(max_workers=min(args.workers, args.svi_seeds)) as ex:
            futs = [ex.submit(_pendigits_worker, s) for s in range(args.svi_seeds)]
            for done, fut in enumerate(as_completed(futs), 1):
                all_rows.extend(fut.result())
                print(f"  [Pendigits {done}/{args.svi_seeds}] done", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT_DIR / "raw_rows.csv", index=False, float_format="%.6f")

    sum_rows = []
    for (bname, method, cfg_name), grp in df.groupby(["benchmark", "method", "config"], sort=False):
        sp = int(grp["sort_proposals"].sum())
        sa = int(grp["sort_accepts"].sum())
        sum_rows.append(
            dict(
                benchmark=bname,
                method=method,
                config=cfg_name,
                n_runs=int(len(grp)),
                E_K_plus=float(grp["E_K_plus"].mean()),
                E_K_plus_sd=float(grp["E_K_plus"].std(ddof=0)),
                MAE=float(grp["MAE"].mean()),
                exact_pct=100.0 * float(grp["exact"].mean()),
                ARI=float(grp["ARI"].mean()),
                ARI_sd=float(grp["ARI"].std(ddof=0)),
                AMI=float(grp["AMI"].mean()),
                ELBO=float(grp["ELBO"].mean()),
                total_steps=int(grp["total_steps"].sum()),
                neg_1e8=int(grp["neg_1e8"].sum()),
                neg_1e6=int(grp["neg_1e6"].sum()),
                neg_1e3=int(grp["neg_1e3"].sum()),
                worst_drop=float(grp["worst_drop"].min()),
                accept_rate=(float(sa) / sp if sp > 0 else float("nan")),
                sort_accepts=sa,
                sort_proposals=sp,
                time_s=float(grp["time_s"].mean()),
            )
        )
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(OUT_DIR / "summary.csv", index=False, float_format="%.6f")
    (OUT_DIR / "results.json").write_text(
        json.dumps(dict(summary=sum_rows, rows=all_rows, total_wall_s=time.perf_counter() - t0), indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 135)
    print("ELBO-GATED & UNIFIED SORTING SUMMARY")
    print("=" * 135)
    print(df_sum.to_string(index=False))
    print(f"\nSaved to {OUT_DIR} (total {time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
