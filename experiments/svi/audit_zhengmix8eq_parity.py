"""Per-restart baseline-parity audit for Zhengmix8eq Dirichlet-Multinomial SVI."""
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
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

from dynmfm_vi.baselines import DPMixtureSVI_Multinomial, FiniteMixtureSVI_Multinomial
from dynmfm_vi.init_utils import sample_random_active_k
from dynmfm_vi.tied_mfm import TiedMFM_Multinomial
from experiments.common.paths import OUTPUTS_DIR
from experiments.data_prep.prepare_zhengmix8eq import prepare_zhengmix8eq_split
from experiments.svi.run_benchmarks import _eval_kplus

METHODS = ("MFM", "DP", "SFM01", "SFM1")


def _make_model(key: str, Y_tr, T: int, a0: float, b0: float, common: dict):
    if key == "DP":
        return DPMixtureSVI_Multinomial(Y_tr, T=T, s1=a0, s2=b0, **common)
    if key == "SFM01":
        return FiniteMixtureSVI_Multinomial(Y_tr, T=T, alpha0=0.01 * T, **common)
    if key == "SFM1":
        return FiniteMixtureSVI_Multinomial(Y_tr, T=T, alpha0=1.0 * T, **common)
    if key == "MFM":
        return TiedMFM_Multinomial(Y_tr, T=T, a0=a0, b0=b0, sort_atoms=True, **common)
    raise ValueError(f"Unknown method: {key}")


def _train_elbo_and_kplus(model, kind: str) -> tuple[float, float]:
    if kind == "MFM":
        elbo, kp = model.compute_elbo(None)
    else:
        elbo, kp = model.elbo(None)
    return float(elbo), float(kp)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    ap.add_argument(
        "--out-path",
        type=Path,
        default=OUTPUTS_DIR / "svi_benchmarks" / "zhengmix8eq_audit" / "audit.json",
    )
    args = ap.parse_args()

    cfg = dict(
        V=1000,
        count_mode="median_norm",
        a_dir0=0.1,
        K_true=8,
        T=25,
        a0=1.0,
        b0=0.3,
        init="multiscale_random",
        init_size=2000,
        restarts=8,
        n_iter=400,
        batch_size=256,
        elbo_size=None,
        tau0=2.0,
        kappa0=0.55,
    )
    fit_kw = dict(
        n_iter=cfg["n_iter"],
        batch_size=cfg["batch_size"],
        tau0=cfg["tau0"],
        kappa0=cfg["kappa0"],
        elbo_every=0,
        elbo_size=cfg["elbo_size"],
        n_restarts=1,
        verbose=False,
    )

    T = cfg["T"]
    a0, b0 = cfg["a0"], cfg["b0"]
    all_records = []
    pairwise_records = []
    dataset_stats = []
    sanity_checks = []

    t_start = time.perf_counter()

    # Read existing all_results.json (read-only) if available for FM-ELBO / reference comparison
    ref_archive_path = OUTPUTS_DIR / "svi_benchmarks" / "all_results.json"
    ref_zheng = {}
    if ref_archive_path.exists():
        try:
            arch = json.loads(ref_archive_path.read_text(encoding="utf-8"))
            if "zhengmix8eq" in arch:
                for row in arch["zhengmix8eq"].get("rows", []):
                    ref_zheng[int(row["seed"])] = row
        except Exception as exc:
            print(f"[WARN] Could not read {ref_archive_path}: {exc}")

    for seed in args.seeds:
        Y_tr, y_tr, Y_te, y_te = prepare_zhengmix8eq_split(
            V=cfg["V"], seed=int(seed), count_mode=cfg["count_mode"]
        )
        tr_lib = np.asarray(Y_tr.sum(axis=1)).ravel()
        te_lib = np.asarray(Y_te.sum(axis=1)).ravel()
        ds_info = dict(
            seed=int(seed),
            n_train=int(Y_tr.shape[0]),
            n_test=int(Y_te.shape[0]),
            V=int(Y_tr.shape[1]),
            train_lib_median=float(np.median(tr_lib)),
            train_lib_mean=float(np.mean(tr_lib)),
            test_lib_median=float(np.median(te_lib)),
            test_lib_mean=float(np.mean(te_lib)),
        )
        dataset_stats.append(ds_info)
        print(
            f"\n=== Seed {seed}: N_tr={ds_info['n_train']}, N_te={ds_info['n_test']}, "
            f"V={ds_info['V']}, median_Mn={ds_info['train_lib_median']:.1f} ===",
            flush=True,
        )

        seed_recs = {m: [] for m in METHODS}

        for r in range(cfg["restarts"]):
            seed_r = int(seed) + 1000 * r
            n_lim = min(int(cfg["init_size"]), Y_tr.shape[0])
            k_init_active = int(sample_random_active_k(T, n_lim, np.random.default_rng(seed_r)))

            common = dict(
                a_dir0=float(cfg["a_dir0"]),
                include_log_h=True,
                init=cfg["init"],
                init_size=n_lim,
                random_state=seed_r,
            )

            z_te_by_m = {}
            a_hat_by_m = {}
            init_a_hat_ref = None
            init_max_diff = {}

            for key in METHODS:
                kind = "MFM" if key == "MFM" else ("DP" if key == "DP" else "SFM")
                m = _make_model(key, Y_tr, T, a0, b0, common)
                if init_a_hat_ref is None:
                    init_a_hat_ref = m.a_hat.copy()
                    init_max_diff[key] = 0.0
                else:
                    diff = float(np.max(np.abs(m.a_hat - init_a_hat_ref)))
                    init_max_diff[key] = diff
                    assert np.array_equal(m.a_hat, init_a_hat_ref), (
                        f"Init a_hat mismatch at seed={seed}, r={r}, method={key}: max_diff={diff}"
                    )

                mt0 = time.perf_counter()
                m.fit(**fit_kw)
                dt = time.perf_counter() - mt0

                train_elbo, train_kp = _train_elbo_and_kplus(m, kind)
                test_kp, test_mode = _eval_kplus(m, kind, Y_te)
                z_te = m.assign(Y_te)
                pll = float(m.predictive_log_lik(Y_te))
                ari = float(adjusted_rand_score(y_te, z_te))
                ami = float(adjusted_mutual_info_score(y_te, z_te))
                nmi = float(normalized_mutual_info_score(y_te, z_te))

                rec = dict(
                    seed=int(seed),
                    method=key,
                    restart=int(r),
                    restart_seed=int(seed_r),
                    k_init_active=int(k_init_active),
                    init_a_hat_max_diff=float(init_max_diff[key]),
                    train_ELBO=float(train_elbo),
                    train_E_Kplus=float(train_kp),
                    test_E_Kplus=float(test_kp),
                    mode_qK=(int(m.kappas[np.argmax(m.pi)]) if key == "MFM" else None),
                    E_K=(float(np.sum(m.pi * m.kappas)) if key == "MFM" else None),
                    ARI=ari,
                    AMI=ami,
                    NMI=nmi,
                    PLL=pll,
                    n_occ_hard_te=int(len(np.unique(z_te))),
                    won_selection=False,
                    time_s=float(dt),
                )
                seed_recs[key].append(rec)
                z_te_by_m[key] = z_te
                a_hat_by_m[key] = m.a_hat.copy()

                del m
                gc.collect()

            # Pairwise baseline parity checks for this (seed, restart)
            dp_sfm01_eq = bool(np.array_equal(z_te_by_m["DP"], z_te_by_m["SFM01"]))
            dp_sfm1_eq = bool(np.array_equal(z_te_by_m["DP"], z_te_by_m["SFM1"]))
            sfm01_sfm1_eq = bool(np.array_equal(z_te_by_m["SFM01"], z_te_by_m["SFM1"]))
            pw = dict(
                seed=int(seed),
                restart=int(r),
                k_init_active=int(k_init_active),
                DP_eq_SFM01=dp_sfm01_eq,
                DP_eq_SFM1=dp_sfm1_eq,
                SFM01_eq_SFM1=sfm01_sfm1_eq,
                ARI_DP_SFM01=float(adjusted_rand_score(z_te_by_m["DP"], z_te_by_m["SFM01"])),
                ARI_DP_SFM1=float(adjusted_rand_score(z_te_by_m["DP"], z_te_by_m["SFM1"])),
                ARI_SFM01_SFM1=float(adjusted_rand_score(z_te_by_m["SFM01"], z_te_by_m["SFM1"])),
                a_hat_max_diff_DP_SFM01=float(np.max(np.abs(a_hat_by_m["DP"] - a_hat_by_m["SFM01"]))),
                a_hat_max_diff_DP_SFM1=float(np.max(np.abs(a_hat_by_m["DP"] - a_hat_by_m["SFM1"]))),
                a_hat_max_diff_SFM01_SFM1=float(np.max(np.abs(a_hat_by_m["SFM01"] - a_hat_by_m["SFM1"]))),
            )
            pairwise_records.append(pw)

        # Mark ELBO winners and check against n_restarts=8 (and archive if present)
        for key in METHODS:
            recs = seed_recs[key]
            best_idx = int(np.argmax([x["train_ELBO"] for x in recs]))
            recs[best_idx]["won_selection"] = True
            all_records.extend(recs)

            win = recs[best_idx]
            if seed in ref_zheng:
                ref_row = ref_zheng[seed]
                sanity_checks.append(
                    dict(
                        seed=int(seed),
                        method=key,
                        winner_restart=best_idx,
                        audit_Kplus=win["test_E_Kplus"],
                        archive_Kplus=float(ref_row[f"{key}_Kplus"]),
                        audit_ARI=win["ARI"],
                        archive_ARI=float(ref_row[f"{key}_ARI"]),
                        abs_diff_Kplus=abs(win["test_E_Kplus"] - float(ref_row[f"{key}_Kplus"])),
                        abs_diff_ARI=abs(win["ARI"] - float(ref_row[f"{key}_ARI"])),
                    )
                )

        # Also run a direct n_restarts=8 verification on seed 42 for MFM and DP
        if int(seed) == 42:
            for key in ("MFM", "DP"):
                kind = key
                common8 = dict(
                    a_dir0=float(cfg["a_dir0"]),
                    include_log_h=True,
                    init=cfg["init"],
                    init_size=min(int(cfg["init_size"]), Y_tr.shape[0]),
                    random_state=int(seed),
                )
                fit_kw8 = dict(fit_kw, n_restarts=8)
                m8 = _make_model(key, Y_tr, T, a0, b0, common8).fit(**fit_kw8)
                elbo8, _ = _train_elbo_and_kplus(m8, kind)
                kp8, _ = _eval_kplus(m8, kind, Y_te)
                ari8 = float(adjusted_rand_score(y_te, m8.assign(Y_te)))
                win = [x for x in seed_recs[key] if x["won_selection"]][0]
                sanity_checks.append(
                    dict(
                        seed=int(seed),
                        method=f"{key}_direct_8restarts",
                        winner_restart=win["restart"],
                        audit_ELBO=win["train_ELBO"],
                        direct8_ELBO=elbo8,
                        audit_Kplus=win["test_E_Kplus"],
                        direct8_Kplus=kp8,
                        audit_ARI=win["ARI"],
                        direct8_ARI=ari8,
                        abs_diff_ELBO=abs(win["train_ELBO"] - elbo8),
                        abs_diff_ARI=abs(win["ARI"] - ari8),
                    )
                )
                del m8
                gc.collect()

        # Print compact per-restart table for this seed
        print(
            f"{'Meth':<5} {'r':>2} {'k0':>2} | {'ELBO':>12} | {'trK+':>5} {'teK+':>5} {'qK':>3} | "
            f"{'ARI':>6} {'AMI':>6} {'PLL':>9} | {'Win':>3}"
        )
        print("-" * 78)
        for key in METHODS:
            for rec in seed_recs[key]:
                qk_s = f"{rec['mode_qK']:3d}" if rec["mode_qK"] is not None else "  -"
                win_s = " *" if rec["won_selection"] else "  "
                print(
                    f"{key:<5} {rec['restart']:2d} {rec['k_init_active']:2d} | "
                    f"{rec['train_ELBO']:12.2f} | {rec['train_E_Kplus']:5.2f} {rec['test_E_Kplus']:5.2f} {qk_s} | "
                    f"{rec['ARI']:6.3f} {rec['AMI']:6.3f} {rec['PLL']:9.2f} | {win_s}"
                )
            print("-" * 78)

        print("Pairwise baseline parity (DP vs SFM01 vs SFM1):")
        for pw in [p for p in pairwise_records if p["seed"] == int(seed)]:
            print(
                f"  r={pw['restart']} (k0={pw['k_init_active']:2d}): "
                f"eq(DP,SFM01)={pw['DP_eq_SFM01']} eq(DP,SFM1)={pw['DP_eq_SFM1']} "
                f"ARI(DP,SFM01)={pw['ARI_DP_SFM01']:.6f} ARI(DP,SFM1)={pw['ARI_DP_SFM1']:.6f} "
                f"max|da_hat|={max(pw['a_hat_max_diff_DP_SFM01'], pw['a_hat_max_diff_DP_SFM1']):.3e}"
            )

    payload = dict(
        config=cfg,
        dataset_stats=dataset_stats,
        records=all_records,
        pairwise_baselines=pairwise_records,
        sanity_checks=sanity_checks,
        archive_ref={str(k): ref_zheng[k] for k in args.seeds if k in ref_zheng},
        elapsed_s=time.perf_counter() - t_start,
    )
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    args.out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved audit JSON to {args.out_path.resolve()} ({payload['elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
