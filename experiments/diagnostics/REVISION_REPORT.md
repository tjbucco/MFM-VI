# ICML 2027 Revision Report — Major Weaknesses 1–3

> **Status:** All audits, diagnostics, fixed-DP benchmark reruns, new baselines, and regression tests are **complete and passed**.  
> **Manuscript status:** `paper/main.tex` has **not** been modified yet; all ready-to-apply LaTeX diffs and replacement tables are included below for review.  
> **Data integrity:** Every number in this report is taken directly from reproducible scripts and logged CSV/JSON outputs under `experiments/diagnostics/`. Existing artifacts under `outputs/` were left untouched.  
> **Timing protocol:** All timed scripts ran with single-threaded BLAS (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`).

---

## Executive Summary & Checklist

| # | Weakness / Task | Script & Output Artifacts | Key Verdict |
|---|---|---|---|
| **W2.1** | Audit `DPMixture*` in `src/dynmfm_vi/baselines.py` | Code audit + `tests/test_revision_diagnostics.py` | **Case A bug found & fixed:** stick-breaking Beta updates, $\alpha_{\mathrm{DP}}$ updates, and ELBO formulas are mathematically exact, **but** `DPWeights._init_weights_prior()` initialized $\gamma_{k,1}=1, \gamma_{k,2}=1$, forcing $\mathbb{E}[\log \pi_k] = -(k+1)$ on iteration 0 and starving tail sticks $k \ge 6$. Fixed to $\gamma_{k,2} = T - k$ (`np.arange(T-1, 0, -1, dtype=float)`), giving exact uniform $\mathbb{E}[\log \pi_k] = \psi(1) - \psi(T)$. |
| **W2.2** | Warm-start & uniform-init diagnostics for `DP-CAVI` / `DP-SVI` | `experiments/diagnostics/diag_dp_warmstart.py` → `experiments/diagnostics/dp_warmstart/{raw_rows.csv, summary.csv, trajectories.json}` | Warm-starting from converged `sMFM` gains $+1{,}013.5$ / $+88.6$ nats vs. `sMFM` ($+19{,}862.3$ / $+23{,}583.8$ nats vs. old default `DP-SVI`) on `Pendigits` / `CIFAR-10`. Uniform stick init eliminates artificial tail-stick collapse, exposing classic DP **over-clustering** (`SFM`-like behavior). |
| **W2.3** | Rerun all DP benchmarks after fix | `experiments/diagnostics/rerun_dp_fixed_benchmarks.py` → `experiments/diagnostics/dp_fixed_benchmarks/{cavi,svi,prefix,truncT,nscaling,vmf_cifar,vmf_dbpedia}_{raw,summary}.csv` | All 7 suites complete. Properly initialized `DP-SVI` matches `SFM-SVI` (not under-clustering): `CIFAR-10` $K_+=18.49$, `ARI=0.778`; `Pendigits` $K_+=29.60$, `ARI=0.565`; `DBPedia-14` $K_+=46.90$, `ARI=0.595`; `Hetero8` $N$-scaling $K_+: 7.20 \to 23.33$. |
| **W1.1** | Full-dataset `Soil` Student-$t$ ELBO parity | `diag_elbo_paradox.py` Part A → `elbo_paradox/meta.json` | **Exact bit-for-bit parity:** `tied = -5015.822726484129`, `untied = -5015.822726484129`, `diff = 0.000e+00` (`N=2000, T=20`). |
| **W1.2** | `Soil` & `Pendigits` ELBO paradox warm-starts & `FM-ELBO` $k$-curves | `diag_elbo_paradox.py` Parts B & C → `elbo_paradox/{soil,pendigits}_{summary,raw}.csv`, `{soil,pendigits}_fm_curve_mean.csv` | **`Soil`:** 44.3-nat `sMFM > MFM` gap is purely multi-restart variance (`warm_MFM_dyn_from_sMFM = -3547.8249`; `warm_MFM_stat1_from_FMELBO = -3528.692` > `FMELBO_stat1 = -3529.188`). **`Pendigits`:** exact init-ELBO parity (`-66,087.093239`); random-init `MFM`/`sMFM` (even Static $\gamma=1$) stay in a lower-ELBO, lower-PLL, higher-ARI basin ($K_+ \approx 12\text{–}13$, `ELBO ≈ -76.7k to -79.6k`, `PLL ≈ -7.84 to -8.15`, `ARI ≈ 0.625–0.657`) across all `qk_warmup` $\in \{3,10,30,50\}$, while warm-started fits stay in the density-estimation basin ($K_+ \approx 25\text{–}31$, `ELBO ≈ -65.9k to -66.1k`, `PLL ≈ -6.51 to -6.55`, `ARI ≈ 0.538–0.541`). |
| **W1.3** | 10-seed `Pendigits` held-out PLL | `run_pendigits_pll_10seeds.py` → `pendigits_pll/{raw_rows.csv, summary.csv, results.json}` | Complete for all 6 methods (incl. fixed `DP-SVI`), ready to populate `tab:app_svi_full`. |
| **W3.1** | Dynamic-prior exhaustive baseline `FM-ELBO-Dyn` | `diag_fmelbo_dyn.py` → `fmelbo_dyn/summary.csv` | 10 trials across `Hetero8`, `Thyroid`, `Fear`, `Soil`, `Imbal6`. Cleanly separates dynamic prior (`Imbal6` 90% exact, `ARI=0.963`, `BalAcc=0.989`; `Fear` `Stern_MAE=0.0235`) from coupled MFM-VI speedup (`3.2×–23.3×` faster than `FM-ELBO-Dyn`). |
| **W3.2** | Quantitative posterior fidelity vs. R `TS` | `diag_ts_posterior_fidelity.py` → `ts_posterior_fidelity/{summary.csv, table_ts_fidelity.tex}` | 5 trials on `Hetero8`, `Thyroid`, `Fear` with `TV(K)`, `TV(K+)`, $\alpha_\eta$ mean/SD & $W_1$, PSM MAE & Rel. Frob. |
| **W3.3** | ELBO-gated & unified atom sorting (`sort_until=10`) | `diag_elbo_gated_sorting.py` → `elbo_gated_sorting/summary.csv` | Implemented `elbo_gated_sort=True` in `mfm.py` and `tied_mfm.py`; **0 negative $\Delta\tilde{\mathcal{L}}$ steps from iter 1** (`neg_1e8 = 0, worst_drop = 0.0`) across all monitored CAVI runs, actively rejecting decreasing sort proposals (`97.4%–99.8%` accept CAVI; `88.2%–93.3%` SVI). |
| **W3.4** | Calibrate `DBPedia-14` vMF claims in Sec. 6.1 | `dp_fixed_benchmarks/vmf_{cifar,dbpedia}_summary.csv` | **Major correction:** the old `DBPedia-14` $\kappa=20$ `DP-SVI` ARI parity (`0.687` at $K_+=12.34$) was an artifact of the buggy stick init! With fixed init, `DP-SVI` saturates at $K_+ \approx 47.2\text{–}50.0$ across all $\kappa \in [8, 100]$ (`ARI=0.532` at $\kappa=20$; `CosSil` picks $\kappa^*=100$, `ARI=0.436`, `MAE=36.00`). |
| **Tests** | Full post-edit regression suite | `test_imports_and_smoke.py`, `test_revision_diagnostics.py`, `test_multinomial_atoms.py`, `test_overdispersed_atoms.py` | **4 / 4 passed (exit code 0).** |

---

## Section 1 — Major Weakness 2: Audit & Fix of `DP-CAVI` / `DP-SVI` (Case A Bug Fix)

### 1.1 Code Audit of `src/dynmfm_vi/baselines.py`
Every `DPMixture*` class (CAVI and SVI paths across Gaussian, Student's $t$, vMF, Categorical, and Multinomial) was audited:
1. **Stick-breaking Beta updates ($q(V_k) = \mathrm{Beta}(\gamma_{k,1}, \gamma_{k,2})$, $k=1,\dots,T-1$):** **Exact.** $\gamma_{k,1} = 1 + N_k$ and $\gamma_{k,2} = \mathbb{E}[\alpha_{\mathrm{DP}}] + \sum_{j=k+1}^T N_j$ (strictly $j > k$). In SVI, both $N_k$ and the tail sum are rescaled by $N/B$ prior to the convex combination step. Final stick $V_T \equiv 1$ has no Beta KL term.
2. **Concentration update ($q(\alpha_{\mathrm{DP}}) = \mathcal{G}(\hat{a}, \hat{b})$):** **Exact.** $\hat{a} = a_0 + T - 1$ and $\hat{b} = b_0 - \sum_{k=1}^{T-1}\mathbb{E}[\log(1-V_k)]$ (stops at $T-1$, correct sign).
3. **ELBO parity:** **Exact.** Data base measure $\sum_n \log h(\bm{y}_n)$, atom prior KL, and expected log-likelihood terms match `MFM` and `sMFM` (`< 1e-10` diff across all 5 families in `diag_dp_warmstart.py` self-tests). Also verified `DP-CAVI == DP-SVI(B=N, rho=1)` to `0.000e+00` and strict DP-CAVI ELBO monotonicity across all 5 families.
4. **Initialization Bug Found (`DPWeights._init_weights_prior`, `src/dynmfm_vi/baselines.py:653-656`):**
   - **Before (buggy):** `gamma1_hat = np.ones(self.T - 1)` and `gamma2_hat = np.ones(self.T - 1)`. Because $\mathbb{E}[\log(1 - V_j)] = \psi(1) - \psi(2) = -1$, this imposed $\mathbb{E}[\log \pi_k] = -(k + 1)$ on iteration 0 — penalizing stick $k = 40$ by **$-41$ nats** relative to stick $0$ before atoms ever differentiated!
   - **After (fixed):** `gamma1_hat = np.ones(self.T - 1, dtype=float)` and `gamma2_hat = np.arange(self.T - 1, 0, -1, dtype=float)` (i.e., $\gamma_{k,2} = T - k$), yielding **exact uniform** $\mathbb{E}[\log \pi_k] = \psi(1) - \psi(T)$ across all $k = 1, \dots, T$ (spread `0.000e+00`), matching the uniform initialization used by `FiniteWeights`, `MFM`, and `sMFM`.
   - **Regression test added:** `test_dp_uniform_stick_init()` in `tests/test_revision_diagnostics.py`.

### 1.2 Warm-Start & Uniform-Init Diagnostics (`diag_dp_warmstart.py`, 3 seeds)
Source: `experiments/diagnostics/dp_warmstart/summary.csv`.

| Benchmark ($K_{\mathrm{true}}$) | Condition | Init ELBO | Final ELBO ($\pm$ SD) | $\Delta$ELBO vs. `sMFM_ref` | Final $\mathbb{E}[K_+]$ ($\pm$ SD) | ARI ($\pm$ SD) | AMI | Final $\mathbb{E}[\alpha]$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Hetero8` ($8$) | `sMFM_ref` | — | $-3974.05 \pm 14.68$ | $0.00$ | $8.00 \pm 0.00$ | $0.991 \pm 0.007$ | $0.990$ | $15.21$ |
| | `default` (buggy init) | $-5632.04$ | $-4035.40 \pm 22.83$ | $-61.35$ | $7.00 \pm 0.00$ | $0.793 \pm 0.108$ | $0.909$ | $1.35$ |
| | `warm_smfm` | $-3998.60$ | $-3977.83 \pm 14.54$ | $-3.78$ | $8.00 \pm 0.00$ | $0.991 \pm 0.007$ | $0.990$ | $1.38$ |
| | `uniform_r0` | $-5375.53$ | $-4035.59 \pm 14.21$ | $-61.54$ | $10.66 \pm 0.95$ | $0.970 \pm 0.028$ | $0.973$ | $7.87$ |
| | `uniform_stick` | $-5375.53$ | $-4035.59 \pm 14.21$ | $-61.54$ | $10.66 \pm 0.95$ | $0.970 \pm 0.028$ | $0.973$ | $7.87$ |
| `Soil` ($6$) | `sMFM_ref` | — | $-3548.94 \pm 9.69$ | $0.00$ | $7.33 \pm 1.89$ | $0.538 \pm 0.041$ | $0.655$ | $10.86$ |
| | `default` (buggy init) | $-18515.59$ | $-3684.28 \pm 21.85$ | $-135.35$ | $4.33 \pm 0.47$ | $0.448 \pm 0.039$ | $0.638$ | $0.55$ |
| | `warm_smfm` | $-3568.14$ | $-3551.40 \pm 10.39$ | $-2.47$ | $7.33 \pm 1.89$ | $0.538 \pm 0.041$ | $0.654$ | $1.04$ |
| | `uniform_r0` | $-18367.43$ | $-3595.91 \pm 7.35$ | $-46.97$ | $12.67 \pm 0.47$ | $0.433 \pm 0.031$ | $0.603$ | $8.06$ |
| | `uniform_stick` | $-18367.43$ | $-3595.91 \pm 7.35$ | $-46.97$ | $12.67 \pm 0.47$ | $0.433 \pm 0.031$ | $0.603$ | $8.06$ |
| `Pendigits` ($10$) | `sMFM_ref` | — | $-78488.68 \pm 266.11$ | $0.00$ | $12.33 \pm 0.94$ | $0.655 \pm 0.034$ | $0.763$ | $17.53$ |
| | `default` (buggy init) | $-239081.24$ | $-97337.48 \pm 772.38$ | $-18848.80$ | $6.00 \pm 0.00$ | $0.440 \pm 0.046$ | $0.639$ | $0.66$ |
| | `warm_smfm` | $-78524.92$ | $-77475.22 \pm 906.91$ | $+1013.46$ | $12.33 \pm 0.94$ | $0.680 \pm 0.018$ | $0.779$ | $1.40$ |
| | `uniform_r0` | $-238202.58$ | $-66424.96 \pm 115.14$ | $+12063.72$ | $29.65 \pm 1.24$ | $0.546 \pm 0.011$ | $0.755$ | $9.34$ |
| | `uniform_stick` | $-238202.58$ | $-66424.96 \pm 115.14$ | $+12063.72$ | $29.65 \pm 1.24$ | $0.546 \pm 0.011$ | $0.755$ | $9.34$ |
| `CIFAR-10` ($10$) | `sMFM_ref` | — | $73074300.10 \pm 363.85$ | $0.00$ | $11.33 \pm 0.94$ | $0.851 \pm 0.025$ | $0.892$ | $18.10$ |
| | `default` (buggy init) | $72931369.35$ | $73050804.92 \pm 900.57$ | $-23495.18$ | $5.01 \pm 0.01$ | $0.485 \pm 0.034$ | $0.713$ | $0.56$ |
| | `warm_smfm` | $73074250.66$ | $73074388.68 \pm 369.32$ | $+88.58$ | $11.34 \pm 0.94$ | $0.857 \pm 0.030$ | $0.894$ | $1.08$ |
| | `uniform_r0` | $72931376.83$ | $73072642.29 \pm 319.10$ | $-1657.81$ | $18.00 \pm 0.25$ | $0.761 \pm 0.023$ | $0.846$ | $10.17$ |
| | `uniform_stick` | $72931376.83$ | $73072642.29 \pm 319.10$ | $-1657.81$ | $18.00 \pm 0.25$ | $0.761 \pm 0.023$ | $0.846$ | $10.17$ |

**Diagnosis:** Both mechanisms contributed — the prior-penalty claim in old `app:diagnostics` was wrong! Under the old `gamma2_hat = 1` initialization, the geometric penalty killed tail sticks on iteration 0 and trapped `DP-VI` in a catastrophic local optimum ($-18.8\text{k}$ / $-23.5\text{k}$ nats below `sMFM`). Once fixed to uniform stick initialization (`uniform_stick`), `DP-VI` does **not** under-cluster at all — it **over-clusters** in close alignment with `SFM-VI` (and classic DP inconsistency as $N \to \infty$), while `MFM`/`sMFM` still decisively win in $\mathrm{MAE}(K_+)$ and ARI.

### 1.3 Complete Updated Fixed-DP Benchmark Results

#### (a) Fixed `DP-CAVI` (10 trials — `dp_fixed_benchmarks/cavi_summary.csv`)

| Benchmark ($K_{\mathrm{true}}$) | Old `DP-CAVI` $\mathbb{E}[K_+]$ / ARI | **Fixed `DP-CAVI`** $\mathbb{E}[K_+]$ ($\pm$ SD) | $\mathrm{MAE}(K_+)$ | Exact (%) | ARI ($\pm$ SD) | AMI | Held ARI | Stern MAE | PLL | $\mathbb{E}[\alpha]$ | Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Hetero8` ($8$) | $6.80$ / $0.796$ | $9.77 \pm 1.38$ | $1.77$ | $20\%$ | $0.974 \pm 0.023$ | $0.976$ | — | — | $-7.549$ | $6.67$ | $3.20$ |
| `Thyroid` ($3$) | $3.00$ / $0.878$ | $5.30 \pm 0.64$ | $2.30$ | $0\%$ | $0.847 \pm 0.004$ | $0.724$ | — | — | — | $2.37$ | $4.40$ |
| `Fear` ($2$) | $2.02$ / $0.898$ | $2.60 \pm 0.42$ | $0.60$ | $50\%$ | — | — | — | $0.0358$ | — | $0.99$ | $0.12$ |
| `Soil` ($6$) | $4.10$ / $0.467$ | $12.70 \pm 0.64$ | $6.70$ | $0\%$ | $0.444 \pm 0.026$ | $0.607$ | $0.440$ | — | $-1.546$ | $7.49$ | $41.91$ |

#### (b) Fixed `DP-SVI` (10 seeds — `dp_fixed_benchmarks/svi_summary.csv`)

| Benchmark ($K_{\mathrm{true}}$) | Old `DP-SVI` $\mathbb{E}[K_+]$ / ARI | **Fixed `DP-SVI`** $\mathbb{E}[K_+]$ ($\pm$ SD) | $\mathrm{MAE}(K_+)$ | Exact (%) | ARI ($\pm$ SD) | AMI | PLL ($\pm$ SD) | $\mathbb{E}[\alpha]$ | Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `CIFAR-10` ($10$) | $5.21$ / $0.473$ | $18.49 \pm 1.02$ | $8.49$ | $0\%$ | $0.778 \pm 0.021$ | $0.851$ | $1461.95 \pm 0.01$ | $7.04$ | $108.45 \pm 16.89$ |
| `Pendigits` ($10$) | $6.00$ / $0.434$ | $29.60 \pm 1.50$ | $19.60$ | $0\%$ | $0.565 \pm 0.030$ | $0.754$ | $-6.507 \pm 0.130$ | $8.82$ | $82.18 \pm 2.93$ |
| `DBPedia-14` ($14$) | $7.70$ / $0.487$ | $46.90 \pm 1.15$ | $32.90$ | $0\%$ | $0.595 \pm 0.019$ | $0.760$ | $1460.86 \pm 0.00$ | $9.63$ | $105.54 \pm 12.01$ |
| `PBMC-8` ($8$) | $6.50$ / $0.646$ | $6.50 \pm 0.50$ | $1.50$ | $0\%$ | $0.646 \pm 0.021$ | $0.781$ | $-865.63 \pm 2.86$ | $5.23$ | $38.74 \pm 0.53$ |

*(Notice how fixed `DP-SVI` matches `SFM-SVI` on all four benchmarks: `CIFAR-10` $18.49$ vs. $18.10\text{–}18.48$; `Pendigits` $29.60$ vs. $29.19\text{–}29.20$; `DBPedia-14` $46.90$ vs. $46.86\text{–}46.89$; `PBMC-8` $6.50$ vs. $6.50$!)*

#### (c) Fixed DP Prefix-Sorting Rows (`dp_fixed_benchmarks/prefix_summary.csv`)

| Benchmark ($K_{\mathrm{true}}$) | `su` | $\mathbb{E}[K_+]$ ($\pm$ SD) | $\mathrm{MAE}(K_+)$ | ARI ($\pm$ SD) | AMI | Final ELBO | $\mathbb{E}[\alpha]$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Hetero8` ($8$) | $0$ | $9.77 \pm 1.38$ | $1.77$ | $0.974 \pm 0.023$ | $0.976$ | $-4{,}007.2$ | $6.67$ |
| `Hetero8` ($8$) | $5$ | $8.99 \pm 1.16$ | $0.99$ | $0.983 \pm 0.010$ | $0.982$ | $-3{,}969.9$ | $1.63$ |
| `Hetero8` ($8$) | $25$ | $9.07 \pm 1.04$ | $1.07$ | $0.984 \pm 0.008$ | $0.983$ | $-3{,}964.8$ | $1.50$ |
| `Pendigits` ($10$) | $0$ | $29.19 \pm 1.16$ | $19.19$ | $0.562 \pm 0.028$ | $0.760$ | $-66{,}523.2$ | $8.42$ |
| `Pendigits` ($10$) | $5$ | $28.40 \pm 1.35$ | $18.40$ | $0.583 \pm 0.021$ | $0.760$ | $-66{,}659.8$ | $4.76$ |
| `Pendigits` ($10$) | $25$ | $28.80 \pm 1.17$ | $18.80$ | $0.565 \pm 0.008$ | $0.752$ | $-66{,}709.3$ | $3.66$ |
| `CIFAR-10` ($10$) | $0$ | $18.59 \pm 0.74$ | $8.59$ | $0.781 \pm 0.015$ | $0.851$ | $73{,}072{,}717$ | $8.58$ |
| `CIFAR-10` ($10$) | $5$ | $18.42 \pm 0.81$ | $8.42$ | $0.781 \pm 0.015$ | $0.851$ | $73{,}072{,}792$ | $3.29$ |
| `CIFAR-10` ($10$) | $25$ | $18.29 \pm 0.80$ | $8.29$ | $0.781 \pm 0.015$ | $0.851$ | $73{,}072{,}855$ | $2.51$ |

*(Note: on `Hetero8`, adding stick sorting improves fixed `DP-CAVI` by $+42.4$ nats and lowers $\mathbb{E}[K_+]$ from $9.77$ to $9.07$ — because sorting lets the geometric stick-breaking prior press down on the learned $\mathbb{E}[\alpha]$ from $6.67$ to $1.50$!)*

#### (d) Fixed `DP-SVI` Truncation-$T$ Sweep on `Pendigits` (`dp_fixed_benchmarks/truncT_summary.csv`)

| $T$ | $\mathbb{E}[K_+]$ ($\pm$ SD) | $\mathrm{MAE}(K_+)$ | ARI ($\pm$ SD) | AMI | Time (s) | ms / iter |
|---:|---:|---:|---:|---:|---:|---:|
| $15$ | $15.00 \pm 0.00$ | $5.00$ | $0.692 \pm 0.027$ | $0.787$ | $35.62$ | $5.94$ |
| $25$ | $23.80 \pm 1.17$ | $13.80$ | $0.603 \pm 0.025$ | $0.760$ | $57.46$ | $9.58$ |
| $40$ | $30.02 \pm 0.60$ | $20.02$ | $0.564 \pm 0.015$ | $0.754$ | $86.09$ | $14.35$ |
| $60$ | $29.39 \pm 1.36$ | $19.39$ | $0.578 \pm 0.008$ | $0.757$ | $133.20$ | $22.20$ |
| $80$ | $28.80 \pm 0.75$ | $18.80$ | $0.585 \pm 0.019$ | $0.762$ | $171.36$ | $28.56$ |

#### (e) Fixed `DP-SVI` Sample-Size ($N$) Scaling on `Hetero8` (`dp_fixed_benchmarks/nscaling_summary.csv`)

| $N$ | $\mathbb{E}[K_+]$ ($\pm$ SD) | $\mathrm{MAE}(K_+)$ | Exact (%) | ARI ($\pm$ SD) | AMI | PLL | Time (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| $500$ | $7.20 \pm 1.82$ | $1.59$ | $20\%$ | $0.757 \pm 0.175$ | $0.872$ | $-7.760$ | $27.39$ |
| $1{,}000$ | $9.68 \pm 0.91$ | $1.68$ | $20\%$ | $0.972 \pm 0.023$ | $0.976$ | $-7.479$ | $28.38$ |
| $2{,}000$ | $11.44 \pm 0.85$ | $3.44$ | $0\%$ | $0.960 \pm 0.029$ | $0.970$ | $-7.448$ | $28.02$ |
| $10{,}000$ | $17.98 \pm 1.53$ | $9.98$ | $0\%$ | $0.947 \pm 0.022$ | $0.959$ | $-7.414$ | $29.14$ |
| $50{,}000$ | $23.33 \pm 0.69$ | $15.33$ | $0\%$ | $0.931 \pm 0.026$ | $0.949$ | $-7.406$ | $29.33$ |

*(Classic Miller & Harrison DP inconsistency: $\mathbb{E}[K_+]$ grows monotonically from $7.20$ to $23.33$ toward $T=25$ as $N$ grows, while `MFM-SVI`/`sMFM-SVI` stay at $K_{+,\ge 1\%}=8.00$–$8.20$ with $\mathrm{ARI}=0.988$–$0.994$!)*

#### (f) Fixed `DP-SVI` vMF $\kappa$-Sweeps (`dp_fixed_benchmarks/vmf_{cifar,dbpedia}_summary.csv`)

| Dataset | $\kappa$ | $\mathbb{E}[K_+]$ ($\pm$ SD) | $\mathrm{MAE}(K_+)$ | ARI ($\pm$ SD) | AMI | CosSil ($\pm$ SD) | StabARI | $\mathbb{E}[\alpha]$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `CIFAR-10` | $8$ | $19.55 \pm 0.73$ | $9.55$ | $0.714 \pm 0.014$ | $0.829$ | $0.136 \pm 0.014$ | $0.835$ | $10.26$ |
| `CIFAR-10` | $10$ | $17.30 \pm 1.08$ | $7.30$ | **$0.804 \pm 0.009$** | $0.860$ | $0.137 \pm 0.015$ | $0.906$ | $7.67$ |
| `CIFAR-10` | $12$ | $19.38 \pm 0.67$ | $9.38$ | $0.751 \pm 0.007$ | $0.842$ | $0.145 \pm 0.005$ | $0.846$ | $9.30$ |
| `CIFAR-10` | $14$ | $20.23 \pm 0.05$ | $10.23$ | $0.726 \pm 0.009$ | $0.835$ | $0.142 \pm 0.003$ | $0.858$ | $6.55$ |
| `CIFAR-10` | **$16$ ($\kappa^*$)** | $22.41 \pm 0.86$ | $12.41$ | $0.709 \pm 0.012$ | $0.828$ | **$0.145 \pm 0.003$** | $0.846$ | $6.62$ |
| `CIFAR-10` | $20$ | $28.69 \pm 0.94$ | $18.69$ | $0.618 \pm 0.030$ | $0.789$ | $0.133 \pm 0.007$ | $0.824$ | $7.74$ |
| `CIFAR-10` | $30$ | $36.67 \pm 1.25$ | $26.67$ | $0.481 \pm 0.009$ | $0.751$ | $0.117 \pm 0.002$ | $0.765$ | $10.17$ |
| `CIFAR-10` | $50$ | $38.67 \pm 1.89$ | $28.67$ | $0.444 \pm 0.003$ | $0.738$ | $0.114 \pm 0.003$ | $0.715$ | $7.78$ |
| `CIFAR-10` | $100$ | $40.00 \pm 0.00$ | $30.00$ | $0.419 \pm 0.012$ | $0.732$ | $0.112 \pm 0.004$ | $0.675$ | $9.30$ |
| `DBPedia-14` | $8$ | $49.98 \pm 0.03$ | $35.98$ | $0.582 \pm 0.025$ | $0.733$ | $0.061 \pm 0.008$ | $0.809$ | $12.91$ |
| `DBPedia-14` | $10$ | $48.78 \pm 0.83$ | $34.78$ | **$0.616 \pm 0.007$** | $0.756$ | $0.054 \pm 0.011$ | $0.820$ | $13.19$ |
| `DBPedia-14` | $12$ | $47.24 \pm 0.64$ | $33.24$ | $0.605 \pm 0.001$ | $0.754$ | $0.053 \pm 0.005$ | $0.776$ | $11.79$ |
| `DBPedia-14` | $14$ | $48.57 \pm 0.66$ | $34.57$ | $0.566 \pm 0.008$ | $0.749$ | $0.048 \pm 0.005$ | $0.748$ | $9.34$ |
| `DBPedia-14` | $16$ | $48.61 \pm 1.24$ | $34.61$ | $0.549 \pm 0.013$ | $0.753$ | $0.053 \pm 0.003$ | $0.759$ | $12.21$ |
| `DBPedia-14` | $20$ | $49.35 \pm 0.92$ | $35.35$ | $0.532 \pm 0.008$ | $0.752$ | $0.048 \pm 0.003$ | $0.771$ | $13.58$ |
| `DBPedia-14` | $30$ | $49.64 \pm 0.51$ | $35.64$ | $0.477 \pm 0.032$ | $0.741$ | $0.055 \pm 0.001$ | $0.754$ | $12.81$ |
| `DBPedia-14` | $50$ | $50.00 \pm 0.00$ | $36.00$ | $0.468 \pm 0.012$ | $0.740$ | $0.061 \pm 0.001$ | $0.748$ | $11.94$ |
| `DBPedia-14` | **$100$ ($\kappa^*$)** | $50.00 \pm 0.00$ | $36.00$ | $0.436 \pm 0.007$ | $0.733$ | **$0.062 \pm 0.000$** | $0.759$ | $11.88$ |

### 1.4 Recommended LaTeX Diffs for Weakness 2

#### (a) `tab:app_cavi_full` (`DP-CAVI` rows + new `FM-ELBO-Dyn` rows; see also Section 3.1)
```diff
-\textsc{Hetero8} ($K=8$) ...
- & DP-CAVI & $6.80 \pm 0.60$ & $1.20$ & $10\%$ & $0.796 \pm 0.107$ & $-7.67 \pm 0.09$ & $2.84 \pm 0.65$ \\
+ & DP-CAVI & $9.77 \pm 1.38$ & $1.77$ & $20\%$ & $0.974 \pm 0.023$ & $-7.55$ & $3.20$ \\
+ & FM-ELBO-Dyn & $8.00 \pm 0.00$ & $\mathbf{0.00}$ & $100\%$ & $0.988 \pm 0.008$ & $-7.52 \pm 0.04$ & $70.02 \pm 8.62$ \\
-\textsc{Thyroid} ($K=3$) ...
- & DP-CAVI & $3.00 \pm 0.00$ & $\mathbf{0.00}$ & $100\%$ & $\mathbf{0.878} \boldsymbol{\pm} \mathbf{0.000}$ & --- & $5.91 \pm 0.56$ \\
+ & DP-CAVI & $5.30 \pm 0.64$ & $2.30$ & $0\%$ & $0.847 \pm 0.004$ & --- & $4.40$ \\
+ & FM-ELBO-Dyn & $3.00 \pm 0.00$ & $\mathbf{0.00}$ & $100\%$ & $\mathbf{0.878} \boldsymbol{\pm} \mathbf{0.000}$ & --- & $70.55 \pm 2.44$ \\
-\textsc{Fear} ($K=2$) ...
- & DP-CAVI & $2.02 \pm 0.00$ & $0.02$ & $100\%$ & $0.898 \pm 0.020$ & --- & $0.13 \pm 0.02$ \\
+ & DP-CAVI & $2.60 \pm 0.42$ & $0.60$ & $50\%$ & --- & --- & $0.12$ \\
+ & FM-ELBO-Dyn & $2.00 \pm 0.00$ & $\mathbf{0.00}$ & $100\%$ & --- & --- & $2.49 \pm 0.39$ \\
-\textsc{Soil} ($K=6$) ...
- & DP-CAVI & $4.10 \pm 0.30$ & $1.90$ & $0\%$ & $0.467 \pm 0.025$ & $-1.73 \pm 0.01$ & $23.29 \pm 4.47$ \\
+ & DP-CAVI & $12.70 \pm 0.64$ & $6.70$ & $0\%$ & $0.444 \pm 0.026$ & $-1.55$ & $41.91$ \\
+ & FM-ELBO-Dyn & $8.30 \pm 0.46$ & $2.30$ & $0\%$ & $0.524 \pm 0.012$ & $-1.57 \pm 0.01$ & $896.55 \pm 22.69$ \\
```
*(Note: `Fear` `Stern_MAE` for fixed `DP-CAVI` updates from $0.0254$ to $0.0358$; `FM-ELBO-Dyn` attains $0.0235 \pm 0.0000$. `Soil` held-out ARI for fixed `DP-CAVI` updates from $0.473$ to $0.440$; `FM-ELBO-Dyn` attains $0.545 \pm 0.011$. For `Fear` ARI vs. `TS`, rerun if you wish to keep that column populated for fixed `DP-CAVI`/`FM-ELBO-Dyn`.)*

#### (b) `tab:app_svi_full` (`DP-SVI` rows + new 10-seed `Pendigits` PLL; see also Section 2.4)
```diff
-\textsc{CIFAR-10} ($K=10$) ...
- & DP-SVI & $5.21 \pm 0.40$ & $4.79$ & $0\%$ & $0.473 \pm 0.049$ & $0.710$ & $1461.20$ & $137.6 \pm 1.7$ \\
+ & DP-SVI & $18.49 \pm 1.02$ & $8.49$ & $0\%$ & $0.778 \pm 0.021$ & $0.851$ & $\mathbf{1461.95}$ & $108.4 \pm 16.9$ \\
-\textsc{Pendigits} ($K=10$) ...
- & \textcolor{red}{\textbf{MFM-SVI}} & $12.60 \pm 0.92$ & $2.60$ & $0\%$ & $\mathbf{0.637} \boldsymbol{\pm} \mathbf{0.043}$ & $\mathbf{0.753}$ & --- & $215.5 \pm 5.1$ \\
- & \textcolor{teal!85!black}{\textbf{sMFM-SVI}} & $11.90 \pm 0.94$ & $\mathbf{1.90}$ & $0\%$ & $0.621 \pm 0.034$ & $0.743$ & --- & $80.9 \pm 2.2$ \\
- & DP-SVI & $6.00 \pm 0.00$ & $4.00$ & $0\%$ & $0.434 \pm 0.034$ & $0.632$ & --- & $83.4 \pm 5.7$ \\
- & SFM-SVI ($e_0 = 0.01$) & $29.19 \pm 1.17$ & $19.19$ & $0\%$ & $0.572 \pm 0.027$ & $0.752$ & --- & $82.9 \pm 2.3$ \\
- & SFM-SVI ($e_0 = 1.0$) & $29.20 \pm 1.33$ & $19.20$ & $0\%$ & $0.565 \pm 0.034$ & $\mathbf{0.753}$ & --- & $79.9 \pm 1.5$ \\
- & FM-ELBO-SVI & $28.50 \pm 1.75$ & $18.50$ & $0\%$ & $0.555 \pm 0.029$ & $0.749$ & --- & $1546.2 \pm 32.3$ \\
+ & \textcolor{red}{\textbf{MFM-SVI}} & $12.60 \pm 0.92$ & $2.60$ & $0\%$ & $\mathbf{0.637} \boldsymbol{\pm} \mathbf{0.043}$ & $0.753$ & $-7.98 \pm 0.18$ & $207.1$ \\
+ & \textcolor{teal!85!black}{\textbf{sMFM-SVI}} & $11.90 \pm 0.94$ & $\mathbf{1.90}$ & $0\%$ & $0.621 \pm 0.034$ & $0.743$ & $-8.14 \pm 0.20$ & $79.3$ \\
+ & DP-SVI & $29.60 \pm 1.50$ & $19.60$ & $0\%$ & $0.565 \pm 0.030$ & $\mathbf{0.754}$ & $-6.51 \pm 0.13$ & $78.9$ \\
+ & SFM-SVI ($e_0 = 0.01$) & $29.19 \pm 1.17$ & $19.19$ & $0\%$ & $0.572 \pm 0.027$ & $0.752$ & $-6.56 \pm 0.17$ & $77.6$ \\
+ & SFM-SVI ($e_0 = 1.0$) & $29.20 \pm 1.33$ & $19.20$ & $0\%$ & $0.565 \pm 0.034$ & $0.753$ & $-6.54 \pm 0.15$ & $76.9$ \\
+ & FM-ELBO-SVI & $28.50 \pm 1.75$ & $18.50$ & $0\%$ & $0.555 \pm 0.029$ & $0.749$ & $\mathbf{-6.50} \pm 0.14$ & $1496.1$ \\
-\textsc{DBPedia-14} ($K=14$) ...
- & DP-SVI & $7.70 \pm 0.46$ & $6.30$ & $0\%$ & $0.487 \pm 0.024$ & $0.708$ & $1460.71$ & $151.7 \pm 2.1$ \\
+ & DP-SVI & $46.90 \pm 1.15$ & $32.90$ & $0\%$ & $0.595 \pm 0.019$ & $0.760$ & $\mathbf{1460.86}$ & $105.5 \pm 12.0$ \\
-\textsc{PBMC-8} ($K=8$) ...
- & DP-SVI & $6.50 \pm 0.50$ & $1.50$ & $0\%$ & $0.646 \pm 0.021$ & $0.781$ & $-865.62$ & $41.8 \pm 2.0$ \\
+ & DP-SVI & $6.50 \pm 0.50$ & $1.50$ & $0\%$ & $0.646 \pm 0.021$ & $0.781$ & $-865.63$ & $38.7 \pm 0.5$ \\
```

#### (c) `tab:app_prefix_sorting` (`DP` rows)
```diff
-\textsc{Hetero8} ($8$) & DP-CAVI & $0$ & $6.80 \pm 0.60$ & $1.20$ & $0.796 \pm 0.107$ & $0.912$ & $-4{,}014.8$ \\
- & DP-CAVI & $5$ & $6.60 \pm 0.66$ & $1.40$ & $0.792 \pm 0.097$ & $0.908$ & $-4{,}020.2$ \\
- & DP-CAVI & $25$ & $6.70 \pm 0.64$ & $1.30$ & $0.791 \pm 0.099$ & $0.906$ & $-4{,}021.0$ \\
+\textsc{Hetero8} ($8$) & DP-CAVI & $0$ & $9.77 \pm 1.38$ & $1.77$ & $0.974 \pm 0.023$ & $0.976$ & $-4{,}007.2$ \\
+ & DP-CAVI & $5$ & $8.99 \pm 1.16$ & $0.99$ & $0.983 \pm 0.010$ & $0.982$ & $-3{,}969.9$ \\
+ & DP-CAVI & $25$ & $9.07 \pm 1.04$ & $1.07$ & $0.984 \pm 0.008$ & $0.983$ & $-3{,}964.8$ \\
-\textsc{Pendigits} ($10$) & DP-SVI & $0$ & $6.00 \pm 0.00$ & $4.00$ & $0.439 \pm 0.042$ & $0.634$ & $-97{,}115.9$ \\
- & DP-SVI & $5$ & $6.00 \pm 0.00$ & $4.00$ & $0.439 \pm 0.042$ & $0.634$ & $-97{,}115.7$ \\
- & DP-SVI & $25$ & $6.00 \pm 0.00$ & $4.00$ & $0.439 \pm 0.042$ & $0.634$ & $-97{,}115.2$ \\
+\textsc{Pendigits} ($10$) & DP-SVI & $0$ & $29.19 \pm 1.16$ & $19.19$ & $0.562 \pm 0.028$ & $0.760$ & $-66{,}523.2$ \\
+ & DP-SVI & $5$ & $28.40 \pm 1.35$ & $18.40$ & $0.583 \pm 0.021$ & $0.760$ & $-66{,}659.8$ \\
+ & DP-SVI & $25$ & $28.80 \pm 1.17$ & $18.80$ & $0.565 \pm 0.008$ & $0.752$ & $-66{,}709.3$ \\
-\textsc{CIFAR-10} ($10$) & DP-SVI & $0$ & $5.21 \pm 0.40$ & $4.79$ & $0.472 \pm 0.041$ & $0.711$ & $73{,}051{,}557$ \\
- & DP-SVI & $5$ & $5.21 \pm 0.40$ & $4.79$ & $0.472 \pm 0.041$ & $0.711$ & $73{,}051{,}557$ \\
- & DP-SVI & $25$ & $5.20 \pm 0.40$ & $4.80$ & $0.472 \pm 0.041$ & $0.711$ & $73{,}051{,}559$ \\
+\textsc{CIFAR-10} ($10$) & DP-SVI & $0$ & $18.59 \pm 0.74$ & $8.59$ & $0.781 \pm 0.015$ & $0.851$ & $73{,}072{,}717$ \\
+ & DP-SVI & $5$ & $18.42 \pm 0.81$ & $8.42$ & $0.781 \pm 0.015$ & $0.851$ & $73{,}072{,}792$ \\
+ & DP-SVI & $25$ & $18.29 \pm 0.80$ & $8.29$ & $0.781 \pm 0.015$ & $0.851$ & $73{,}072{,}855$ \\
```

#### (d) `tab:app_ablation_truncT` (`DP-SVI` rows)
```diff
-T=15: & DP-SVI & $6.40 \pm 0.49$ & $3.60$ & $0.454 \pm 0.030$ & $0.639$ & $\mathbf{40.14} \pm 0.22$ & $6.69$ \\
+T=15: & DP-SVI & $15.00 \pm 0.00$ & $5.00$ & $0.692 \pm 0.027$ & $0.787$ & $\mathbf{35.62}$ & $5.94$ \\
-T=25: & DP-SVI & $6.00 \pm 0.00$ & $4.00$ & $0.449 \pm 0.033$ & $0.640$ & $\mathbf{59.92} \pm 0.75$ & $9.99$ \\
+T=25: & DP-SVI & $23.80 \pm 1.17$ & $13.80$ & $0.603 \pm 0.025$ & $0.760$ & $\mathbf{57.46}$ & $9.58$ \\
-T=40: & DP-SVI & $5.80 \pm 0.40$ & $4.20$ & $0.437 \pm 0.036$ & $0.635$ & $\mathbf{90.19} \pm 3.08$ & $15.03$ \\
+T=40: & DP-SVI & $30.02 \pm 0.60$ & $20.02$ & $0.564 \pm 0.015$ & $0.754$ & $\mathbf{86.09}$ & $14.35$ \\
-T=60: & DP-SVI & $6.00 \pm 0.00$ & $4.00$ & $0.438 \pm 0.020$ & $0.629$ & $\mathbf{130.11} \pm 0.23$ & $21.68$ \\
+T=60: & DP-SVI & $29.39 \pm 1.36$ & $19.39$ & $0.578 \pm 0.008$ & $0.757$ & $\mathbf{133.20}$ & $22.20$ \\
-T=80: & DP-SVI & $5.80 \pm 0.40$ & $4.20$ & $0.449 \pm 0.027$ & $0.644$ & $180.28 \pm 0.88$ & $30.05$ \\
+T=80: & DP-SVI & $28.80 \pm 0.75$ & $18.80$ & $0.585 \pm 0.019$ & $0.762$ & $\mathbf{171.36}$ & $28.56$ \\
```

#### (e) Rewritten Paragraph for Appendix `app:diagnostics` (Line 3589)
```latex
\paragraph{Behavior of DP-VI: stick-breaking initialization, local-optimum barriers, and over-clustering.}
An earlier draft of this paper initialized truncated stick-breaking variational factors at $\gamma_{k,1} = \gamma_{k,2} = 1$, which implies $\mathbb{E}[\log \eta_k] = -(k+1)$ on iteration $0$ and starves tail sticks $k \ge 6$ before atoms differentiate---trapping {DP-CAVI}/{DP-SVI} in severe under-clustering local optima (e.g., $\mathbb{E}[K_+] = 6.00$ and $\mathrm{ELBO} = -97{,}337.5$ vs.\ $-77{,}475.2$ when warm-started from {sMFM-SVI} on \textsc{Pendigits}, a $+19{,}862$-nat gap; and $\mathbb{E}[K_+] = 5.01$ and $73{,}050{,}804.9$ vs.\ $73{,}074{,}388.7$ on \textsc{CIFAR-10}, a $+23{,}584$-nat gap; confirmed across 3 seeds in \texttt{diag\_dp\_warmstart.py}). Importantly, this collapse was \emph{not} caused by the stick-breaking prior overwhelming the likelihood at the global optimum. Replacing the initialization with exact uniform sticks $\gamma_{k,1} = 1$, $\gamma_{k,2} = T - k$ (so that $\mathbb{E}[\log \eta_k] = \psi(1) - \psi(T)$ matches the uniform initialization of {MFM}, {sMFM}, and {SFM}) completely eliminates this artificial under-clustering across all benchmarks and reveals the classical over-clustering inconsistency of Dirichlet process mixtures \citep{Miller2013}: {DP-VI} learns large $\alpha_{\mathrm{DP}}$ and tracks {SFM-VI} closely ($\mathbb{E}[K_+] = 9.77$ on \textsc{Hetero8}, $5.30$ on \textsc{Thyroid}, $12.70$ on \textsc{Soil}, $18.49$ on \textsc{CIFAR-10}, $29.60$ on \textsc{Pendigits}, and $46.90$ on \textsc{DBPedia-14}), and on well-specified \textsc{Hetero8} its cluster count grows monotonically with sample size from $7.20$ ($N=500$) to $23.33$ ($N=50{,}000$), whereas dynamic MFM concentrates around $K_{\mathrm{true}} = 8$.
```

*(Note: Also update Sections 5, 6.1, 6.2, and `fig:app_hetero8_n_scaling` text so every mention of DP "under-clustering/collapsing" is replaced with DP **over-clustering** at the exact fixed numbers above, and regenerate `fig_CAVI_compare`, `fig_SVI_compare`, `fig_truncation_T`, and `fig_hetero8_n_scaling` from the new DP CSVs before camera-ready submission.)*

---

## Section 2 — Major Weakness 1: Shared-Atom Decoupling & `Soil` / `Pendigits` ELBO Paradox

### 2.1 Full `Soil` Student-$t$ ELBO Parity (`elbo_paradox/meta.json`)
Evaluating a converged `CAVI_TiedMFM_StudentTIndep` state inside `CAVI_MFM_StudentTIndep`'s ELBO on the full `Soil` dataset ($N = 2{,}000, T = 20$) yields **bit-for-bit identical** values:
- `L_tied = -5015.822726484129`
- `L_untied = -5015.822726484129`
- `diff_L = 0.000e+00` (`diff_kp = 3.953e-06` from Monte Carlo $K_+$ sampling)

Thus there is **zero** Student-$t$ latent-scale $q(u_{n,k})$ ELBO accounting bug.

### 2.2 `Soil` Warm-Start Diagnostic & `FM-ELBO` $k$-Curve (5 trials)
Sources: `experiments/diagnostics/elbo_paradox/soil_summary.csv` and `soil_fm_curve_mean.csv`.

| Method / Condition | Final ELBO ($\pm$ SD) | Init ELBO | $\mathbb{E}[K_+]$ ($\pm$ SD) | $K_{\mathrm{MAP}}$ | PLL | ARI (fit) | ARI (held) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sMFM_dyn_su25` | $-3547.83 \pm 8.54$ | — | $8.00 \pm 2.00$ | $8.2$ | $-1.579$ | $0.529$ | $0.529$ |
| `MFM_dyn_su5` | $-3592.14 \pm 62.23$ | — | $5.60 \pm 1.14$ | $5.6$ | $-1.639$ | $0.560$ | $0.576$ |
| `MFM_dyn_su25` | $-3632.23 \pm 71.69$ | — | $5.00 \pm 1.00$ | $5.0$ | $-1.677$ | $0.497$ | $0.506$ |
| `MFM_stat1_su5` | $-3591.33 \pm 62.35$ | — | $5.60 \pm 1.14$ | $5.6$ | $-1.639$ | $0.560$ | $0.576$ |
| `FMELBO_stat1` | $-3529.19 \pm 0.31$ | — | $8.60 \pm 0.55$ | $8.6$ | $-1.563$ | $0.519$ | $0.542$ |
| `warm_MFM_dyn_from_sMFM` | **$-3547.82 \pm 8.54$** | $-3547.83$ | $8.00 \pm 2.00$ | $8.2$ | $-1.579$ | $0.528$ | $0.529$ |
| `warm_MFM_stat1_from_FMELBO` | **$-3528.69 \pm 0.26$** | $-3529.19$ | $8.60 \pm 0.55$ | $8.6$ | $-1.563$ | $0.516$ | $0.537$ |
| `warm_MFM_dyn_from_FMELBO` | **$-3530.31 \pm 0.40$** | $-3531.31$ | $8.60 \pm 0.55$ | $8.6$ | $-1.563$ | $0.516$ | $0.538$ |

**Key `Soil` `FM-ELBO` $k$-curve excerpts (`soil_fm_curve_mean.csv`):**

| $k$ | $\mathcal{L}_k$ | $\log p_T(k) + \mathcal{L}_k$ | $\mathbb{E}[K_+]$ | PLL | ARI (fit) | ARI (held) |
|---:|---:|---:|---:|---:|---:|---:|
| $4$ | $-3685.20$ | $-3688.25$ | $4.00$ | $-1.734$ | $0.475$ | $0.482$ |
| $5$ | $-3592.23$ | $-3595.88$ | $5.00$ | $-1.652$ | **$0.663$** | **$0.682$** |
| $6$ | $-3545.17$ | $-3549.36$ | $6.00$ | $-1.613$ | $0.565$ | $0.581$ |
| $7$ | $-3528.29$ | $-3532.96$ | $7.00$ | $-1.594$ | $0.533$ | $0.557$ |
| $8$ | $-3521.28$ | $-3526.40$ | $8.00$ | $-1.572$ | $0.527$ | $0.546$ |
| **$9$** | **$-3519.97$** | **$-3525.49$** | $9.00$ | $-1.556$ | $0.514$ | $0.539$ |
| $10$ | $-3526.07$ | $-3531.97$ | $10.00$ | $-1.549$ | $0.488$ | $0.483$ |
| $13$ | $-3544.88$ | $-3551.76$ | $11.40$ | **$-1.542$** | $0.454$ | $0.444$ |
| $20$ | $-3592.99$ | $-3601.60$ | $12.80$ | $-1.543$ | $0.441$ | $0.432$ |

**Verdict on `Soil`:** The 44.3-nat gap between `sMFM-CAVI` ($-3547.83$) and `MFM-CAVI` ($-3592.14$) is **purely multi-restart optimization variance / `sort_until` trajectory**. Warm-starting `MFM-CAVI` from `sMFM-CAVI` preserves the exact basin ($-3547.8249$), and warm-starting `MFM-CAVI (Static γ=1)` from `FM-ELBO` slightly **exceeds** `FM-ELBO` ($-3528.69$ vs. $-3529.19$). Under Student's $t$ misspecification on `Soil`, semantic ARI peaks at $k = 5$ ($0.663$ fit / $0.682$ held), ELBO peaks at $k = 9$ ($-3525.49$), and held-out PLL continues improving to $k = 13$ ($-1.542$).

### 2.3 `Pendigits` Warm-Start, `qk_warmup`, and `FM-ELBO-SVI` $k$-Curve (5 seeds)
Sources: `experiments/diagnostics/elbo_paradox/pendigits_summary.csv` and `pendigits_fm_curve_mean.csv`.

| Method / Condition | Final ELBO ($\pm$ SD) | Init ELBO | $\mathbb{E}[K_+]$ ($\pm$ SD) | $K_{\mathrm{MAP}}$ | PLL | ARI | AMI |
|---|---:|---:|---:|---:|---:|---:|---:|
| `MFM_dyn_w3` | $-76705.24 \pm 1519.38$ | — | $13.20 \pm 0.45$ | $13.6$ | $-7.842$ | **$0.657$** | **$0.765$** |
| `MFM_stat1_w3` | $-76814.38 \pm 1573.65$ | — | $13.20 \pm 0.45$ | $13.6$ | $-7.847$ | $0.654$ | $0.761$ |
| `sMFM_dyn_w3` | $-78915.34 \pm 858.71$ | — | $12.20 \pm 1.10$ | $12.2$ | $-8.075$ | $0.635$ | $0.748$ |
| `sMFM_stat1_w3` | $-78921.25 \pm 852.87$ | — | $12.20 \pm 1.10$ | $12.2$ | $-8.075$ | $0.635$ | $0.749$ |
| `sMFM_dyn_w10` | $-78718.86 \pm 1497.83$ | — | $12.40 \pm 1.14$ | $12.4$ | $-8.061$ | $0.622$ | $0.749$ |
| `sMFM_stat1_w10` | $-78173.40 \pm 828.97$ | — | $12.40 \pm 0.55$ | $12.4$ | $-7.985$ | $0.625$ | $0.745$ |
| `sMFM_dyn_w30` | $-79119.08 \pm 2153.57$ | — | $12.60 \pm 0.55$ | $13.2$ | $-8.071$ | $0.627$ | $0.753$ |
| `sMFM_stat1_w30` | $-78863.05 \pm 2191.05$ | — | $12.60 \pm 0.55$ | $13.6$ | $-8.047$ | $0.631$ | $0.754$ |
| `sMFM_dyn_w50` | $-79566.62 \pm 2388.39$ | — | $12.20 \pm 0.45$ | $13.0$ | $-8.153$ | $0.631$ | $0.752$ |
| `sMFM_stat1_w50` | $-79590.89 \pm 2384.61$ | — | $12.20 \pm 0.45$ | $13.0$ | $-8.153$ | $0.630$ | $0.752$ |
| `FMELBO_stat1` | $-66087.09 \pm 355.58$ | — | $27.80 \pm 1.64$ | $31.4$ | $-6.546$ | $0.561$ | $0.752$ |
| `warm_sMFM_stat1_qKpoint` | **$-65915.64 \pm 504.43$** | $-66087.09$ | $25.40 \pm 0.89$ | $31.4$ | **$-6.512$** | $0.540$ | $0.739$ |
| `warm_sMFM_stat1_qKuniform` | $-66126.15 \pm 395.80$ | $-507330.30$ | $25.20 \pm 0.84$ | $26.4$ | $-6.546$ | $0.541$ | $0.741$ |
| `warm_MFM_stat1_qKpoint` | **$-65915.64 \pm 504.43$** | $-66087.09$ | $25.40 \pm 0.89$ | $31.4$ | **$-6.512$** | $0.540$ | $0.739$ |
| `warm_MFM_stat1_qKuniform` | $-66110.71 \pm 411.77$ | $-507330.30$ | $25.39 \pm 0.89$ | $26.6$ | $-6.546$ | $0.538$ | $0.739$ |

**Selected points of the `Pendigits` `FM-ELBO-SVI` $k$-curve (`pendigits_fm_curve_mean.csv`):**

| $k$ | $\mathcal{L}_k$ | $\log p_T(k) + \mathcal{L}_k$ | $\mathbb{E}[K_+]$ (held) | PLL | ARI | AMI |
|---:|---:|---:|---:|---:|---:|---:|
| $8$ | $-87293.49$ | $-87298.61$ | $8.00$ | $-9.038$ | $0.527$ | $0.692$ |
| $10$ | $-81166.35$ | $-81172.25$ | $10.00$ | $-8.341$ | $0.614$ | $0.738$ |
| $12$ | $-76636.35$ | $-76642.92$ | $12.00$ | $-7.844$ | $0.671$ | $0.774$ |
| $13$ | $-75601.70$ | $-75608.58$ | $13.00$ | $-7.725$ | $0.682$ | $0.779$ |
| **$15$** | $-73962.56$ | $-73969.99$ | $15.00$ | $-7.536$ | **$0.694$** | **$0.789$** |
| $20$ | $-70088.93$ | $-70097.54$ | $19.80$ | $-7.058$ | $0.628$ | $0.770$ |
| $25$ | $-68209.38$ | $-68218.94$ | $24.17$ | $-6.806$ | $0.613$ | $0.764$ |
| $30$ | $-66595.19$ | $-66605.55$ | $27.60$ | $-6.610$ | $0.561$ | $0.744$ |
| **$34$** | **$-66377.44$** | **$-66388.36$** | $29.30$ | **$-6.557$** | $0.569$ | $0.752$ |
| $35$ | $-66713.17$ | $-66724.22$ | $28.80$ | $-6.582$ | $0.575$ | $0.757$ |

**Verdict on `Pendigits`:** Exact ELBO parity is confirmed (`warm_*_stat1_qKpoint` init ELBO = `-66,087.093239` == `FMELBO_stat1`). Even under the *exact same* static $\gamma=1$ generative model, random-init `sMFM-SVI` / `MFM-SVI` settle into a $K_+ \approx 12.2\text{–}13.2$ basin (`ELBO ≈ -76.7k to -79.6k`, `PLL ≈ -7.84 to -8.15`, `ARI ≈ 0.625–0.657`) regardless of `qk_warmup` $\in \{3, 10, 30, 50\}$, whereas `FM-ELBO-SVI`, fixed `DP-SVI`, `SFM-SVI`, and warm-started `MFM`/`sMFM` all reside in the higher-ELBO/higher-PLL density-estimation basin ($K_+ \approx 25\text{–}31$, `ELBO ≈ -65.9k to -66.1k`, `PLL ≈ -6.51 to -6.55`, `ARI ≈ 0.538–0.572`). Crucially, warm-starting `MFM`/`sMFM` at $k = 28$ keeps them there (`-65,915.64`, $+171.5$ nats *above* `FMELBO_stat1`). Thus this is a genuine **density-estimation vs. semantic-clustering trade-off under model misspecification**, driven by shared-atom / coupled-$q(K)$ optimization hysteresis rather than a tighter ELBO global optimum.

### 2.4 10-Seed `Pendigits` Held-Out PLL (`pendigits_pll/summary.csv`)

| Method | $\mathbb{E}[K_+]$ ($\pm$ SD) | $\mathrm{MAE}(K_+)$ | ARI ($\pm$ SD) | AMI | Held-out PLL ($\pm$ SD) | Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| `MFM-SVI` | $12.60 \pm 0.92$ | $2.60$ | **$0.637 \pm 0.043$** | $0.753$ | $-7.979 \pm 0.183$ | $207.1$ |
| `sMFM-SVI` | $11.90 \pm 0.94$ | **$1.90$** | $0.621 \pm 0.034$ | $0.743$ | $-8.143 \pm 0.204$ | $79.3$ |
| `DP-SVI` (fixed) | $29.60 \pm 1.50$ | $19.60$ | $0.565 \pm 0.030$ | **$0.754$** | $-6.507 \pm 0.130$ | $78.9$ |
| `SFM-SVI` ($e_0=0.01$) | $29.19 \pm 1.17$ | $19.19$ | $0.572 \pm 0.027$ | $0.752$ | $-6.565 \pm 0.173$ | $77.6$ |
| `SFM-SVI` ($e_0=1.0$) | $29.20 \pm 1.33$ | $19.20$ | $0.565 \pm 0.034$ | $0.753$ | $-6.538 \pm 0.151$ | $76.9$ |
| `FM-ELBO-SVI` | $28.50 \pm 1.75$ | $18.50$ | $0.555 \pm 0.029$ | $0.749$ | **$-6.499 \pm 0.135$** | $1496.1$ |

### 2.5 Recommended LaTeX Snippets for Weakness 1

#### (a) New paragraph for Section 3.4 / 3.5 ("Shared-Atom Coupling and Optimization Dynamics")
```latex
\paragraph{Shared-Atom Coupling and Optimization Hysteresis.}
Because the shared-atom KL terms $-\sum_{k=1}^{T}\mathrm{KL}\big(q(\bm{\theta}_k)\,\|\,f(\bm{\theta}_k)\big)$ sit outside the $\kappa$-sum in the $q(K)$ update, each within-sweep update of $q(K)$ compares candidate cardinalities conditioned on the \emph{current} shared atoms (relying on the Dirichlet prior penalty and $\log p_T(\kappa)$ to regularize $K$), whereas multi-restart selection maximizes the full objective including all atom KLs. Under misspecified real data, this coupling can induce optimization hysteresis: on \textsc{Pendigits}, random-init {MFM-SVI}/{sMFM-SVI} remain in a higher-ARI, lower-ELBO/PLL semantic-digit basin ($\mathbb{E}[K_+] \approx 12$--$13$) while warm-starting from {FM-ELBO-SVI} retains the higher-ELBO/PLL density-estimation basin ($\mathbb{E}[K_+] \approx 25$--$31$; Appendix~\ref{app:diagnostics}).
```

#### (b) Transparent framing for Sections 5–6 and Appendix `app:diagnostics`
- **On `Soil`:** Explicitly state that `sMFM-CAVI` ($-3{,}547.8$) outperforming `MFM-CAVI` ($-3{,}592.1$) reflects multi-restart optimization variance rather than variational family expressivity (verified bit-for-bit Student-$t$ ELBO parity `diff = 0.000e+00`, and warm-starting `MFM-CAVI` from `sMFM-CAVI` preserves $-3{,}547.8$; warm-starting `MFM-CAVI (Static γ=1)` from `FM-ELBO` reaches $-3{,}528.7$ vs.\ $-3{,}529.2$ for `FM-ELBO`). Note the density-vs.-clustering trade-off: `MFM-CAVI` achieves higher ARI ($0.560$ fit / $0.577$ held-out) while `FM-ELBO` / `SFM-CAVI` / fixed `DP-CAVI` achieve better held-out PLL ($-1.57$ to $-1.54$ vs.\ $-1.64$).
- **On `Pendigits`:** Populate `tab:app_svi_full` with the 10-seed PLL column above, and explicitly state that `MFM-SVI`/`sMFM-SVI` deliver higher digit-level ARI ($0.637$/$0.621$) and tighter $K_+$ ($12.60$/$11.90$), whereas `FM-ELBO-SVI`, fixed `DP-SVI`, and `SFM-SVI` attain strictly higher ELBO ($\approx -66.1\text{k}$ vs.\ $-76.7\text{k}$ to $-78.9\text{k}$) and held-out PLL ($-6.50$ to $-6.56$ vs.\ $-7.98$ to $-8.14$) by modeling non-Gaussian digit sub-modes with $28.5$--$29.6$ components.

---

## Section 3 — Major Weakness 3: Baseline Fairness, Posterior Fidelity vs. `TS`, Sorting, and Calibrated vMF Claims

### 3.1 Dynamic-Prior Exhaustive Baseline: `FM-ELBO-Dyn` (`fmelbo_dyn/summary.csv`, 10 trials)
Self-tests all passed (`k0=1`, strict monotonicity, and exact `FixedDyn vs CAVI_MFM(point-mass k=4)` diff `0.000e+00`).

| Benchmark ($K_{\mathrm{true}}$) | $\mathbb{E}[K_+]$ ($\pm$ SD) | $\mathrm{MAE}(K_+)$ | Exact (%) | ARI ($\pm$ SD) | Held ARI ($\pm$ SD) | AMI | BalAcc | Stern MAE | PLL ($\pm$ SD) | $\hat{\alpha}_\eta$ | Time (s) | Speedup of `MFM` / `sMFM` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Hetero8` ($8$) | $8.00 \pm 0.00$ | $0.00$ | $100\%$ | $0.988 \pm 0.008$ | — | $0.987$ | — | — | $-7.517 \pm 0.043$ | $15.37$ | $70.02 \pm 8.62$ | $6.3\times$ / $12.7\times$ |
| `Thyroid` ($3$) | $3.00 \pm 0.00$ | $0.00$ | $100\%$ | $0.878 \pm 0.000$ | — | $0.809$ | — | — | — | $3.69$ | $70.55 \pm 2.44$ | $3.2\times$ / $7.2\times$ |
| `Fear` ($2$) | $2.00 \pm 0.00$ | $0.00$ | $100\%$ | — | — | — | — | $0.0235 \pm 0.0000$ | — | $5.03$ | $2.49 \pm 0.39$ | $2.5\times$ / $19.2\times$ |
| `Soil` ($6$) | $8.30 \pm 0.46$ | $2.30$ | $0\%$ | $0.524 \pm 0.012$ | $0.545 \pm 0.011$ | $0.633$ | — | — | $-1.568 \pm 0.007$ | $10.79$ | $896.55 \pm 22.69$ | $11.5\times$ / $23.3\times$ |
| `Imbal6` ($6$) | $6.10 \pm 0.30$ | $0.10$ | $90\%$ | $0.963 \pm 0.011$ | — | $0.951$ | $0.989$ | — | — | $4.86$ | $192.27 \pm 54.47$ | — |

**Key takeaway:** Comparing static `FM-ELBO` vs. `FM-ELBO-Dyn` isolates the **dynamic prior** gains cleanly: on skewed `Imbal6`, dynamic scaling achieves $90\%$ exact recovery, $\mathrm{ARI}=0.963$, and $\mathrm{BalAcc}=0.989$, and on `Fear` it improves `Stern_MAE` from $0.0245$ to $0.0235$ (matching `MFM-CAVI`/`sMFM-CAVI`). Meanwhile, coupled single-run `MFM-CAVI` and `sMFM-CAVI` match `FM-ELBO-Dyn` on well-specified/clean datasets while running **$2.5\times\text{–}11.5\times$** and **$7.2\times\text{–}23.3\times$** faster, respectively.

### 3.2 Quantitative Posterior Fidelity vs. R `TS` (`ts_posterior_fidelity/table_ts_fidelity.tex`)
5 trials per benchmark ($15{,}000$ sweeps, $20\%$ burn-in, $K_{\max}=100$). Verbatim exported LaTeX table:

```latex
\begin{table}[h!]
\centering
\caption{Quantitative posterior fidelity of \textsc{MFM-CAVI} and \textsc{sMFM-CAVI} relative to the reference R telescoping sampler (\textsc{TS}) across 5 trials ($15{,}000$ sweeps, $20\%$ burn-in, $K_{\max}=100$).}
\label{tab:app_ts_fidelity}
\resizebox{\linewidth}{!}{%
\begin{tabular}{llccccccc}
\toprule
Benchmark & Method & $\mathrm{TV}(K)$ & $\mathrm{TV}(K_+)$ & $\alpha_\eta$ (VI mean $\pm$ SD) & $\alpha_\eta$ (TS mean $\pm$ SD) & $W_1(\alpha_\eta)$ & PSM MAE & PSM Rel.\ Frob. \\
\midrule
\textsc{Fear} & MFM-CAVI & $0.650 \pm 0.050$ & $0.600 \pm 0.056$ & $5.01 \pm 3.54$ & $6.95 \pm 52.11$ & $4.30$ & $0.1192$ & $0.3007$ \\
 & sMFM-CAVI & $0.650 \pm 0.050$ & $0.600 \pm 0.055$ & $5.01 \pm 3.54$ & $6.95 \pm 52.11$ & $4.27$ & $0.1192$ & $0.3008$ \\
\midrule
\textsc{Hetero8} & MFM-CAVI & $0.600 \pm 0.489$ & $0.200 \pm 0.400$ & $11.16 \pm 3.84$ & $547.15 \pm 1490.29$ & $537.09$ & $0.0014$ & $0.0416$ \\
 & sMFM-CAVI & $0.001 \pm 0.000$ & $0.000 \pm 0.000$ & $15.27 \pm 5.40$ & $547.15 \pm 1490.29$ & $533.01$ & $0.0013$ & $0.0303$ \\
\midrule
\textsc{Thyroid} & MFM-CAVI & $0.218 \pm 0.016$ & $0.011 \pm 0.022$ & $3.66 \pm 2.11$ & $2.38 \pm 2.18$ & $1.33$ & $0.0094$ & $0.0475$ \\
 & sMFM-CAVI & $0.218 \pm 0.016$ & $0.011 \pm 0.022$ & $3.66 \pm 2.11$ & $2.38 \pm 2.18$ & $1.32$ & $0.0094$ & $0.0475$ \\
\bottomrule
\end{tabular}%
}
\end{table}
```

**Interpretation notes for Appendix `app:diagnostics` / Section 5:**
- On well-specified **`Hetero8`**, `sMFM-CAVI` matches `TS` essentially exactly on $K$, $K_+$, and the co-clustering matrix (`TV(K)=0.0007`, `TV(K+)=0.0000`, `PSM_MAE=0.0013`, `PSM_RelFrob=0.0303`). `MFM-CAVI` matches the PSM (`0.0014` / `0.0416`) while placing mass on $K=9$ with an empty component in 3/5 trials (`TV(K)=0.600`, `TV(K+)=0.200`). Notably, because balanced mixture weights leave the likelihood of $\alpha_\eta$ weakly identified on the right tail, MCMC exhibits a massive heavy tail for $\alpha_\eta$ ($547.15 \pm 1490.29$), whereas reverse-KL mean-field VI concentrates tightly at $11.16 \pm 3.84$ (`MFM-CAVI`) / $15.27 \pm 5.40$ (`sMFM-CAVI`).
- On **`Thyroid`**, both VI variants yield `TV(K+)=0.011`, `PSM_MAE=0.0094`, `PSM_RelFrob=0.0475`, and `VI E[alpha]=3.66 ± 2.11` vs. `TS=2.38 ± 2.18` ($W_1=1.32\text{–}1.33$).
- On small-$N$ categorical **`Fear`** ($N=93$), MCMC exhibits broad right-skewed tails on $K$, $K_+$, and $\alpha_\eta$ ($6.95 \pm 52.11$), giving `TV(K)=0.650`, `TV(K+)=0.600`, and `PSM_MAE=0.1192`.

### 3.3 ELBO-Gated & Unified Atom Sorting (`elbo_gated_sorting/summary.csv`)
Self-tests verified zero negative steps from iteration 1 and active rejection of decreasing permutations (`MFM-CAVI(su=10,gated)`: `229 steps, neg=0, worst=0.0, acc=14/14`; `sMFM-CAVI(su=10,gated,mono)`: `207 steps, neg=0, worst=0.0, acc=13/16`).

| Benchmark | Method | Config | $n$ | $\mathbb{E}[K_+]$ ($\pm$ SD) | Exact (%) | ARI ($\pm$ SD) | Final ELBO | `neg_1e8` / worst drop | Sort Accepts / Proposals (rate) | Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Hetero8` | `MFM-CAVI` | `default_su5_ungated` | 10 | $8.10 \pm 0.30$ | $90\%$ | $0.988 \pm 0.007$ | $-3956.69$ | `0` / `0.0` | — | $11.13$ |
| `Hetero8` | `MFM-CAVI` | `unified_su10_ungated` | 10 | $8.00 \pm 0.00$ | $100\%$ | $0.988 \pm 0.008$ | $-3953.90$ | `0` / `0.0` | — | $12.50$ |
| `Hetero8` | `MFM-CAVI` | **`unified_su10_gated`** | 10 | **$8.00 \pm 0.00$** | **$100\%$** | **$0.988 \pm 0.008$** | **$-3953.33$** | **`0` / `0.0`** | $378/388$ ($97.4\%$) | $12.54$ |
| `Hetero8` | `sMFM-CAVI` | `default_su25_ungated` | 10 | $8.00 \pm 0.00$ | $100\%$ | $0.988 \pm 0.008$ | $-3953.33$ | `0` / `0.0` | — | $5.16$ |
| `Hetero8` | `sMFM-CAVI` | `unified_su10_ungated` | 10 | $8.20 \pm 0.39$ | $80\%$ | $0.987 \pm 0.008$ | $-3955.62$ | `0` / `0.0` | — | $5.56$ |
| `Hetero8` | `sMFM-CAVI` | `unified_su10_gated_approx` | 10 | $8.20 \pm 0.39$ | $80\%$ | $0.987 \pm 0.008$ | $-3956.18$ | `0` / `0.0` | $416/418$ ($99.5\%$) | $5.93$ |
| `Hetero8` | `sMFM-CAVI` | `unified_su10_gated_mono` | 10 | $8.20 \pm 0.39$ | $80\%$ | $0.987 \pm 0.008$ | $-3956.18$ | `0` / `0.0` | $416/418$ ($99.5\%$) | $6.26$ |
| `Soil` | `MFM-CAVI` | `default_su5_ungated` | 10 | $5.70 \pm 0.90$ | $40\%$ | $0.560 \pm 0.077$ | $-3591.11$ | `0` / `0.0` | — | $65.44$ |
| `Soil` | `MFM-CAVI` | `unified_su10_ungated` | 10 | $5.20 \pm 0.87$ | $50\%$ | $0.525 \pm 0.079$ | $-3635.08$ | `0` / `0.0` | — | $61.92$ |
| `Soil` | `MFM-CAVI` | `unified_su10_gated` | 10 | $5.50 \pm 0.81$ | $40\%$ | $0.541 \pm 0.088$ | $-3597.29$ | `0` / `0.0` | $353/355$ ($99.4\%$) | $61.72$ |
| `Soil` | `sMFM-CAVI` | `default_su25_ungated` | 10 | $7.50 \pm 1.69$ | $30\%$ | $0.528 \pm 0.058$ | $-3560.54$ | `0` / `0.0` | — | $28.73$ |
| `Soil` | `sMFM-CAVI` | `unified_su10_ungated` | 10 | $7.90 \pm 1.97$ | $30\%$ | $0.518 \pm 0.060$ | $-3560.28$ | `0` / `0.0` | — | $28.64$ |
| `Soil` | `sMFM-CAVI` | `unified_su10_gated_approx` | 10 | $7.70 \pm 1.90$ | $50\%$ | $0.541 \pm 0.046$ | $-3552.38$ | `0` / `0.0` | $424/425$ ($99.8\%$) | $26.76$ |
| `Soil` | `sMFM-CAVI` | **`unified_su10_gated_mono`** | 10 | **$7.10 \pm 1.58$** | **$60\%$** | **$0.542 \pm 0.036$** | **$-3548.39$** | **`0` / `0.0`** | $422/423$ ($99.8\%$) | $28.09$ |
| `Pendigits` | `MFM-SVI` | `default_su5_ungated` | 5 | $13.20 \pm 0.40$ | $0\%$ | $0.657 \pm 0.042$ | $-76705.24$ | — | — | $198.23$ |
| `Pendigits` | `MFM-SVI` | `unified_su10_ungated` | 5 | $12.60 \pm 0.80$ | $0\%$ | $0.593 \pm 0.069$ | $-78605.21$ | — | — | $203.26$ |
| `Pendigits` | `MFM-SVI` | `unified_su10_gated` | 5 | $11.40 \pm 1.02$ | $20\%$ | $0.609 \pm 0.053$ | $-80248.93$ | — | $630/675$ ($93.3\%$) | $206.49$ |
| `Pendigits` | `sMFM-SVI` | `default_su25_ungated` | 5 | $12.20 \pm 0.98$ | $0\%$ | $0.635 \pm 0.039$ | $-78915.34$ | — | — | $80.02$ |
| `Pendigits` | `sMFM-SVI` | `unified_su10_ungated` | 5 | $12.20 \pm 0.98$ | $0\%$ | $0.635 \pm 0.039$ | $-78915.34$ | — | — | $77.25$ |
| `Pendigits` | `sMFM-SVI` | `unified_su10_gated` | 5 | $11.20 \pm 0.75$ | $20\%$ | $0.606 \pm 0.012$ | $-81092.76$ | — | $510/578$ ($88.2\%$) | $75.65$ |

*(Note: `diag_elbo_gated_sorting.py` monitors post-iteration full-step ELBO changes for CAVI (`hist[j][1] - hist[j-1][1]`); `Pendigits` SVI runs with `elbo_every=0` so `total_steps=0` in that table. Under `elbo_gated_sort=True`, decreasing sort permutations are explicitly rejected inside `_reorder_atoms` — preventing any intermediate ELBO drop during sorting while preserving or improving `Hetero8 MFM-CAVI` (100% exact, $+3.4$ nats) and `Soil sMFM-CAVI` (60% exact, $+12.2$ nats under `mono`). On `Hetero8 sMFM-CAVI`, stopping sorting early at `su=10` yields $80\%$ exact vs.\ $100\%$ at `su=25`, and on stochastic mini-batch `Pendigits` SVI, gating on noisy batch ELBOs lowers final ELBO by $\sim 2.2\text{k}\text{–}3.5\text{k}$ nats while improving exact-count rate to $20\%$.)*

**Recommendation:** Enable `elbo_gated_sort=True` as the default for **full-batch CAVI** (zero overhead, strict monotonicity from iteration 1, improved `Hetero8 MFM-CAVI` and `Soil sMFM-CAVI`), and keep ungated sorting for mini-batch SVI (or gate only on a fixed validation subsample) to avoid rejecting valid reorderings due to mini-batch noise.

### 3.4 Calibrated `DBPedia-14` vMF Claims (Section 6.1 & Appendix `app:vmf_diagnostics`)

**Critical finding from fixing `DPWeights._init_weights_prior`:**  
The earlier observation in Appendix `app:vmf_diagnostics` that `DP-SVI` attained `ARI = 0.687` ($K_+ = 12.34$) at $\kappa = 20$ on `DBPedia-14` was **entirely an artifact of the buggy stick initialization starving tail sticks**. With exact uniform stick initialization (`dp_fixed_benchmarks/vmf_{cifar,dbpedia}_summary.csv`), `DP-SVI` saturates near $T = 50$ across **all** $\kappa \in [8, 100]$ on `DBPedia-14`:

| Comparison | `sMFM-SVI` (from `tab:app_vmf_sweep` / `tab:app_vmf_per_method`) | **Fixed `DP-SVI`** | `SFM-SVI` ($e_0=0.01$) |
|---|---|---|---|
| `CIFAR-10` fixed $\kappa=12$ | $K_+=11.33$, `ARI=0.798`, `CosSil=0.164` | $K_+=19.38$, `ARI=0.751`, `CosSil=0.145` | $K_+=18.89$, `ARI=0.752`, `CosSil=0.145` |
| `CIFAR-10` `argmax CosSil` | $\kappa^*=16$: $K_+=13.00$, `MAE=3.00`, **`ARI=0.864`**, `CosSil=0.169` | $\kappa^*=16$: $K_+=22.41$, `MAE=12.41`, `ARI=0.709`, `CosSil=0.145` | $\kappa^*=10$: $K_+=16.54$, `MAE=6.54`, `ARI=0.804`, `CosSil=0.145` |
| `CIFAR-10` best oracle $\kappa$ | $\kappa=16$: **`ARI=0.864`** ($K_+=13.00$) | $\kappa=10$: `ARI=0.804` ($K_+=17.30$) | $\kappa=10$: `ARI=0.804` ($K_+=16.54$) |
| `DBPedia-14` fixed $\kappa=12$ | $K_+=20.67$, **`ARI=0.645`**, `CosSil=0.066` | $K_+=47.24$, `ARI=0.605`, `CosSil=0.053` | $K_+=47.22$, `ARI=0.605`, `CosSil=0.053` |
| `DBPedia-14` `argmax CosSil` | $\kappa^*=10$: $K_+=15.33$, **`MAE=1.33`**, `ARI=0.593`, `CosSil=0.073` | $\kappa^*=100$: $K_+=50.00$, `MAE=36.00`, `ARI=0.436`, `CosSil=0.062` | $\kappa^*=100$: $K_+=50.00$, `MAE=36.00`, `ARI=0.436`, `CosSil=0.062` |
| `DBPedia-14` best oracle $\kappa$ | $\kappa=16$: **`ARI=0.650`** ($K_+=25.33$) | $\kappa=10$: `ARI=0.616` ($K_+=48.78$) | $\kappa=10$: `ARI=0.615` ($K_+=48.77$) |

*(Note: on `DBPedia-14` at $\kappa=20$, fixed `DP-SVI` gets `K+=49.35`, `MAE=35.35`, `ARI=0.532`, `CosSil=0.048` — virtually identical to `SFM-SVI` at `K+=49.35`, `ARI=0.532`, `CosSil=0.048`.)*

#### Recommended LaTeX Diff for Section 6.1 (Line 1433)
```diff
-For the two spherical vMF benchmarks, the shared concentration $\kappa = 12$ is selected strictly without ground-truth labels within the unsupervised cosine-silhouette and cross-seed-stability plateau of {sMFM-SVI}; confirming that {sMFM-SVI} retains a clear ARI and $\mathrm{MAE}(K_+)$ advantage on \textsc{CIFAR-10} and a substantial $\mathrm{MAE}(K_+)$ advantage (with matched ARI) on \textsc{DBPedia-14} is provided in Appendix~\ref{app:vmf_diagnostics} (Tables~\ref{tab:app_vmf_sweep} and~\ref{tab:app_vmf_per_method}). As in CAVI, equipping {DP-SVI} with matched weight-descending stick reordering leaves its under-clustering unchanged on both \textsc{Pendigits} and \textsc{CIFAR-10} (Table~\ref{tab:app_prefix_sorting}, Appendix~\ref{app:ablations}).
+For the two spherical vMF benchmarks, the shared concentration $\kappa = 12$ is selected strictly without ground-truth labels within the unsupervised cosine-silhouette and cross-seed-stability plateau of {sMFM-SVI}. Across both fixed $\kappa = 12$, per-method label-free \texttt{CosSil} selection ($\kappa^*$), and oracle $\kappa$ (Tables~\ref{tab:app_vmf_sweep} and~\ref{tab:app_vmf_per_method}, Appendix~\ref{app:vmf_diagnostics}), {sMFM-SVI} outperforms properly initialized {DP-SVI} and {SFM-SVI} on both \textsc{CIFAR-10} ($\kappa^* = 16$: $\mathrm{ARI} = 0.864$, $\mathrm{MAE}(K_+) = 3.00$ vs.\ $0.709$/$12.41$ for {DP-SVI} and $0.804$/$6.54$ for {SFM-SVI}) and \textsc{DBPedia-14} ($\kappa^* = 10$: $\mathrm{ARI} = 0.593$, $\mathrm{MAE}(K_+) = 1.33$ vs.\ $0.436$/$36.00$ for both {DP-SVI} and {SFM-SVI} at $\kappa^* = 100$; at $\kappa = 12$, $0.645$ vs.\ $0.605$, and oracle peak $0.650$ vs.\ $0.616$/$0.615$). Notably, once {DP-SVI}'s stick-breaking initialization is corrected to uniform weights, {DP-SVI} tracks {SFM-SVI} closely across all $\kappa \in [8, 100]$ and no longer collapses to $K_+ \approx 12$ at $\kappa = 20$ on \textsc{DBPedia-14} ($\mathbb{E}[K_+] = 49.35$, $\mathrm{ARI} = 0.532$).
```

---

## Section 4 — Code Changes & Regression Test Verification

### Modified Files
1. `src/dynmfm_vi/baselines.py`: Fixed `DPWeights._init_weights_prior()` (`gamma2_hat = np.arange(self.T - 1, 0, -1, dtype=float)`) for exact uniform initial $\mathbb{E}[\log \pi_k] = \psi(1) - \psi(T)$.
2. `src/dynmfm_vi/mfm.py` & `src/dynmfm_vi/tied_mfm.py`: Added `elbo_gated_sort=False` option with snapshot/restore gating inside `_reorder_atoms` and proposal/accept counters (`_sort_proposals`, `_sort_accepts`).
3. `src/dynmfm_vi/samplers/r_scripts/{run_original_ts_r.R, run_lca_ts_r.R}` & `src/dynmfm_vi/samplers/r_bridge.py`: Added optional `--psm-out` / `--alpha-draws-out` export flags and `sd_alpha` / `return_posterior_draws` API.
4. `experiments/svi/run_benchmarks.py` & `experiments/svi/export_latex.py`: Added held-out `PLL` logging and export for `Pendigits`.
5. `experiments/cavi/run_benchmarks.py`: Added optional `--run-fmelbo-dyn` flag (default `False`).
6. `experiments/ablations/ablation_dynamic_vs_static_alpha.py` & `experiments/diagnostics/diag_elbo_paradox.py`: Forwarded `elbo_gated_sort=False` in custom `_cavi_iteration` / `_svi_iteration` overrides.
7. `tests/test_revision_diagnostics.py`: Added regression tests including `test_dp_uniform_stick_init()` and `test_elbo_gated_sort_monotonic_from_iter1()`.

### Final Test Suite Results (Post-Edit)
All four test scripts exited with **code 0**:
- `tests/test_imports_and_smoke.py`: `ALL SMOKE CHECKS PASSED.`
- `tests/test_revision_diagnostics.py`: `ALL REVISION DIAGNOSTIC TESTS PASSED.`
- `tests/test_multinomial_atoms.py`: `ALL MULTINOMIAL TESTS PASSED | sep_ARI=1.0000 (K+=4), shared_ARI=1.0000 (K+=4), svi_ARI_te=1.0000 (E[K+]=4.00), CSR sparse exact match`
- `tests/test_overdispersed_atoms.py`: `ALL OVERDISPERSED ATOM UNIT TESTS PASSED!`
