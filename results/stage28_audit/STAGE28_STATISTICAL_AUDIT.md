# Stage 28 Statistical Audit (READ-ONLY)

This report audits all 45 rows of `results/stage28_table_fill/paired_diffs.csv`, single-method CIs in `config.json` / `summary.md`, bootstrap resampling protocols, multiple-comparison impact, fold-level heterogeneity, and the Negative Control distribution. All checks were recomputed independently from saved prediction files (`pred_libero.csv`, `pred_own.csv`, `pred_donut.csv`) and `config.json`.

---

## 1. Prediction-Level Arithmetic & Bootstrap Reproduction

| Check | Result | Evidence |
|---|---|---|
| Exact reproduction of all 45 rows in `paired_diffs.csv` | **PASS** | Independent recomputation from `pred_*.csv` using `B=10,000`, `seed=0`: `max |err_diff| = 0.000047 pp`, `max |err_lo| = 0.000049 pp`, `max |err_hi| = 0.000049 pp` (exact match to 4 decimal places). |
| Paired index preservation | **PASS** | Identical bootstrap index matrix (`bidx`) used for both `method` and `baseline` within each benchmark (`stage28_table_fill.py` L509, L645, L745). |
| Point estimate definition (`diff_pp`) | **PASS** | Exact observed difference `metric(method) - metric(baseline)` (NOT bootstrap mean). Bootstrap mean agrees within `<= 0.09 pp` across all 45 rows. |
| CI percentile calculation | **PASS** | Exact 2.5th and 97.5th percentiles (`np.percentile(diff, [2.5, 97.5])`) of the 10,000 paired bootstrap draws. |
| `B = 10,000`, `seed = 0` | **PASS** | Verified in code (`B = 10_000`, `seed = 0`) and reproduced bit-for-bit against `paired_diffs.csv`. |
| Rounding consistency (`summary.md` vs `config.json`) | **PASS** | All 1-decimal table numbers in `summary.md` match IEEE round-to-1dp of `config.json` exact fractions. |

---

## 2. Benchmark-Specific Protocol, Unit Independence & Stratification Audit

### A. LIBERO-Goal (120 clips, 3-session LOSO, chance 10.0%, accuracy %)
- **Unit & metric:** 120 clips (`40` per session: `s1`, `s2`, `s3`; `12` per goal `G01`–`G10`), overall accuracy (%).
- **Resampling scheme used by Stage 28:** Unstratified clip bootstrap (`rng.integers(0, 120, size=(10000, 120))`) with overall accuracy.
- **Audit findings:**
  1. **Minor divergence from Stage 21A `score_boot`:** Stage 21A (`stage21a_goal.py` L437–445) computed class-averaged recall inside each unstratified bootstrap draw (`score_boot`), whereas Stage 28 computed overall accuracy `np.mean(pred == y)`. Sensitivity check on key comparisons shows near-identical CIs (difference `<= 0.5 pp`, zero sign flips): e.g., `ego p50 ACF-e2e - cat` is `[+2.50, +20.83]` (acc) vs `[+2.56, +20.84]` (`score_boot`).
  2. **Session-stratification sensitivity:** Switching from unstratified to session-stratified clip bootstrap changes CI endpoints by at most `0.8 pp` and flips zero significance decisions across all 32 LIBERO comparisons.
  3. **Unit-independence caveat (structural limitation of benchmark):** All 120 clips come from **1 single human actor** across only **3 sessions**, and all 40 test clips in a session share the same outer-fold trained model. Clip bootstrap therefore quantifies *within-actor clip sampling uncertainty*, NOT cross-subject or cross-session generalization variance.

### B. Own Tables (81 clips, 4 shared tables A–D, LOPO, chance 44.4%, pooled accuracy %)
- **Unit & metric:** 81 clips (`A: 27 [K=3]`, `B: 18 [K=2]`, `C: 18 [K=2]`, `D: 18 [K=2]`), pooled accuracy (%). Chance = `(27/3 + 18/2 + 18/2 + 18/2)/81 = 36/81 = 44.44%`.
- **Resampling scheme used by Stage 28:** Table-stratified clip bootstrap (`boot_stratified(strata, seed=0)`), matching Stage 27b verbatim.
- **Unit-independence caveat:** Clips are clustered within 3 persons × 3 repetitions per table (outer CV holds out 1 person at a time). Table-stratified clip bootstrap matches Stage 27b but treats clips within a table/person as exchangeable.

### C. HABIT Donut (277 episodes, 5-block LOBO, chance 25.0%, balanced accuracy %)
- **Unit & metric:** 277 gold S7414 episodes across 5 blocks (`260414/1082/01: 86`, `260416/1014/01: 39`, `260416/1014/02: 62`, `260416/1014/03: 44`, `260417/1014/01: 46`), 4-class balanced accuracy (%).
- **Resampling scheme used by Stage 28:** Block-stratified episode bootstrap (`boot_stratified(g, seed=0)`), matching Stage 27 and Stage 27b verbatim.
- **Unit-independence caveat:** Episodes within a block share recording session/camera geometry and the same outer-fold model; block-stratified episode bootstrap matches Stage 27/27b and captures within-block episode sampling variance conditional on the 5 observed blocks.

---

## 3. Multiple Comparisons & Exact Hypothesis Testing Audit

`paired_diffs.csv` reports **45 unadjusted 95% CIs** (`32` LIBERO-Goal, `4` Own tables, `9` HABIT donut) with **no family-wise error or FDR correction**. Because Stage 28 is explicitly exploratory, unadjusted CIs cannot support confirmatory superiority claims.

We computed **exact two-sided McNemar p-values** (`n10/n01` discordant clips), **two-sided paired bootstrap p-values** (`p_boot`), and **Benjamini-Hochberg FDR q-values across all 45 comparisons (`q_BH45`)**:

| Benchmark | View | Point | Method | Baseline | Δ (pp) | 95% CI (unadj) | Strat. 95% CI | `n10/n01` | `p_McNemar` | `p_boot` | `q_BH45` | Survives FDR `0.05`? |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `libero` | `ego` | `p25` | `late_fusion` | `videomae` | -7.50 | [-14.2, -0.8] | [-14.2, -0.8] | 4/13 | 0.0490 | 0.0308 | 0.1067 | No |
| `libero` | `ego` | `p25` | `ACF-stack-adapt` | `cat` | +9.17 | [+0.8, +17.5] | [+0.8, +17.5] | 19/8 | 0.0522 | 0.0332 | 0.1067 | No |
| `libero` | `ego` | `p50` | `ACF-stack` | `videomae` | +2.50 | [-4.2, +10.0] | [-4.2, +9.2] | 11/8 | 0.6476 | 0.5746 | 0.6804 | No |
| `libero` | `ego` | `p50` | `ACF-stack` | `cat` | +10.00 | [+1.7, +18.3] | [+1.7, +18.3] | 20/8 | 0.0357 | 0.0242 | 0.0990 | **No** |
| `libero` | `ego` | `p50` | `ACF-e2e` | `videomae` | +4.17 | [-4.2, +12.5] | [-4.2, +12.5] | 15/10 | 0.4244 | 0.3678 | 0.5653 | No |
| `libero` | `ego` | `p50` | `ACF-e2e` | `cat` | +11.67 | [+2.5, +20.8] | [+2.5, +20.8] | 24/10 | 0.0243 | 0.0180 | 0.0900 | **No** |
| `libero` | `tren` | `p25` | `late_fusion` | `cat` | +6.67 | [+0.8, +12.5] | [+0.8, +12.5] | 11/3 | 0.0574 | 0.0420 | 0.1192 | No |
| `libero` | `tren` | `p25` | `ACF-stack` | `videomae` | -6.67 | [-13.3, -0.8] | [-12.5, -0.8] | 3/11 | 0.0574 | 0.0320 | 0.1067 | No |
| `libero` | `tren` | `p25` | `ACF-stack-adapt` | `videomae` | -10.00 | [-17.5, -2.5] | [-17.5, -2.5] | 5/17 | 0.0169 | 0.0102 | 0.0765 | No |
| `libero` | `tren` | `p50` | `late_fusion` | `cat` | +10.00 | [+2.5, +18.3] | [+2.5, +17.5] | 18/6 | 0.0227 | 0.0122 | 0.0784 | **No** |
| `libero` | `tren` | `p50` | `ACF-stack` | `videomae` | -3.33 | [-10.0, +3.3] | [-10.0, +3.3] | 7/11 | 0.4807 | 0.4020 | 0.5653 | No |
| `libero` | `tren` | `p50` | `ACF-stack` | `cat` | +8.33 | [+0.8, +16.7] | [+0.8, +15.8] | 17/7 | 0.0639 | 0.0466 | 0.1234 | **No** |
| `libero` | `tren` | `p50` | `ACF-e2e` | `videomae` | -4.17 | [-14.2, +5.8] | [-14.2, +5.8] | 16/21 | 0.5114 | 0.4562 | 0.6038 | No |
| `libero` | `tren` | `p50` | `ACF-e2e` | `cat` | +7.50 | [-1.7, +16.7] | [-1.7, +16.7] | 21/12 | 0.1628 | 0.1312 | 0.2806 | No |
| `own` | `ego` | `p25` | `ACF-e2e` | `videomae` | -13.58 | [-24.7, -2.5] | [-24.7, -2.5] | 6/17 | 0.0347 | 0.0208 | 0.0936 | No |
| `own` | `ego` | `p25` | `ACF-e2e` | `cat_all` | -12.35 | [-23.5, -1.2] | [-23.5, -1.2] | 7/17 | 0.0639 | 0.0424 | 0.1192 | No |
| `own` | `ego` | `p50` | `ACF-e2e` | `videomae` | -3.70 | [-13.6, +6.2] | [-13.6, +6.2] | 8/11 | 0.6476 | 0.5476 | 0.6689 | No |
| `own` | `ego` | `p50` | `ACF-e2e` | `cat_all` | -4.94 | [-13.6, +3.7] | [-13.6, +3.7] | 6/10 | 0.4545 | 0.3518 | 0.5653 | No |
| `donut` | `robot` | `end-1s` | `late_robot` | `videomae_robot` | -10.70 | [-15.6, -5.9] | [-15.6, -5.9] | 13/41 | 0.0002 | <0.0001 | <0.0001 | **Yes (worse)** |
| `donut` | `robot` | `end-1s` | `late_robot` | `cat_robot` | -2.69 | [-7.3, +1.8] | [-7.3, +1.8] | 18/26 | 0.2912 | 0.2456 | 0.4093 | No |
| `donut` | `robot` | `end-1s` | `late_robot` | `cat_all` | -13.44 | [-18.7, -8.1] | [-18.7, -8.1] | 12/49 | <0.0001 | <0.0001 | <0.0001 | **Yes (worse)** |
| `donut` | `robot` | `end` | `late_robot` | `videomae_robot` | -29.27 | [-35.8, -22.5] | [-35.8, -22.5] | 18/96 | <0.0001 | <0.0001 | <0.0001 | **Yes (worse)** |
| `donut` | `robot` | `end` | `late_robot` | `cat_robot` | -15.62 | [-21.4, -9.7] | [-21.4, -9.7] | 15/58 | <0.0001 | <0.0001 | <0.0001 | **Yes (worse)** |
| `donut` | `robot` | `end` | `late_robot` | `cat_all` | -26.56 | [-32.1, -21.3] | [-32.1, -21.3] | 8/81 | <0.0001 | <0.0001 | <0.0001 | **Yes (worse)** |

**Key statistical takeaways:**
1. **Zero comparisons show statistically significant superiority of ANY fusion method over `VideoMAE`** (even before multiple-comparison correction).
2. **All positive gains vs `Concat` (`+8.3` to `+11.7 pp` on LIBERO-Goal `p50`) are nominal/exploratory only:** they exclude 0 under unadjusted 95% bootstrap CIs, but **none survive BH-FDR (`q < 0.05`) across the 45 exploratory tests** (and `tren p50 ACF-stack - cat` has exact McNemar `p = 0.0639 > 0.05` even unadjusted).
3. **The only comparisons surviving strict FDR and Bonferroni correction (`p < 0.0011`) are the severe degradations of `late_robot` on HABIT donut** (`-10.7 pp` vs `videomae_robot` at `end-1s`; `-29.3 pp` at `end`).

---

## 4. Fold / Stratum Heterogeneity Breakdown

### 4.1 LIBERO-Goal Per-Session Accuracy (`s1 / s2 / s3`, `n = 40` each)
- **`ego p50`:** `videomae` (`62.5 / 67.5 / 67.5`), `cat` (`60.0 / 62.5 / 52.5`), `ACF-stack` (`62.5 / 65.0 / 77.5` — note gain vs VideoMAE comes **solely from `s3`**, while `s1` ties and `s2` drops `-2.5 pp`!), `ACF-e2e` (`72.5 / 67.5 / 70.0` — modest positive/tie across all 3 sessions).
- **`tren p50`:** `videomae` (`37.5 / 47.5 / 40.0`), `cat` (`35.0 / 30.0 / 25.0`), `late_fusion` (`35.0 / 50.0 / 35.0`), `ACF-stack` (`35.0 / 37.5 / 42.5`), `ACF-e2e` (`40.0 / 37.5 / 35.0`). Under exo view, **VideoMAE beats all fusion methods overall** (`41.7%`).

### 4.2 Own Tables Per-Table Accuracy (`A / B / C / D`)
- **`p25`:** `videomae` (`66.7 / 55.6 / 100.0 / 100.0`, pooled `79.0%`) vs `ACF-e2e` (`48.1 / 50.0 / 77.8 / 94.4`, pooled `65.4%`) — `ACF-e2e` degrades on **all 4 tables**.
- **`p50`:** `videomae` (`70.4 / 33.3 / 100.0 / 100.0`, pooled `75.3%`), `late_all` (`70.4 / 50.0 / 100.0 / 100.0`, pooled `79.0%`), `ACF-e2e` (`63.0 / 55.6 / 94.4 / 77.8`, pooled `71.6%` — gains on Table B where SigLIP is stronger, but loses `-22.2 pp` on Table D and `-7.4 pp` on Table A).

### 4.3 HABIT Donut Per-Block Balanced Accuracy (`260414/1082/01`, `260416/1014/01`, `02`, `03`, `260417/1014/01`)
- **`end-1s`:**
  - `videomae_robot`: `17.1 | 86.2 | 90.4 | 94.7 | 92.1` (overall `66.7%`)
  - `siglip_robot`: `25.3 | 26.9 | 38.3 | 28.3 | 24.3` (overall `26.3%`)
  - `cat_robot`: `25.2 | 50.7 | 80.2 | 83.5 | 92.1` (overall `58.6%`)
  - `late_robot`: `22.1 | 48.8 | 89.2 | 76.0 | 75.2` (overall `56.0%`) — degrades vs `videomae_robot` in **4 of 5 blocks** (every non-collapsed block!).
- **`end`:** `videomae_robot` (`57.0 | 89.0 | 86.1 | 100.0 | 95.4`, `80.9%`) vs `late_robot` (`24.6 | 60.7 | 48.8 | 64.9 | 98.3`, `51.6%`) — drops `-28` to `-37 pp` in 4 of 5 blocks because overconfident near-chance `siglip_robot` probabilities (`32.5%`) corrupt the unweighted 50/50 average.

---

## 5. Negative Control Statistical Audit (LIBERO-Goal `ACF-stack`, `p50`)

| View | `n` | Mean (%) | Pop SD (`ddof=0`) | Sample SD (`ddof=1`) | SE (%) | `t` vs 10% | Median (%) | IQR (%) | Min / Max (%) | PREREG Threshold | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `ego` | 20 | 10.917 | 3.455 | 3.545 | 0.793 | +1.156 | 10.00 | [8.33, 12.92] | 5.0 / 17.5 | `< 25.0%` | **PASS** |
| `tren` | 20 | 9.833 | 1.481 | 1.520 | 0.340 | -0.490 | 10.00 | [8.96, 10.83] | 7.5 / 13.3 | `< 25.0%` | **PASS** |

- **Minor reporting issue:** `stage28_table_fill.py` L501 uses `np.std(rep_accs)` (`ddof=0`) rather than sample SD (`ddof=1`). Correcting to `ddof=1` gives `10.92% ± 3.54%` (ego) and `9.83% ± 1.52%` (tren).
- **Missing NC:** No permutation NC was run for `ACF-e2e` on LIBERO-Goal or Own tables → **NOT VERIFIED** empirically.
