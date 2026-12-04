# Stage 28 Audit Checklist (READ-ONLY)

**Summary Counts:**
- **PASS:** 66
- **FAIL:** 4 *(2 CRITICAL LaTeX table conflations, 1 MAJOR missing multiple-comparison adjustment, 1 MINOR population SD `ddof=0` instead of `ddof=1`)*
- **NOT VERIFIED:** 3 *(1 empirical permutation NC not run for `ACF-e2e`, 1 continuous probability columns omitted from `pred_*.csv` so `late_fusion`/`late_robot` averaging verified via code inspection rather than CSV arithmetic, 1 cross-subject generalization uncertainty not estimable from single-actor LIBERO-Goal / 3-person Own clip bootstrap)*

---

## A. Provenance & Integrity (6 checks)
| ID | Check | Status | Notes |
|---|---|---|---|
| A1 | Stage 28 directory and all 10 artifacts present & hashed (SHA-256) | **PASS** | Recorded in `STAGE28_AUDIT_REPORT.md` §2.2 |
| A2 | `PREREG.md` SHA-256 matches `prereg_hash.txt` and `config.json` | **PASS** | `8071d6b2...e76c6a6` identical across all 3 |
| A3 | Reference git commit SHAs & blob SHA-256s recorded | **PASS** | 7 git refs & 11 reference CSV/MD blobs hashed |
| A4 | No Stage 28 numbers taken from chat summary without raw CSV verification | **PASS** | All checks recomputed directly from `pred_*.csv` and git blobs |
| A5 | Read-only constraint maintained (zero edits to old stages, code, PREREG, `main.tex`) | **PASS** | Verified via `git status --short` |
| A6 | No training, evaluation, benchmark, rollout, feature extraction, GPU, commit, push, or branch switch | **PASS** | Confirmed |

## B. G0 Reproducibility Gate (43 cells + 2 structural checks = 45 checks)
| ID | Check | Status | Notes |
|---|---|---|---|
| B1–B12 | LIBERO-Goal 12 G0 cells (`siglip`/`videomae`/`cat` × `ego`/`tren` × `p25`/`p50`) | **PASS** (12/12) | `max |diff| = 0.0000 pp`; `120/120` clip match vs Stage 21A `recog.csv` |
| B13–B22 | Own tables 10 G0 cells (`videomae`/`siglip`/`cat_all`/`late_all`/`ACF-stack` × `p25`/`p50`) | **PASS** (10/10) | `max |diff| = 0.0000 pp`; `81/81` clip match vs Stage 27b `pred_own.csv` & Stage 19 `accuracy.csv` |
| B23–B43 | HABIT donut 21 G0 cells (4 singles + `cat_robot` + `cat_all` + `late_all` × 3 points) | **PASS** (21/21) | `max |diff| = 0.0000 pp`; `277/277` episode match vs Stage 22 / 27 / 27b |
| B44 | Exact 1-decimal rounding consistency (`summary.md` vs `config.json`) | **PASS** | Zero rounding discrepancies |
| B45 | Authentic reader-to-reference mapping (no post-hoc remapping) | **PASS** | Exact 1-to-1 match |

## C. Negative Control Audit (7 checks)
| ID | Check | Status | Notes |
|---|---|---|---|
| C1 | Label permutation applied ONLY to training fold inside each outer fold | **PASS** | `stage28_table_fill.py` L492–497 (`y_shuf = y[tr].copy()`) |
| C2 | Test fold labels untouched; zero test data leaks into training/C/gate | **PASS** | Verified in L490–498 |
| C3 | Accuracy computed against true labels; chance level = 10.0% (10 balanced goals) | **PASS** | Verified in L499 |
| C4 | 20 repeats independent within each view (`ego`, `tren`) | **PASS** | 60 distinct seeds `rep*100 + fold_i` per view (note: paired across views) |
| C5 | PREREG PASS threshold (`< 25%`) met (`10.92%` ego, `9.83%` tren) | **PASS** | `t = +1.16` (ego), `-0.49` (tren) vs 10.0% |
| C6 | Unbiased sample SD (`ddof=1`) reported for 20-repeat NC | **FAIL** *(MINOR)* | Code L501 uses `np.std(..., ddof=0)` (`3.46%` / `1.48%` vs `ddof=1` `3.54%` / `1.52%`) |
| C7 | Empirical permutation NC verified for `ACF-e2e` (LIBERO & Own) | **NOT VERIFIED** | Not run in Stage 28 (only `ACF-stack` `p50` was run per prompt/PREREG) |

## D. Statistical & Bootstrap Audit (9 checks)
| ID | Check | Status | Notes |
|---|---|---|---|
| D1 | All 45 rows of `paired_diffs.csv` reproduced from `pred_*.csv` (`B=10,000`, `seed=0`) | **PASS** | `max |err| < 0.00005 pp` |
| D2 | Paired bootstrap preserves identical clip/episode indices across method & baseline | **PASS** | Verified in code & exact recomputation |
| D3 | `diff_pp` is exact observed metric difference (not bootstrap mean) | **PASS** | Exact match (`<= 0.000047 pp`); bootstrap mean within `<= 0.09 pp` |
| D4 | 95% CIs computed as exact 2.5 / 97.5 percentiles of bootstrap distribution | **PASS** | Verified across all 45 rows |
| D5 | Stratification protocol matches upstream stages (table-stratified Own, block-stratified HABIT; LIBERO sensitivity verified) | **PASS** | Session-stratified LIBERO sensitivity changes CIs by `<= 0.8 pp`, 0 sign flips |
| D6 | Benchmark-specific metrics & chance levels preserved (acc 10%, acc 44.4%, bal_acc 25%) | **PASS** | Verified |
| D7 | Multiple-comparison adjustment reported across 45 exploratory tests | **FAIL** *(MAJOR)* | Missing in Stage 28; under BH-FDR (`q<0.05`), 0 positive gains survive (`q_BH45 >= 0.078`), only HABIT `late_robot` losses survive |
| D8 | Cross-subject / cross-session generalization variance captured by clip bootstrap | **NOT VERIFIED** | Structural limit: clip bootstrap cannot estimate between-actor variance (LIBERO = 1 actor, 3 sessions; Own = 3 persons) |
| D9 | Continuous probabilities saved in `pred_*.csv` for standalone `late_fusion`/`late_robot` re-averaging | **NOT VERIFIED** | `pred_*.csv` stores hard predictions only; probability averaging verified via static code inspection (L435, L724) |

## E. Method, Architecture & Code Audit (8 checks)
| ID | Check | Status | Notes |
|---|---|---|---|
| E1 | `ACF-stack` & `ACF-stack-adapt` match Stage 27b algorithm verbatim | **PASS** | Verified line-by-line vs `stage27b_acf.py` |
| E2 | `ACF-e2e` uses correct NLL `F.nll_loss(torch.log(p + 1e-12), ...)` (no double-softmax) | **PASS** | Verified L319 & selftest |
| E3 | `ACF-e2e` has ZERO explicit duration `T`, `(n-pos)/fps`, `p_ratio`, or `pt` inputs | **PASS** | Verified L248–266 (discrete `rel_lag` only) |
| E4 | `ACF-e2e` PCA & z-score strictly causal (`:n_tok`) and fold-isolated (`tr`) | **PASS** | Verified L269–288 (stricter than Stage 27b) |
| E5 | `ACFNet` causality verified (masked future tokens produce `max |Δp| = 0.00e+00`) | **PASS** | Verified L253–266 & selftest |
| E6 | Outer/inner CV fold isolation verified across all 3 benchmarks | **PASS** | Verified via code inspection & 100% G0 unit-level match |
| E7 | `ACF-e2e` vs Stage 27b `ACF-neural-reg` vs Stage 27 `ACF-robot` architectural equivalence | **PASS** *(Audit verified they are NOT equivalent)* | Documented in `STAGE28_METHOD_AUDIT.md` §1.3 |
| E8 | Token-set asymmetry (`[S, p25, p50]` vs single-window `S+M`) & gate collapse (`g=0.02–0.04`) documented | **PASS** | Documented in `STAGE28_METHOD_AUDIT.md` §1.1 & §1.3 |

## F. LaTeX Table Audit (4 checks)
| ID | Check | Status | Notes |
|---|---|---|---|
| F1 | Separate rows for incompatible models (`ACF-e2e` vs `ACF-neural-reg` vs `ACF-unreg`) in Stage 28 draft table | **FAIL** *(CRITICAL)* | Draft table merged all 3 into one row; fixed in `STAGE28_LATEX_CORRECTED.tex` |
| F2 | Separate HABIT `Head` column from `Both` multi-view column in Stage 28 draft table | **FAIL** *(CRITICAL)* | Draft table placed single-view `47.0` / `73.3` under `Both`; fixed in `STAGE28_LATEX_CORRECTED.tex` |
| F3 | Corrected standalone LaTeX table exported to `STAGE28_LATEX_CORRECTED.tex` | **PASS** | Verified exact provenance for every cell |
| F4 | `main.tex` left completely untouched | **PASS** | Confirmed |
