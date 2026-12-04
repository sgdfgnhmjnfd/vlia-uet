# Stage 28 Method & Code Audit (READ-ONLY)

**Audited source file:** `results/stage28_table_fill/stage28_table_fill.py` (SHA-256 `2aff6af5316d06f5f16295969162416429708b68f383ce057bf681bb30445e1f`)  
**Reference scripts compared:** `stage18_scene_motion.py`, `stage19_temporal.py`, `stage21a_goal.py`, `stage27_acf.py`, `stage27b_acf.py` (via `git show`).

---

## 1. Method-by-Method Code Verification

### 1.1 `ACF-stack` (`fit_gate(..., adapt=False)`, lines 183–211, 444–483, 608–613)
- **Implementation:** Matches `stage27b_acf.py` verbatim.
  - Per-branch balanced L2 Logistic Regression (`LogReg`, float64, L-BFGS `strong_wolfe`, exact Stage 18 objective) on concatenated causal tokens `0..cur_tok` for SigLIP (`Xo_cat`) and VideoMAE (`Xm_cat`).
  - `C` chosen strictly inside `tr` via inner CV (`choose_C` with `bal_acc` for LIBERO/donut; `choose_C_reps` with accuracy count for Own).
  - Inner OOF probabilities (`po_in`, `pm_in`) computed using the selected `C` via inner leave-one-group-out CV strictly on `tr`.
  - Gate `g = sigmoid(w)` (`w ∈ R^K`, initialized to 0 → `g = 0.5`) fitted via L-BFGS minimizing class-balanced NLL of `p = normalize(g * po_in + (1 - g) * pm_in)` on `(po_in, pm_in, y[tr])` only, then applied to outer test probabilities `(po_te, pm_te)`.
- **Audit finding (Subtle OOF optimism in inner `C` reuse):** Just as in Stage 27b, `po_in` / `pm_in` are computed at the single `C` selected by inner CV on the same inner folds (no nested inner-inner CV). This matches Stage 27b identically and does not touch outer test `te`.
- **Audit finding (Feature-space & token-set asymmetry on LIBERO-Goal):**
  - Single-window Stage 21A `videomae`, `siglip`, `cat`, and `late_fusion` use `[S, M]` difference features (`[z[0], mean(z) - z[0]]` and `[vm_S, vm_w - vm_S]`) at the single milestone `w`.
  - `ACF-stack` (and `ACF-e2e`) use raw token concatenation `[S, p25]` at `p25` and `[S, p25, p50]` at `p50`.
  - At `p50`, `ACF-stack` and `ACF-e2e` therefore receive an **extra intermediate temporal token (`p25`)** that `videomae`, `cat`, and `late_fusion` do NOT see. This means comparisons at `p50` bundle *cross-modal gating* with *multi-token temporal history*.

### 1.2 `ACF-stack-adapt` (`fit_gate(..., adapt=True)`, lines 183–211)
- **Implementation:** Matches `stage27b_acf.py` verbatim: `g = sigmoid(w + v * (H(p_mot) - H(p_obj)))`, where `H(p) = -sum(p * log(p + 1e-12)) / log(K)` is normalized Shannon entropy.
- **Audit observation:** Recorded as descriptive only in `summary.md` and `paired_diffs.csv` (excluded from main LaTeX table, consistent with PREREG). On LIBERO-Goal it improves ego `p25` (`55.8%`) but degrades ego `p50` (`64.2%`) and both tren horizons (`19.2%`, `33.3%`), confirming instability of entropy-driven gating on small datasets.

### 1.3 `ACF-e2e` (`ACFNet`, `causal_pca_zfit`, `acf_e2e_train_predict`, `run_acf_e2e_fold`, lines 217–360)
- **Architecture:**
  - `po: Linear(do, 128)`, `pm: Linear(dm, 128)`, discrete slot embeddings `eo/em: Embedding(n_tokens, 128)`, `Dropout(0.3)`.
  - `CausalPool(recent=True)`: `s = (x @ q)/sqrt(128) - lam * rel_lag`, masked softmax over valid tokens.
  - Cross-attention `MultiheadAttention(128, 2)` (`h_s` querying `tm`) + residual `LayerNorm(h_x + m_sum)`.
  - Branch heads `hs: Linear(128, k)`, `hm: Linear(128, k)` → `ps = softmax(ls)`, `pm = softmax(lm)`.
  - Adaptive gate MLP `Linear(258, 32) -> ReLU -> Linear(32, k)` taking `[h_s, h_m, ent_s, ent_m]` → `gt = sigmoid(...)`.
  - Output probability `p = (gt * ps + (1 - gt) * pm) / sum(...)`.
- **Loss function audit (Line 319):**
  ```python
  loss = F.nll_loss(torch.log(p + 1e-12), yt[b], weight=cw) + 0.5 * (
      F.cross_entropy(ls, yt[b], weight=cw) + F.cross_entropy(lm, yt[b], weight=cw)
  )
  ```
  - **Double-softmax check:** **PASS.** `p` is already a normalized probability vector and is passed to `F.nll_loss(torch.log(p + 1e-12), ...)` (NOT `F.cross_entropy(p, ...)`). Auxiliary heads pass raw logits `ls, lm` to `F.cross_entropy`. Class weights `cw` match balanced weighting.
- **Duration `T` & future-token leakage audit:**
  - **Explicit duration `T` / `fps` / `p_ratio` / `pt`:** **PASS (ABSENT).** `ACFNet.forward(xo, xm, mask, cur_tok)` accepts NO timestamps, NO `fps`, NO `duration_s`, NO `p_ratio`, and NO `pt`. `rel_lag = torch.clamp(cur_tok - pos, min=0)` is purely discrete integer slot lag (`[1, 0]` at `p25`, `[2, 1, 0]` at `p50`), strictly identical across all clips at a given observation point.
  - **Causal PCA & z-score isolation (`causal_pca_zfit`, lines 269–288):** **PASS (STRICTLY CAUSAL & FOLD-ISOLATED).** Fits `mu1, sd1`, SVD PCA `W`, and post-PCA `mu2, sd2` ONLY on `X[tr, :n_causal_tok]`. Note this is **stricter** than Stage 27b's `pca_fit(Xo, tr)` (which reshaped all 4 tokens of training episodes including future training tokens).
  - **Physical prefix truncation (lines 296–297):** Only `Xo_raw[:, :n_tok]` and `Xm_raw[:, :n_tok]` are transformed and fed to `ACFNet`; tokens beyond `cur_tok` never enter training or inference.
  - **Caveat on *implicit* duration in cached percentage windows:** Because `p25 = t_on + 0.25*(t_end - t_on)` and `p50 = t_on + 0.50*(t_end - t_on)` use `t_end` to define the benchmark window itself, VideoMAE's 16-frame uniform sampling over `[0, end_s]` implicitly encodes window length in apparent motion speed. This is a property of the upstream Stage 19 / Stage 21A percentage-progress protocol affecting **all** readers equally, not a bug introduced by Stage 28.
- **Architectural & Small-Sample Pathology Findings:**
  1. **PCA rank shift between inner CV and outer refit on Own tables:** `d = min(64, vt.shape[0], max(1, a_ctr.shape[0] - 1))`. On Own tables B/C/D at `p25`, inner train has `8 clips × 2 tokens = 16` rows → `d = 15`, while outer train has `12 clips × 2 tokens = 24` rows → `d = 23`. Thus inner hyperparameter selection tunes `(epochs, wd)` on a different input dimension than the outer refit model, and `ACFNet` (~120k parameters) severely overfits `12–18` training clips (`65.4%` at `p25`, `-13.6 pp` vs VideoMAE).
  2. **Hyperparameter boundary saturation:** In `config.json["chosen_nn"]`, inner CV hits the maximum epoch cap `ep = 50` in `18/36` folds (`4/12` LIBERO, `14/24` Own) and selects the minimum weight decay `wd = 0.01` in `35/36` folds.
  3. **Gate collapse to near-unimodal VideoMAE on LIBERO-Goal:** Observed mean SigLIP gate weights in `config.json["libero_gates"]`:
     - `ACF-e2e`: `ego p25 = 0.094`, `ego p50 = 0.040`, `tren p25 = 0.165`, `tren p50 = 0.020` (96–98% weight on VideoMAE at `p50`!).
     - `ACF-stack`: `ego p25 = 0.229`, `ego p50 = 0.149`, `tren p25 = 0.549`, `tren p50 = 0.413`.
     - Thus `ACF-e2e` suppresses SigLIP almost completely on LIBERO-Goal rather than combining complementary appearance cues.
  4. **Incompatibility with Stage 27 (`ACF-robot`) and Stage 27b (`ACF-neural-reg`):**

| Property | Stage 28 `ACF-e2e` | Stage 27b `ACF-neural-reg` | Stage 27 `ACF-robot` / `ACF-both` |
|---|---|---|---|
| PCA compression | Causal prefix-only (`d <= 64`, varies on Own) | Full 4-token train PCA (`d = 64`) | None (raw 1152/768-d or 2304/1536-d) |
| Time distance in `Pool` | Discrete `rel_lag` (no seconds, no `T`) | Continuous `dist` in seconds | Continuous `dist` in seconds |
| Gate MLP input | `[h_s, h_m, ent_s, ent_m]` (258-d, no `pt`) | `[h_s, h_m, ent_s, ent_m, pt]` (259-d) | `[h_s, h_m, ent_s, ent_m, pt]` (259-d) |
| Model granularity | Separate model per point | Separate model per point | Single joint model across all 3 points |
| Hyperparameter search | Inner CV over `(ep, wd)` (10 configs) | Inner CV over `(ep, wd)` (10 configs) | Inner CV over `{T-mean,T-recent}×{G-const,G-adapt}`, fixed 150 ep |

**Audit verdict:** These three methods **MUST NOT** be collapsed into a single row in `tab:readers`.

---

## 2. Fold Isolation & Leakage Audit

| Pipeline Component | Train/Test Isolation | Verification Method | Verdict |
|---|---|---|---|
| LIBERO-Goal G0 + `late_fusion` (L413–437) | `tr = sessions != f`, `te = sessions == f`; `choose_C` & z-score on `tr` only | Static code inspection + 120/120 exact match vs Stage 21A | **PASS** |
| LIBERO-Goal `ACF-stack` / `ACF-e2e` (L444–483) | All inner CV, gate fitting, PCA, z-score, weights on `tr` only | Static code inspection | **PASS** |
| Own tables G0 + `ACF-e2e` (L599–632) | Per-table `tr = og != person`, `te = og == person`; inner CV on `rep` inside `tr` | Static code inspection + 81/81 exact match vs Stage 27b | **PASS** |
| HABIT donut G0 + `late_robot` (L708–724) | `tr = g != b`, `te = g == b`; `late_robot = 0.5*(R[siglip_robot]+R[videomae_robot])` | Static code inspection + 277/277 exact match vs Stage 22/27/27b | **PASS** |
| Continuous probability auditability in `pred_*.csv` | `pred_*.csv` store hard labels only, not continuous `p1..pK` | File inspection | **MINOR GAP** (cannot re-average `late_fusion`/`late_robot` from `pred_*.csv` alone without re-running models; verified via code inspection) |

---

## 3. Selftest Audit (`cmd_selftest`, lines 779–814)

| Selftest Check | Implemented? | Verdict |
|---|---|---|
| Causality (`ACFNet` perturbation of masked token `t=2` at `cur_tok=1`) | Yes (`max |Δp| < 1e-6`, observed `0.00e+00`) | **PASS** |
| NLL vs double-softmax sanity check | Yes (`F.nll_loss(log(p))=0.0010` vs `F.cross_entropy(p)=0.5521`) | **PASS** |
| Discrete token lag / zero duration `T` signature | Implicit in `ACFNet.forward` signature (no time argument exists) | **PASS** |
| Synthetic overfit check (`ACF-e2e` > 95% train acc) | Yes (observed `1.000`) | **PASS** |
| Automated fold-isolation unit test | **No** (omitted from `cmd_selftest`, unlike Stage 19/21A) | **MINOR GAP** (compensated by static code audit + exact G0 clip match) |
| Permutation NC inside `selftest` or for `ACF-e2e` | **No** | **NOT VERIFIED** empirically for `ACF-e2e` |

---

## 4. Negative Control Code Audit (Lines 486–506)

- **Train-only shuffling verified:** `y_shuf = y[tr].copy(); np.random.default_rng(rep * 100 + fold_i).shuffle(y_shuf)` — test labels `y[te]` are untouched; `y_train_override=y_shuf` is passed to `branch_logreg` and `fit_gate`.
- **Seed audit:** Within each view, `rep ∈ {0..19}` × `fold_i ∈ {0..2}` yields 60 distinct seeds (`0, 1, 2, 100, 101, 102, ..., 1902`). Across `ego` and `tren`, the same 60 seeds are reused (paired across views, independent across the 20 repeats within a view).
- **Metric audit:** `100.0 * float(np.mean(P_nc.argmax(1) == y))` against true unshuffled `y` (chance = `10.0%` for 10 balanced goals).
