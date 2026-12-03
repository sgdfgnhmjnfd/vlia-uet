# Stage 28 PREREG: Exploratory Table Completion for PreludeVLA Table II (`tab:readers`)

**Status:** Exploratory table completion (not confirmatory hypothesis testing).  
**Date:** 2026-12-03  
**Compute:** CPU only (`CUDA_VISIBLE_DEVICES=""`, 4 threads: `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=4`, `torch.set_num_threads(4)`).  
**Feature caches:** Existing cached features ONLY (zero re-extraction, zero GPU usage, zero modification of prior stage results, zero contact with HARMONIC / Stage 25, zero modification of `main.tex`, zero git push).

---

## 1. Scope & Missing Cells to Complete

### Benchmark 1: LIBERO-Goal (Stage 21A)
- **Dataset & split:** 120 clips, 10 goals (`G01`–`G10`), 3 sessions (`s1`, `s2`, `s3`), leave-one-session-out (LOSO, 3 outer folds). Inner CV = leave-one-training-session-out (2 inner folds), C grid `{0.01, 0.1, 1, 10, 100}` with one-step edge extension (`0.001` or `1000`), balanced accuracy selection criterion (`stage18_scene_motion.choose_C`), identical to Stage 21A.
- **Feature cache:** `/media/dhqg/d3/vlia_outputs/stage21a/features/<clip_id>_<view>.npz` (`views = ego, tren`).
- **Evaluation points:** `p25` and `p50` (causal windows ending at `t_on + 0.25*(t_end - t_on)` and `t_on + 0.50*(t_end - t_on)`).
- **Metric:** Overall accuracy (%) over 120 clips (chance = 10.0%).
- **G0 gate (mandatory before interpreting new rows; tolerance ≤ 0.15 pp vs Stage 21A `summary.csv`):**
  - `siglip` ego/tren: p25 = 28.3 / 17.5; p50 = 33.3 / 21.7
  - `videomae` ego/tren: p25 = 50.8 / 29.2; p50 = 65.8 / 41.7
  - `cat` ego/tren: p25 = 46.7 / 20.8; p50 = 58.3 / 30.0
- **New fusion rows (both `ego` and `tren`, at `p25` and `p50`):**
  1. `late_fusion`: Mean outer-fold probability `0.5 * (p_siglip + p_videomae)` of the Stage 21A `siglip` (S+M) and `videomae` (S+M) linear classifiers.
  2. `ACF-stack`: Exact Stage 27b algorithm (`scripts/stage27b_acf.py`) on causal token sequences `[S, p25]` (at `p25`) and `[S, p25, p50]` (at `p50`). SigLIP tokens: `S = z[0]`, `p_w = mean(z[times <= end_w])`. VideoMAE tokens: `vm_S`, `vm_p25`, `vm_p50`. Per-branch balanced LogReg with C chosen by inner LOSO; per-class gate `g = sigmoid(w)` (`w ∈ R^10`, init 0) fitted via L-BFGS on inner OOF probabilities only (minimizing balanced NLL of `normalize(g * p_obj + (1 - g) * p_mot)`), then applied to outer test probabilities. (`ACF-stack-adapt` with normalized entropy difference recorded as descriptive diagnostic.)
  3. `ACF-e2e`: End-to-end learned-gate ACF network (Stage 27/27b `ACF-neural-reg` architecture) with:
     - **Correct NLL loss (no double-softmax):** `F.nll_loss(torch.log(p + 1e-12), y, weight=cw) + 0.5 * (F.cross_entropy(ls, y, weight=cw) + F.cross_entropy(lm, y, weight=cw))`.
     - **Zero clip-duration leakage:** NO absolute duration `(n - pos)/fps`, NO `duration_s`, NO `p_ratio`, NO `pt` input. Temporal pooling uses ONLY discrete token slot embeddings `0..L-1` and discrete relative token lag `max(0, cur_tok - pos)` (identical across all clips at evaluation point `j`). Gate MLP takes `[h_s, h_m, H(p_s), H(p_m)]`.
     - **Strict fold & causal isolation:** Per-branch z-score + PCA (`d = min(64, n_train_tokens - 1, D)`) + post-PCA z-score fitted strictly on training clips and causal tokens `0..j+1` only. One model per evaluation point `j`. Hyperparameters `(epochs, weight_decay) ∈ {2, 5, 10, 20, 50} × {1e-2, 1e-1}` selected per outer fold by inner LOSO balanced accuracy (seed 0; ties → fewer epochs, smaller weight decay); outer test prediction = mean probability over seeds `{0, 1, 2}`.
- **Negative Control (NC):** Label permutation inside the training fold of each outer fold (true test labels unchanged; C and gate refitted inside each outer fold on permuted training labels) for `ACF-stack` at `p50` (both `ego` and `tren`, 20 repeats, seed 0; expected ~10%, flag if mean ≥ 25%).

### Benchmark 2: Own Tables (Stage 19 / Stage 27b)
- **Dataset & split:** Shared tables A–D, 81 clips (3 persons × 3 reps per task; K = 3, 2, 2, 2), per-table leave-one-person-out (LOPO), inner leave-one-rep-out (`stage19_temporal.choose_C_reps`), identical to Stage 19 / Stage 27b.
- **Feature cache:** VideoMAE `/media/dhqg/d3/vlia_outputs/stage19/feat/own/<vid>.npz` (`S, V25, V50, V100`); SigLIP `/media/dhqg/d3/vlia_outputs/stage16/emb/<vid>.npz`.
- **Evaluation points:** `p25` and `p50`.
- **Metric:** Pooled accuracy (%) over 81 clips (chance = 44.4%).
- **G0 gate (tolerance ≤ 0.15 pp vs Stage 27b `summary.md`):**
  - `videomae`: p25 = 79.0%, p50 = 75.3%
  - `cat_all`: p25 = 77.8%, p50 = 76.5%
  - `ACF-stack`: p25 = 71.6%, p50 = 74.1%
  - (Plus `siglip` 69.1 / 77.8 and `late_all` 80.2 / 79.0 verified.)
- **New row (at `p25` and `p50`):**
  - `ACF-e2e`: Same leak-free, double-softmax-free end-to-end ACF network as above, per table & per point `j`, causal tokens `0..j+1` (`[S, V25]` at `p25`, `[S, V25, V50]` at `p50`), per-fold causal PCA `d = min(64, n_train_tokens - 1, D)`, inner leave-one-rep-out selection over `{2, 5, 10, 20, 50} × {1e-2, 1e-1}` (accuracy; seed 0; ties → fewer epochs, smaller wd), final outer prediction = mean probability over seeds `{0, 1, 2}`.

### Benchmark 3: HABIT Donut (Stage 22 / Stage 27b)
- **Dataset & split:** 277 gold S7414 episodes, K = 4, leave-one-block-out (5 blocks), inner leave-one-block-out balanced accuracy C selection, identical to Stage 22 / Stage 27b.
- **Feature cache:** `/media/dhqg/d3/vlia_outputs/stage22_features/<ep:06d>_<view>.npz`.
- **Evaluation points:** `end-2s`, `end-1s`, `end` (primary table column: `end-1s`).
- **Metric:** Balanced accuracy (%) over 277 episodes (chance = 25.0%).
- **G0 gate (tolerance ≤ 0.15 pp vs Stage 27b `summary.md`):**
  - `late_all` (both): end-1s = 69.1% (end-2s = 31.9%, end = 82.4%)
  - `videomae_robot`: end-1s = 66.7% (end-2s = 23.8%, end = 80.9%)
  - `siglip_robot`: end-1s = 26.3% (end-2s = 23.1%, end = 32.5%)
  - (Plus `videomae_head`, `siglip_head`, `cat_all`, `cat_robot` verified against Stage 27/27b.)
- **New row (at `end-2s`, `end-1s`, `end`):**
  - `late_robot`: Mean outer-fold probability `0.5 * (p_siglip_robot + p_videomae_robot)` using robot camera only.

---

## 2. Bootstrap & Paired Comparisons

- **Bootstrap:** `B = 10,000`, `seed = 0`, identical bootstrap index matrix across all methods within each benchmark (paired):
  - LIBERO-Goal: clip bootstrap over 120 clips (`rng.integers(0, 120, size=(10000, 120))`).
  - Own tables: table-stratified clip bootstrap over 81 clips (exact Stage 27b `boot`).
  - HABIT donut: block-stratified clip bootstrap over 277 episodes (exact Stage 27b `boot`).
- **Paired differences (`paired_diffs.csv`):** 95% percentile bootstrap CI (2.5%, 97.5%) for every newly completed fusion row against:
  - VideoMAE single-modality baseline (`videomae` / `videomae_robot`)
  - Concatenation baseline (`cat` / `cat_all` / `cat_robot`)

---

## 3. Interpretation Guardrails

- This is an **exploratory table completion** run; all results (positive, neutral, or negative) are reported verbatim.
- If any G0 cell deviates by `> 0.15 pp`, stop and report G0 FAIL without interpreting downstream cells.
- HABIT donut wording: *"nhận ra bánh được chọn từ cử chỉ chỉ tay (gần xong)"* (near-completion recognition), never *"đoán trước"*.
