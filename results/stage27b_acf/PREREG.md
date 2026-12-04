# Stage 27b PREREG: ACF fixes, HABIT S7414 donut + own videos (exploratory, one round)

Written 01/12 after Stage 27 (ACF-both 44.8 at end-1s, H-ACF1/H-ACF2 FAIL). Diagnosis (from Stage 27 inner CV, not the
test blocks): (1) the neural ACF overfits (~220 train episodes, 2304/1536-d input, 150 fixed epochs; inner CV also
27–64%); (2) the gate was fitted on training predictions, where the high-dimensional SigLIP head looks best, so it
put ~0.68 weight on the weakest branch; (3) all three points were trained jointly. One pre-registered round; every
result is reported, PASS or FAIL. At most one further round, with a new PREREG, and the number of rounds is stated.
EgoIntent: not used (Trang 01/12).

## Data, split, metric (unchanged sources)
- **Donut** = Stage 22/27: 277 gold episodes, K = 4, leave-one-block-out (5 blocks), balanced accuracy,
  block-stratified bootstrap. Tokens S, W-2, W-1, W0 from the Stage 22 cache; points end-2s, end-1s, end.
- **Own videos** = Stage 16/19 protocol: shared tables A–D, 81 clips (3 persons × 3 reps per task), per-table K
  (A 3, B 2, C 2, D 2), leave-one-person-out per table, inner leave-one-rep-out, pooled accuracy (chance 44.4%),
  clip bootstrap stratified by table. Tokens S, V25, V50, V100: VideoMAE from the Stage 19 cache
  (`stage19/feat/own`); SigLIP so400m from the Stage 16 per-frame cache (`stage16/emb`): S = frame at t = 0,
  Vp = mean of the frames in the Stage 16 window [t_on, t_on + p% (t_end − t_on)] (≤ 16 evenly spaced).
  Points p25, p50, p100.
- Bootstrap B 10,000, seed 0, same indices for every row (paired). Causal: a point uses only tokens ending at or
  before it.

## Rows
- Single rows: Stage 18 balanced LogReg on the one token ending at the point (donut: 4 = feature × view;
  own: VideoMAE, SigLIP). C by inner CV (donut: leave-one-block-out, balanced accuracy; own: Stage 19
  choose_C_reps, leave-one-rep-out, accuracy).
- cat_all: same LogReg on the concatenation of the single rows' tokens at the point. late_all: mean probability of
  the single rows. Own also videomae_SM = [VideoMAE S, VideoMAE Vp] (Stage 19 "S+M").
- **ACF-stack (main):** object branch = LogReg on the concatenated SigLIP tokens S..t (all views); motion branch =
  LogReg on the concatenated VideoMAE tokens S..t; C and the inner out-of-fold probabilities of each branch from the
  same inner CV. A per-class gate g ∈ [0, 1]^K (sigmoid of K parameters) is fitted on the inner out-of-fold
  probabilities only (balanced NLL of normalize(g·p_obj + (1 − g)·p_mot), L-BFGS, init g = 0.5), then applied to the
  branches refitted on the whole training fold. One model per point.
- ACF-stack-adapt (descriptive): g_c = sigmoid(w_c + v·(H(p_mot) − H(p_obj))), H normalised entropy, same fitting.
- ACF-neural-reg (donut only, descriptive): Stage 27 network with T-recent/G-adapt fixed, per-branch z-score + PCA to
  64 dims fitted on the training fold, one model per point; epochs ∈ {2, 5, 10, 20, 50} × weight decay ∈ {1e-2,
  1e-1} chosen per outer block by inner leave-one-block-out balanced accuracy at that point (1 seed; ties → fewer
  epochs, then smaller wd); final = mean of seeds 0, 1, 2.

## Gates
- **G0:** donut 16 single cells = Stage 22 (±0.15 pp); own VideoMAE S, M25, M50, M100, S+M25, S+M50, S+M100 =
  Stage 19 `accuracy.csv` (±0.15 pp). Else stop without interpretation.
- **NC:** labels permuted within block (donut) / within table (own), ACF-stack: flag if donut ≥ 40% or
  own ≥ 59.4% (chance + 15).

## Tests (three, Bonferroni: 98.33% CI = percentiles 0.833 / 99.167)
- **H1 (donut, end-1s):** ACF-stack-both − cat_all > 0 and CI lower > 0.
- **H2 (donut, end-1s):** ACF-stack-both − videomae_head > 0 and CI lower > 0.
- **H3 (own, p50):** ACF-stack − cat_all > 0 and CI lower > 0.
- Descriptive only: other points; ACF-stack-robot (donut, robot view only); ACF-stack-adapt; ACF-neural-reg;
  late_all; gate g by point and class; per block / per table.

## Wording
Donut: "nhận ra bánh được chọn từ cử chỉ chỉ tay (gần xong)", never "đoán trước". If H1/H3 fail: "a learned
per-class gate does not add over concatenation on these small datasets".
