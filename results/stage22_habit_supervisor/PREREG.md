# Stage 22 PREREG (HABIT-Supervisor), written 29/11 before Step 4

**Data.** S7414 "Provide the desired donut to the person", first pointing of each episode. Labels = gold k
(`k_gold_S7414.csv`): 277 episodes where Trang and Hưng agree (kappa 0.990), K = 4, chance 25%.
Classes: k1 81, k2 78, k3 70, k4 48 (k4 under-represented: 22 of Hưng's 27 unclear are Trang's k4; DEVIATIONS 9).
S8789 is not part of any rule (DEVIATIONS 10–11).

**Anchor (DEVIATIONS 10, option A).** end = last frame of the first human pointing subtask (index 44). fps 10.
- S = first frame of the episode.
- M(end−2 s), M(end−1 s), M(end) = 2 s windows (20 frames) ending at end−20, end−10, end frames, start clipped at frame 0
  (number of shortened windows reported).

**Views.** front_view (robot camera, primary), human_front_view (head-mounted, secondary).

**Features** (frozen, cached).
- VideoMAE-SSv2 (`MCG-NJU/videomae-base-finetuned-ssv2`, Stage 19 code path: 16 frames evenly in the window, 224 centre
  crop, fc_norm of the mean token, L2-normalised, q/v bias fix). S = the first frame repeated 16 times.
- SigLIP (`google/siglip-so400m-patch14-384`, Stage 16/18 encoder) image embedding, mean over 16 frames evenly in the
  window; S = the first frame.

**Classifier.** Stage 18 LogReg (balanced class weights, standardised on train folds, L-BFGS), C chosen by inner CV on
the training folds from (0.01, 0.1, 1, 10, 100), extended one step at the grid edge.

**Split.** Grouped CV by recording block (5 blocks of S7414: 260414/1082/01, 260416/1014/01–03, 260417/1014/01),
leave one block out. Inner CV for C: leave one block out within the training blocks.

**Metric.** Balanced accuracy on out-of-fold predictions. 95% CI: bootstrap over episodes, resampled within blocks,
B = 10,000, seed 0.

**Rules (front_view, VideoMAE = main feature; SigLIP and human_front_view descriptive).**
- **R0 (no scene leak):** S ≤ chance + 10 points (≤ 35%).
- **R1:** dropped (pointing starts at frame 0, no pre-pointing window).
- **R2 (intent from motion):** M(end−1 s) − S > 0, paired bootstrap CI lower bound > 0.
- **R3 (early):** M(end−1 s) ≥ 0.8 × M(end). Reported either way.
- **Descriptive:** accuracy vs window (end−2 s / end−1 s / end); front vs human view; VideoMAE vs SigLIP; per class;
  per block; number of windows that may contain robot motion (reach heuristic, DEVIATIONS 5, unreliable).
- No cross-task transfer (only one task with labels).

**Wording.** If only M(end) is good, write "recognises the chosen donut from the completed pointing gesture", not
"predicts intention before acting". No claim about unseen persons (no person id).
