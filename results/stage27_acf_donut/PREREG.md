# Stage 27 PREREG: Adaptive Causal Fusion (ACF) on HABIT S7414 donut (exploratory)
Data/split/metric/bootstrap = Stage 22 (f25a16a, PREREG 987e52c6): 277 gold episodes, K = 4, leave-one-block-out
(5 blocks), balanced accuracy, block-stratified bootstrap B 10,000 seed 0, same indices for all rows (paired).
Features: Stage 22 cache only (no extraction). Causal token sequence S, W-2, W-1, W0 (2 s windows, step 1 s);
prediction points end-2s, end-1s, end use only windows ending at or before the point.
Model: spec in the Stage 27 prompt §3, fixed; 4 configs {T-mean, T-recent} x {G-const, G-adapt}; 150 epochs,
AdamW 1e-3, wd 1e-2, 3 seeds averaged.
Selection: per outer block, inner leave-one-block-out on the 4 training blocks, by inner end-1s balanced accuracy,
ties -> simpler config. Test block used once.
G0: the 16 single cells reproduce Stage 22 within ±0.15 pp, else stop without interpretation.
Primary (ACF-both, end-1s; two tests, Bonferroni, 97.5% CI = percentiles 1.25/98.75):
H-ACF1: ACF-both − videomae_head (best single, Stage 22: 73.3) > 0 and CI lower > 0.
H-ACF2: ACF-both − cat_all (concat baseline) > 0 and CI lower > 0  (new contribution only if H-ACF2 passes).
NC: labels permuted within block, chosen config at end-1s: expect ~25%, flag if >= 40%.
Descriptive only: end-2s and end; ACF-robot vs videomae_robot and cat_robot; late_all; chosen config per block;
mean gate g by time point and by class; per-block results (block 260414/1082/01 was ~chance).
Expectation before training: only ~220 training episodes per fold and 3 time steps, so a learned gate and
cross-attention may not beat concat or the best single feature. A FAIL is reported as a result.
Wording: "nhận ra bánh được chọn từ cử chỉ chỉ tay (gần xong)", never "đoán trước".
