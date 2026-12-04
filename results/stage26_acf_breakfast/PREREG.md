# Stage 26 PREREG: Adaptive Causal Fusion (ACF), Breakfast Part A (exploratory)

Data/splits/metric/bootstrap as Stage 23b (8bebb10) and 24c (53604f0): 492 videos, 4 official splits, balanced
accuracy, chance 0.10, person bootstrap 10,000 seed 0, same weights for all rows (paired differences).
Inputs: cached SigLIP 32-frame grid (23b) and new VideoMAE-SSv2 windows of 16 consecutive frames every 2 s up to
p50 (Stage 26 cache); strictly causal: only frames < prefix_n(T, p).
Model: spec in the Stage 26 prompt §3, fixed; 4 configs {T-mean, T-causal} x {G-const, G-adapt}; 40 epochs,
AdamW 1e-3, wd 1e-2, 3 seeds averaged at test.
Selection: per outer split, 3-fold person-grouped inner CV on training people, by inner p25 balanced accuracy,
ties -> simpler config. Test folds are used once.
G0: siglip and cat24c baselines reproduce 23b/24c at p10/p25/p50 within 0.002, else stop without interpretation.
Primary (p25, two tests, Bonferroni, 97.5% CI = percentiles 1.25/98.75):
H-ACF1: ACF − siglip > 0 and CI lower > 0.
H-ACF2: ACF − cat24c > 0 and CI lower > 0  (ACF counts as a new contribution only if H-ACF2 passes).
NC: labels permuted within person, chosen config at p25: expect ≈ 0.10, flag if ≥ 0.20.
Descriptive only: p10, p50; cat-cont (continuous windows without gate); chosen config per split; mean gate g by p
and by class (does trust shift from SigLIP to motion as p grows?); per-class recall.
Expectation before training: 24c concat gave +0.022 at p25 (CI includes 0); with ~370 training videos per split
a learned gate may not beat concat. A FAIL is reported as a result.
