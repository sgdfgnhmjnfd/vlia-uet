# Stage 23b pre-registration: SigLIP on raw Breakfast videos (written before any accuracy is computed)

Reference: `results/stage23_breakfast/prereg.md`, sha256 281df06d29fb33de72c7cb48c395fc0c7542a11f8601549ea30de65f7caba0d9.
Everything not stated here is identical to Stage 23 (4 official splits; C by 3-fold GroupKFold over train people, grid
{0.01,0.1,1,10} extended once at edge; StandardScaler/PCA fit on train only; logistic class_weight="balanced";
balanced accuracy; person bootstrap 10,000 resamples seed 0, paired on the same resamples; T = Conv1D 2 layers, 128 ch,
3 seeds, early stopping on 20% of train people; Part B leakage checks; label-shuffle check).

## Data
- 492 videos, one camera per recording (priority cam01 > webcam01 > webcam02 > stereo01 > cam02), all 52 people;
  11 recordings excluded (video vs ground-truth frame-count mismatch > 15). List: `videos_used.csv`.
- Video source: Hugging Face third-party copy of the Breakfast videos (frame counts checked against ground truth).
- A*_23b (Part B actions, >= 1 test segment per split with >= 3 dishes): pour_milk (K=4), crack_egg (K=3),
  take_plate (K=3). `astar_23b.json`.

## Run level: 2 (sparse)
Measured speed made level 1 (72.8 h) and level 2 (19.5 h at 3 threads) both exceed 14 h; Trang chose level 2,
32 frames/video, 6 threads (decided before any accuracy).
- Part A grid: 32 frames evenly spaced over time (middle of 32 equal parts).
- Part B own frames: 4 fps inside each A*_23b segment [s, e) (segment >= 1 s), at most 8, evenly spaced;
  context frame s-4 (if >= 0) for CTX-S.
- Dropped at level 2: H-pred, HIST-pred, S+M+H-pred. T runs on the 32-frame sequence.

## Features (z = L2-normalised SigLIP so400m-patch14-384 image embedding, 1152-d; extraction copied from
`code/scripts/score_own_videos.py` @1e35290: AutoProcessor/AutoModel, pooler_output, F.normalize fp32, BGR->RGB)
- S = z of first grid frame (independent of p).
- M-delta = mean(z_t - z_S) over observed grid frames (frame index < n, n = Stage 23 prefix definition); 1 frame => 0.
- S+M = [S, M-delta]. T = observed grid sequence -> StandardScaler -> PCA-256 (train) -> Conv1D.
- Part B: SEG = mean z over own frames in [s,e); CTX-S = z at s-4 (zero vector if s-4 < 0);
  PRE = mean z of grid frames with index < s; HIST-oracle identical to Stage 23, rerun on these videos.

## I3D comparison rows (same videos, same samples)
- I3D-matched (main): full 2048-d I3D x_t taken at exactly the same frame indices as SigLIP (from the Stage 23 zip),
  same S/M-delta/S+M/T/SEG/CTX-S/PRE definitions. Asserted same sample list and frame indices.
- I3D-Stage23 (reference, descriptive): saved Stage 23 predictions restricted to these videos.

## Hypotheses (Part A K=10, chance 0.10, p25 unless stated)
- HS-1: SigLIP S >= 0.80 => "scene already sufficient with SigLIP".
- HS-2 (main): SigLIP S - I3D-matched S; "SigLIP sees more scene" if CI lower bound > 0.
- HS-3 (main): SigLIP M-delta CI lower bound > 0.10.
- HS-4 (main): SigLIP (S+M) - SigLIP S CI lower bound > 0.
- HS-5 (descriptive): SigLIP S+M - I3D-matched S+M and SigLIP T - I3D-matched T at p10/25/50/100.
- HS-6: SigLIP SEG macro CI lower bound > macro chance (mean 1/K_a).
- HS-7 (level 2, descriptive): SigLIP PRE - SigLIP SEG.
- Descriptive: SigLIP SEG - I3D-matched SEG; SigLIP CTX-S - I3D-matched CTX-S.

## Conclusion rule
1. HS-3 and HS-4 pass: "With VLIA's SigLIP features, on Breakfast the temporal change still carries dish information beyond the scene; Stage 23 does not depend on I3D alone."
2. HS-3 passes, HS-4 fails: "With SigLIP, temporal change carries dish information but adds nothing over the scene."
3. HS-3 fails: "With SigLIP, temporal change is not shown to carry dish information on Breakfast; Stage 23's result is tied to I3D (built-in motion)."
Plus one sentence from HS-2.

## Required checks
Label shuffle (SigLIP S+M p25 ~ 0.10); selftest on synthetic data before the real run (no person in both train and test;
scaler/PCA/C train-only; M-delta = 0 for identical frames; S independent of p; no frame >= n in prefix; CTX-S/PRE use no
frame >= s; SEG only frames in [s,e); I3D-matched and SigLIP use identical sample lists and frame indices).
