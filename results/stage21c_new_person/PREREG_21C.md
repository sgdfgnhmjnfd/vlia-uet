# Stage 21C preregistration: goal recognition on a new person (p4)

Written and committed (local only) before any s4 feature extraction or any s4 prediction. Branch
`claude/stage21c-nguoi-moi`, base `b8669f6`. Script `scripts/stage21c_new_person.py`.

## Question and scope

Train the Stage 21A reader on all 120 clips of sessions s1–s3 (one person, Trang). Test it **once** on the 40 clips of
session s4, recorded by a different person (p4). The labels are the same ten LIBERO-Goal goals G01–G10, the scene is the
same and both cameras are the same. Results describe recognition "trên một người khác (p4)". With only one new person they
do not show generalization to people in general.

## Data and Step 0 checks (done before this commit)

- Dataset: `own_libero_goal_2026-12-04`. `labels_all.csv` sha256 `93be6d6d51aa755342beb3c1a7f40b787bd6600dd5014da0b7e5a9d812f25bfb`, 160 rows.
- s4: 40 clips, 4 per goal, 80 mp4 (tren and ego), all present.
- s1–s3: the md5 of all 240 mp4 equals the 01/12 data. The 14 old label columns differ in 0 cells. The 120-row subset reproduces the 21A label sha256 `64f923cb…8747`.
- s4 batches: batch 1 is s4_01–s4_24 (ego iPhone 12 Pro Max); batch 2 is s4_25–s4_40 (ego iPhone 14 Pro).
- Block order: G01, G02, G04, G05, G06, G07 | G08, G09, G10, G03. One annotator, ±0.5 s.
- Rotation for s4, from the prompt §0 table; s1–s3 use the 21A table unchanged:
  - tren: s4_01–24 rotated 90° clockwise; s4_25–40 not rotated.
  - ego: s4_01–23 rotated 180°; s4_25 rotated 90° counter-clockwise; the rest not rotated.
  - All frames are then padded to a square, with no centre crop.
- Contact sheets (first frame after rotation, kept outside git) were reviewed against the table:
  - the person is at the bottom edge in all 40 tren clips;
  - the 7 objects are in the same layout as s1–s3;
  - the drawers are closed and the stove is off;
  - ego is upright in both batches.
  - No STOP.
  - Per-clip geometry: `geometry_s4.csv`.
- tren–ego lag:
  - Method: motion energy at 10 fps (grey 64×64 mean absolute frame difference), Pearson r over ±2 s.
  - This is a re-implementation; 21A has no alignment code in the repository. On s1–s3 it reproduces the 21A `alignment_tren_ego.csv`: 111/120 lags identical and 119/120 within 0.1 s. Median |lag| is 0.4 s in both.
  - s4 batch 1: median lag −0.2 s, median |lag| 0.25 s (IQR 0.175–0.425), 0 clips with |lag| > 1 s.
  - s4 batch 2: median lag +0.3 s, median |lag| 0.30 s (IQR 0.175–0.50), 0 clips with |lag| > 1 s.
  - The batch-2 median |lag| is not above the 0.5 s limit. The s4 data report states that batch-2 tren is 0.5–1 s late; the measurement shows less. Both are reported.
  - Anchors are not shifted. Per-clip lags: `alignment_s4.csv`.

## Reader (Stage 21A, unchanged)

`scripts/stage21a_goal.py` at `b8669f6` is imported, not copied. It fixes:

- encoders: SigLIP so400m (4 fps; S = z₁; M = mean(z_t − z₁)) and VideoMAE-SSv2 (16 frames; M = V − S; query/value biases restored); `cat` = both;
- windows: S, Pre, On+0.5, On+1, On+2, p25, p50, p75, p100; same clamping;
- views: tren, ego, tren+ego (concatenation);
- classifier: balanced logistic regression; standardization fit on the training set; `C_GRID` (0.01, 0.1, 1, 10, 100) with edge extension.

The only change is the s4 rotation entries above.

Features:

- s1–s3: the 21A feature cache (`vlia_outputs/stage21a/features`, extracted on GPU) is reused read-only.
- s4: extracted on CPU, 4 threads.
- Check that this mix is valid: s1_01 was re-extracted on CPU and compared with the 21A GPU cache. Every array has relative L2 difference ≤ 0.22% and cosine ≥ 0.999998.
- CPU-vs-GPU extraction is a deviation from 21A and will be listed in `DEVIATIONS.md`.
- Speed: 67.5 s per video, about 90 min for the 80 s4 mp4. This is a timing measurement only; no s4 output was inspected. The speed test used s4_01 and s4_02 features, which were written to a separate directory and not read.

## Training and test

For every reader × view × window × mode (S or S+M):

1. Select `C` by the 21A inner rule: leave-one-session-out over s1, s2 and s3, scored by balanced accuracy.
2. Fit once on all 120 s1–s3 clips.
3. Predict the 40 s4 clips once.

No s4 information is used for any choice. No refit happens after seeing s4.

Metric: ten-goal balanced accuracy. With 4 clips per goal this equals accuracy; chance is 10%.

Bootstrap:

- Resample the 40 s4 clips with replacement, 10,000 times, seed 0, using the 21A `score_boot` statistic.
- Paired differences use identical resample indices.

## Decision rules (δ = 0.10)

- **R0-p4** (scene leakage): cat / tren / S accuracy on s4 must be ≤ 0.20. If it fails, report the leakage and do not claim P1.
- **P1:** cat / tren / p50. (S+M) − S must be ≥ 0.10, and the lower bound of the paired 97.5% bootstrap interval must be > 0.
- **P2:** videomae / ego / p50, same rule as P1.
- P1 and P2 use Bonferroni correction (two tests, hence 97.5% intervals).
- 21A reference values, LOSO within Trang:
  - cat/tren: S 0.100, p50 0.300, difference +0.200;
  - videomae/ego: S 0.083, p50 0.658, difference +0.575.

Descriptive only (no decision):

- every reader × view × window, S and S+M, with 95% intervals;
- the drop from 21A LOSO to s4 for every cell (`drop_vs_loso.csv`);
- per-goal recall and confusion matrices;
- six-group accuracy (drawer, bowl, cheese, bottle, plate, stove; chance 1/6);
- batch 1 (24 clips) vs batch 2 (16 clips) accuracy;
- a negative control for cat/tren/p50 and videomae/ego/p50: shuffle the 120 training labels, reselect C, fit and test on s4, repeated 20 times (seeds 0–19).

## Wording and limitations (fixed now)

- Wording:
  - Say "trên một người khác (p4)", never "người mới nói chung".
  - Any gain after `t_on` is "nhận ra mục tiêu sau khi thấy một phần hành động", not prediction before acting.
- Limitations:
  - s4 goals were recorded in blocks (order above). Block order can correlate with lighting or the camera batch.
  - The ego camera changed between batches (different phone, colour and angle).
  - The data report states a batch-2 tren lag of 0.5–1 s; the measured median is 0.3 s.
- 21A H2 remains FAIL. Stage 21C does not test or revisit it.

## Compute

- CPU only, 4 threads, at most 3 h CPU time in total.
- Check `uptime` and `nvidia-smi` before extraction.
- No downloads; `HF_HUB_OFFLINE=1`.
- Outputs:
  - features: `/media/dhqg/d3/vlia_outputs/stage21c/features/`;
  - results: `results/stage21c_new_person/`;
  - no video, frames or contact sheets in git.
