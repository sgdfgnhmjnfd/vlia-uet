# Stage 22 Extension — `ego` and `tren+ego` Views (SigLIP vs VideoMAE)

## Scope and relationship to Stage 22 (`tren`)

- Base Stage 22 results in `results/stage22_goal_recognition/` (`tren` only) are untouched.
- This extension evaluates two additional views under the exact Stage 22 protocol:
  1. `ego` (chest/egocentric camera, 120 clips)
  2. `tren+ego` (feature-level concatenation `[X_tren, X_ego]` along the feature axis prior to per-fold standardization)
- `tren` is re-evaluated from the existing cached features (`/media/dhqg/d3/vlia_outputs/stage22_goal_recognition/features/<clip_id>_tren.npz`) as a reproducibility gate: all `tren` accuracies, balanced accuracies, and macro-F1 values must match `results/stage22_goal_recognition/summary.csv` to within `1e-12`.

## Dataset, geometry, and splits

- Canonical dataset: `/home/dhqg/Downloads/full-20261202T053038Z-1-001/full/own_libero_goal_full_2026-12-01/own_libero_goal` (`labels_all.csv`, SHA-256 `64f923cb4b95f508bb318af29ab2cb2e4675584abdf43a8b76792ad96beb8747`).
- 120 unique clip IDs, 10 goals (`G01`–`G10`), 3 sessions (`s1`, `s2`, `s3`), 4 clips per goal per session.
- Geometry normalization before square black-border padding (no crop), identical to Stage 21A and `scripts/stage22_goal_recognition.py`:
  - `tren`: `s1` rotate 180°, `s2_20_G02` rotate 90° CW, `s3` (except `s3_26_G03`) rotate 90° CW, all others identity.
  - `ego`: `s1` and `s3_26_G03` rotate 90° CCW, all others identity.
- Outer split: leave-one-recording-session-out (`s1` / `s2` / `s3`, 40 test clips per outer fold).
- Inner split: leave-one-training-session-out for `C` selection on balanced accuracy with edge extension (`C_grid = [0.01, 0.1, 1.0, 10.0, 100.0]`, extending by `/10` or `*10` if boundary wins).

## Causal windows and encoders

- Endpoints: `p25`, `p50`, `p75`, `p100` of actual decoded clip duration `(frames - 1) / fps`, strictly causal from frame 0.
- SigLIP: `google/siglip-so400m-patch14-384` (snapshot `9fdffc58afc957d1a03a25b10dba0329ab15c2a3`), 4-fps sampling (plus VideoMAE indices, identical to Stage 22 `tren` extractor), L2-normalized embeddings, feature `[z1, mean(z_t - z1)]`.
- VideoMAE: `MCG-NJU/videomae-base-finetuned-ssv2` (snapshot `e3f23b7a9bcc6f6b0bbf44da097c0f94548c6ec5`), 16 evenly spaced causal frames at 224×224 with ImageNet mean/std normalization, restored `q_bias`/`v_bias` and zeroed `k_bias`, L2-normalized `fc_norm(mean(last_hidden_state))`.
- Classifier: class-balanced float64 multinomial logistic regression via LBFGS (`max_iter=500`, `strong_wolfe`).
- Feature extraction device for `ego`: `cuda` (offline cache `HF_HOME=/media/dhqg/d3/hf_cache`, `HF_HUB_OFFLINE=1`).

## Metrics and comparisons

- Accuracy, balanced accuracy, macro-F1, per-session accuracy, per-goal precision/recall/F1, and confusion matrices for every `(method, view, observation)`.
- Paired clip-level bootstrap (`B = 10,000`, `seed = 0`):
  1. Method comparison within each view (`SigLIP - VideoMAE`).
  2. View comparisons within each method (`ego - tren`, `tren+ego - tren`, `tren+ego - ego`).

## Boundary

Offline video recognition only. No robot rollouts or Stage 21A Part B execution.
