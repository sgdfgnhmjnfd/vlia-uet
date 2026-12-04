# Stage 22 — SigLIP vs VideoMAE protocol

## Units and split

- Dataset: canonical `/home/dhqg/Downloads/full-20261202T053038Z-1-001/full/own_libero_goal_full_2026-12-01/own_libero_goal`.
- Unit: one clip ID plus one camera view.
- Primary and sole view: tren. Ego is not evaluated in this run; the task does not require ego reporting.
- Primary evaluation: leave-one-recording-session-out over s1/s2/s3.
- 120 clip IDs and 40 test clips per outer fold.
- Inner C selection leaves out one training recording session.
- No frame or clip appears in both training and test sets of an outer fold.

## Causal windows

Actual duration is the decoded frame count divided by FPS. Endpoints:
- p25 = 25% of actual duration
- p50 = 50% of actual duration
- p75 = 75% of actual duration
- p100 = 100% of actual duration

Only frames at or before the endpoint are used.

## SigLIP

- `google/siglip-so400m-patch14-384`
- Snapshot `9fdffc58afc957d1a03a25b10dba0329ab15c2a3`
- 4-fps causal frame sampling
- First-frame/motion feature: `[z1, mean(z_t-z1)]`
- L2-normalized embeddings
- Fixed square padding and no crop
- Class-balanced float64 multinomial logistic regression
- C grid: 0.01, 0.1, 1.0, 10.0, 100.0

## VideoMAE

- `MCG-NJU/videomae-base-finetuned-ssv2`
- Snapshot `e3f23b7a9bcc6f6b0bbf44da097c0f94548c6ec5`
- 16 frames evenly sampled from 0 through the causal endpoint
- 224×224, Stage 19 mean/std normalization
- Restore q/v biases and zero key bias
- L2-normalized `fc_norm(mean(last_hidden_state))`
- Same classifier, C grid and split as SigLIP

## Metrics

Accuracy, balanced accuracy, macro-F1, per-class precision/recall, confusion matrices and paired video-level bootstrap. Bootstrap: 10,000 iterations, seed 0.

## Boundary

Offline recognition only. No robot rollout, 20-episode probe or Stage 21A Part B gate is authorized.
