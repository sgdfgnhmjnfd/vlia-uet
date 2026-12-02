# Stage 21A preregistration

## Question and scope

Recognize the intended LIBERO-Goal task (ten closed-set labels G01–G10) from one person's recordings of the same tabletop scene. The primary comparison is scene-only (`S`) against scene plus observed motion (`S+M`) across three recording sessions. This is not a test of generalization to other people. Robot rollouts are Part B and are not authorized by this preregistration.

## Data and provenance

- Dataset: `own_libero_goal_full_2026-12-01`, 120 labeled clips, two views per clip, three sessions, four clips per goal per session.
- Labels: `labels_all.csv`, expected and observed SHA-256 `64f923cb4b95f508bb318af29ab2cb2e4675584abdf43a8b76792ad96beb8747`.
- The supplied ZIP's expected SHA-256 is `4ecb88fb7bf9c143bf8216f84a42911e882d171d1c17a2967268646fdd1bd8f5`; the local ZIP's observed hash is `67a4b0bf1e0b5428eab15ed7663d085dfd50950eee416b06d65a239432e94f64`. ZIP CRC validation passed. The discrepancy is retained and does not change or exclude any labeled clip.
- The recorded camera geometry is normalized using the fixed rotation table in `config.json`; all frames are then padded to a square with black borders, never center-cropped. The reviewed contact sheets and source videos remain outside Git.
- Labels are aligned to the ego camera. The measured median absolute tren–ego motion lag is 0.4 s (IQR 0.175–0.7 s); no labels or camera timestamps will be shifted. All 120 pairs are retained, including the four pairs with absolute lag above one second.

## Frozen representations

- SigLIP so400m patch14 384, local Hugging Face snapshot `9fdffc58afc957d1a03a25b10dba0329ab15c2a3`. Sample each clip at 4 fps through `t_end`; apply the model's frozen image processor to the square-padded frames and L2-normalize each frame embedding. `S = z_1`; `M` is the mean of `z_t - z_1` for sampled frames within the causal window; `S+M = [z_1, M]`.
- VideoMAE-base fine-tuned on SSv2, local snapshot `e3f23b7a9bcc6f6b0bbf44da097c0f94548c6ec5`, frozen. Use 16 frames evenly spaced from the start through each window endpoint; for `S`, repeat the first frame 16 times. Resize square-padded frames to 224×224 and apply ImageNet normalization. The representation is the L2-normalized `fc_norm(mean(last_hidden_state))`; `S` is the first-frame representation, `M = V - S`, and `S+M = [S, M]`. Restore the checkpoint's query/value biases and zero key bias, matching the Stage 19 implementation.
- `cat` concatenates the SigLIP and VideoMAE `S` or `S+M` representations. Each view is encoded independently; `tren+ego` concatenates the two corresponding view representations and is descriptive only.
- Readers are fixed frozen-feature logistic regressions. Standardization is fit on the training fold only. Select `C` using the Stage 18 grid `(0.01, 0.1, 1, 10, 100)`, with its edge extension, using leave-one-training-session-out inner CV and balanced accuracy. The three outer folds leave out one complete session.
- Required causal endpoints are `S` (0 s), `Pre` (`t_on`), `On+0.5`, `On+1`, `On+2`, and `p25`, `p50`, `p75`, `p100` of the interval from `t_on` to `t_end`. Each endpoint is clamped to the available clip duration. The same label timestamps are used for both views.

## Evaluation and decision rules

- Primary split: leave-one-session-out (LOSO), 80 training and 40 test clips per fold. Secondary descriptive split: four repetition folds, taking the within-session/goal clips in `order_idx` order.
- Report ten-goal accuracy (chance 10%) and six-group accuracy (chance 1/6), including every clip, reader, view, window, per-goal, per-session, and confusion matrix.
- Bootstrap clips with replacement 10,000 times using seed 0. Paired comparisons use identical clip-resample indices.
- Negative control: for cat/tren/p50, shuffle training labels within each LOSO outer fold, reselect `C` by inner CV, and repeat 20 times.
- **Primary reader/view/split:** cat, tren, LOSO. Practical effect margin is fixed at δ = 0.10.
- **R0:** cat/tren/LOSO scene-only (`S`) accuracy must be at most 0.20. If it fails, report the scene leakage and do not claim H1.
- **H1:** at p50, `(S+M) - S` must be at least 0.10 and the lower bound of the paired 95% clip-bootstrap interval must be above zero.
- **H2:** `On+1 - Pre` must be at least 0.10 and the lower bound of the paired 97.5% interval must be above zero (Bonferroni for H1 and H2).
- If performance improves only after `t_on`, describe the result as recognition after observing part of the action, not prediction before acting. Conclusions are limited to cross-session performance for the recorded person.

## Compute and implementation

The user explicitly authorized GPU use despite the protocol's CPU default. The preregistered feature-extraction benchmark and full feature extraction will use CUDA only if the one-minute load is below 8 and no other compute job is present; classifiers use four CPU threads. The five-clip benchmark is a speed estimate only and will not be used for model selection. No feature extraction, task evaluation, or accuracy analysis has been run before this preregistration commit.

Implementation source: Stage 19 at base commit `4942b23` for VideoMAE preprocessing/bias restoration; Stage 18 at base commit `4942b23` for the balanced logistic regression, `C_GRID`, and edge extension. The Stage 21A script includes its own geometry, temporal windows, and folds.
