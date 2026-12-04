# Pre-registration: retrain with the official recipe R* (28/11/2026)

Decided by Trang at STOP A (28/11), changed the same day: no Kaggle, the lab trains both models. Written before any training of this stage.

## Recipe R* (= `lerobot/smolvla_libero` train_config, but VLM frozen as in the SmolVLA paper)
Dataset `lerobot/libero` rev a1aaacb (1,693 episodes, 40 tasks, 273,465 frames, all used, no oracle subset, no phase padding);
state 8-D; cameras image→camera1, image2→camera2; empty_cameras 0; resize 512; chunk 50, n_action_steps 50, flow 10;
freeze_vision_encoder True, train_expert_only True, train_state_proj True; AdamW lr 1e-4, betas (0.9, 0.95), eps 1e-8,
weight decay 1e-10, grad clip 10; LeRobot cosine_decay_with_warmup (warmup 1,000, decay 25,000, min 2.5e-6);
batch 32; fp32 (no AMP); seed 1000; init `lerobot/smolvla_base`; **S = 25,000 steps**, checkpoint every 2,500.
Gradient accumulation only if batch 32 does not fit in 16 GB (probe: peak 8.7 GB, not needed).

Diff vs our old recipe: data (LIBERO-10 335 ep with phase padding → all 1,693 ep, no phase padding); state declared
6 → 8; empty_cameras 1 → 0; weight decay 1e-4 → 1e-10; betas (0.9, 0.999) → (0.9, 0.95); no grad clip → clip 10;
our linear-warmup cosine to the last step → LeRobot schedule (decay 25k); seed 0 → 1000. Freeze flags unchanged.

## Models (only difference: the instruction channel)
- VLIA: empty instruction + intention token = row of `task_embeddings.npz` (40 tasks, SigLIP so400m T1).
- Baseline SmolVLA: task instruction, no token.
Both on the lab, alternating 5,000-step blocks (VLIA first), each block resumed with optimizer, scheduler and sampler
state; `scripts/run_train_official_all.sh`.

## Evaluation
LIBERO-10, harness `scripts/libero_goal_ablation.py` unchanged, 300 units, episode e uses init state e and seed 1000 + e,
520 steps, each checkpoint with its own config and stats. Order (later rows dropped first if time runs out):
1 baseline `correct`; 2 VLIA `I-only`; 3 VLIA `I-wrong`; 4 baseline `empty`; 5 VLIA `I-para`, `I-goal`;
6 baseline `L-para`, `L-goal`. Official `lerobot/smolvla_libero`: reuse the harness-check files (300 units, 145/300), added as a row of the summary.
Freeze rule: if both models have not reached S by 12:00 on 03/12/2026, evaluate at the last 5,000-step milestone both have.

## Pre-registered rules
Use `paired_bootstrap` (B = 10,000, seed 0) over the same units.

- **N1.** VLIA `I-only` − VLIA `I-wrong`: CI lower bound > 0. The token is still used under the new recipe.
- **N2.** Baseline `correct` (new) − baseline `correct` (old 25k, 55/300): CI lower bound > 0. The recipe change helped.
- **N3, descriptive, no pass/fail.** VLIA `I-only` − baseline `correct`; `I-para` − `L-para`; `I-goal` − `L-goal`;
  new − old for every condition; new baseline − official checkpoint.
  The three rollout seeds showed about 5 points of evaluation noise at 25k. Call any difference under 5 points a tie.

## Gates
G1 equivalence (script vs stock lerobot-train on one fixed batch; VLIA with zero adapter = plain policy, empty
instruction); G2 timing (200-step probe; stop if S must drop by more than one 2,500 block); G3 smoke eval at the first
checkpoints (loads and runs only, 10 units per model).
