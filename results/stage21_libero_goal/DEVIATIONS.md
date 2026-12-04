# Stage 21 deviations (written before any training or rollout)

1. **Training data (Trang, STOP A 27/11):** LIBERO-Goal uses all 428/428 demos (52,042 frames) of `lerobot/libero` task_index 10–19; the LIBERO-10 25k runs used 335/379 demos kept by the oracle phase filter. No phase filter is written for Goal.
2. **No semantic (phase-boundary) action padding** for Goal: there are no phases, so action chunks are padded only at the episode end (native LeRobot padding). The LIBERO-10 runs padded at oracle phase boundaries for both models.
3. **Steps:** 25k steps, batch 32, as the LIBERO-10 runs (Trang). On 52k frames this is about 15 epochs vs about 9 on LIBERO-10; stated as a limitation.
4. **Episode limit 300 steps** (LeRobot default for `libero_goal`; Trang OK).
5. **Intention table:** `task_embeddings_goal.npz` = the 10 Goal rows of the existing `libero_intention_only_v1/task_embeddings.npz` (built by `v3_stage4_task_embeddings.py`, same encoder and template), not a re-encoding; sha256 c5209f9d….
6. **sklearn is not installed;** first-frame logistic regression uses the Stage 15 torch `LogReg` (C = 1).
7. **LIBERO's own `is_close` / `turn_off` predicates return False at exactly qpos 0** (strict inequalities); all drawers and the stove are at qpos 0.0 (closed / off) in every init state.
8. **Checkpoints:** every 2,500 steps kept (no pruning), at `/media/dhqg/d3/vlia_outputs/stage21/train/{vlia,smolvla}`.
