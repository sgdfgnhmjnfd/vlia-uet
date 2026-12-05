# cfg_official_300: deviations

1. **Work folders by environment variable.** `bosung_c_rerun.py` (`C_WORK`, `C_RES`) and `run_stage12_e2e.py` (`F_WORK`, `F_RES`) read their work and results folders from the environment. The defaults are unchanged, so Stage 12, Stage 15 and the bosung files are never read back or overwritten. Everything else in those scripts is unchanged. The F contact sheet stays outside git in `F_RES`.
2. **Harness output root.** `check_out()` in `libero_goal_ablation.py` also accepts `/media/dhqg/d3/vlia_outputs/cfg_official_300/` for the closed-loop row, in addition to the bosung folder. Nothing else in the harness changed.
3. **Start time.** GPU work waits until the Part B B2 and support jobs are gone (Trang, 04/12). B2 ended 18:58; support started 19:14.
4. **Interruptions (no effect on the numbers; every step resumed from its own finished files).**
   - 04/12 20:51 paused by Trang during C extract (139 feature files kept); resumed 21:25.
   - The runner's wait loop first matched another session's monitor shell; the pattern was narrowed to real Part B python/launcher processes (commit b873f21).
   - 04/12 21:28 machine restart (power loss) during C extract, 142/379 feature files kept; resumed 05/12 12:45.
   - 05/12 13:31 an automatic NVIDIA driver upgrade (kernel module 595.99, userspace 595.112) broke NVML and EGL. C (GPU) had finished. F score ran on CUDA, which still worked; Gate F passed with tokens, asks and τ identical to Stage 12. The first rollout failed at EGL setup with 0 episodes written. After Trang rebooted (15:48, driver 595.112.07) the rollouts ran from scratch with EGL as registered.
5. **Stage 14b files copied into this branch.** `scripts/run_stage14b_variants.py` and `results/stage14b_generate_variants/sentences_G2.csv` are byte copies of commit `a469873` (the branch base did not contain them); `scripts/cfg_g_check.py` imports them unchanged and only points the work folder to `cfg_official_300/g_check`. G check 20/20 byte-equal, so the stored sentences were used.
6. **Media in git (Trang, 05/12).** Rollout videos (`videos/`), episode files (`episodes/`), the F contact sheet and the run log (`STATE.md`) are committed at Trang's request. They are outputs only; no number was changed.
