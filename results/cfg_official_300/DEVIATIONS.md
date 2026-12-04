# cfg_official_300: deviations

1. **Work folders by environment variable.** `bosung_c_rerun.py` (`C_WORK`, `C_RES`) and `run_stage12_e2e.py` (`F_WORK`, `F_RES`) read their work and results folders from the environment. The defaults are unchanged, so Stage 12, Stage 15 and the bosung files are never read back or overwritten. Everything else in those scripts is unchanged. The F contact sheet stays outside git in `F_RES`.
2. **Harness output root.** `check_out()` in `libero_goal_ablation.py` also accepts `/media/dhqg/d3/vlia_outputs/cfg_official_300/` for the closed-loop row, in addition to the bosung folder. Nothing else in the harness changed.
3. **Start time.** GPU work waits until the Part B B2 and support jobs are gone (Trang, 04/12). B2 ended 18:58; support started 19:14.
