# Stage 28 Scientific Audit Report (READ-ONLY)

**Audit Date:** 2026-12-03  
**Audit Scope:** `results/stage28_table_fill/` (exploratory table completion for PreludeVLA Table II / `tab:readers`)  
**Audit Mode:** Strictly READ-ONLY (no training, no evaluation, no benchmark execution, no rollout, no feature extraction, no GPU, no edits to Stage 28 files, PREREG, or `main.tex`, no git commit/push/branch switch).

---

## 1. Executive Verdict

Stage 28's **computational reproducibility** is verified at exact clip/episode resolution across all 43 G0 reference cells (`max |diff| = 0.0000 pp`, 100% clip-by-clip prediction match against Stage 19, Stage 21A, Stage 22, Stage 27, and Stage 27b) and across all 45 rows of `paired_diffs.csv` (`max |err| < 0.00005 pp`). Its `ACF-stack` Negative Control on LIBERO-Goal `p50` behaves as expected around 10% chance (`10.92%` ego, `9.83%` tren/exo).

However, the audit identifies **two CRITICAL reporting/table flaws**, **two MAJOR statistical/methodological caveats**, and **several MINOR gaps** that MUST be fixed before placing Stage 28 numbers into the thesis or paper:

1. **[CRITICAL — LaTeX Row Conflation]** The draft `tab:readers` merged three architecturally and methodologically incompatible models into a single row labeled `ACF (e2e learned gate)`: Stage 28 `ACF-e2e` (causal prefix PCA, no duration `T`, no `pt`), Stage 27b `ACF-neural-reg` (full-train-token PCA, duration `dist` in seconds, `pt` in gate), and Stage 27 unregularized `ACF-robot` (no PCA, fixed 150 epochs, joint multi-point training). Fixed in [STAGE28_LATEX_CORRECTED.tex](STAGE28_LATEX_CORRECTED.tex).
2. **[CRITICAL — LaTeX Column Conflation]** The draft `tab:readers` placed single-view HABIT head-camera baselines (`siglip_head = 47.0`, `videomae_head = 73.3`) inside a column titled `Both` directly above multi-view `robot+head` fusion models (`cat_all`, `late_all`, `ACF-stack-both`, `ACF-neural-reg`). Fixed by adding a dedicated `Head` column in [STAGE28_LATEX_CORRECTED.tex](STAGE28_LATEX_CORRECTED.tex).
3. **[MAJOR — Multiple Comparisons & Non-Superiority vs VideoMAE]** None of the 45 comparisons in `paired_diffs.csv` are adjusted for multiple testing. Under BH-FDR across the 45 exploratory tests (`q < 0.05`), **zero positive gains** of `ACF-stack`, `ACF-e2e`, or `late_fusion` remain statistically significant (`q_BH45 >= 0.078`). Even *without* adjustment, **no ACF variant significantly outperforms single-branch VideoMAE on any benchmark, view, or horizon**.
4. **[MAJOR — Mechanism Confound on LIBERO-Goal `p50`]** At `p50`, `ACF-stack` and `ACF-e2e` ingest 3 temporal tokens (`[S, p25, p50]`) whereas `videomae`, `cat`, and `late_fusion` use only single-window `S+M` (`[S, p50 - S]`). Furthermore, `ACF-e2e` drives the SigLIP gate weight to `g = 0.040` (ego) and `g = 0.020` (tren/exo) — assigning **96–98% weight to VideoMAE**. Thus, the nominal `70.0%` vs `65.8%` point-estimate difference on LIBERO-Goal ego `p50` (CI `[-4.2, +12.5]`, `p_mcnemar = 0.424`) reflects near-unimodal multi-token VideoMAE aggregation rather than demonstrated cross-modal synergy.
5. **[MAJOR — Unverified Empirical NC for `ACF-e2e`]** Permutation Negative Control was run only for `ACF-stack` on LIBERO-Goal `p50`. No empirical permutation NC was executed for `ACF-e2e` on LIBERO-Goal or Own tables (`NOT VERIFIED` empirically; leak-freedom is supported by static code inspection and causality selftest only).

---

## 2. Provenance: Git Commits, Worktrees, and SHA-256 Hashes

### 2.1 Git State & Branch SHAs (Read-Only Snapshot)
- **Active repository:** `/home/dhqg/vlia-uet` (symlink to `/media/dhqg/d3/vlia-uet`)
- **Active branch:** `main` (`b04e8c06adb777105caf9707ec6b43f66f65d904`, behind `origin/main` by 21 commits; zero modified tracked files)
- **Untracked directories in working tree:** `results/stage22_audit/`, `results/stage25_harmonic/`, `results/stage28_table_fill/`, `results/v3_stage1_aggfusion__supplementary_untracked_20261027/` (plus newly created `results/stage28_audit/`)

| Git Ref | Full Commit SHA | Role in Audit |
|---|---|---|
| `HEAD` (`main`) | `b04e8c06adb777105caf9707ec6b43f66f65d904` | Active workspace checkout |
| `origin/main` | `30ccbe985b05aace4145ed6d35413d46659df2d3` | Remote main |
| `claude/stage16-scene-motion` | `e41e72c9eddf58bf542ea986f370a985c0e07915` | Own-tables `inventory.csv` & `t_on_manual.csv` |
| `claude/stage19-temporal` | `4942b23e20b432013a6e4244c3ae2b1bde6381d2` | Stage 19 Own-tables `accuracy.csv` |
| `claude/stage21a-goal-recog` | `b8669f6c192a322fd671f370a5bc3fafda2637b1` | Stage 21A LIBERO-Goal `summary.csv` & `recog.csv` |
| `claude/stage22-habit-supervisor` | `f25a16ab453071221301bbcbe3e249a382b502b1` | Stage 22 HABIT supervisor base commit |
| `claude/stage27-acf-donut` | `cdea5bedc64f0fb8006470c8ab19e3c49b30a0b5` | Stage 22/27/27b HABIT & Own-tables references |

Worktrees listed by `git worktree list`: 16 entries (1 active main worktree `/media/dhqg/d3/vlia-uet` and 15 prunable historical worktrees including `vlia-acf-donut`, `vlia-ego`, `vlia-goal-recog`, `vlia-habit`, `vlia-stage25-harmonic`).

### 2.2 Stage 28 Input File SHA-256 Checksums
| File Path | SHA-256 |
|---|---|
| `results/stage28_table_fill/PREREG.md` | `8071d6b29f054195c1df605dd8b6b4152567765072ff843a85b5e889ae76c6a6` |
| `results/stage28_table_fill/prereg_hash.txt` | `7401d792c7fee8ad3f79b2a833c7cee6a6f8be1afb1ee4796675ef8d3366ca6d` |
| `results/stage28_table_fill/stage28_table_fill.py` | `2aff6af5316d06f5f16295969162416429708b68f383ce057bf681bb30445e1f` |
| `results/stage28_table_fill/summary.md` | `1773edeb68b4fee1e4ac39afbfaad900972ee7bf3a18fcf7ceeac348d8e30dd9` |
| `results/stage28_table_fill/paired_diffs.csv` | `c3d5cafd75949668f40746d5e1ad622693457c64e1ea3b99caf59d00392dfff6` |
| `results/stage28_table_fill/config.json` | `3b8cc1f731b2c139434d42e821b34baf5b37a0caa8236e91b6040f3d2e32f2fe` |
| `results/stage28_table_fill/pred_libero.csv` | `fcbdb56d98018e0e94a14c9fbf169edffbd1c43e974b13fda5f73ce24bf7b549` |
| `results/stage28_table_fill/pred_own.csv` | `290852b0cba932b86080b9d94c74466cca99b77a2d44cbdafaf30637caf8971c` |
| `results/stage28_table_fill/pred_donut.csv` | `b7c394a7de56466bf27fe51d91947f2695cf86424de70218d41412283114493b` |
| `results/stage28_table_fill/run.log` | `f9da2834c8b908eca0d908e8d264fae9f34e9a04e58bf53fd5686ab3b6fcf1f4` |

**PREREG hash integrity:** `prereg_hash.txt` contains `8071d6b29f054195c1df605dd8b6b4152567765072ff843a85b5e889ae76c6a6  PREREG.md`, matching `sha256sum PREREG.md` and `config.json["prereg_sha256"]` identically → **PASS**.

### 2.3 Reference Stage Git Blob SHA-256 Checksums
| Git Spec | SHA-256 | Bytes |
|---|---|---:|
| `claude/stage21a-goal-recog:results/stage21a_goal_recog/summary.csv` | `e612fdb2da36ae8e661b41a0554871609b486e44ff42c1e6d20522cf89598518` | 16,189 |
| `claude/stage21a-goal-recog:results/stage21a_goal_recog/recog.csv` | `6e987d1b45ed1bc58bca6ca9f2814f2fec9db9f0d0912499c0d77dd89a4fece1` | 1,381,665 |
| `claude/stage19-temporal:results/stage19_temporal/accuracy.csv` | `ac4a7d68eda2c6b24f8ac33c2661f49ae9682a68f07605f4d022105ce75bb292` | 1,843 |
| `claude/stage27-acf-donut:results/stage22_habit_supervisor/recog.csv` | `3fd0485e424852d4b35e9e04c3b6554b44d2d198a1c163ad8b7c785a95902818` | 237,160 |
| `claude/stage27-acf-donut:results/stage22_habit_supervisor/k_gold_S7414.csv` | `e2a8a2815504ca49b39d44f95a63734f5f3872b560867ad148b239eb955e788e` | 2,249 |
| `claude/stage27-acf-donut:results/stage27_acf_donut/pred.csv` | `17b0b38bce2359711a62641a6942aa40890ee5d18fb191676a3022eaf6667b35` | 554,327 |
| `claude/stage27-acf-donut:results/stage27b_acf/pred_own.csv` | `61f5a63e1a3c85540e89b4cb85be78bb4c72b5ae2e1cad3554b597dc7d544acf` | 51,871 |
| `claude/stage27-acf-donut:results/stage27b_acf/pred_donut.csv` | `d2f8e5bbba88d65863034a3b8caca0eb7cff155472f39e4dc6ea361682ab0029` | 416,362 |
| `claude/stage27-acf-donut:results/stage27b_acf/summary.md` | `9aac13efda8c4679f62eab2da0eaadd5f0972f3ec113f1d9ca0baf34127e423b` | 4,619 |
| `e41e72c:results/stage16_scene_motion/inventory.csv` | `fdc785df87129a4d746cbbedf562a6a28557af7f19c4daa0fc548cac5984298f` | 10,274 |
| `e41e72c:results/stage16_scene_motion/t_on_manual.csv` | `c043194ea4a6c2bd6070adfeab4f7ba717cc2b7b9b93817550a42d7a3483c19d` | 3,414 |

---

## 3. Independent G0 Audit (43/43 Cells)

Every G0 cell was recomputed directly from Stage 28's saved prediction files (`pred_libero.csv`, `pred_own.csv`, `pred_donut.csv`) and compared against the original stage CSVs in git at BOTH aggregate metric level and **individual unit (clip/episode) prediction level**. Tolerance: `|diff| <= 0.15 pp`.

### 3.1 LIBERO-Goal (12/12 Cells — Accuracy %, 120 clips, LOSO 3 sessions)
Reference: `claude/stage21a-goal-recog:results/stage21a_goal_recog/summary.csv` & `recog.csv` (`split=LOSO`, `mode=S+M`).

| # | Reader | View | Point | Reference (%) | Stage 28 (%) | Diff (pp) | Clip Match | 1dp Rounding | Verdict |
|---:|---|---|---|---:|---:|---:|---:|---:|---|
| 1 | `siglip` | `ego` | `p25` | 28.3333 | 28.3333 | +0.0000 | 120/120 | 28.3 | **PASS** |
| 2 | `videomae` | `ego` | `p25` | 50.8333 | 50.8333 | +0.0000 | 120/120 | 50.8 | **PASS** |
| 3 | `cat` | `ego` | `p25` | 46.6667 | 46.6667 | +0.0000 | 120/120 | 46.7 | **PASS** |
| 4 | `siglip` | `ego` | `p50` | 33.3333 | 33.3333 | +0.0000 | 120/120 | 33.3 | **PASS** |
| 5 | `videomae` | `ego` | `p50` | 65.8333 | 65.8333 | +0.0000 | 120/120 | 65.8 | **PASS** |
| 6 | `cat` | `ego` | `p50` | 58.3333 | 58.3333 | +0.0000 | 120/120 | 58.3 | **PASS** |
| 7 | `siglip` | `tren` | `p25` | 17.5000 | 17.5000 | +0.0000 | 120/120 | 17.5 | **PASS** |
| 8 | `videomae` | `tren` | `p25` | 29.1667 | 29.1667 | +0.0000 | 120/120 | 29.2 | **PASS** |
| 9 | `cat` | `tren` | `p25` | 20.8333 | 20.8333 | +0.0000 | 120/120 | 20.8 | **PASS** |
| 10 | `siglip` | `tren` | `p50` | 21.6667 | 21.6667 | +0.0000 | 120/120 | 21.7 | **PASS** |
| 11 | `videomae` | `tren` | `p50` | 41.6667 | 41.6667 | +0.0000 | 120/120 | 41.7 | **PASS** |
| 12 | `cat` | `tren` | `p50` | 30.0000 | 30.0000 | +0.0000 | 120/120 | 30.0 | **PASS** |

### 3.2 Own Tables (10/10 Cells — Accuracy %, 81 clips, per-table LOPO)
Reference: `claude/stage27-acf-donut:results/stage27b_acf/pred_own.csv` and `claude/stage19-temporal:results/stage19_temporal/accuracy.csv` (`method=B`, `variant=S+M`).

| # | Reader | Point | Ref Stage 27b (%) | Ref Stage 19 (%) | Stage 28 (%) | Diff (pp) | Clip Match | 1dp Rounding | Verdict |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 13 | `videomae` | `p25` | 79.0123 | 79.0123 | 79.0123 | +0.0000 | 81/81 | 79.0 | **PASS** |
| 14 | `videomae` | `p50` | 75.3086 | 75.3086 | 75.3086 | +0.0000 | 81/81 | 75.3 | **PASS** |
| 15 | `siglip` | `p25` | 69.1358 | — | 69.1358 | +0.0000 | 81/81 | 69.1 | **PASS** |
| 16 | `siglip` | `p50` | 77.7778 | — | 77.7778 | +0.0000 | 81/81 | 77.8 | **PASS** |
| 17 | `cat_all` | `p25` | 77.7778 | — | 77.7778 | +0.0000 | 81/81 | 77.8 | **PASS** |
| 18 | `cat_all` | `p50` | 76.5432 | — | 76.5432 | +0.0000 | 81/81 | 76.5 | **PASS** |
| 19 | `late_all` | `p25` | 80.2469 | — | 80.2469 | +0.0000 | 81/81 | 80.2 | **PASS** |
| 20 | `late_all` | `p50` | 79.0123 | — | 79.0123 | +0.0000 | 81/81 | 79.0 | **PASS** |
| 21 | `ACF-stack` | `p25` | 71.6049 | — | 71.6049 | +0.0000 | 81/81 | 71.6 | **PASS** |
| 22 | `ACF-stack` | `p50` | 74.0741 | — | 74.0741 | +0.0000 | 81/81 | 74.1 | **PASS** |

### 3.3 HABIT Donut (21/21 Cells — Balanced Accuracy %, 277 episodes, LOBO 5 blocks)
Reference: `stage22_habit_supervisor/recog.csv` (12 single-view cells), `stage27_acf_donut/pred.csv` (`cat_robot`), `stage27b_acf/pred_donut.csv` (all other rows).

| # | Reader | Point | Ref Stage 22/27/27b (%) | Stage 28 (%) | Diff (pp) | Ep. Match | 1dp Rounding | Verdict |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 23 | `videomae_robot` | `end-2s` | 23.7514 | 23.7514 | +0.0000 | 277/277 (S22 & S27b) | 23.8 | **PASS** |
| 24 | `videomae_robot` | `end-1s` | 66.6576 | 66.6576 | +0.0000 | 277/277 (S22 & S27b) | 66.7 | **PASS** |
| 25 | `videomae_robot` | `end` | 80.9174 | 80.9174 | +0.0000 | 277/277 (S22 & S27b) | 80.9 | **PASS** |
| 26 | `videomae_head` | `end-2s` | 42.7686 | 42.7686 | +0.0000 | 277/277 (S22 & S27b) | 42.8 | **PASS** |
| 27 | `videomae_head` | `end-1s` | 73.3227 | 73.3227 | +0.0000 | 277/277 (S22 & S27b) | 73.3 | **PASS** |
| 28 | `videomae_head` | `end` | 74.4920 | 74.4920 | +0.0000 | 277/277 (S22 & S27b) | 74.5 | **PASS** |
| 29 | `siglip_robot` | `end-2s` | 23.0947 | 23.0947 | +0.0000 | 277/277 (S22 & S27b) | 23.1 | **PASS** |
| 30 | `siglip_robot` | `end-1s` | 26.3395 | 26.3395 | +0.0000 | 277/277 (S22 & S27b) | 26.3 | **PASS** |
| 31 | `siglip_robot` | `end` | 32.5060 | 32.5060 | +0.0000 | 277/277 (S22 & S27b) | 32.5 | **PASS** |
| 32 | `siglip_head` | `end-2s` | 31.7675 | 31.7675 | +0.0000 | 277/277 (S22 & S27b) | 31.8 | **PASS** |
| 33 | `siglip_head` | `end-1s` | 46.9684 | 46.9684 | +0.0000 | 277/277 (S22 & S27b) | 47.0 | **PASS** |
| 34 | `siglip_head` | `end` | 67.9272 | 67.9272 | +0.0000 | 277/277 (S22 & S27b) | 67.9 | **PASS** |
| 35 | `cat_robot` | `end-2s` | 23.6426 | 23.6426 | +0.0000 | 277/277 (S27) | 23.6 | **PASS** |
| 36 | `cat_robot` | `end-1s` | 58.6460 | 58.6460 | +0.0000 | 277/277 (S27) | 58.6 | **PASS** |
| 37 | `cat_robot` | `end` | 67.2612 | 67.2612 | +0.0000 | 277/277 (S27) | 67.3 | **PASS** |
| 38 | `cat_all` | `end-2s` | 29.2136 | 29.2136 | +0.0000 | 277/277 (S27b) | 29.2 | **PASS** |
| 39 | `cat_all` | `end-1s` | 69.3914 | 69.3914 | +0.0000 | 277/277 (S27b) | 69.4 | **PASS** |
| 40 | `cat_all` | `end` | 78.2076 | 78.2076 | +0.0000 | 277/277 (S27b) | 78.2 | **PASS** |
| 41 | `late_all` | `end-2s` | 31.9365 | 31.9365 | +0.0000 | 277/277 (S27b) | 31.9 | **PASS** |
| 42 | `late_all` | `end-1s` | 69.0506 | 69.0506 | +0.0000 | 277/277 (S27b) | 69.1 | **PASS** |
| 43 | `late_all` | `end` | 82.3587 | 82.3587 | +0.0000 | 277/277 (S27b) | 82.4 | **PASS** |

**G0 Summary:** **43/43 PASS** (`max |diff| = 0.0000 pp`, exact prediction-level match on every clip and episode). Zero mapping manipulation detected.

---

## 4. Negative Control Summary

Detailed statistical breakdown in [STAGE28_STATISTICAL_AUDIT.md](STAGE28_STATISTICAL_AUDIT.md) §5 and code audit in [STAGE28_METHOD_AUDIT.md](STAGE28_METHOD_AUDIT.md) §4.

- **LIBERO-Goal `ACF-stack` `p50` (20 train-only outer-fold permutations, chance = 10.0%, PREREG flag threshold `>= 25.0%`):**
  - `ego`: mean = `10.92%`, pop SD (`ddof=0`) = `3.46%` (sample SD `ddof=1` = `3.54%`), median = `10.00%`, IQR `[8.33, 12.92]`, min/max `5.0% / 17.5%`, `t_vs_10% = +1.16` → **PASS** (per PREREG criterion).
  - `tren/exo`: mean = `9.83%`, pop SD (`ddof=0`) = `1.48%` (sample SD `ddof=1` = `1.52%`), median = `10.00%`, IQR `[8.96, 10.83]`, min/max `7.5% / 13.3%`, `t_vs_10% = -0.49` → **PASS** (per PREREG criterion).
- **Important Limitations:**
  1. `ego` and `tren` reuse the same 60 fold-permutation seeds (`rep * 100 + fold_i`), so repeats are independent *within* each view (20 distinct seeds × 3 folds) but paired *across* views.
  2. `sd_acc` in `config.json`/`summary.md` used `np.std(..., ddof=0)` rather than unbiased sample SD `ddof=1` (difference `0.08 pp` / `0.04 pp`).
  3. **No permutation NC was run for `ACF-e2e`** (LIBERO-Goal or Own tables) — empirical NC for `ACF-e2e` is **NOT VERIFIED**.
  4. A passing label-permutation NC rules out label-target leakage / test-label snooping in training, **NOT** feature-level or duration-encoding confounds baked into pre-extracted percentage-window features.

---

## 5. Companion Audit Reports

- Statistical & bootstrap audit: [STAGE28_STATISTICAL_AUDIT.md](STAGE28_STATISTICAL_AUDIT.md)
- Method, architecture & code leakage audit: [STAGE28_METHOD_AUDIT.md](STAGE28_METHOD_AUDIT.md)
- Corrected standalone LaTeX table: [STAGE28_LATEX_CORRECTED.tex](STAGE28_LATEX_CORRECTED.tex)
- Scientific claims matrix & thesis placement rules: [STAGE28_CLAIMS_MATRIX.md](STAGE28_CLAIMS_MATRIX.md)
- Full itemized checklist (PASS/FAIL/NOT VERIFIED counts): [STAGE28_AUDIT_CHECKLIST.md](STAGE28_AUDIT_CHECKLIST.md)
