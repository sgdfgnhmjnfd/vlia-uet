# Stage 21A Part B — Readiness Report

**Status: BLOCKED**

**Audit date:** 2026-12-02
**Protocol sources:**
- Gated Stage 21A Part B instruction supplied in the 2026-12-02 conversation
- `results/stage21a_goal_recog/PREREG.md`
- `results/stage21a_goal_recog/STATE.md`
- `results/stage21a_goal_recog/DEVIATIONS.md`
- `results/stage21a_goal_recog/summary.md`

**Baseline:** branch `claude/stage21a-goal-recog`; commit `53183858e6e7954f9f43ad70ac743bda897f2b59`; remote branch synchronized. This report is intentionally uncommitted and the worktree has no other pending changes.

## STOP B prerequisite audit

| Check | Status | Evidence |
|---|---|---|
| R0 — scene-only cat/tren/S ≤ 20% | PASS | 10.0%; R0 limit 20.0% |
| H1 — cat/tren/p50 (S+M) − S ≥ 10 points and lower paired 95% CI > 0 | PASS | difference +20.0 points; paired 95% CI [+12.9, +27.4] |
| H2 — On+1 − Pre ≥ 10 points and lower 97.5% CI > 0 | FAIL | difference +6.7 points; 97.5% paired CI [+2.0, +12.1]. H2 is secondary and did not invalidate R0/H1. |
| Stage 21A feature cache and OOF predictions complete | PASS | 240/240 clip-view feature caches; 120 OOF clips for S and 120 for p50; SHA-256 `e8d3e61cc40b4f19e628a2b54f537598c5c178687f9f0e4c2995f48223c6ac1a` |
| Negative-control sanity | PASS | mean 10.3%, range 6.7–13.3%; chance 10% |
| No private media staged or pushed | PASS | Git branch contains code and lightweight CSV/Markdown results only |

STOP B core gates allow the Part B design stage to proceed: R0 passes and H1 passes. H2 fails as expected and is reported, not silently repaired.

## Required Part B artifacts and readiness

| Requirement | Status | Evidence / missing item |
|---|---|---|
| 10×LIBERO-Goal goal mapping | PASS | Exact sentence mapping verified against the locally loaded benchmark and `sim_tasks.json`; human G01–G10 map to task IDs 0,3,8,1,4,6,9,2,5,7 respectively. |
| 25k VLIA R* checkpoint | PASS | `/media/dhqg/d3/vlia_outputs/train_official/vlia/intention_only/seed_1000/checkpoint_025000/pretrained_model`; complete config + 911140272-byte safetensors; SHA-256 `add43d0a56bd2422999ec2da95c391577948a28637237aa9a65fe2f3916d35f9`. |
| 25k baseline R* checkpoint | PASS | `/media/dhqg/d3/vlia_outputs/train_official/baseline/baseline/seed_1000/checkpoint_025000/pretrained_model`; complete config + 906712520-byte safetensors; SHA-256 `b279f008fdba51e0031bb92aad42bcbb6ddf6b88fbc83547883f7c83d28d8c85`. |
| Goal task embedding table | PASS | `/media/dhqg/d3/vlia_outputs/stage21/task_embeddings_goal.npz`; 10 tasks × 1152 float32; SHA-256 `c5209f9deba36d69c0c3803ccd4c1f455e8ff87a6d70230ef21024efbf9f8d74`; task order matches LIBERO-Goal language. |
| Pre-registered Part B document `PREREG_B.md` | BLOCKED | No Part B preregistration file exists in the Stage 21A branch. The exact unit construction, conditions, launch command and analysis rules must be committed before rollout. |
| Fixed 240-unit manifest and SHA-256 | BLOCKED | OOF has 120 clips but no approved `units.csv` yet. The protocol requires 24 init states per task and exactly 2 init states per clip; assignment rule and seed-to-unit mapping are not encoded in repository evidence. |
| Exact condition implementation | BLOCKED | Repository runner has LIBERO-10-style `I-only/I-wrong/I-goal/I-para/E2E/E2E-human/I-tok`, not the exact Part B names `L-oracle/T-oracle/T-wrong/E2E-person/E2E-scene/No-token` or any validated Goal-specific mapping. |
| Predicted-goal/scene-goal separation | BLOCKED | OOF S and p50 predictions exist, but no approved script converts them to rollout tokens or proves no ground-truth goal leakage. |
| Oracle/empty-language behavior | BLOCKED | Checkpoint interfaces pass an intention vector and language string separately. Exact per-condition language and token vectors are not yet encoded in a Goal-specific runner/config. |
| G1 policy gate evidence | BLOCKED | Existing R* and I-only evidence is from the LIBERO-10 protocol, not from the 10-task LIBERO-Goal rollout prescribed by Stage 21A. Existing numbers therefore cannot serve as Goal T-oracle/T-wrong evidence. |
| R3 evidence | BLOCKED | No LIBERO-Goal E2E-person/E2E-scene/T-wrong or paired rollout evidence exists. |
| 20-episode GPU probe and 8-hour estimate | BLOCKED | No approved 20-episode Goal probe has been run and no measured GPU ETA exists. |
| Init-state preflight and scene gate | BLOCKED | The earlier inventory proves all 500 sampled states are at zero articulated positions and the 300 first frames have 7% 5-fold accuracy. It is not the required final Part B unit manifest or a rollout-approved test. |
| LeRobot environment / LIBERO cache | PASS, with condition | `/home/dhqg/lerobot/.venv` and local LIBERO package/cache exist; exact benchmark loads 10 tasks × 50 init states. Final rollout command must use this environment and EGL. |
| GPU / system preflight | PASS | Load 1.57 (1 min), 360 MiB GPU memory used, 16 GB GPU capacity, 1.4 TB free on `/media/dhqg/d3`. |

## Condition mapping proposed only for review

These mappings are derived from the benchmark and Stage 21A labels; they are not yet preregistered or executable as a rollout without separate approval:

| Human label | LIBERO-Goal task ID | Sentence |
|---|---:|---|
| G01 | 0 | open the middle drawer of the cabinet |
| G02 | 3 | open the top drawer and put the bowl inside |
| G03 | 8 | put the bowl on the plate |
| G04 | 1 | put the bowl on the stove |
| G05 | 4 | put the bowl on top of the cabinet |
| G06 | 6 | put the cream cheese in the bowl |
| G07 | 9 | put the wine bottle on the rack |
| G08 | 2 | put the wine bottle on top of the cabinet |
| G09 | 5 | push the plate to the front of the stove |
| G10 | 7 | turn on the stove |

## Risks

1. **Protocol-name mismatch:** the existing repository runner and prior Stage 11 protocol use I-only/I-wrong/E2E terms, whereas the requested Part B protocol uses L-oracle/T-oracle/T-wrong/E2E-person/E2E-scene. A new explicit mapping is required.
2. **Wrong token leakage:** T-wrong must be `(g+1) mod 10` for the same fixed task mapping and must never be generated from the predicted goal.
3. **OOF leakage:** E2E-person and E2E-scene must consume frozen OOF predictions from separate files, with no ground-truth goal for the human clip used in those conditions.
4. **Checkpoint mismatch:** the current 25k checkpoint pair is complete and valid for the R* recipe, but no Goal-specific rollout manifest/config has been produced.
5. **Unit pairing:** all conditions must use the same 240 units, `(session, order_idx)` clip selection, two init states per clip, seed `1000 + unit_index`, and one paired replay of crashes if allowed.

## Conclusion

**BLOCKED — no rollout started.**

The STOP B video-recognition gates are sufficient to move to Part B design, but the required Part B implementation and preregistration remain incomplete. Before rollout, the repository must receive an approved Part B preregistration and exact units/config, then pass G1 checkpoint-policy readiness and a 20-episode probe estimate. No rollout, checkpoint change or Git commit/push is appropriate until that is complete.

---

# Remediation-only audit — 2026-12-02

**Scope:** source and artifact audit only. No rollout, probe, checkpoint access for execution, Git commit, or Git push was performed. Existing evidence and the original report were preserved; this section adds provenance and next actions.

## 1. H2 FAIL and Part B eligibility

| Item | Status | Evidence and exact references | Required next action |
|---|---|---|---|
| Exact H2 definition | **PASS — traceable** | The approved Stage 21A preregistration says: `H2: On+1 - Pre >= 0.10` and the lower bound of the paired 97.5% interval must be above zero, as a secondary hypothesis with Bonferroni treatment for H1/H2: [PREREG.md](/media/dhqg/d3/vlia-goal-recog/results/stage21a_goal_recog/PREREG.md:32). Computation is in [stage21a_goal.py](/media/dhqg/d3/vlia-goal-recog/scripts/stage21a_goal.py:691): `h2_dist = cat/tren/On+1 - cat/tren/Pre`, with 97.5% CI at lines 692 and gate logic at 797. |
| H2 result | **FAIL** | The primary result is On+1 = 20.833% and Pre = 14.167%, so the mean difference is +6.674 percentage points. The paired 97.5% interval is [+2.048, +12.125] percentage points: [paired.csv](/media/dhqg/d3/vlia-goal-recog/results/stage21a_goal_recog/paired.csv:84), [summary.md](/media/dhqg/d3/vlia-goal-recog/results/stage21a_goal_recog/summary.md:175). The H2 result fails both the δ=10-point requirement and the 97.5% Bonferroni gate logic is not cured by the lower-CI condition alone. |
| Implication | **BLOCKED for eligibility inference** | H2 is explicitly secondary, while R0 and H1 are primary gates. H2 failure does not retroactively change R0 or H1 and does not create a PASS in place of H2. However, the source documents do not explicitly state whether an H2 FAIL authorizes or prohibits Part B. |
| Explicit continuation permission after H2 FAIL | **NOT FOUND** | [PREREG.md](/media/dhqg/d3/vlia-goal-recog/results/stage21a_goal_recog/PREREG.md) contains R0/H1/H2 but no rule that H2 FAIL permits or blocks Part B. The original STOP B text says to report the table, gates and notable findings and wait for `Trang`; it does not grant automatic continuation after H2 FAIL. The current prompt explicitly asks to continue audit remediation, not robot rollout. |
| Final H2/Part B status | **BLOCKED** | Do not infer eligibility from H1/R0. H2 FAIL remains recorded. Part B remains blocked until the approved continuation rule and all remaining gates are satisfied or an explicit written authorization superseding the earlier STOP B protocol is provided. |

## 2. Existing Part B protocol materials

| Item | Status | Evidence and exact references | Required next action |
|---|---|---|---|
| Stage 21A Part B instruction | **PASS — traceable, external to repository** | The user-provided 2026-12-02 gated protocol is the source for 240 units, conditions L-oracle/T-oracle/T-wrong/E2E-person/E2E-scene/No-token, G1, R3 and the 20-episode probe. It is not stored as a dated immutable repository file. |
| `PREREG_B.md` or exact alternate filename | **NOT FOUND** | A repository-wide bounded search found no `PREREG_B*`; no filename under the Stage 21A branch or its existing result folders contains the exact Goal-robot preregistration. Existing [prereg_stage11_libero_goal.md](/media/dhqg/d3/vlia-goal-recog/results/prereg_stage11_libero_goal.md) covers earlier Stage 11 I-goal/I-para and is not PREREG_B. |
| Missing protocol content | **BLOCKED** | No approved repository document fixes PREREG_B's unit manifest hash, condition launch syntax, crash policy, exact probe condition/count, paired-bootstrap cluster unit, H2-to-Part-B continuation rule, or commit/approval workflow. |
| Required next action | **BLOCKED** | Obtain an approved PREREG_B or written equivalent that is immutable and versioned. Do not synthesize a replacement protocol or change existing Stage 21A criteria. |

## 3. `units.csv` provenance and unit definition

| Item | Status | Evidence and exact references | Required next action |
|---|---|---|---|
| Existing `units.csv` copies | **NOT FOUND** | Filesystem search found no exact `units.csv` under `/media/dhqg/d3`; no copy exists in the Stage 21A result folder or the existing Stage 21/official worktrees. |
| Required unit definition | **PASS — protocol traceable** | Original Part B protocol: 240 units = 10 LIBERO-Goal tasks × 24 init states, 2 init states per human clip, clip order `(session, order_idx)`, seed `1000 + unit_index`, and all conditions on the same units. |
| Existing OOF data is not a unit manifest | **FAIL as substitute** | [oof_predictions.csv](/media/dhqg/d3/vlia-goal-recog/results/stage21a_goal_recog/oof_predictions.csv) has 120 p50 clips and 120 S clips, not 240 rollout units. It contains clip predictions but no LIBERO init-state assignment, seed, task mapping or paired condition set. |
| Provenance | **BLOCKED** | No existing `units.csv` provenance, file hash or implementation code establishes the required 240 assignments. |
| Required next action | **BLOCKED** | Do not regenerate or infer missing experimental data. Obtain the approved manifest and SHA-256 or an approved amendment that defines its generation. |

## 4. Condition implementation audit

| Condition | Status | Evidence and exact references | Required next action |
|---|---|---|---|
| L-oracle | **PARTIAL / UNVERIFIED** | Existing baseline runner's `correct` condition sets the original language in [libero_goal_ablation.py](/media/dhqg/d3/vlia-goal-recog/scripts/libero_goal_ablation.py:30) and seeds init state/episode in lines 210–221. This proves an analogous LIBERO-10 baseline, not an approved Goal-specific L-oracle set. |
| T-oracle | **PARTIAL / UNVERIFIED** | Existing VLIASmolVLAPolicy, task embedding table and `I-only` path use an empty language plus task embedding: [libero_goal_ablation.py](/media/dhqg/d3/vlia-goal-recog/scripts/libero_goal_ablation.py:152), [config check](/media/dhqg/d3/vlia-goal-recog/scripts/libero_goal_ablation.py:198), and [task embedding load](/media/dhqg/d3/vlia-goal-recog/scripts/libero_goal_ablation.py:155). The Goal table `/media/dhqg/d3/vlia_outputs/stage21/task_embeddings_goal.npz` exists, but no Goal-specific T-oracle condition script/config was found. |
| T-wrong | **FAIL / INCONSISTENT** | Existing `I-wrong` maps task `t -> (t+5) mod 10`: [libero_goal_ablation.py](/media/dhqg/d3/vlia-goal-recog/scripts/libero_goal_ablation.py:47) and wrong-task logic around lines 74–82. The approved Part B rule is `(g+1) mod 10`, where `g` is the LIBERO-Goal task corresponding to the human goal label. This is not the same mapping in general and must not be substituted. |
| E2E-person | **NOT FOUND** | No exact condition name or Goal-specific token-generation script exists in the Stage 21A branch. The existing `E2E`/`E2E-human` implementation accepts external token text keyed by `(task, episode)` in [libero_goal_ablation.py](/media/dhqg/d3/vlia-goal-recog/scripts/libero_goal_ablation.py:79), but it has no link to LOSO p50 OOF predictions and no leak-proof clip-to-unit mapping. |
| E2E-scene | **NOT FOUND** | No exact condition name, token table or no-goal ground-truth path exists. The cat/tren S predictions exist in [oof_predictions.csv](/media/dhqg/d3/vlia-goal-recog/results/stage21a_goal_recog/oof_predictions.csv), but no approved rollout converter or unit assignment exists. |
| No-token | **PARTIAL / UNVERIFIED** | Existing baseline `empty`/`I-only` language handling can supply an empty instruction, but no exact Goal-specific No-token policy condition is preregistered or implemented. Existing names do not establish that this is a valid Part B condition. |
| Ground-truth leakage and CLI verification | **BLOCKED** | No implementation proves that OOF-person cannot use ground-truth goal; no OOF-S leakage test exists; no exact Goal-specific condition matrix or preflight test is stored. |

Goal mapping itself is verified sentence-to-task: G01→0, G02→3, G03→8, G04→1, G05→4, G06→6, G07→9, G08→2, G09→5, G10→7, based on [sim_tasks.json](/media/dhqg/d3/vlia-goal/results/stage21_libero_goal/sim_tasks.json) and the local LIBERO-Goal loader. It remains descriptive until PREREG_B fixes it for rollout.

## 5. G1 and R3 evidence

| Gate | Status | Evidence and exact references | Required next action |
|---|---|---|---|
| G1 definition | **PASS — traceable from original protocol** | `T-oracle >= 0.5 * L-oracle`, and `T-oracle - T-wrong >= 20 percentage points` with lower paired-CI bound >0. |
| G1 evidence on R* | **FAIL to establish exact Goal gate** | The R* training and LIBERO-10 N1 evidence exists: [train_official/config.json](/media/dhqg/d3/vlia-official/results/train_official/config.json) reports VLIA I-only 97/300 vs I-wrong 0/300, +32.3 points, 95% lower bound +27.0. This is analogous, not T-oracle/T-wrong on the 10 LIBERO-Goal tasks. It does not satisfy G1. |
| G1 checkpoint pair | **PASS — artifact exists** | 25k VLIA and baseline R* checkpoints exist with complete config/safetensors under `/media/dhqg/d3/vlia_outputs/train_official/{vlia,intention_only,baseline}`. SHA values are preserved in the original readiness report. |
| R3 definition | **PASS — traceable from original protocol** | Require E2E-person − E2E-scene ≥10 points and E2E-person − T-wrong ≥10 points, both lower bounds of paired clip-cluster bootstrap >0. |
| R3 evidence | **NOT FOUND** | No Goal-specific E2E-person, E2E-scene or T-wrong rollout JSON/CSV exists. No paired clip-cluster bootstrap result exists. R3 remains untested, not FAIL. |
| Required next action | **BLOCKED** | Exact Goal G1/R3 rollout evidence must come from the approved 240-unit Part B run. No existing LIBERO-10 evidence may be reclassified as Goal evidence. |

## 6. 20-episode probe

| Item | Status | Evidence and exact references | Required next action |
|---|---|---|---|
| Protocol definition | **PASS — traceable from original prompt** | Before rollout, use 20 trial episodes to estimate GPU hours. If estimated time exceeds 8 hours, report and let `Trang` choose a reduced scope. Existing protocol text does not say it is already authorized or that it may run before PREREG_B/units. |
| Required conditions | **NOT FOUND** | The source prompt says 20 trial episodes but does not define whether they cover T-oracle, T-wrong, L-oracle and/or all 10 tasks, or which fixed units/seeds are used. |
| Authorization status | **BLOCKED** | Strict remediation rule explicitly says do not run the probe. It also remains outside this report's audit because no PREREG_B/units or explicit authorization is found. |
| Existing 3-episode or 20-episode evidence | **NOT FOUND for Part B** | Earlier LIBERO-10 probe evidence (3 episodes) and rollout timing exist in [libero_goal_ablation_v1/config.json](/media/dhqg/d3/vlia-official/results/libero_goal_ablation_v1/config.json), but it is not a Goal 20-episode probe and cannot replace it. |
| Required next action | **BLOCKED** | Approve exact probe conditions/count and add them to PREREG_B or a written protocol amendment. Then execute only as explicitly authorized, with no rollout before G1 eligibility and unit preparation. |

## Remediation conclusion

**BLOCKED — no rollout started.**

Required remediation items remain unresolved: exact H2 continuation permission is not explicit; PREREG_B and `units.csv` are absent; E2E-person/E2E-scene/T-wrong/No-token Goal implementations are missing or unverified; exact Goal G1 and R3 evidence is absent; and the 20-episode probe has no exact approved condition/authorization. The H2 FAIL is retained unchanged and is not used as a PASS. No existing source permits rewriting or bypassing these requirements.
