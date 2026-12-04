# Stage 21A Part B Pre-Registration — Reviewed Revision (`PREREG_B_reviewed.md`)

**Document Status:** **LOCKED — FINAL AUTHOR SIGN-OFF (`Trang`, 2026-12-04). This file is the binding Part B pre-registration; its SHA-256 is recorded in `PREREG_B_decision_log.md` §5. Original draft `PREREG_B.md` preserved unchanged. No experiment code, training, or rollout until a separate execution command from `Trang`.**  
**Date:** 2026-12-04  
**Supersedes:** `results/stage21a_partB/PREREG_B.md` (draft preserved untouched). See companion `PREREG_B_decision_log.md` for full change rationale and the sign-off record.

---

## 1. Scientific Scope, Permanent Stage 21A H2 FAIL Record & Follow-Up Framing

### 1.1 Unchanged Stage 21A Part A Verdict
Stage 21A Part A evaluated frozen-feature recognition of the 10 closed-set LIBERO-Goal tasks (`G01`–`G10`) on 120 human clips (1 actor, 3 sessions, LOSO) using the pre-registered primary configuration `cat / tren / LOSO` (`claude/stage21a-goal-recog`, commit `b8669f6`):
- **R0 (Primary — Scene Leakage):** `cat/tren/S = 10.0% <= 20.0%` → **PASS**.
- **H1 (Primary — Action-Motion Recognition):** `cat/tren/p50 (S+M) − S = +20.0 pp` (`30.0%` vs `10.0%`), paired 95% CI `[+12.9, +27.4] pp` (`>= 10 pp` margin and lower bound `> 0`) → **PASS**.
- **H2 (Secondary — Fixed Early Window `On+1 − Pre`):** `cat/tren/On+1 − Pre = +6.7 pp` (`20.8%` vs `14.2%`), paired 97.5% CI `[+2.0, +12.1] pp` (`< 10 pp` required margin) → **FAIL**.

### 1.2 Explicit Non-Retroactivity & Follow-Up Justification
- **H2 FAIL is permanently preserved.** Part B is strictly a **follow-up closed-loop evaluation** and **cannot modify, supersede, or reinterpret the Stage 21A H2 FAIL verdict**.
- Continuation to Part B is justified solely by both primary Part A gates passing (**R0 PASS** and **H1 PASS**), demonstrating above-chance cross-session action-motion recognition at `p50` for the recorded human actor.
- Any positive or negative outcome in Part B applies strictly to **1-actor closed-loop transfer into the frozen R\* 25k VLIA policy on LIBERO-Goal**; cross-participant generalization remains separate (Participant 2).

---

## 2. Frozen Artifacts & Triple-Verified Canonical LIBERO-Goal Mapping

| Artifact | Fixed Path | Verified Provenance / SHA-256 |
|---|---|---|
| **VLIA R\* 25k Policy** | `/media/dhqg/d3/vlia_outputs/train_official/vlia/intention_only/seed_1000/checkpoint_025000/pretrained_model` | `type=vlia_smolvla`, `use_intention_token=true`, `intention_dim=1152`, `state=[8]`, `action=[7]`, `empty_cameras=0`, `resize=[512,512]`; `model.safetensors` SHA-256 `add43d0a56bd2422999ec2da95c391577948a28637237aa9a65fe2f3916d35f9`. Trained on all 40 `lerobot/libero` tasks (incl. 428 LIBERO-Goal demos). |
| **Baseline SmolVLA R\* 25k Policy** | `/media/dhqg/d3/vlia_outputs/train_official/baseline/baseline/seed_1000/checkpoint_025000/pretrained_model` | `type=smolvla`, identical R\* recipe with standard text language channel and no intention adapter; `model.safetensors` SHA-256 `b279f008fdba51e0031bb92aad42bcbb6ddf6b88fbc83547883f7c83d28d8c85`. |
| **LIBERO-Goal Task Embeddings** | `/media/dhqg/d3/vlia_outputs/stage21/task_embeddings_goal.npz` | 10 tasks × 1152 float32 (SigLIP so400m T1 text embeddings, canonical LIBERO-Goal order `0..9`); SHA-256 `c5209f9deba36d69c0c3803ccd4c1f455e8ff87a6d70230ef21024efbf9f8d74`. |
| **Primary OOF Predictions (Stage 21A)** | `claude/stage21a-goal-recog:results/stage21a_goal_recog/oof_predictions.csv` | Frozen LOSO OOF predictions for `cat/tren/p50` (120 clips) and `cat/tren/S` (120 clips); SHA-256 `e8d3e61cc40b4f19e628a2b54f537598c5c178687f9f0e4c2995f48223c6ac1a`. |
| **Participant 1 Labels** | `own_libero_goal/labels_all.csv` | 120 clips (`valid==1` for 120/120; exact 12 clips/goal = 4/session × 3 sessions); SHA-256 `64f923cb4b95f508bb318af29ab2cb2e4675584abdf43a8b76792ad96beb8747`. |
| **Runtime Environment** | `/home/dhqg/lerobot/.venv/bin/python`, `MUJOCO_GL=egl`, `VLIA_RECIPE=official` | LeRobot commit `79c68214` + `lerobot_local_changes.diff`; `--env.type=libero --env.task=libero_goal`; `n_init = 50` per task verified directly from live `libero_goal` benchmark. |

### 2.1 Triple-Verified Canonical LIBERO-Goal Task Mapping (`0..9`)
Verified identically across three independent sources: (i) live `libero.libero.benchmark.get_benchmark_dict()["libero_goal"]()`, (ii) `sim_tasks.json`, and (iii) `task_embeddings_goal.npz["tasks"]`:

| Canonical `task_id` (`t`) | Verified `n_init` | Human Label | Object Group | Exact Canonical LIBERO-Goal Language Instruction |
|---:|---:|---|---|---|
| `0` | 50 | `G01` | `drawer` | `open the middle drawer of the cabinet` |
| `1` | 50 | `G04` | `bowl` | `put the bowl on the stove` |
| `2` | 50 | `G08` | `bottle` | `put the wine bottle on top of the cabinet` |
| `3` | 50 | `G02` | `drawer` | `open the top drawer and put the bowl inside` |
| `4` | 50 | `G05` | `bowl` | `put the bowl on top of the cabinet` |
| `5` | 50 | `G09` | `plate` | `push the plate to the front of the stove` |
| `6` | 50 | `G06` | `cheese` | `put the cream cheese in the bowl` |
| `7` | 50 | `G10` | `stove` | `turn on the stove` |
| `8` | 50 | `G03` | `bowl` | `put the bowl on the plate` |
| `9` | 50 | `G07` | `bottle` | `put the wine bottle on the rack` |

---

## 3. Reader Locking: Primary Confirmatory Arm vs. Disabled-by-Default Exploratory Arms

- **Primary Confirmatory Arm (Locked — Determines Official Gate R3 Verdict):**
  - **`E2E-person`:** Stage 21A pre-registered primary reader **`cat / tren / p50`** (`30.0%` LOSO OOF accuracy) from frozen `oof_predictions.csv`.
  - **`E2E-scene`:** Stage 21A pre-registered scene-only reader **`cat / tren / S`** (`10.0%` LOSO OOF accuracy) from frozen `oof_predictions.csv`.
  - Observed accuracies of other readers (`65.8%` VideoMAE-ego, `68.3%` ACF-stack-ego) are **never** used to replace the pre-specified primary reader.
- **Stage B3 Exploratory Arms (`DISABLED BY DEFAULT`):**
  - Candidate exploratory arms (`videomae/ego/p50` + `S`, `ACF-stack/ego/p50`) are **NOT authorized by this PREREG** and remain **disabled by default**.
  - Running any Stage B3 exploratory rollout requires **separate written author approval AFTER Primary Stage B2 results are completed, analyzed, and reviewed**, and must always be reported as strictly **EXPLORATORY** without altering the Primary Gate R3 verdict.

---

## 4. Rollout Conditions, `T-wrong` Verification & `No-token` vs. `L-empty` Distinction

### 4.1 Six Core Primary Rollout Conditions (240 Paired Units Each = 1,440 Episodes)
| Condition | Checkpoint | Text Instruction (`instr`) | Intention Input (`z_int`) | Execution Path | Role |
|---|---|---|---|---|---|
| `L-oracle` | Baseline SmolVLA R\* 25k | Canonical `orig[t]` | None (baseline has no adapter) | `[IMG][LANG=orig[t]][STATE]` | Language-conditioned oracle reference (G1a) |
| `T-oracle` | VLIA R\* 25k | `""` (empty) | `emb[orig[t]]` (true task `t`) | `[IMG][LANG=""][INT=t][STATE]` | Token-conditioned oracle (G1a, G1b) |
| `T-wrong` | VLIA R\* 25k | `""` (empty) | `emb[orig[(t+1)%10]]` | `[IMG][LANG=""][INT=(t+1)%10][STATE]` | Deterministic wrong-token control (G1b, R3b) |
| `E2E-person` | VLIA R\* 25k | `""` (empty) | `emb[orig[t(pred_p50(clip))]]` | `[IMG][LANG=""][INT=pred_p50][STATE]` | Primary closed-loop human-video transfer (R3a, R3b) |
| `E2E-scene` | VLIA R\* 25k | `""` (empty) | `emb[orig[t(pred_S(clip))]]` | `[IMG][LANG=""][INT=pred_S][STATE]` | Scene-only closed-loop control (R3a) |
| `No-token` | VLIA R\* 25k | `""` (empty) | `None` (token omitted, NOT zero vector) | `[IMG][LANG=""][STATE]` (VLIA weights) | VLIA null-conditioning control (rules out VLIA visual shortcuts) |

### 4.2 Verified `T-wrong = (task_id + 1) mod 10` Semantic & Cosine Mapping Table
Fixed deterministic cyclic derangement over canonical LIBERO-Goal `task_id ∈ {0..9}` (zero fixed points, strictly independent of OOF predictions, NOT tuned to minimize cosine similarity). Reference distribution across all 90 off-diagonal LIBERO-Goal pairs in `task_embeddings_goal.npz`: **`mean = 0.702`, `median = 0.677`, `range = [0.596, 0.876]`**. Under `(task_id + 1) mod 10`: **`mean = 0.668`, `median = 0.660`, `range = [0.604, 0.839]`** (0/10 same-object-group pairs; includes high-similarity cross-group pair `t=3 → w=4` at `cos = 0.839`).

| True `t` (`G`) | True Instruction (`group`) | Wrong `w = (t+1)%10` (`G`) | Wrong Instruction (`group`) | SigLIP T1 Cosine | Same Group? |
|---:|---|---:|---|---:|---|
| `0` (`G01`) | open the middle drawer of the cabinet (`drawer`) | `1` (`G04`) | put the bowl on the stove (`bowl`) | `0.659` | No |
| `1` (`G04`) | put the bowl on the stove (`bowl`) | `2` (`G08`) | put the wine bottle on top of the cabinet (`bottle`) | `0.642` | No |
| `2` (`G08`) | put the wine bottle on top of the cabinet (`bottle`) | `3` (`G02`) | open the top drawer and put the bowl inside (`drawer`) | `0.677` | No |
| `3` (`G02`) | open the top drawer and put the bowl inside (`drawer`) | `4` (`G05`) | put the bowl on top of the cabinet (`bowl`) | `0.839` | No |
| `4` (`G05`) | put the bowl on top of the cabinet (`bowl`) | `5` (`G09`) | push the plate to the front of the stove (`plate`) | `0.662` | No |
| `5` (`G09`) | push the plate to the front of the stove (`plate`) | `6` (`G06`) | put the cream cheese in the bowl (`cheese`) | `0.604` | No |
| `6` (`G06`) | put the cream cheese in the bowl (`cheese`) | `7` (`G10`) | turn on the stove (`stove`) | `0.623` | No |
| `7` (`G10`) | turn on the stove (`stove`) | `8` (`G03`) | put the bowl on the plate (`bowl`) | `0.677` | No |
| `8` (`G03`) | put the bowl on the plate (`bowl`) | `9` (`G07`) | put the wine bottle on the rack (`bottle`) | `0.626` | No |
| `9` (`G07`) | put the wine bottle on the rack (`bottle`) | `0` (`G01`) | open the middle drawer of the cabinet (`drawer`) | `0.674` | No |

### 4.3 Operational Distinction Between `No-token` and `L-empty` (Decision: `L-empty` Excluded)
`No-token` and `L-empty` share identical input tensors and prefix geometry (`[IMAGE][LANG=""][STATE]`, zero intention token in the prefix), **but they are NOT redundant — they execute DIFFERENT trained policy checkpoints and answer DIFFERENT scientific questions**:

| Dimension | `No-token` (Core — Included) | `L-empty` (Excluded from Core 6 Conditions) |
|---|---|---|
| **Checkpoint weights** | **VLIA R\* 25k** (`vlia_smolvla`, `911 MB`, trained 25k steps with `instr=""` + `z_int`) | **Baseline SmolVLA R\* 25k** (`smolvla`, `907 MB`, trained 25k steps with text instruction, no adapter) |
| **Prefix / code path** | `VLIAFlowMatching.embed_prefix(..., z_int=None)` → returns upstream `[IMG][""][STATE]` (verified `0.0` loss diff vs plain SmolVLA at init) | `VLAFlowMatching.embed_prefix(...)` → `[IMG][""][STATE]` |
| **Scientific question** | *"Does the **VLIA policy** collapse when its intention token is omitted (proving VLIA does not exploit visual/init-state shortcuts)?"* | *"Does the **Baseline SmolVLA policy** collapse when language is emptied on LIBERO-Goal (confirming `L-oracle` relies on language, as `0/300` did on LIBERO-10)?"* |
| **Direct paired contrast** | Paired against `T-oracle`, `T-wrong`, `E2E-person`, `E2E-scene` (same VLIA weights) | Paired against `L-oracle` (same Baseline weights) |
| **Status** | **Included** in the 6 core conditions (`1,440` total episodes) | **Excluded** (not required by Gate G1 or Gate R3; avoids `+240` extra rollouts) |

**Locked scope:** Retain exactly the **6 core conditions** (`L-oracle`, `T-oracle`, `T-wrong`, `E2E-person`, `E2E-scene`, `No-token`; `240` units each = `1,440` episodes). `L-empty` is excluded.

---

## 5. Verified 240-Unit Manifest (`units.csv`), Seeds, Clustering & Crash/Replay Policy

### 5.1 Verified 240-Unit Construction & 120 Clip Clusters
Direct read-only verification on Participant 1's `labels_all.csv` confirmed `120/120` valid clips, exact `12` clips per goal (`4` in `s1`, `4` in `s2`, `4` in `s3`), and unique `(session, int(order_idx))` keys within every goal:
- **Schema of locked `units.csv` (240 rows):**
  `unit_index,task_id,goal,clip_id,session,order_idx,init_state_id,seed,wrong_task_id`
- **Deterministic assignment:** For each goal `g ∈ G01..G10` (`task_id = map(g)`):
  1. Sort its 12 clips by `(session, int(order_idx))` → rank `r ∈ {0..11}` (12 clips × 10 goals = **120 distinct clip clusters**).
  2. Assign clip rank `r` to **exactly two** LIBERO-Goal initial states: `init_state_id = 2*r` and `init_state_id = 2*r + 1` (`0..23`, strictly `< 50`).
  3. Set `unit_index = task_id * 24 + init_state_id` (`0..239`).
  4. Set `seed = 1000 + unit_index` (`1000..1239`), **strictly identical across every condition** on unit `unit_index`.
  5. Set `wrong_task_id = (task_id + 1) % 10`.
- **Invariants verified before rollout:** `len == 240`; `24` units per `task_id`; `2` units per `clip_id` across `120` unique clips; unique `(task_id, init_state_id)` pairs; unique `seed` per unit; `units.csv` SHA-256 locked before Stage B0.

### 5.2 Unified 120-Clip-Cluster Paired Bootstrap Specification (All Gates: G1a, G1b, R3a, R3b & Descriptive)
To keep statistical inference **100% consistent across Gate G1 and Gate R3** and prevent artificially narrow CIs from treating two paired init states of the same clip as independent observations, **every paired bootstrap CI in Part B resamples the `120` clip clusters (NOT `240` independent units)**:
- **Rollout & point-estimate level:** All `240` units are rolled out per condition; per-condition success rate is exact `rate(cond) = (1/240) * sum_{u=0..239} y_cond[u]`.
- **Cluster aggregation (`120` clusters):** Order the `120` unique `clip_id`s from `units.csv` lexicographically (`c = 0..119`), each mapped to its exact 2 paired unit indices `(u_c0, u_c1)` (`init_state_id ∈ {2r, 2r+1}`). For every condition `cond`, compute the clip-cluster mean success:
  $$s_{\text{cond}}[c] = \frac{1}{2}\left(y_{\text{cond}}[u_{c0}] + y_{\text{cond}}[u_{c1}]\right) \in \{0.0, 0.5, 1.0\}, \quad c = 0, \dots, 119.$$
  Because every cluster has equal size `2`, cluster averaging preserves exact point estimates identically:
  $$\frac{1}{120}\sum_{c=0}^{119} s_{\text{cond}}[c] = \text{rate}(\text{cond}), \quad \frac{1}{120}\sum_{c=0}^{119}\bigl(s_A[c] - s_B[c]\bigr) = \text{rate}(A) - \text{rate}(B),$$
  $$\frac{1}{120}\sum_{c=0}^{119}\bigl(s_{\text{T-oracle}}[c] - 0.5\,s_{\text{L-oracle}}[c]\bigr) = \text{rate}(\text{T-oracle}) - 0.5\,\text{rate}(\text{L-oracle}).$$
- **Shared paired resample matrix:** Draw **one** shared index matrix `idx` of shape `(10000, 120)` using `np.random.default_rng(0).integers(0, 120, size=(10000, 120))` (`B = 10,000`, `seed = 0`). Use the exact same `idx` matrix across every G1, R3, and descriptive paired contrast.
- **Per-draw paired statistic:** Each bootstrap draw `b` resamples exactly **`120` clip clusters with replacement** (each sampled cluster contributes both of its `2` units through `s_cond[c]`). For a paired contrast `A − B`, the draw statistic is the mean paired cluster difference over the sampled clusters:
  $$\Delta^{*}_{b}(A - B) = \frac{1}{120}\sum_{j=0}^{119}\bigl(s_A[\text{idx}[b,j]] - s_B[\text{idx}[b,j]]\bigr), \quad b = 0, \dots, 9999.$$
  For `Δ_G1a` the draw statistic is `(1/120) Σ_j (s_T-oracle[idx[b,j]] − 0.5 · s_L-oracle[idx[b,j]])` (a **difference**, not a ratio).
- **Interval percentiles:**
  - **Bonferroni-adjusted 97.5% CI (binding for `G1b`, `R3a`, `R3b`; also reported diagnostically for `G1a`):** percentiles `[1.25, 98.75]` of the `10,000` cluster-bootstrap draws.
  - **95% CI (descriptive transparency alongside):** percentiles `[2.5, 97.5]` of the same `10,000` cluster-bootstrap draws.
- **Secondary unit-level diagnostics (NON-PRIMARY):** Exact two-sided unit-level McNemar `p` and unit-level Wilson 95% CIs may be printed in supplementary tables only, **with an explicit warning that unit-level McNemar ignores the 2-units-per-clip cluster structure and is NEVER used for primary PASS/FAIL inference**.

### 5.3 Atomic Logging & Crash/Replay Policy
- Every episode writes atomically (`tmp` → `os.replace`) to `episodes/<condition>_u<unit_index:03d>_t<task_id>_e<init_state_id>.json`, storing: `unit_index`, `condition`, `task_id`, `init_state_id`, `seed`, `clip_id`, `instruction`, `z_int_task`, `use_intention_token_step`, `success`, `n_steps`, `seconds`, `checkpoint_sha256`, `embeddings_sha256`, `units_sha256`, `git_commit`, `max_steps`, `rename_map_sha256`.
- **Crash/replay:** At most **1 deterministic replay** for an incomplete/crashed episode (no valid atomic JSON written), using identical `(unit_index, task_id, init_state_id, seed)` and logged in `DEVIATIONS_B.md`. Completed episodes (`success=True` or `False`) are NEVER replayed. A second crash on the same `(condition, unit_index)` marks the unit `crashed`; report both **strict paired complete-case** (unit excluded across all conditions) and **conservative ITT** (crashed episode scored `success=False`, preserving all 120 clip clusters).

---

## 6. Staged Execution, Strict B0→B1 Reuse Rule, Multiplicity & Stop Rules

### 6.1 Stage B0 — 20-Episode Probe (`T-oracle` Only) & Strict Zero-Selection Reuse Verification
- **Exact probe unit set (pre-fixed, zero outcome-based selection):** The 20 units in `units.csv` with `init_state_id ∈ {0, 1}` across all 10 tasks (`task_id = 0..9`, `unit_index ∈ {0, 1, 24, 25, ..., 216, 217}`, `seed = 1000 + unit_index`).
- **Mandatory identity check for reuse in Stage B1:** The 20 B0 `T-oracle` episodes may be reused in Stage B1 **ONLY IF an automated verifier asserts 100% exact equality across ALL fields**:
  1. `condition == "T-oracle"`, `task_id`, `init_state_id`, `seed`, `unit_index` match `units.csv` verbatim;
  2. `checkpoint_sha256`, `embeddings_sha256`, `units_sha256`, `git_commit`, `max_steps`, `rename_map_sha256`, `VLIA_RECIPE == "official"`, `MUJOCO_GL == "egl"` are **byte-for-byte identical** between B0 and B1;
  3. Zero code edits, config edits, or selective filtering occurred after B0.
  - **If ANY single field differs (including a code bug fix after B0), ALL 20 B0 episodes MUST be discarded to a separate archive folder and re-run fresh in Stage B1.**
  - Note: Legacy `libero_goal_ablation.py --probe` only ran `task 0` and wrote to `probe/`; the Part B runner must read the exact 20 `units.csv` rows directly and enforce the metadata equality check above.
- **Stop Rules S0 / S1:** If projected 6-condition Primary runtime (`1,440 × mean_s_per_ep`) exceeds **`8.0 hours`** OR any environment/config crash occurs, **STOP immediately** and report to the author before Stage B1.

### 6.2 Stage B1 — Gate G1 (Policy Adequacy & Token Discrimination; Unified 120-Clip-Cluster Bootstrap)
- **Conditions:** `L-oracle`, `T-oracle`, `T-wrong` on all 240 units (`720` episodes; `700` new if B0 passes strict 12-field reuse verification).
- **Exact Binding PASS Criteria (BOTH `G1a` AND `G1b` REQUIRED — zero ambiguity):**
  - **G1a (Relative Competence Floor — point-estimate rule locked):**
    - **Binding PASS rule:** Point estimate **`rate(T-oracle) >= 0.5 * rate(L-oracle)`** (equivalently `Δ_G1a = rate(T-oracle) - 0.5 * rate(L-oracle) >= 0`).
    - **Diagnostic CI (non-binding):** Report the **120-clip-cluster paired bootstrap 97.5% CI and 95% CI** (`B = 10,000`, `seed = 0`, same `idx` as §5.2) for the **difference** `Δ_G1a = rate(T-oracle) − 0.5 · rate(L-oracle)` (not the ratio) to convey estimation uncertainty. **This CI is NOT a PASS condition for G1a**; G1a is decided by the point estimate alone.
  - **G1b (Token Discrimination — effect-size margin AND Bonferroni 97.5% clip-cluster CI):**
    - **Binding PASS rule:** **`PASS` if and only if BOTH**:
      1. Effect-size margin: **`rate(T-oracle) - rate(T-wrong) >= 0.20`** (20 percentage points), **AND**
      2. Statistical criterion: **lower bound of the Bonferroni-adjusted 97.5% 120-clip-cluster paired bootstrap CI** (percentiles `[1.25, 98.75]` over `120` clip clusters, `B = 10,000`, `seed = 0`) **`> 0`**.
    - **Verdict sentence (verbatim):** **G1b PASS if and only if the point estimate `rate(T-oracle) − rate(T-wrong) >= 20 percentage points` AND the lower bound of the 97.5% 120-clip-cluster paired bootstrap CI of `T-oracle − T-wrong` is `> 0`; otherwise G1b FAIL.** Rollouts and success rates use all `240` units; only the CI resamples `120` clip clusters (2 units each, cluster score = mean of its 2 outcomes per condition), never `240` independent units.
    - **Secondary diagnostics (non-binding):** Unadjusted 95% clip-cluster CI and exact two-sided unit-level McNemar `p`. **Unit-level McNemar is a secondary metric only, not primary inference, because it does not account for the correlation between the 2 units of the same clip.**
  - **Rationale for the 97.5% level:** The **97.5% 120-clip-cluster CI** (two-sided 97.5% CI (1.25% per tail), equivalent to a one-sided test at level 0.0125) for `G1b` (and diagnostically for `G1a`) is chosen for consistency with R3a/R3b and Stage 21A; conservative, since the G1 conjunction (intersection-union) does not itself require multiplicity correction and G1a is a point-estimate rule, not a test.
- **Stop Rule S2 (Hard Stop):** **If Gate G1 FAILS (either G1a or G1b fails), STOP immediately.** Report G1 FAIL verbatim; do **NOT** execute Stage B2 (`E2E-person`, `E2E-scene`, `No-token`).

### 6.3 Stage B2 — Gate R3 (Primary Closed-Loop Human-Video Transfer; Co-Primary Bonferroni 97.5% Clip-Cluster CIs)
Executed **ONLY if Gate G1 PASSES**.
- **Conditions:** `E2E-person` (`cat/tren/p50`), `E2E-scene` (`cat/tren/S`), `No-token` (`VLIA`, `z_int=None`, `instr=""`) on the exact same 240 units (`720` episodes).
- **Exact Binding Co-Primary Gate R3 Criteria (BOTH `R3a` AND `R3b` REQUIRED; Bonferroni 97.5% 120-clip-cluster paired bootstrap CI `[1.25, 98.75]`, `B = 10,000`, `seed = 0`):**
  - **R3a:** **`rate(E2E-person) - rate(E2E-scene) >= 0.10`** (10 pp) **AND** lower bound of **97.5% 120-clip-cluster paired CI `> 0`**.
  - **R3b:** **`rate(E2E-person) - rate(T-wrong) >= 0.10`** (10 pp) **AND** lower bound of **97.5% 120-clip-cluster paired CI `> 0`**.
- **Verdict sentences (verbatim, same form as G1b):** **R3a PASS iff the point estimate `rate(E2E-person) − rate(E2E-scene) >= 10 pp` AND the lower bound of its 97.5% 120-clip-cluster paired bootstrap CI is `> 0`. R3b PASS iff the point estimate `rate(E2E-person) − rate(T-wrong) >= 10 pp` AND the lower bound of its 97.5% 120-clip-cluster paired bootstrap CI is `> 0`.** Same per-draw statistic and shared `idx` as §5.2.
- **Secondary diagnostics (non-binding):** Unadjusted 95% clip-cluster CI, exact unit-level McNemar `p` (secondary metric only, not primary inference, because it does not account for the correlation between the 2 units of the same clip), per-task (`10`) and per-session (`s1/s2/s3`) tables, and descriptive 120-clip-cluster contrasts (`E2E-person − T-oracle`, `E2E-scene − No-token`, `T-wrong − No-token`, `T-oracle − L-oracle`).
- **Stage B3 Exploratory Gate (Stop Rule S3):** **STOP after Stage B2 analysis is written.** Do NOT run any exploratory reader (`videomae/ego`, `ACF-stack/ego`) without a separate written approval after Primary B2 review.

---

## 7. Author Decisions Resolved & Single Final Sign-Off Gate

### 7.1 Resolved Author Decisions (Incorporated Above)
- [x] **`G1a` binding rule:** Point-estimate adequacy floor `rate(T-oracle) >= 0.5 * rate(L-oracle)`; 120-clip-cluster 97.5% & 95% CIs reported diagnostically only.
- [x] **G1 & R3 unified resampling unit:** **120-clip-cluster paired bootstrap** (`B = 10,000`, `seed = 0`, 2 paired init states averaged per clip cluster) used consistently for `G1a` diagnostic CI, `G1b` binding 97.5% CI, `R3a` binding 97.5% CI, and `R3b` binding 97.5% CI. Unit-level exact McNemar `p` retained strictly as a non-primary diagnostic.
- [x] **`L-empty` excluded:** Core protocol locked to exactly 6 conditions (`L-oracle`, `T-oracle`, `T-wrong`, `E2E-person`, `E2E-scene`, `No-token`; `1,440` episodes).
- [x] **`T-wrong` rule:** Canonical cyclic permutation `(task_id + 1) mod 10` (verified across live LIBERO-Goal, `sim_tasks.json`, and `task_embeddings_goal.npz`).
- [x] **B0 reuse & B3 disabled:** Reuse 20 B0 `T-oracle` episodes ONLY if all 12 provenance/config fields match identically; Stage B3 exploratory arms remain disabled until separate post-B2 approval.
- [x] **Stage 21A H2 FAIL preserved permanently** in all Part B and thesis/paper reports.

### 7.2 Final Author Sign-Off — APPROVED 2026-12-04
- [x] **Final Sign-Off (`Trang`, 2026-12-04):** After reviewing the final diff between original `PREREG_B.md` and `PREREG_B_reviewed.md`, approved:
  1. Locking `PREREG_B_reviewed.md` **in place** as the binding Part B pre-registration (original `PREREG_B.md` kept unchanged as the draft); its SHA-256 is recorded in `PREREG_B_decision_log.md` §5, and
  2. Creating dedicated branch `claude/stage21b-goal-partb` forked from `claude/train-official-recipe` (`7d510aa`) and committing the pre-registration documents locally (no push). **No experiment code, training, or rollout until a separate execution command from `Trang` is issued.**
