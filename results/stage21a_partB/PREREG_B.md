# Stage 21A Part B Pre-Registration (`PREREG_B.md`)

**Document Status:** **DRAFT FOR FINAL AUTHOR SIGN-OFF (NOT YET LOCKED — NO CODE EDITS, NO ROLLOUTS, NO RETRAINING)**  
**Date:** 2026-12-04  
**Protocol Continuity:** Follow-up robot-execution evaluation to Stage 21A Part A (`claude/stage21a-goal-recog:results/stage21a_goal_recog/PREREG.md`, commit `b8669f6`).  
**Lock Rule:** Once approved and signed off by the author (`Trang`), freeze this file on a dedicated Part B working branch forked from `claude/train-official-recipe` (`7d510aa`), record its SHA-256 in `prereg_b_hash.txt`, and make zero edits before all Part B rollouts complete. Any post-lock change requires a dated amendment (`DEVIATIONS_B.md`).

---

## 1. Scientific Scope, Stage 21A H2 FAIL Record & Continuation Justification

### 1.1 Unchanged Stage 21A Part A Record
Stage 21A Part A evaluated frozen-feature recognition of the 10 closed-set LIBERO-Goal tasks (`G01`–`G10`) from 120 human clips (1 actor, 3 sessions, LOSO) using the pre-registered primary configuration `cat / tren / LOSO`:
- **Gate R0 (Primary — Scene Leakage):** `cat/tren/S = 10.0% <= 20.0%` → **PASS**.
- **Gate H1 (Primary — Action-Motion Recognition):** `cat/tren/p50 (S+M) − S = +20.0 pp` (30.0% vs 10.0%), paired 95% CI `[+12.9, +27.4] pp` (`>= 10 pp` margin and lower bound `> 0`) → **PASS**.
- **Gate H2 (Secondary — Fixed Early Window `On+1 − Pre`):** `cat/tren/On+1 − Pre = +6.7 pp` (20.8% vs 14.2%), paired 97.5% CI `[+2.0, +12.1] pp` (`< 10 pp` required practical margin) → **FAIL**.

### 1.2 Explicit Continuation Authorization After H2 FAIL
- **H2 remains permanently recorded as FAIL** and is **not** retroactively modified, weakened, or reinterpreted as PASS.
- Part B proceeds strictly as a **follow-up closed-loop evaluation** justified by **both primary Part A gates passing (R0 PASS and H1 PASS)**: human videos contain non-trivial cross-session goal signal at `p50` above scene-only chance (`+20.0 pp`), warranting a controlled test of whether predicted intention tokens transfer to robot execution on the LIBERO-Goal simulator.
- Part B evaluates **closed-loop transfer of recognized goals from 1 recorded human actor** into the frozen 40-task VLIA policy. It does **not** alter Stage 21A's negative finding on `On+1 − Pre` (H2) and does **not** test cross-participant generalization (deferred to Participant 2).

---

## 2. Frozen Artifacts & Provenance (No Retraining / No Architecture Changes)

| Artifact | Fixed Path | Verified Provenance / SHA-256 |
|---|---|---|
| **VLIA R\* 25k Policy** | `/media/dhqg/d3/vlia_outputs/train_official/vlia/intention_only/seed_1000/checkpoint_025000/pretrained_model` | `type=vlia_smolvla`, `use_intention_token=true`, `intention_dim=1152`, `state=[8]`, `action=[7]`, `empty_cameras=0`, `resize=[512,512]`; `model.safetensors` SHA-256 `add43d0a56bd2422999ec2da95c391577948a28637237aa9a65fe2f3916d35f9`. Trained on all 40 `lerobot/libero` tasks (incl. 428 LIBERO-Goal demos). |
| **Baseline SmolVLA R\* 25k Policy** | `/media/dhqg/d3/vlia_outputs/train_official/baseline/baseline/seed_1000/checkpoint_025000/pretrained_model` | `type=smolvla`, identical R\* recipe with standard text language channel and no intention token; `model.safetensors` SHA-256 `b279f008fdba51e0031bb92aad42bcbb6ddf6b88fbc83547883f7c83d28d8c85`. |
| **LIBERO-Goal Task Embeddings** | `/media/dhqg/d3/vlia_outputs/stage21/task_embeddings_goal.npz` | 10 tasks × 1152 float32 (SigLIP so400m T1 text embeddings, canonical LIBERO-Goal order `0..9`); SHA-256 `c5209f9deba36d69c0c3803ccd4c1f455e8ff87a6d70230ef21024efbf9f8d74`. |
| **Primary OOF Predictions (Stage 21A)** | `claude/stage21a-goal-recog:results/stage21a_goal_recog/oof_predictions.csv` | Frozen LOSO OOF predictions for `cat/tren/p50` (120 clips) and `cat/tren/S` (120 clips); SHA-256 `e8d3e61cc40b4f19e628a2b54f537598c5c178687f9f0e4c2995f48223c6ac1a`. |
| **Secondary Exploratory OOF Predictions** | `results/stage28_table_fill/pred_libero.csv` (and `stage21a_goal_recog/recog.csv` for `videomae/ego/S`) | `pred_libero.csv` SHA-256 `fcbdb56d98018e0e94a14c9fbf169edffbd1c43e974b13fda5f73ce24bf7b549`; `recog.csv` SHA-256 `6e987d1b45ed1bc58bca6ca9f2814f2fec9db9f0d0912499c0d77dd89a4fece1`. |
| **Runtime Environment** | `/home/dhqg/lerobot/.venv/bin/python` + `MUJOCO_GL=egl` | LeRobot commit `79c68214` + archived `lerobot_local_changes.diff`; `--env.type=libero --env.task=libero_goal`; `VLIA_RECIPE=official`. |

### 2.1 Canonical Goal Mapping (`G01`–`G10` ↔ LIBERO-Goal Task ID `0..9`)
Verified against `sim_tasks.json`, the local LIBERO-Goal loader, and `task_embeddings_goal.npz`:

| Task ID `t` | Human Label | Object Group | Canonical LIBERO-Goal Task Instruction |
|---:|---|---|---|
| `0` | `G01` | `drawer` | `open the middle drawer of the cabinet` |
| `1` | `G04` | `bowl` | `put the bowl on the stove` |
| `2` | `G08` | `bottle` | `put the wine bottle on top of the cabinet` |
| `3` | `G02` | `drawer` | `open the top drawer and put the bowl inside` |
| `4` | `G05` | `bowl` | `put the bowl on top of the cabinet` |
| `5` | `G09` | `plate` | `push the plate to the front of the stove` |
| `6` | `G06` | `cheese` | `put the cream cheese in the bowl` |
| `7` | `G10` | `stove` | `turn on the stove` |
| `8` | `G03` | `bowl` | `put the bowl on the plate` |
| `9` | `G07` | `bottle` | `put the wine bottle on the rack` |

---

## 3. Reader Locking: Primary (Confirmatory) vs. Exploratory Arms

To strictly prevent post-hoc reader selection (HARKing) based on previously observed Stage 21A / Stage 28 recognition accuracies (`30.0%` vs `65.8%` vs `68.3%`), reader roles are permanently separated:

### 3.1 Primary Confirmatory Arm (Determines Official Gate R3 Verdict)
- **`E2E-person` (Primary):** Uses Stage 21A's pre-specified primary reader **`cat / tren / p50`** from frozen `oof_predictions.csv` (`30.0%` 10-way LOSO accuracy).
- **`E2E-scene` (Primary):** Uses Stage 21A's pre-specified scene-only reader **`cat / tren / S`** from frozen `oof_predictions.csv` (`10.0%` 10-way LOSO accuracy).
- **Rule:** Regardless of whether primary R3 passes or fails, the primary verdict is reported verbatim and **may never be replaced by an exploratory arm**.

### 3.2 Secondary Exploratory Arms (Optional; Executed ONLY After Primary Completes & Within Compute Budget)
All secondary arms are **strictly exploratory (no confirmatory PASS/FAIL claims)** and are included solely for pre-specified scientific diagnostics:
1. **`E2E-person-vm-ego` (Exploratory):** `videomae / ego / p50` (`65.8%` OOF) paired with **`E2E-scene-vm-ego`** (`videomae / ego / S`, `8.3%` OOF).  
   *Scientific rationale:* Isolates whether the closed-loop performance gap between `E2E-person` and `T-oracle` is bottlenecked by viewpoint occlusion / SigLIP concatenation collapse in `cat/tren`, using an unobstructed ego camera and a temporal-only motion encoder.
2. **`E2E-person-acf-ego` (Exploratory):** Stage 28 `ACF-stack / ego / p50` (`68.3%` OOF, verified NC `10.9 ± 3.5%`).  
   *Scientific rationale:* Tests whether OOF-gated cross-modal fusion yields any closed-loop execution difference relative to single-branch `videomae/ego` (note: Stage 28 found no significant recognition gain over `videomae/ego`, CI `[-4.2, +10.0] pp`; included strictly as an exploratory check if compute permits).

---

## 4. Rollout Conditions & Semantic Definition of `T-wrong`

### 4.1 Six Core Primary Rollout Conditions (Evaluated on Identical 240 Units)
| Condition | Policy Checkpoint | Text Instruction (`instr`) | Intention Vector (`z_int`) | Purpose |
|---|---|---|---|---|
| `L-oracle` | Baseline SmolVLA R\* 25k | Canonical LIBERO-Goal sentence `orig[t]` | None (no adapter) | Language-conditioned oracle upper reference |
| `T-oracle` | VLIA R\* 25k | `""` (empty string) | `emb[orig[t]]` (true task `t`) | Token-conditioned oracle upper reference |
| `T-wrong` | VLIA R\* 25k | `""` (empty string) | `emb[orig[w(t)]]` where `w(t) = (t + 1) mod 10` | Deterministic wrong-token control |
| `E2E-person` | VLIA R\* 25k | `""` (empty string) | `emb[orig[task_id(pred_p50(clip))]]` | Primary end-to-end human-video closed loop (`cat/tren/p50`) |
| `E2E-scene` | VLIA R\* 25k | `""` (empty string) | `emb[orig[task_id(pred_S(clip))]]` | Scene-only closed-loop control (`cat/tren/S`) |
| `No-token` | VLIA R\* 25k | `""` (empty string) | `None` (token omitted from prefix, NOT zero vector) | Null-conditioning control verifying adapter is not bypassed by scene shortcuts |

*(Optional diagnostic baseline if time permits: `L-empty` = Baseline SmolVLA R\* 25k with `instr = ""`.)*

### 4.2 Exact Definition & Semantic Audit of `T-wrong`
- **Mapping rule:** Canonical LIBERO-Goal cyclic permutation **`w(t) = (t + 1) mod 10`** over the simulator's fixed task index `t ∈ {0..9}`.
- **Methodological properties:**
  1. **Zero fixed points (strict derangement):** `w(t) != t` for all 10 tasks; bijection (`{w(t)} = {0..9}`).
  2. **Deterministic & independent of predictions:** Computed strictly from the static LIBERO-Goal benchmark index `0..9`; never depends on human-clip OOF predictions or observed rollout outcomes.
  3. **Not engineered to artificially minimize similarity:** Across all 90 off-diagonal task pairs in `task_embeddings_goal.npz`, SigLIP T1 cosine similarity has **`mean = 0.702`, `median = 0.677`, `range = [0.596, 0.876]`**. Under `w(t) = (t + 1) mod 10`, the 10 paired cosines have **`mean = 0.668`, `median = 0.660`, `range = [0.604, 0.839]`** — closely matching the overall off-diagonal median (`0.660` vs `0.677`), including semantically related pairs such as `t=3 → w=4` (`cos = 0.839`, both involving manipulating the bowl with the cabinet).
  4. **Why canonical `task_id` index rather than human `G01..G10` label order:** Human labels `G01`–`G10` were numbered sequentially by object group (`G01–G02` drawer, `G03–G05` bowl, `G07–G08` bottle), so shifting `G`-index would leave 4/10 pairs manipulating the **same target object** (`median cos = 0.784`, inflated `+0.107` above the off-diagonal median), creating ambiguous partial-object distractors. Using the benchmark's own canonical `task_id` order (`0..9`) yields an unbiased, pre-registered cyclic derangement where all 10 wrong tokens specify a distinct goal and distinct primary object group.

| True `t` (`G`) | True Task (`group`) | Wrong `w = (t+1)%10` (`G`) | Wrong Task (`group`) | SigLIP T1 Cosine | Same Group? |
|---:|---|---:|---|---:|---|
| `0` (`G01`) | open middle drawer of cabinet (`drawer`) | `1` (`G04`) | put bowl on stove (`bowl`) | `0.659` | No |
| `1` (`G04`) | put bowl on stove (`bowl`) | `2` (`G08`) | put wine bottle on top of cabinet (`bottle`) | `0.642` | No |
| `2` (`G08`) | put wine bottle on top of cabinet (`bottle`) | `3` (`G02`) | open top drawer and put bowl inside (`drawer`) | `0.677` | No |
| `3` (`G02`) | open top drawer and put bowl inside (`drawer`) | `4` (`G05`) | put bowl on top of cabinet (`bowl`) | `0.839` | No |
| `4` (`G05`) | put bowl on top of cabinet (`bowl`) | `5` (`G09`) | push plate to front of stove (`plate`) | `0.662` | No |
| `5` (`G09`) | push plate to front of stove (`plate`) | `6` (`G06`) | put cream cheese in bowl (`cheese`) | `0.604` | No |
| `6` (`G06`) | put cream cheese in bowl (`cheese`) | `7` (`G10`) | turn on stove (`stove`) | `0.623` | No |
| `7` (`G10`) | turn on stove (`stove`) | `8` (`G03`) | put bowl on plate (`bowl`) | `0.677` | No |
| `8` (`G03`) | put bowl on plate (`bowl`) | `9` (`G07`) | put wine bottle on rack (`bottle`) | `0.626` | No |
| `9` (`G07`) | put wine bottle on rack (`bottle`) | `0` (`G01`) | open middle drawer of cabinet (`drawer`) | `0.674` | No |

---

## 5. Fixed 240-Unit Manifest (`units.csv`), Seeds & Crash/Replay Policy

### 5.1 Deterministic Unit Construction (`240` Units)
Before any probe or rollout, generate and hash `results/stage21a_partB/units.csv` (SHA-256 saved in `units_sha256.txt`) with exact columns:
```
unit_index,task_id,goal,clip_id,session,order_idx,init_state_id,seed,wrong_task_id
```
- **Unit count:** `240` units = `10` LIBERO-Goal tasks (`task_id ∈ 0..9`) × `24` initial states (`init_state_id ∈ 0..23`, strictly within the 50 verified zero-qpos LIBERO-Goal init states).
- **Clip-to-unit pairing:** For each goal `g ∈ G01..G10`, sort its `12` Participant 1 clips strictly by `(session, int(order_idx))` (rank `r ∈ 0..11`). Assign clip rank `r` to **exactly two** initial states: `init_state_id = 2*r` and `init_state_id = 2*r + 1`.
- **Global unit index:** `unit_index = task_id * 24 + init_state_id` (`0..239`).
- **Fixed per-unit seed:** `seed = 1000 + unit_index` (`1000..1239`), stored explicitly in `units.csv`. **Every condition (`L-oracle`, `T-oracle`, `T-wrong`, `E2E-person`, `E2E-scene`, `No-token`, and any exploratory arm) MUST run on the exact same `(task_id, init_state_id, seed)` triplet for every unit `0..239`**, guaranteeing exact 1-to-1 pairing across conditions.
- **Anti-leakage separation:** `E2E-person` and `E2E-scene` token JSON files are generated by a standalone converter (`build_partb_tokens.py`) that strips all ground-truth `goal`/`correct` columns upon reading OOF CSVs, verified by a byte-identity mutation unit test before rollout.

### 5.2 Logging, Crash & Replay Policy
- **Atomic episode logging:** Each episode writes to a temporary file then atomically renames (`os.replace`) to `episodes/<condition>_u<unit_index:03d>_t<task_id>_e<init_state_id>.json`, recording `unit_index`, `condition`, `task_id`, `init_state_id`, `seed`, `clip_id`, `instruction`, `z_int_task`, `use_intention_token_step`, `success`, `n_steps`, `seconds`, `checkpoint_sha256`, and `git_commit`.
- **Crash / replay rule:**
  1. If a simulator/EGL/process crash occurs mid-episode (no valid atomic JSON written), allow **at most 1 deterministic replay** of that exact `(condition, unit_index)` with the same `(init_state_id, seed)` and log the incident (timestamp, exception, unit, condition) in `DEVIATIONS_B.md`.
  2. Never replay a completed episode (whether `success=True` or `success=False`).
  3. If the same `(condition, unit_index)` crashes a second time, mark it `crashed` (do not silently drop or alter seeds); report **both** strict paired complete-case counts (excluding that unit across all conditions) and conservative intention-to-treat counts (treating unrecoverable crash as `success=False`).

---

## 6. Staged Execution, Metrics, Statistical Tests & Stop Rules

### 6.1 Stage B0 — 20-Episode Timing Probe (`T-oracle` First)
- **Scope:** Run **`T-oracle` only** on `20` fixed units from `units.csv`: `init_state_id ∈ {0, 1}` across all `10` tasks (`task_id = 0..9`, 1 clip × 2 init states per task).
- **Purpose:** Verify end-to-end R\* 25k VLIA loading (`empty_cameras=0`), EGL rendering, `task_embeddings_goal.npz` lookup, atomic JSON logging, and measure exact mean `seconds / episode`.
- **Stop Rule S0 (Compute Budget):** Compute projected GPU wall-clock time for Gate G1 (`720` episodes) and full 6-condition Primary Part B (`1,440` episodes). **If projected full Primary runtime exceeds `8.0 hours`, STOP immediately** and report measured timing to the author (`Trang`) to decide on scope reduction before launching Stage B1.
- **Stop Rule S1 (Pipeline Sanity):** If `T-oracle` probe encounters any environment crash, shape mismatch, or `0/20` complete failure due to preprocessor/camera-key mismatch, STOP and audit before running Stage B1.

### 6.2 Stage B1 — Gate G1 (Policy Token-Following Check on LIBERO-Goal)
- **Conditions:** `L-oracle`, `T-oracle`, `T-wrong` on all `240` units (`720` episodes; reuse the 20 already-completed `T-oracle` probe episodes if probe parameters are 100% identical → `700` new episodes).
- **Metrics & Inference:**
  - Per-condition success rate `k / 240` and Wilson 95% CI.
  - Unit-paired bootstrap (`B = 10,000`, `seed = 0`, resampling the `240` units with replacement) + exact two-sided McNemar test.
- **Gate G1 Criteria (BOTH required):**
  - **G1a:** `rate(T-oracle) >= 0.5 * rate(L-oracle)`
  - **G1b:** `rate(T-oracle) - rate(T-wrong) >= 0.20` (20 pp) **AND** lower bound of paired 95% bootstrap CI `> 0`.
- **Stop Rule S2 (Hard Gate):** **If Gate G1 FAILS, STOP immediately.** Report G1 FAIL verbatim and do **NOT** execute `E2E-person`, `E2E-scene`, `No-token`, or any exploratory arms (a policy that does not reliably follow oracle tokens on LIBERO-Goal cannot test human-video transfer).

### 6.3 Stage B2 — Gate R3 (Primary Closed-Loop Human-Video Transfer)
Executed **ONLY if Gate G1 PASSES**.
- **Conditions:** `E2E-person` (`cat/tren/p50`), `E2E-scene` (`cat/tren/S`), and `No-token` (`VLIA`, `z_int=None`, `instr=""`) on the exact same `240` units (`720` episodes).
- **Metrics & Inference:**
  - Per-condition success rate `k / 240` + Wilson 95% CI + per-task (`10` tasks) and per-session (`s1/s2/s3`) breakdown.
  - **Primary inference (accounting for clip clustering):** Because each of the `120` human clips appears in `2` rollout units, all R3 comparisons MUST use **clip-cluster paired bootstrap** (`B = 10,000`, `seed = 0`, resampling the `120` human clips with replacement and keeping both paired init states per sampled clip together). Unit-paired bootstrap and exact McNemar `p` are reported as supplementary diagnostics only.
- **Gate R3 Criteria (BOTH required; Bonferroni-adjusted 97.5% CI = percentiles `[1.25, 98.75]` across the 2 primary R3 tests, plus 95% CI reported alongside):**
  - **R3a:** `rate(E2E-person) - rate(E2E-scene) >= 0.10` (10 pp) **AND** lower bound of clip-cluster paired 97.5% CI `> 0` (also report 95% CI).
  - **R3b:** `rate(E2E-person) - rate(T-wrong) >= 0.10` (10 pp) **AND** lower bound of clip-cluster paired 97.5% CI `> 0` (also report 95% CI).
- **Descriptive comparisons (no PASS/FAIL):** `E2E-person − T-oracle` (recognition-error transfer gap), `E2E-scene − No-token`, `T-wrong − No-token`, `T-oracle − L-oracle`.
- **Null/Negative Outcome Policy:** A G1 FAIL or R3 FAIL is a valid scientific result and MUST be reported verbatim without altering readers, thresholds, or units.

### 6.4 Stage B3 — Optional Exploratory Arms (Only After Primary Stage B2 Is Complete & Logged)
- Executed only if Stage B2 completes within budget and with explicit author go-ahead: `E2E-person-vm-ego` + `E2E-scene-vm-ego` (and optionally `E2E-person-acf-ego`) on the exact same `240` units, analyzed with the same clip-cluster paired bootstrap and labeled **EXPLORATORY** in every table, CSV, and thesis sentence.

---

## 7. Git Branching & Implementation Governance

- **Do NOT modify** `main`, `claude/stage28-table-fill`, or any prior stage results/PREREG files.
- Once this PREREG is approved, create a dedicated branch **`claude/stage21b-goal-partb`** forked cleanly from **`claude/train-official-recipe` (`7d510aa`)** (which already carries `VLIA_RECIPE=official` and `empty_cameras == 0` support).
- Implement only the minimal audited fixes from `results/lab_audit_p2_wait/next_pipeline_fix_plan.md` (atomic JSON writes, `No-token` `z_int=None` guard, `T-wrong = (t+1) mod 10`, leak-proof `build_partb_tokens.py`, `build_partb_units.py`, and full unit/mutation test suite) and pass all unit tests + `--dry-run` BEFORE starting Stage B0.

---

## 8. Final Items Requiring Author (`Trang`) Sign-Off Before Locking

Please confirm or edit these 5 final checkboxes before we lock `prereg_b_hash.txt` and open branch `claude/stage21b-goal-partb`:

- [ ] **Approval 1 — `T-wrong` rule:** Confirm canonical cyclic permutation **`w(t) = (t + 1) mod 10`** (mean cosine `0.668`, median `0.660` vs all-pair median `0.677`; 0/10 same-object-group pairs).
- [ ] **Approval 2 — R3 CI level:** Confirm **Bonferroni 97.5% clip-cluster CI** for the 2 co-primary R3 inequalities (`R3a` & `R3b`, matching Stage 21A's Bonferroni convention) vs unadjusted 95% clip-cluster CI (both will be printed; one must be designated as the binding PASS/FAIL rule).
- [ ] **Approval 3 — Reuse of 20 probe episodes:** Confirm that the 20 `T-oracle` probe units (`init_state_id ∈ {0, 1}` across tasks `0..9`, exact same seeds/manifest) may be reused directly inside Stage B1 `T-oracle` (saving ~3 min, zero protocol difference).
- [ ] **Approval 4 — Exploratory arms authorization:** Confirm whether Stage B3 (`videomae/ego/p50` + `S`, and/or `ACF-stack/ego/p50`) is pre-authorized to run immediately after Primary Stage B2 finishes (if total time `< 8 h`), OR should pause for a separate go-ahead after seeing Primary Stage B2.
- [ ] **Approval 5 — `L-empty` (Baseline SmolVLA empty instruction):** Confirm whether to omit `L-empty` (staying strictly at the 6 core conditions = `1,440` ep) or add `L-empty` (`+240` ep, ~30 min) as a descriptive reference alongside `No-token`.
