# Stage 21A Part B Pre-Registration — Review Decision Log (`PREREG_B_decision_log.md`)

**Date:** 2026-12-04  
**Reviewed Document:** `results/stage21a_partB/PREREG_B.md` (preserved unchanged)  
**Revised Document:** `results/stage21a_partB/PREREG_B_reviewed.md`  
**Status:** **REVIEW ONLY — AWAITING AUTHOR SIGN-OFF** (zero code edits, zero hash lock, zero branch creation, zero rollouts, zero commit/push).

---

## 1. Item-by-Item Resolution Table (Items 1–7)

| Item | Review Directive | Verification Performed (Read-Only) | Resolution in `PREREG_B_reviewed.md` | Status |
|---:|---|---|---|---|
| **1** | Keep `T-wrong = (task_id + 1) mod 10`; verify against canonical LIBERO-Goal task IDs and document explicitly. | Triple-verified `task_id = 0..9` identically across: (a) live `libero.libero.benchmark.get_benchmark_dict()["libero_goal"]()` (`n_init = 50` for all 10 tasks), (b) `sim_tasks.json`, and (c) `task_embeddings_goal.npz["tasks"]`. Computed exact SigLIP T1 text cosine similarities (`mean 0.668`, `median 0.660`, `range [0.604, 0.839]` vs all 90 off-diagonal pairs `median 0.677`, `mean 0.702`). | Locked `w(t) = (t + 1) mod 10` in §2.1 & §4.2 with full 10-row canonical mapping, object groups, and exact cosine similarity table proving it is a neutral cyclic derangement. | **RESOLVED** |
| **2** | Use Bonferroni 97.5% CI for the two co-primary R3 comparisons; review multiplicity handling for G1 and specify inference procedure. | Analyzed Intersection-Union conjunction structure for both R3 (`R3a` & `R3b`) and G1 (`G1a` & `G1b`). Identified that original draft left G1a with no CI specification and G1b at 95% without addressing G1a/G1b multiplicity. | Locked **Bonferroni 97.5% clip-cluster paired bootstrap CI** (`[1.25, 98.75]`, 120 clip clusters, `B=10,000, seed=0`) as binding for `R3a` & `R3b` (§6.3). Upgraded `G1b` to **Bonferroni 97.5% unit-paired bootstrap CI** (`240` units, `B=10,000, seed=0`) + exact McNemar `p` + diagnostic 97.5%/95% CIs on `Δ_G1a = T-oracle − 0.5·L-oracle` (§6.2). Flagged whether `G1a` remains point-estimate floor vs strict lower-CI `> 0` as Open Decision 1. | **RESOLVED** *(1 minor author choice on G1a)* |
| **3** | Verify whether the 20 B0 probe episodes are identical to B1 units in task, init state, seed, checkpoint, config; reuse ONLY if all fields match; zero outcome-based selection. | Inspected legacy `scripts/libero_goal_ablation.py` (L132, L185) and confirmed legacy `--probe` ran `task 0` only and wrote to `probe/` (NOT compatible with reuse!). Designed explicit 20-unit manifest slice (`init_state_id ∈ {0, 1}` × `task_id = 0..9`) with strict programmatic equality check across 12 provenance/config fields (`checkpoint_sha256`, `embeddings_sha256`, `units_sha256`, `git_commit`, `max_steps`, `rename_map_sha256`, `seed`, `task_id`, `init_state_id`, etc.). | Added mandatory automated field-by-field reuse verifier in §6.1: reuse permitted **only** if all fields match identically; ANY mismatch or post-B0 code edit forces complete discard & fresh re-run in B1; zero outcome-based selection allowed. | **RESOLVED** |
| **4** | Keep Stage B3 exploratory runs disabled by default; require separate author approval after Primary B2 review. | Checked original draft §6.4 & §8 (which had asked whether to auto-run B3 if `< 8 h`). | Removed auto-run option. Locked Stage B3 (`videomae/ego`, `ACF-stack/ego`) as **DISABLED BY DEFAULT** (§3 & §6.3 Stop Rule S3), requiring separate written author approval **after** Primary Stage B2 results are reviewed. | **RESOLVED** |
| **5** | Clarify operational difference between `L-empty` and `No-token`; do not add redundant condition; if different, specify exact difference & scientific question. | Inspected both R\* 25k checkpoints (`train_official/baseline` `906,712,520 B` vs `train_official/vlia` `911,140,272 B`) and `policies/smolvla/modeling_smolvla.py` (L90–95, L472–482). Confirmed **identical input/prefix geometry** (`[IMAGE][""][STATE]`), **DIFFERENT trained action-expert weights** (Baseline trained with language vs VLIA trained with `""` + `z_int`), answering **different scientific questions** (VLIA visual-shortcut check vs Baseline language-dependence check). | Documented exact side-by-side comparison in §4.3. Kept `No-token` as core (paired directly against VLIA conditions); set `L-empty` to **excluded by default** (`0` extra episodes) unless author explicitly approves `+240` episodes (~30–40 min) in Open Decision 2. | **RESOLVED** *(1 optional author choice on L-empty)* |
| **6** | Verify 240-unit manifest, 2 init states per clip, seed consistency, 120 clip clusters, crash/replay policy, and bootstrap implementation. | Verified directly on Participant 1 `labels_all.csv`: `120/120` `valid==1`, exact `12` clips/goal (`4` per session `s1/s2/s3`), unique `(session, int(order_idx))` per goal; verified live `libero_goal` has `50` init states/task (`0..23 < 50`). | Specified exact deterministic generator formulas (`unit_index = task_id*24 + init_state_id`, `seed = 1000 + unit_index` identical across all conditions), exact 120-cluster bootstrap algorithm (`s_cond[c] = 0.5*(y[u_c0] + y[u_c1])`, `default_rng(0)`), and strict 1-replay / complete-case + ITT crash reporting in §5.1–§5.3. | **RESOLVED** |
| **7** | Preserve H2 FAIL from Stage 21A; state explicitly Part B is follow-up and cannot change original H2 verdict. | Checked Stage 21A `summary.md` & `paired.csv`: `On+1 − Pre = +6.7 pp`, 97.5% CI `[+2.0, +12.1] pp` (`< 10 pp` margin → FAIL). | Reinforced explicit non-retroactivity clause in §1.1–§1.2: H2 remains permanently FAIL and Part B cannot alter or reinterpret Stage 21A's H2 conclusion. | **RESOLVED** |

---

## 2. Diff Summary: `PREREG_B.md` (Original Draft) → `PREREG_B_reviewed.md`

1. **Canonical task list triple-verified:** Added live `libero_goal` benchmark + `n_init = 50` verification (§2.1) and Participant 1 `120/120` valid clip-balance verification (§5.1).
2. **G1 multiplicity tightened:** Upgraded `G1b` binding CI from 95% to Bonferroni 97.5% (with 95% also reported) and specified explicit `Δ_G1a` diagnostic CI + IUT/Bonferroni rationale (§6.2) *(rationale wording revised 2026-12-04, see §4)*.
3. **R3 binding CI locked:** Removed ambiguity between 95% and 97.5%; locked **Bonferroni 97.5% clip-cluster paired bootstrap CI** (`[1.25, 98.75]`, 120 clip clusters) as binding (§5.2, §6.3).
4. **B0→B1 reuse hardened:** Replaced informal "same parameters" language with a mandatory automated 12-field provenance/config equality assertion and explicit discard-on-any-change rule (§6.1).
5. **Stage B3 locked off by default:** Added Stop Rule S3 halting execution after Stage B2; removed pre-authorized B3 continuation (§3, §6.3).
6. **`No-token` vs `L-empty` operationally disambiguated:** Added explicit architecture/weight/scientific-question table (§4.3) and defaulted `L-empty` to excluded unless explicitly approved.
7. **Reduced open decisions from 5 → 3** (§7 of `PREREG_B_reviewed.md`).

---

## 3. Author Decisions (Status as of 2026-12-04; matches `PREREG_B_reviewed.md` §7.1)

1. **Decision 1 (`G1a` binding rule) — RESOLVED 2026-12-04:** `G1a` is decided by the **point estimate** `rate(T-oracle) >= 0.5 * rate(L-oracle)`. The 120-clip-cluster 97.5%/95% CIs of `Δ_G1a = rate(T-oracle) − 0.5·rate(L-oracle)` are reported **for diagnosis only** and are not a PASS condition.
2. **Decision 2 (`L-empty`) — RESOLVED 2026-12-04:** `L-empty` is **not added**; the core protocol stays at the 6 conditions (`1,440` episodes).
3. **Decision 3 (Final Sign-Off) — APPROVED by `Trang` 2026-12-04:** `PREREG_B_reviewed.md` locked in place as the binding Part B pre-registration (SHA-256 in §5; original `PREREG_B.md` kept unchanged); dedicated branch `claude/stage21b-goal-partb` forked from `claude/train-official-recipe` (`7d510aa`); pre-registration documents committed locally, not pushed. No experiment code, training, or rollout until a separate execution command from `Trang`.

---

## 4. Decision Entry — 2026-12-04: G1b and G1a Diagnostic CI Moved to 120-Clip-Cluster Bootstrap

- **Reason:** The 2 units of each clip (2 init states) may be correlated, because they share the same human video and therefore the same reader prediction. A paired bootstrap over `240` independent units treats them as independent and yields a CI narrower than the true uncertainty.
- **Change:**
  - **G1b (`T-oracle − T-wrong`):** binding CI changed from the `240`-unit paired bootstrap (as written in row 2 of §1 above, now **superseded**) to the **paired bootstrap over `120` clip clusters**: cluster score per condition = mean of its 2 unit outcomes; each draw resamples `120` clusters with replacement; draw statistic = mean of `(s_T-oracle − s_T-wrong)` over the sampled clusters; Bonferroni **97.5%** CI (percentiles `[1.25, 98.75]`). Verdict: **G1b PASS iff point estimate `>= 20 pp` AND 97.5% cluster-CI lower bound `> 0`** (`20 pp` threshold unchanged from `PREREG_B.md`).
  - **G1b CI level:** changed from **95%** (original `PREREG_B.md` §6.2: "lower bound of paired 95% bootstrap CI > 0") to **97.5% (Bonferroni)**. Reason: chosen for consistency with R3a/R3b and Stage 21A; conservative, since the G1 conjunction (intersection-union) does not itself require multiplicity correction and G1a is a point-estimate rule, not a test. This change was made **before any Part B data were collected** (no B0/B1/B2 rollout of the Part B R\* 25k checkpoints on the `units.csv` units has been run; no Part B outcome seen). The only earlier LIBERO-Goal rollouts on this machine are the legacy `vlia_outputs/libero_goal_ablation_v1` (2026-10-23/30, different checkpoint `oracle_matched_LIBERO7D_FIXED/baseline/seed_0`), which are not Part B data.
  - **G1a diagnostic CI:** computed with the same `120`-cluster bootstrap on the **difference** `Δ_G1a = rate(T-oracle) − 0.5·rate(L-oracle)`; explicitly **not** a PASS condition.
  - **Unit-level exact McNemar:** kept as a secondary metric only (does not account for within-clip correlation).
  - **R3a/R3b:** unchanged (97.5% paired clip-cluster CI); verdict wording aligned with G1b.
- **Bootstrap settings:** `B = 10,000`, `seed = 0` (`np.random.default_rng(0)`), one shared `idx (10000×120)` — **taken from `PREREG_B.md` §6.2 (not a supplement)**.
- **Unchanged:** data, rollout units (`240`/condition) and episode counts (`1,440`), success-rate point estimates (computed on all `240` units), G1a point-estimate threshold (`>= 0.5 × L-oracle`), G1b/R3 effect thresholds (`20 pp` / `10 pp`), the 6 core conditions (`L-empty` excluded), `T-wrong = (task_id + 1) mod 10`, B0 reuse rule, B3 disabled by default, and **Stage 21A H2 = FAIL** (Part B is a follow-up on LIBERO-Goal executability and does not modify or reverse H2).

---

## 5. Lock Record — 2026-12-04 (Final Sign-Off by `Trang`)

- **Precondition checked:** `PREREG_B.md` (original draft, unchanged) SHA-256 = `e07a8c17d9d4ca1271c165c8fcd48c8111450c744aa28d7bc7bd39beb16f68aa` (identical before and after every review edit).
- **Locked pre-registration:** `results/stage21a_partB/PREREG_B_reviewed.md`
  SHA-256 = `c30c23e38fb66c14a2c552fa4b6a77d8cd7698645fd4f15c3c8fc2889f3d89ee`
- **Branch:** `claude/stage21b-goal-partb`, forked from `claude/train-official-recipe` (`7d510aa`); local commit only, not pushed.
- **Scope after lock:** no experiment code, no training, no rollout until a separate execution command from `Trang`. Any later change to `PREREG_B_reviewed.md` must be logged here as a deviation with a new hash.
