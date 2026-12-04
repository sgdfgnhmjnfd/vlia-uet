# Pre-registration: C, F and G on the official-recipe VLIA (04/12/2026)

Written before any new feature extraction, sentence generation or rollout of this stage. Branch
`claude/cfg-official-300` from `7d510aa` (train_official results). Local commits only.

## Question

Table 4.13 reports the intention routes only on the old-recipe VLIA 25k (seed 0, 299 units):

- C (supervised classifier), closed loop: 51/299;
- F (sentence matching): 35/299;
- F + simulated ask-back: 50/299;
- G (free sentence generation): 3/299.

The official recipe R* (PREREG `895ec17b…`, commit `7d510aa`) has I-only, I-wrong and correct on 300 units, but no C, F or G. This stage runs video → token → policy for C, F and G with the R* VLIA checkpoint, on the same units.

The work is descriptive: there is no pass/fail rule. All numbers are reported, including null results.

## Fixed inputs

- **Policy:**
  - Checkpoint: `/media/dhqg/d3/vlia_outputs/train_official/vlia/intention_only/seed_1000/checkpoint_025000/pretrained_model`.
  - `VLIA_RECIPE=official`, empty instruction.
  - Token = row of `/media/dhqg/d3/vlia_outputs/train_100k/eval_token_table.npz` (SigLIP so400m T1), the table used for every R* row.
  - All token texts of the C, F and G rows are present in this table (checked: 0 missing).
- **Harness:**
  - `scripts/libero_goal_ablation.py`, LIBERO-10, unit (t, e): init state e, seed 1000 + e, 520 steps.
  - Launched without the ROS/conda `LD_LIBRARY_PATH`.
  - The only code change allows a new output root for the closed-loop row; see `DEVIATIONS.md`.
- **Units:**
  - All 300 (t = 0–9, e = 0–29) are listed.
  - The input "human video" of unit (t, e) is demo e of task t in `lerobot/libero` (snapshot `a1aaacb`), agent camera.
  - Demos per task: 33, 49, 41, 35, 38, 41, 36, 43, **29**, 34.
  - Unit (8, 29) has no demo video; it is recorded as missing and not replaced. **299 usable units.**
  - Every comparison uses these 299 units.
  - The R* rows on 300 units are restricted to the same 299 for pairing.
- **Prefix:** p = 25% of the demo (8 evenly spaced frames over the first 25%, as in Stage 12, Stage 15 and the bosung C row).
- **Limitation, fixed now:**
  - The demo videos used as input are episodes of `lerobot/libero`, which R* was trained on (all 1,693 episodes).
  - The video is read only by C, F or G, not by the policy.
- **Statistics:**
  - Wilson 95%.
  - Paired bootstrap over units (harness `paired_bootstrap`, B 10,000, seed 0).
  - Exact two-sided McNemar.
  - Per task: successes of 29 or 30.

## Rows

1. **`E2E-sup-p25-CL-official` (C, closed loop).**
   - C is trained again exactly as `scripts/run_bosung_c.sh` / `bosung_c_rerun.py` (Stage 15 code at `2e865a6`, worktree `vlia-sup`): SigLIP features extracted again from the raw demo videos, nested CV 5 outer × 4 inner with the same seeds (out-of-fold, no leakage), primary model, strict top-1 at p = 25.
   - The new work folder is `/media/dhqg/d3/vlia_outputs/cfg_official_300/c_rerun`.
   - **Gate C:** the 299 predictions must equal the bosung predictions (`results/bosung_2026-11-20/c_predictions_p25.csv`; expected 299/299 equal, 298 correct). Otherwise the row is not rolled out and waits for Trang.
   - Token = description of the predicted task.
   - All 299 units are rolled out; no unit reuses I-only. The harness condition name is `E2E-sup-p25-CL`.
2. **`E2E-F-official` (F).**
   - `scripts/run_stage12_e2e.py`, steps extract → score → plan, unchanged, with a new work folder and results folder:
     - SigLIP so400m;
     - context mean of 2,000 non-LIBERO-10 episodes (C2);
     - template T1;
     - A0 query;
     - strict top-1 at p = 25;
     - τ = 25% quantile of the calibration margins (demos 30–49).
   - **Gate F:** the 299 token texts and the 299 ask flags must equal Stage 12 `e2e_tokens.json` (expected 209/299 correct, 51 asks, τ 0.010561). Otherwise no rollout; wait for Trang.
   - Token = description of the task F picked.
   - All 299 units are rolled out. The harness condition name is `E2E`.
3. **`E2E-F-ask-official` (F + simulated ask-back).**
   - Stage 12 rule: units with margin < τ (51/299 = 17.1%) "ask" and take the `I-only-official` result of the same unit; all other units take `E2E-F-official`.
   - No new rollout. This is an extra configuration, not a replacement for F.
4. **`E2E-G-official` (G, free sentence).**
   - Sentences: the registered G2 p = 25 sentences (Stage 14b `a469873`, `sentences_G2.csv`): Qwen2.5-VL-3B-Instruct, greedy decoding, 40 new tokens, first sentence. These are the same sentences as the old 25k `E2E-gen-p25` row (299/299 identical in `unit_sentences.json`).
   - **Generation check:** because decoding is greedy, the sentences are regenerated with the Stage 14b code for 20 units (2 per task, chosen with seed 0). All 20 must equal the stored sentences byte for byte. If any differs, all 299 are regenerated and the new sentences are used, with a deviation recorded.
   - **Sentence scoring first:**
     - a sentence is scored correct when its registered nearest task (SigLIP T1 nearest description, column `nearest_task`) equals the true task;
     - expected 92/299;
     - this count is reported before any success count.
   - **Rollout rule (default, as registered for `E2E-gen-p25`):**
     - token = T1 embedding of the sentence itself;
     - all 299 units are rolled out. The harness condition name is `E2E-gen-p25`.
   - Also reported: success among units with a correctly scored sentence, and among the rest (subsets of the same rollouts).
   - Trang may replace this rule at STOP A, before any G rollout. Such a change is written as an amendment with its own sha256.
5. **Controls (not rerun):** `I-only-official` 97/300, `I-wrong-official` 0/300 and `correct-official` (baseline) 119/300, read from the R* episode files and restricted to the 299 units.

## Analysis

For each row:

- successes / 299, Wilson 95%, and per task;
- paired difference against `I-only-official` and against `I-wrong-official` (bootstrap 95% CI, McNemar).

Descriptive extras:

- each row − the same row of the old 25k recipe (51, 35, 50, 3 of 299);
- `correct-official` vs each row;
- success when the route picked the right task vs the wrong task;
- the 2×2 table of C against I-only.

Differences under 5 points are called a tie (the evaluation-noise rule of train_official N3).

Outputs: `results/cfg_official_300/summary.md`, `summary.csv`, `paired.csv`, `per_task.csv`, `config.json`, `DEVIATIONS.md`.

## Run order (fixed now, never by results)

Only one heavy job at a time: GPU or simulator, 15 GB RAM. Each job resumes from its own finished files after a power cut.

1. C extract (GPU, about 55 min), cv (CPU, about 10 min), predict, then Gate C.
2. F extract (CPU decode), score (GPU), plan, then Gate F.
3. Rollouts: `E2E-sup-p25-CL` 299, then `E2E` 299 (about 8 s per episode, about 1.4 h together).
4. **STOP B:** preliminary table for C, F and F-ask; G not analysed.
5. G check (20 units, GPU), then the G rollout of 299 units (about 0.7 h), then the full analysis and a local commit.
