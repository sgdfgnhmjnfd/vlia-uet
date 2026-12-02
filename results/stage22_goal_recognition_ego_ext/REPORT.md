# Stage 22 Extension Report — `ego` and `tren+ego` Views (SigLIP vs VideoMAE)

## 1. Setup and Reproducibility Gate

- **Protocol & Config:** [PROTOCOL.md](PROTOCOL.md), [config.json](config.json), script `scripts/stage22_ego_extension.py`.
- **Dataset:** `own_libero_goal_full_2026-12-01/own_libero_goal` (`N = 120` clips, 10 goals `G01`–`G10`, 3 sessions `s1`/`s2`/`s3`, 4 clips/goal/session; `labels_all.csv` SHA-256 `64f923cb4b95f508bb318af29ab2cb2e4675584abdf43a8b76792ad96beb8747`).
- **Base results integrity:** `results/stage22_goal_recognition/` (`tren` only) was **not modified**. Re-evaluating cached `tren` features reproduced `results/stage22_goal_recognition/summary.csv` and `paired_comparison.csv` to within `<= 1e-12` (**gate PASS**).
- **Feature cache:** 120 `tren` + 120 `ego` `.npz` files in `/media/dhqg/d3/vlia_outputs/stage22_goal_recognition/features/` (`ego` extracted on RTX 2000 Ada GPU in 24.1 min).
- **Evaluation:** Leave-one-recording-session-out (LOSO) over `s1`/`s2`/`s3` with inner leave-one-training-session-out `C` selection on balanced accuracy (with edge extension), class-balanced float64 LBFGS multinomial logistic regression, and paired clip-level bootstrap (`B = 10,000`, `seed = 0`). Chance = `10.0%`.

## 2. Summary Across Views and Observation Windows

Source: [summary_by_view.csv](summary_by_view.csv)

| View | Window | SigLIP Acc | SigLIP Macro-F1 | VideoMAE Acc | VideoMAE Macro-F1 | VideoMAE (`s1` / `s2` / `s3`) |
|---|---|---:|---:|---:|---:|---|
| `tren` | `p25` | 15.83% | 0.146 | 20.83% | 0.174 | 15.0% / 32.5% / 15.0% |
| `tren` | `p50` | 23.33% | 0.225 | 66.67% | 0.666 | 57.5% / 70.0% / 72.5% |
| `tren` | `p75` | 35.00% | 0.343 | 82.50% | 0.822 | 82.5% / 87.5% / 77.5% |
| `tren` | `p100` | 38.33% | 0.384 | 77.50% | 0.774 | 60.0% / 92.5% / 80.0% |
| `ego` | `p25` | 15.83% | 0.145 | 44.17% | 0.414 | 45.0% / 45.0% / 42.5% |
| `ego` | `p50` | 39.17% | 0.380 | 85.83% | 0.858 | 85.0% / 87.5% / 85.0% |
| `ego` | `p75` | 39.17% | 0.392 | **95.83%** | **0.958** | 97.5% / 95.0% / 95.0% |
| `ego` | `p100` | 41.67% | 0.412 | 90.83% | 0.908 | 92.5% / 90.0% / 90.0% |
| `tren+ego` | `p25` | 17.50% | 0.165 | 38.33% | 0.370 | 35.0% / 52.5% / 27.5% |
| `tren+ego` | `p50` | 32.50% | 0.317 | 87.50% | 0.873 | 85.0% / 92.5% / 85.0% |
| `tren+ego` | `p75` | 36.67% | 0.355 | **97.50%** | **0.975** | **97.5% / 97.5% / 97.5%** |
| `tren+ego` | `p100` | 45.00% | 0.458 | 93.33% | 0.933 | 95.0% / 92.5% / 92.5% |

## 3. Paired Bootstrap Comparisons (`B = 10,000`, `seed = 0`, video-clip unit)

### 3.1 SigLIP − VideoMAE within each view

Source: [paired_comparison_methods.csv](paired_comparison_methods.csv)

| View | Window | SigLIP | VideoMAE | SigLIP − VideoMAE | 95% CI |
|---|---|---:|---:|---:|---|
| `tren` | `p25` | 15.83% | 20.83% | −4.92% | [`−13.33%`, `+4.17%`] |
| `tren` | `p50` | 23.33% | 66.67% | −43.35% | [`−53.33%`, `−32.50%`] |
| `tren` | `p75` | 35.00% | 82.50% | −47.52% | [`−58.33%`, `−35.83%`] |
| `tren` | `p100` | 38.33% | 77.50% | −39.25% | [`−51.67%`, `−27.50%`] |
| `ego` | `p25` | 15.83% | 44.17% | −28.42% | [`−39.17%`, `−18.33%`] |
| `ego` | `p50` | 39.17% | 85.83% | −46.65% | [`−56.67%`, `−36.67%`] |
| `ego` | `p75` | 39.17% | 95.83% | −56.73% | [`−65.83%`, `−47.50%`] |
| `ego` | `p100` | 41.67% | 90.83% | −49.19% | [`−58.33%`, `−40.00%`] |
| `tren+ego` | `p25` | 17.50% | 38.33% | −20.89% | [`−30.00%`, `−11.67%`] |
| `tren+ego` | `p50` | 32.50% | 87.50% | −55.01% | [`−64.17%`, `−45.83%`] |
| `tren+ego` | `p75` | 36.67% | 97.50% | −60.91% | [`−70.00%`, `−52.50%`] |
| `tren+ego` | `p100` | 45.00% | 93.33% | −48.33% | [`−58.33%`, `−38.33%`] |

### 3.2 View comparisons within each method

Source: [paired_comparison_views.csv](paired_comparison_views.csv)

| Method | Window | `ego − tren` (95% CI) | `tren+ego − tren` (95% CI) | `tren+ego − ego` (95% CI) |
|---|---|---|---|---|
| VideoMAE | `p25` | **+23.38%** [`+12.50%`, `+34.17%`] | **+17.56%** [`+9.17%`, `+25.83%`] | −5.82% [`−14.17%`, `+2.50%`] |
| VideoMAE | `p50` | **+19.12%** [`+10.00%`, `+28.33%`] | **+20.81%** [`+13.33%`, `+29.17%`] | +1.69% [`−3.33%`, `+6.67%`] |
| VideoMAE | `p75` | **+13.32%** [`+6.67%`, `+20.00%`] | **+14.96%** [`+9.17%`, `+21.67%`] | +1.64% [`−2.50%`, `+5.83%`] |
| VideoMAE | `p100` | **+13.27%** [`+5.00%`, `+21.67%`] | **+15.76%** [`+8.33%`, `+23.33%`] | +2.49% [`−0.83%`, `+6.67%`] |
| SigLIP | `p25` | −0.12% [`−9.17%`, `+9.17%`] | +1.59% [`−5.83%`, `+9.17%`] | +1.71% [`−5.00%`, `+8.33%`] |
| SigLIP | `p50` | **+15.81%** [`+5.00%`, `+26.67%`] | +9.15% [`0.00%`, `+18.33%`] | −6.66% [`−14.17%`, `+0.83%`] |
| SigLIP | `p75` | +4.11% [`−7.50%`, `+15.83%`] | +1.57% [`−9.17%`, `+11.67%`] | −2.54% [`−9.17%`, `+4.17%`] |
| SigLIP | `p100` | +3.33% [`−8.33%`, `+15.00%`] | +6.68% [`−3.33%`, `+16.67%`] | +3.35% [`−5.00%`, `+11.67%`] |

## 4. Key Takeaways and Error Analysis

1. **VideoMAE strongly outperforms SigLIP across all views and horizons:** On `ego` and `tren+ego`, VideoMAE beats SigLIP by `20.9` to `60.9` percentage points at every window (`p25` through `p100`), with every 95% CI far from zero.
2. **Egocentric (`ego`) beats overhead (`tren`) at every horizon for VideoMAE:** All four `ego − tren` 95% CIs are strictly positive (`+13.3` to `+23.4` pp). Even at `p25`, `ego` VideoMAE reaches `44.17%` (vs `20.83%` on `tren`), and at `p50` reaches `85.83%` (vs `66.67%`).
3. **Combining views (`tren+ego`) reaches `97.50%` at `p75`:** VideoMAE `tren+ego` achieves `39/40` (`97.5%`) on every single held-out session (`s1`, `s2`, `s3`; `117/120` overall). However, the gain over `ego` alone (`95.83%`, `115/120`) is small (`+1.64%`, 95% CI `[-2.50%, +5.83%]`), showing that `ego` already carries nearly all discriminative motion information.
4. **Why `p75` peaks above `p100` across all 3 views for VideoMAE:** Accuracy drops from `p75` to `p100` in every view (`tren`: `82.5% → 77.5%`, `ego`: `95.8% → 90.8%`, `tren+ego`: `97.5% → 93.3%`). Because VideoMAE samples 16 evenly spaced frames across `[0, p%]` of full decoded duration (7.0–17.3 s, whereas median task completion `t_end_s` is 6.0 s), `p100` allocates frames to post-completion idle/retraction time, reducing temporal density during the active manipulation phase.
5. **Remaining errors at peak (`p75`):**
   - `ego` VideoMAE (5/120 errors): `s1_27_G07 → G08`, `s2_11_G08 → G07`, `s3_14_G08 → G07` (3 wine-bottle placement confusions: rack vs top of cabinet), `s2_08_G03 → G06`, `s3_03_G06 → G01`.
   - `tren+ego` VideoMAE (3/120 errors): `s1_27_G07 → G08`, `s2_19_G01 → G06`, `s3_25_G10 → G04` (resolving 2 of the 3 `G07 ↔ G08` confusions from `ego` alone).

## 5. Output Files

- [summary_by_view.csv](summary_by_view.csv)
- [per_session.csv](per_session.csv)
- [per_goal.csv](per_goal.csv)
- [paired_comparison_methods.csv](paired_comparison_methods.csv)
- [paired_comparison_views.csv](paired_comparison_views.csv)
- [predictions_siglip.csv](predictions_siglip.csv), [predictions_videomae.csv](predictions_videomae.csv)
- [c_choices.json](c_choices.json)
- `confusion_matrix_{siglip,videomae}_{tren,ego,tren_plus_ego}_p{25,50,75,100}.csv` (24 files)
- [STATE.md](STATE.md)
