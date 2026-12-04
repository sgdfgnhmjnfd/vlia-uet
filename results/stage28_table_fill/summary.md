# Stage 28: Exploratory Table Completion for PreludeVLA Table II (`tab:readers`)

- **Type:** Exploratory table completion (PREREG sha256 `8071d6b29f054195c1df605dd8b6b4152567765072ff843a85b5e889ae76c6a6`)
- **Compute:** CPU only, 4 threads, existing feature caches only, runtime 31.71 min
- **Bootstrap:** B = 10,000, seed = 0, paired indices within each benchmark
- **G0 Gate (43 reference cells across LIBERO-Goal, Own tables, HABIT donut; tol ≤ 0.15 pp):** max |diff| = 0.0000 pp → **PASS**
- **NC Gate (LIBERO-Goal `ACF-stack` at p50, 20 outer-fold train-label permutations; chance 10.0%):** ego = 10.92% ± 3.46% (rep0 11.7%) → **PASS (near 10% chance)**; tren/exo = 9.83% ± 1.48% (rep0 9.2%) → **PASS (near 10% chance)**

## 1. LIBERO-Goal (Stage 21A, 120 clips, LOSO 3 sessions, accuracy %, chance 10.0%)

| Reader | Ego p25 | Ego p50 | Tren/Exo p25 | Tren/Exo p50 |
|---|---:|---:|---:|---:|
| siglip | 28.3 (20–37) | 33.3 (25–42) | 17.5 (11–24) | 21.7 (14–29) |
| videomae | 50.8 (42–59) | 65.8 (57–74) | 29.2 (21–38) | 41.7 (32–51) |
| cat | 46.7 (38–55) | 58.3 (50–67) | 20.8 (13–28) | 30.0 (22–38) |
| late_fusion | 43.3 (34–52) | 58.3 (49–67) | 27.5 (19–36) | 40.0 (32–48) |
| ACF-stack | 53.3 (44–62) | 68.3 (60–77) | 22.5 (15–30) | 38.3 (30–47) |
| ACF-stack-adapt | 55.8 (47–64) | 64.2 (56–72) | 19.2 (12–27) | 33.3 (25–42) |
| ACF-e2e | 54.2 (45–63) | 70.0 (62–78) | 26.7 (19–35) | 37.5 (29–46) |

Mean SigLIP gate weight `g` (1 − g on VideoMAE): ego ACF-stack p25=0.229, ego ACF-e2e p25=0.094, ego ACF-stack p50=0.149, ego ACF-e2e p50=0.040, tren ACF-stack p25=0.549, tren ACF-e2e p25=0.165, tren ACF-stack p50=0.413, tren ACF-e2e p50=0.020

## 2. Own tables (Stage 19 / Stage 27b, 81 clips, LOPO, accuracy %, chance 44.4%)

| Reader | p25 | p50 |
|---|---:|---:|
| videomae | 79.0 (72–86) | 75.3 (68–83) |
| siglip | 69.1 (59–79) | 77.8 (69–85) |
| cat_all | 77.8 (70–85) | 76.5 (69–84) |
| late_all | 80.2 (73–88) | 79.0 (72–86) |
| ACF-stack | 71.6 (63–80) | 74.1 (65–83) |
| ACF-e2e | 65.4 (56–75) | 71.6 (62–80) |

Mean SigLIP gate weight `g` on Own tables: ACF-stack p25=0.332, ACF-stack p50=0.439, ACF-e2e p25=0.160, ACF-e2e p50=0.251

## 3. HABIT donut (Stage 22 / Stage 27b, 277 episodes, LOBO 5 blocks, balanced accuracy %, chance 25.0%)

*(Wording: nhận ra bánh được chọn từ cử chỉ chỉ tay (gần xong), never đoán trước.)*

| Reader | end-2s | end-1s | end |
|---|---:|---:|---:|
| videomae_robot | 23.8 (19–29) | 66.7 (62–71) | 80.9 (77–85) |
| videomae_head | 42.8 (37–48) | 73.3 (69–77) | 74.5 (70–78) |
| siglip_robot | 23.1 (19–28) | 26.3 (22–31) | 32.5 (28–37) |
| siglip_head | 31.8 (27–37) | 47.0 (42–52) | 67.9 (63–72) |
| cat_robot | 23.6 (19–29) | 58.6 (54–63) | 67.3 (62–72) |
| cat_all | 29.2 (24–34) | 69.4 (65–73) | 78.2 (75–82) |
| late_all | 31.9 (27–37) | 69.1 (65–73) | 82.4 (79–86) |
| late_robot | 21.5 (17–26) | 56.0 (51–61) | 51.6 (47–57) |

## 4. Paired Bootstrap Differences (95% CI, B = 10,000, seed 0)

| Benchmark | View | Point | Method | Baseline | Method % | Base % | Δ (pp) | 95% CI (pp) |
|---|---|---|---|---|---:|---:|---:|---:|
| libero_goal | ego | p25 | late_fusion | videomae | 43.3 | 50.8 | -7.5 | [-14.2, -0.8] |
| libero_goal | ego | p25 | late_fusion | cat | 43.3 | 46.7 | -3.3 | [-10.0, +3.3] |
| libero_goal | ego | p25 | ACF-stack | videomae | 53.3 | 50.8 | +2.5 | [-2.5, +8.3] |
| libero_goal | ego | p25 | ACF-stack | cat | 53.3 | 46.7 | +6.7 | [-1.7, +15.0] |
| libero_goal | ego | p25 | ACF-stack-adapt | videomae | 55.8 | 50.8 | +5.0 | [-0.8, +10.8] |
| libero_goal | ego | p25 | ACF-stack-adapt | cat | 55.8 | 46.7 | +9.2 | [+0.8, +17.5] |
| libero_goal | ego | p25 | ACF-e2e | videomae | 54.2 | 50.8 | +3.3 | [-5.8, +12.5] |
| libero_goal | ego | p25 | ACF-e2e | cat | 54.2 | 46.7 | +7.5 | [-2.5, +17.5] |
| libero_goal | ego | p50 | late_fusion | videomae | 58.3 | 65.8 | -7.5 | [-15.0, +0.0] |
| libero_goal | ego | p50 | late_fusion | cat | 58.3 | 58.3 | +0.0 | [-6.7, +6.7] |
| libero_goal | ego | p50 | ACF-stack | videomae | 68.3 | 65.8 | +2.5 | [-4.2, +10.0] |
| libero_goal | ego | p50 | ACF-stack | cat | 68.3 | 58.3 | +10.0 | [+1.7, +18.3] |
| libero_goal | ego | p50 | ACF-stack-adapt | videomae | 64.2 | 65.8 | -1.7 | [-10.0, +6.7] |
| libero_goal | ego | p50 | ACF-stack-adapt | cat | 64.2 | 58.3 | +5.8 | [-1.7, +13.3] |
| libero_goal | ego | p50 | ACF-e2e | videomae | 70.0 | 65.8 | +4.2 | [-4.2, +12.5] |
| libero_goal | ego | p50 | ACF-e2e | cat | 70.0 | 58.3 | +11.7 | [+2.5, +20.8] |
| libero_goal | tren | p25 | late_fusion | videomae | 27.5 | 29.2 | -1.7 | [-6.7, +3.3] |
| libero_goal | tren | p25 | late_fusion | cat | 27.5 | 20.8 | +6.7 | [+0.8, +12.5] |
| libero_goal | tren | p25 | ACF-stack | videomae | 22.5 | 29.2 | -6.7 | [-13.3, -0.8] |
| libero_goal | tren | p25 | ACF-stack | cat | 22.5 | 20.8 | +1.7 | [-4.2, +7.5] |
| libero_goal | tren | p25 | ACF-stack-adapt | videomae | 19.2 | 29.2 | -10.0 | [-17.5, -2.5] |
| libero_goal | tren | p25 | ACF-stack-adapt | cat | 19.2 | 20.8 | -1.7 | [-8.3, +5.0] |
| libero_goal | tren | p25 | ACF-e2e | videomae | 26.7 | 29.2 | -2.5 | [-10.0, +5.0] |
| libero_goal | tren | p25 | ACF-e2e | cat | 26.7 | 20.8 | +5.8 | [-1.7, +14.2] |
| libero_goal | tren | p50 | late_fusion | videomae | 40.0 | 41.7 | -1.7 | [-8.3, +5.0] |
| libero_goal | tren | p50 | late_fusion | cat | 40.0 | 30.0 | +10.0 | [+2.5, +18.3] |
| libero_goal | tren | p50 | ACF-stack | videomae | 38.3 | 41.7 | -3.3 | [-10.0, +3.3] |
| libero_goal | tren | p50 | ACF-stack | cat | 38.3 | 30.0 | +8.3 | [+0.8, +16.7] |
| libero_goal | tren | p50 | ACF-stack-adapt | videomae | 33.3 | 41.7 | -8.3 | [-17.5, +0.8] |
| libero_goal | tren | p50 | ACF-stack-adapt | cat | 33.3 | 30.0 | +3.3 | [-6.7, +13.3] |
| libero_goal | tren | p50 | ACF-e2e | videomae | 37.5 | 41.7 | -4.2 | [-14.2, +5.8] |
| libero_goal | tren | p50 | ACF-e2e | cat | 37.5 | 30.0 | +7.5 | [-1.7, +16.7] |
| own_tables | ego | p25 | ACF-e2e | videomae | 65.4 | 79.0 | -13.6 | [-24.7, -2.5] |
| own_tables | ego | p25 | ACF-e2e | cat_all | 65.4 | 77.8 | -12.3 | [-23.5, -1.2] |
| own_tables | ego | p50 | ACF-e2e | videomae | 71.6 | 75.3 | -3.7 | [-13.6, +6.2] |
| own_tables | ego | p50 | ACF-e2e | cat_all | 71.6 | 76.5 | -4.9 | [-13.6, +3.7] |
| habit_donut | robot | end-2s | late_robot | videomae_robot | 21.5 | 23.8 | -2.3 | [-6.2, +1.6] |
| habit_donut | robot | end-2s | late_robot | cat_robot | 21.5 | 23.6 | -2.2 | [-7.0, +2.7] |
| habit_donut | robot | end-2s | late_robot | cat_all | 21.5 | 29.2 | -7.7 | [-14.0, -1.6] |
| habit_donut | robot | end-1s | late_robot | videomae_robot | 56.0 | 66.7 | -10.7 | [-15.6, -5.9] |
| habit_donut | robot | end-1s | late_robot | cat_robot | 56.0 | 58.6 | -2.7 | [-7.3, +1.8] |
| habit_donut | robot | end-1s | late_robot | cat_all | 56.0 | 69.4 | -13.4 | [-18.7, -8.1] |
| habit_donut | robot | end | late_robot | videomae_robot | 51.6 | 80.9 | -29.3 | [-35.8, -22.5] |
| habit_donut | robot | end | late_robot | cat_robot | 51.6 | 67.3 | -15.6 | [-21.4, -9.7] |
| habit_donut | robot | end | late_robot | cat_all | 51.6 | 78.2 | -26.6 | [-32.1, -21.3] |
