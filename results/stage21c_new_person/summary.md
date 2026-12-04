# Stage 21C: goal recognition on a different person (p4)

PREREG_21C sha256 `c922d68b…735b` (commit 2b715b1). Train s1–s3 (Trang, 120 clips), test s4 (p4, 40 clips) once. Ten-goal accuracy, chance 10%. Bootstrap over the 40 s4 clips, B 10,000, seed 0.

## Decisions

- **R0-p4** cat/tren/S = 7.5% (95% CI 0.0–15.0), limit ≤ 20%: **PASS**.
- **P1** cat/tren/p50: S 7.5% → S+M 35.0%, diff +27.5 pp, 97.5% CI [+14.7, +41.7]: **PASS**.
- **P2** videomae/ego/p50: S 5.0% → S+M 35.0%, diff +30.0 pp, 97.5% CI [+11.8, +50.0]: **PASS**.

## Accuracy on s4 (%), S+M per window; column S = scene only

| reader | view | S | Pre | On+0.5 | On+1 | On+2 | p25 | p50 | p75 | p100 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| siglip | tren | 7.5 | 2.5 | 5.0 | 10.0 | 10.0 | 7.5 | 7.5 | 15.0 | 25.0 |
| siglip | ego | 12.5 | 20.0 | 20.0 | 22.5 | 27.5 | 22.5 | 27.5 | 32.5 | 32.5 |
| siglip | tren+ego | 10.0 | 5.0 | 15.0 | 17.5 | 25.0 | 20.0 | 17.5 | 20.0 | 27.5 |
| videomae | tren | 10.0 | 20.0 | 27.5 | 32.5 | 37.5 | 27.5 | 35.0 | 50.0 | 47.5 |
| videomae | ego | 5.0 | 20.0 | 15.0 | 27.5 | 45.0 | 25.0 | 35.0 | 57.5 | 60.0 |
| videomae | tren+ego | 7.5 | 20.0 | 27.5 | 30.0 | 67.5 | 42.5 | 52.5 | 72.5 | 72.5 |
| cat | tren | 7.5 | 12.5 | 12.5 | 17.5 | 30.0 | 25.0 | 35.0 | 37.5 | 50.0 |
| cat | ego | 5.0 | 20.0 | 17.5 | 25.0 | 37.5 | 30.0 | 35.0 | 50.0 | 57.5 |
| cat | tren+ego | 2.5 | 20.0 | 25.0 | 32.5 | 52.5 | 37.5 | 47.5 | 60.0 | 70.0 |

## Drop from 21A LOSO (Trang) to s4, p50 S+M and S (pp)

| reader | view | S: LOSO → s4 | p50: LOSO → s4 | drop p50 |
|---|---|---|---|---:|
| siglip | tren | 12.5 → 7.5 | 21.7 → 7.5 | +14.2 |
| siglip | ego | 13.3 → 12.5 | 33.3 → 27.5 | +5.8 |
| siglip | tren+ego | 15.0 → 10.0 | 32.5 → 17.5 | +15.0 |
| videomae | tren | 14.2 → 10.0 | 41.7 → 35.0 | +6.7 |
| videomae | ego | 8.3 → 5.0 | 65.8 → 35.0 | +30.8 |
| videomae | tren+ego | 11.7 → 7.5 | 57.5 → 52.5 | +5.0 |
| cat | tren | 10.0 → 7.5 | 30.0 → 35.0 | -5.0 |
| cat | ego | 14.2 → 5.0 | 58.3 → 35.0 | +23.3 |
| cat | tren+ego | 12.5 → 2.5 | 46.7 → 47.5 | -0.8 |

## Batch 1 (s4_01–24: G01 G02 G04 G05 G06 G07) vs batch 2 (s4_25–40: G08 G09 G10 G03)

Batches differ in goals as well as camera, so this is not a camera-only comparison.

| reader | view | window | batch 1 | batch 2 |
|---|---|---|---:|---:|
| cat | tren | S | 0.0 | 18.8 |
| cat | tren | p50 | 16.7 | 62.5 |
| videomae | ego | S | 4.2 | 6.2 |
| videomae | ego | p50 | 33.3 | 37.5 |
| cat | ego | S | 8.3 | 0.0 |
| cat | ego | p50 | 25.0 | 50.0 |
| cat | tren+ego | S | 0.0 | 6.2 |
| cat | tren+ego | p50 | 41.7 | 56.2 |

## Label shuffle (training labels permuted, C reselected, 20 reps)

- cat/tren/p50: mean 8.4%, max 17.5%; real 35.0%.
- videomae/ego/p50: mean 11.0%, max 20.0%; real 35.0%.

## Six-group accuracy (chance 16.7%)

| reader | view | S | p50 |
|---|---|---:|---:|
| cat | tren | 30.0 | 52.5 |
| videomae | ego | 17.5 | 57.5 |
| cat | ego | 12.5 | 57.5 |
| cat | tren+ego | 20.0 | 72.5 |

Wording: results hold "trên một người khác (p4)"; gains after t_on mean "nhận ra mục tiêu sau khi thấy một phần hành động". Limitations: s4 goals were recorded in blocks; ego camera changed between batches; reported batch-2 tren lag 0.5–1 s (measured median |lag| 0.30 s). 21A H2 remains FAIL.
