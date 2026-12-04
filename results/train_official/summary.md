# train_official: recipe R* (VLM frozen), 25k, LIBERO-10, 300 units

PREREG sha256 `895ec17b9ddcb11612874e5835bd7f2a6cde3b15e33efa5b00756602623e0a4f` (commit bdb9947). Units: task t × init state e (e < 30), seed 1000 + e, 520 steps, same harness for every row. Rows 1–8 = Step 4 order at the 25k milestone; other rows are earlier runs on the same units (not rerun).

| row | success | rate | Wilson 95% |
|---|---:|---:|---|
| baseline correct | 119/300 | 39.7% | 34.3–45.3 |
| VLIA I-only | 97/300 | 32.3% | 27.3–37.8 |
| VLIA I-wrong | 0/300 | 0.0% | 0.0–1.3 |
| baseline empty | 0/300 | 0.0% | 0.0–1.3 |
| VLIA I-para | 85/300 | 28.3% | 23.5–33.7 |
| VLIA I-goal | 76/300 | 25.3% | 20.7–30.5 |
| baseline L-para | 13/300 | 4.3% | 2.5–7.3 |
| baseline L-goal | 17/300 | 5.7% | 3.6–8.9 |
| official checkpoint lerobot/smolvla_libero (correct) | 145/300 | 48.3% | 42.7–54.0 |
| old recipe baseline 25k correct | 55/300 | 18.3% | 14.4–23.1 |
| old recipe VLIA 25k I-only | 52/300 | 17.3% | 13.5–22.0 |
| old recipe VLIA 100k I-only | 71/300 | 23.7% | 19.2–28.8 |

Paired comparisons (same 300 units; bootstrap B 10,000 seed 0; exact McNemar):

| rule | A − B | diff (pp) | 95% CI | A-only / B-only | McNemar p | verdict |
|---|---|---:|---|---:|---:|---|
| N1 | VLIA I-only − VLIA I-wrong | +32.3 | +27.0 … +37.7 | 97 / 0 | 1.26e-29 | PASS |
| N2 | baseline correct − old recipe baseline 25k correct | +21.3 | +15.3 … +27.3 | 82 / 18 | 6.15e-11 | PASS |
| N3 | VLIA I-only − baseline correct | -7.3 | -13.0 … -1.7 | 26 / 48 | 0.0141 | B higher |
| N3 | VLIA I-para − baseline L-para | +24.0 | +18.7 … +29.3 | 77 / 5 | 1.2e-17 | A higher |
| N3 | VLIA I-goal − baseline L-goal | +19.7 | +14.0 … +25.3 | 74 / 15 | 1.53e-10 | A higher |
| N3 | VLIA I-only − baseline empty | +32.3 | +27.0 … +37.7 | 97 / 0 | 1.26e-29 | A higher |
| N3 | VLIA I-only − old recipe VLIA 25k I-only | +15.0 | +9.3 … +20.7 | 65 / 20 | 1.03e-06 | A higher |
| N3 | VLIA I-only − old recipe VLIA 100k I-only | +8.7 | +2.3 … +15.0 | 60 / 34 | 0.00955 | A higher |
| N3 | baseline correct − official checkpoint lerobot/smolvla_libero (correct) | -8.7 | -15.7 … -1.7 | 47 / 73 | 0.0221 | B higher |
| N3 | VLIA I-only − official checkpoint lerobot/smolvla_libero (correct) | -16.0 | -22.7 … -9.3 | 35 / 83 | 1.16e-05 | B higher |

Per task (successes of 30):

| row | t0 | t1 | t2 | t3 | t4 | t5 | t6 | t7 | t8 | t9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline correct | 4 | 8 | 20 | 26 | 6 | 23 | 10 | 3 | 12 | 7 |
| VLIA I-only | 2 | 1 | 18 | 25 | 6 | 24 | 7 | 0 | 11 | 3 |
| VLIA I-wrong | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| baseline empty | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| VLIA I-para | 3 | 2 | 2 | 19 | 5 | 21 | 14 | 1 | 16 | 2 |
| VLIA I-goal | 5 | 1 | 0 | 21 | 6 | 17 | 12 | 3 | 9 | 2 |
| baseline L-para | 0 | 1 | 0 | 3 | 1 | 1 | 2 | 1 | 3 | 1 |
| baseline L-goal | 0 | 9 | 1 | 0 | 3 | 0 | 0 | 0 | 0 | 4 |
| official checkpoint lerobot/smolvla_libero (correct) | 7 | 14 | 23 | 22 | 9 | 21 | 10 | 9 | 13 | 17 |
| old recipe baseline 25k correct | 0 | 1 | 13 | 21 | 1 | 9 | 5 | 0 | 1 | 4 |
| old recipe VLIA 25k I-only | 0 | 0 | 7 | 18 | 0 | 18 | 1 | 0 | 0 | 8 |
| old recipe VLIA 100k I-only | 0 | 0 | 12 | 19 | 3 | 13 | 3 | 1 | 4 | 16 |

Loss (mean of the last 100 steps):

| step | 2500 | 5000 | 7500 | 10000 | 12500 | 15000 | 17500 | 20000 | 22500 | 25000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| vlia | 0.517 | 0.461 | 0.428 | 0.391 | 0.372 | 0.364 | 0.340 | 0.337 | 0.336 | 0.336 |
| baseline | 0.510 | 0.458 | 0.426 | 0.394 | 0.376 | 0.368 | 0.347 | 0.344 | 0.343 | 0.345 |
