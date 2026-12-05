# cfg_official_300: C, F, F-ask and G on the official-recipe VLIA 25k

PREREG sha256 `d4798b2d7d908a1a6cef2544185bad6a6270515e10bf8f8330959fc29608e278`. 299 units (unit 8,29 has no demo). Descriptive; no pass/fail rule. Ties: |difference| < 5 points.

Gates: C 299/299 equal to bosung (298 correct). F tokens/asks/correct equal to Stage 12 (τ 0.010561, 51 asks, 209 correct). G regeneration check 20/20 byte-equal; G sentences scored correct 92/299.

| Row | Success /299 | % [Wilson 95%] | Old 25k | Δ old |
|---|---|---|---|---|
| E2E-sup-p25-CL-official | 97 | 32.4 [27.4, 37.9] | 51 | 46 |
| E2E-F-official | 72 | 24.1 [19.6, 29.2] | 35 | 37 |
| E2E-F-ask-official | 93 | 31.1 [26.1, 36.6] | 50 | 43 |
| E2E-G-official | 9 | 3.0 [1.6, 5.6] | 3 | 6 |
| I-only-official | 97 | 32.4 [27.4, 37.9] |  |  |
| I-wrong-official | 0 | 0.0 [0.0, 1.3] |  |  |
| correct-official (baseline) | 118 | 39.5 [34.1, 45.1] |  |  |

Paired differences (bootstrap 95%, exact McNemar; b = only the row succeeds, c = only the reference):

| Row | vs | Δ pp [95%] | b / c | p | tie |
|---|---|---|---|---|---|
| C | I-only | +0.0 [-1.7, 1.7] | 3 / 3 | 1.0 | yes |
| C | I-wrong | +32.4 [27.1, 37.8] | 97 / 0 | 1.26e-29 | no |
| C | correct | -7.0 [-12.7, -1.3] | 27 / 48 | 0.0203 | no |
| F | I-only | -8.4 [-12.0, -5.0] | 3 / 28 | 4.65e-06 | no |
| F | I-wrong | +24.1 [19.4, 29.1] | 72 / 0 | 4.24e-22 | no |
| F | correct | -15.4 [-21.4, -9.4] | 22 / 68 | 1.25e-06 | no |
| F-ask | I-only | -1.3 [-3.3, 0.7] | 3 / 7 | 0.344 | yes |
| F-ask | I-wrong | +31.1 [25.8, 36.5] | 93 / 0 | 2.02e-28 | no |
| F-ask | correct | -8.4 [-14.0, -2.7] | 24 / 49 | 0.00463 | no |
| G | I-only | -29.4 [-35.1, -24.1] | 4 / 92 | 8.76e-23 | no |
| G | I-wrong | +3.0 [1.3, 5.0] | 9 / 0 | 0.00391 | yes |
| G | correct | -36.5 [-42.1, -30.8] | 4 / 113 | 9.25e-29 | no |

Success by whether the route picked the right task:

- C: right task 97/298, wrong task 0/1
- F: right task 72/209, wrong task 0/90
- G: right task 4/92, wrong task 5/207

C vs I-only 2×2: both succeed 94, only C 3, only I-only 3, neither 199.

Per task: `per_task.csv`. Interruptions: `DEVIATIONS.md`.

Limitation (fixed in the PREREG): the input demo videos are episodes R* was trained on; only C/F/G read them.
