# Stage 23 EXPLORATORY (not pre-registered): causal dilated TCN

TCN: 10 causal dilated layers, 64 ch, on 1-s PCA-256 I3D; multi-task (48 fine labels + dish), 25 epochs, 3 seeds.
Balanced accuracy pooled over 4 splits; 95% CI and paired differences by person bootstrap (10,000, seed 0, same resamples).
Exploratory only: chosen after seeing pre-registered results; do not use as confirmatory evidence.

Per-second fine-label acc on test (48 cls): TCN raw 0.493 (per split 0.503, 0.465, 0.507, 0.498); pre-registered frame classifier raw 0.314.

## Part A (chance 0.10)

| row | p10 | p25 | p50 | p100 |
|---|---|---|---|---|
| T (mean 3 seeds) | 0.307 [0.285, 0.328] | 0.450 [0.426, 0.473] | 0.631 [0.603, 0.658] | 0.702 [0.677, 0.727] |
| T2 (mean 3 seeds) | 0.291 [0.269, 0.311] | 0.440 [0.414, 0.466] | 0.624 [0.596, 0.652] | 0.711 [0.685, 0.738] |
| T2ens | 0.316 [0.291, 0.340] | 0.465 [0.436, 0.494] | 0.643 [0.612, 0.675] | 0.731 [0.704, 0.758] |
| H-pred | 0.258 [0.234, 0.282] | 0.422 [0.389, 0.453] | 0.524 [0.495, 0.554] | 0.567 [0.538, 0.595] |
| H-pred2 | 0.325 [0.299, 0.351] | 0.530 [0.500, 0.558] | 0.667 [0.637, 0.697] | 0.738 [0.716, 0.762] |
| S+M+H-pred | 0.265 [0.244, 0.286] | 0.407 [0.386, 0.428] | 0.555 [0.526, 0.583] | 0.581 [0.552, 0.612] |
| S+M+H-pred2 | 0.293 [0.274, 0.312] | 0.466 [0.445, 0.489] | 0.638 [0.611, 0.665] | 0.704 [0.679, 0.729] |

Paired differences:

- T2ens - T: p10 +0.009 [-0.014, 0.033]; p25 +0.015 [-0.010, 0.038]; p50 +0.012 [-0.016, 0.040]; p100 +0.029 [0.005, 0.053]
- T2 - T: p10 -0.017 [-0.036, 0.003]; p25 -0.010 [-0.031, 0.010]; p50 -0.007 [-0.033, 0.019]; p100 +0.009 [-0.014, 0.032]
- H-pred2 - H-pred: p10 +0.068 [0.044, 0.092]; p25 +0.107 [0.078, 0.136]; p50 +0.143 [0.114, 0.173]; p100 +0.171 [0.145, 0.198]
- S+M+H-pred2 - S+M+H-pred: p10 +0.028 [0.010, 0.046]; p25 +0.059 [0.043, 0.076]; p50 +0.082 [0.063, 0.104]; p100 +0.122 [0.101, 0.145]

## Part B MACRO over 6 actions (chance 0.292)

- SEG: 0.384 [0.359, 0.410]
- HIST-pred: 0.472 [0.446, 0.497]
- HIST-pred2: 0.561 [0.532, 0.588]
- SEG+HIST-pred: 0.406 [0.382, 0.428]
- SEG+HIST-pred2: 0.447 [0.420, 0.472]
- HIST-oracle: 0.676 [0.650, 0.704]
- HIST-pred2 - HIST-pred: +0.089 [0.063, 0.113]
- SEG+HIST-pred2 - SEG+HIST-pred: +0.041 [0.023, 0.058]
- HIST-pred2 - SEG: +0.177 [0.140, 0.213]
