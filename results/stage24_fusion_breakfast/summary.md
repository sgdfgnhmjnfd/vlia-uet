# Stage 24 part 2 (exploratory): SigLIP + I3D fusion, Breakfast Part A (S+M), 492 videos

Balanced accuracy, chance 0.10, 4 official splits pooled, 95% CI person bootstrap 10,000. PREREG sha256 34d8676ccbf6da73033c95dcb3ee876a49b3cd8398a76e77f0b00350dc26978f.

| row | p10 | p25 | p50 | p100 |
|---|---|---|---|---|
| siglip S+M | 0.315 [0.28, 0.36] | 0.409 [0.37, 0.45] | 0.472 [0.43, 0.52] | 0.469 [0.42, 0.51] |
| i3d S+M | 0.158 [0.13, 0.19] | 0.258 [0.22, 0.30] | 0.337 [0.30, 0.38] | 0.371 [0.33, 0.41] |
| cat S+M | 0.266 [0.23, 0.31] | 0.374 [0.33, 0.42] | 0.454 [0.41, 0.50] | 0.482 [0.44, 0.53] |

- G0 reproduce Stage 23b S+M (±0.002): PASS
- HB-F cat − siglip @p25: -0.035 [-0.084, +0.014] → FAIL

