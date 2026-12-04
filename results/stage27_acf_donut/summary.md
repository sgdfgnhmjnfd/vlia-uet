# Stage 27: Adaptive Causal Fusion (ACF) on HABIT S7414 donut (exploratory)

PREREG sha256 `ce496c221d3db911a97901e4601be993cc294344a7d301514b4506b61b7323bd`. 277 gold episodes, K = 4 (chance 25%), leave-one-block-out (5 blocks), balanced accuracy %, 95% CI = block-stratified bootstrap (B 10,000, seed 0, same indices for all rows). Single / cat / late rows use the one window ending at the point; ACF uses every token ending at or before it. Epochs 150.

| row | end-2s | end-1s | end |
|---|---:|---:|---:|
| videomae_robot | 23.8 (19–29) | 66.7 (62–71) | 80.9 (77–85) |
| videomae_head | 42.8 (37–48) | 73.3 (69–77) | 74.5 (70–78) |
| siglip_robot | 23.1 (19–28) | 26.3 (22–31) | 32.5 (28–37) |
| siglip_head | 31.8 (27–37) | 47.0 (42–52) | 67.9 (63–72) |
| cat_robot | 23.6 (19–29) | 58.6 (54–63) | 67.3 (62–72) |
| cat_all | 29.2 (24–34) | 69.4 (65–73) | 78.2 (75–82) |
| late_all | 31.9 (27–37) | 69.1 (65–73) | 82.4 (79–86) |
| ACF-robot | 25.9 (21–31) | 31.2 (26–37) | 30.5 (25–36) |
| ACF-both | 34.6 (29–40) | 44.8 (39–50) | 49.2 (44–55) |

Gates and tests (end-1s):

- **G0** (16 single cells vs Stage 22, ±0.15 pp): max |diff| 0.000 pp → PASS
- **H-ACF1** ACF-both − videomae_head: -28.5 pp, 97.5% CI -35.9 … -21.0 → FAIL
- **H-ACF2** ACF-both − cat_all: -24.6 pp, 97.5% CI -31.1 … -18.2 → FAIL
- **NC** permuted labels within block (chosen configs): 26.1% → ok (< 40%)
- Descriptive: ACF-robot - videomae_robot: -35.4 pp (95% CI -41.6 … -29.0); ACF-robot - cat_robot: -27.4 pp (95% CI -33.6 … -21.2)

Chosen config per outer block:

| block | ACF-both | ACF-robot |
|---|---|---|
| 260414/1082/01 | T-recent/G-adapt | T-recent/G-adapt |
| 260416/1014/01 | T-recent/G-adapt | T-recent/G-adapt |
| 260416/1014/02 | T-mean/G-adapt | T-recent/G-adapt |
| 260416/1014/03 | T-recent/G-adapt | T-recent/G-adapt |
| 260417/1014/01 | T-recent/G-adapt | T-mean/G-const |

Mean gate g (weight on the SigLIP / object branch; 1 − g on VideoMAE / motion):

| variant | end-2s | end-1s | end |
|---|---:|---:|---:|
| ACF-both | 0.704 | 0.677 | 0.663 |
| ACF-robot | 0.699 | 0.646 | 0.629 |

Per block, end-1s:

| row | 260414/1082/01 (n 86) | 260416/1014/01 (n 39) | 260416/1014/02 (n 62) | 260416/1014/03 (n 44) | 260417/1014/01 (n 46) |
|---|---:|---:|---:|---:|---:|
| videomae_robot | 17.1 | 86.2 | 90.4 | 94.7 | 92.1 |
| videomae_head | 27.7 | 71.2 | 90.7 | 100.0 | 87.2 |
| siglip_robot | 25.3 | 26.9 | 38.3 | 28.3 | 24.3 |
| siglip_head | 25.4 | 37.8 | 61.3 | 70.5 | 58.0 |
| cat_robot | 25.2 | 50.7 | 80.2 | 83.5 | 92.1 |
| cat_all | 20.8 | 79.8 | 92.0 | 93.5 | 95.8 |
| late_all | 24.3 | 74.0 | 95.4 | 97.2 | 86.9 |
| ACF-robot | 22.1 | 31.8 | 45.4 | 42.4 | 29.1 |
| ACF-both | 22.2 | 51.2 | 56.0 | 64.5 | 58.4 |

Wording: "nhận ra bánh được chọn từ cử chỉ chỉ tay (gần xong)", never "đoán trước". Exploratory; a FAIL is a result.
