# Stage 27b: ACF fixes on HABIT S7414 donut and own videos (exploratory, one round)

PREREG sha256 `18c48e6e2f8ab2cce9508e1325d5ec46dc5c9faab7972d47e8d0664031448e88`. Bootstrap B 10,000 seed 0, same indices for all rows of a dataset (paired). Tests: Bonferroni over 3, 98.33% CI. Single / cat / late rows use the one token ending at the point; ACF-stack uses every token ending at or before it.

## Gates and tests

- **G0** (23 cells vs Stage 22 / Stage 19, ±0.15 pp): max |diff| 0.000 → PASS
- **H1** donut end-1s, ACF-stack-both − cat_all: -0.0 pp, 98.33% CI -5.4 … +5.4 → FAIL
- **H2** donut end-1s, ACF-stack-both − videomae_head: -4.0 pp, 98.33% CI -10.5 … +2.4 → FAIL
- **H3** own p50, ACF-stack − cat_all: -2.5 pp, 98.33% CI -11.1 … +4.9 → FAIL
- **NC** permuted labels, ACF-stack: donut 26.1% (ok), own 35.8% (ok)

## donut (277 units, metric bal_acc, %; chance 25)

| row | end-2s | end-1s | end |
|---|---:|---:|---:|
| videomae_robot | 23.8 (19–29) | 66.7 (62–71) | 80.9 (77–85) |
| videomae_head | 42.8 (37–48) | 73.3 (69–77) | 74.5 (70–78) |
| siglip_robot | 23.1 (19–28) | 26.3 (22–31) | 32.5 (28–37) |
| siglip_head | 31.8 (27–37) | 47.0 (42–52) | 67.9 (63–72) |
| cat_all | 29.2 (24–34) | 69.4 (65–73) | 78.2 (75–82) |
| late_all | 31.9 (27–37) | 69.1 (65–73) | 82.4 (79–86) |
| ACF-stack-both | 29.2 (24–35) | 69.4 (66–73) | 79.5 (76–82) |
| ACF-stack-robot | 24.9 (20–30) | 50.1 (45–55) | 67.5 (63–72) |
| ACF-stack-both-adapt | 30.8 (25–36) | 69.4 (66–73) | 75.3 (72–79) |
| ACF-stack-robot-adapt | 22.0 (17–27) | 49.7 (44–55) | 68.5 (64–73) |
| ACF-neural-reg | 29.0 (24–34) | 69.8 (65–74) | 75.9 (72–80) |

Mean gate g of ACF-stack-both (weight on SigLIP / object branch), by point: end-2s 0.489, end-1s 0.123, end 0.069

Descriptive (point 2, 95% CI): ACF-stack-robot − cat_all: -19.3 (-25.7 … -13.1); ACF-stack-both-adapt − cat_all: -0.0 (-4.6 … +4.4); ACF-stack-robot-adapt − cat_all: -19.7 (-26.1 … -13.4); ACF-neural-reg − cat_all: +0.4 (-4.4 … +5.1)

Per block, end-1s:

| row | 260414/1082/01 | 260416/1014/01 | 260416/1014/02 | 260416/1014/03 | 260417/1014/01 |
|---|---:|---:|---:|---:|---:|
| videomae_robot | 17.1 | 86.2 | 90.4 | 94.7 | 92.1 |
| videomae_head | 27.7 | 71.2 | 90.7 | 100.0 | 87.2 |
| siglip_robot | 25.3 | 26.9 | 38.3 | 28.3 | 24.3 |
| siglip_head | 25.4 | 37.8 | 61.3 | 70.5 | 58.0 |
| cat_all | 20.8 | 79.8 | 92.0 | 93.5 | 95.8 |
| late_all | 24.3 | 74.0 | 95.4 | 97.2 | 86.9 |
| ACF-stack-both | 17.5 | 94.2 | 91.0 | 92.4 | 100.0 |
| ACF-stack-robot | 23.7 | 56.6 | 78.3 | 63.9 | 61.7 |
| ACF-stack-both-adapt | 17.5 | 94.2 | 91.0 | 92.4 | 100.0 |
| ACF-stack-robot-adapt | 23.4 | 56.6 | 73.0 | 63.9 | 67.3 |
| ACF-neural-reg | 28.0 | 87.8 | 90.7 | 85.2 | 92.8 |

ACF-neural-reg chosen (epochs, wd) per block|point: {"260414/1082/01|0": [50, 0.01], "260414/1082/01|1": [10, 0.01], "260414/1082/01|2": [50, 0.01], "260416/1014/01|0": [10, 0.01], "260416/1014/01|1": [10, 0.1], "260416/1014/01|2": [5, 0.01], "260416/1014/02|0": [20, 0.1], "260416/1014/02|1": [10, 0.1], "260416/1014/02|2": [50, 0.1], "260416/1014/03|0": [20, 0.01], "260416/1014/03|1": [50, 0.1], "260416/1014/03|2": [10, 0.01], "260417/1014/01|0": [5, 0.01], "260417/1014/01|1": [5, 0.01], "260417/1014/01|2": [5, 0.01]}

## own (81 units, metric acc, %; chance 44.4)

| row | p25 | p50 | p100 |
|---|---:|---:|---:|
| videomae | 79.0 (72–86) | 75.3 (68–83) | 91.4 (85–96) |
| siglip | 69.1 (59–79) | 77.8 (69–85) | 80.2 (72–88) |
| cat_all | 77.8 (70–85) | 76.5 (69–84) | 84.0 (77–91) |
| late_all | 80.2 (73–88) | 79.0 (72–86) | 84.0 (77–90) |
| videomae_SM | 71.6 (63–80) | 67.9 (59–77) | 82.7 (75–90) |
| ACF-stack | 71.6 (63–80) | 74.1 (65–83) | 81.5 (74–89) |
| ACF-stack-adapt | 81.5 (74–89) | 77.8 (69–85) | 79.0 (72–86) |

Mean gate g of ACF-stack (weight on SigLIP / object branch), by point: p25 0.332, p50 0.439, p100 0.439

Descriptive (point 2, 95% CI): ACF-stack-adapt − cat_all: +1.2 (-6.2 … +8.6)

Per table, p50:

| row | A | B | C | D |
|---|---:|---:|---:|---:|
| videomae | 70.4 | 33.3 | 100.0 | 100.0 |
| siglip | 66.7 | 55.6 | 100.0 | 94.4 |
| cat_all | 70.4 | 38.9 | 100.0 | 100.0 |
| late_all | 70.4 | 50.0 | 100.0 | 100.0 |
| videomae_SM | 51.9 | 38.9 | 100.0 | 88.9 |
| ACF-stack | 63.0 | 50.0 | 100.0 | 88.9 |
| ACF-stack-adapt | 63.0 | 55.6 | 100.0 | 100.0 |

Wording: donut = "nhận ra bánh được chọn từ cử chỉ chỉ tay (gần xong)", never "đoán trước". One pre-registered round; a FAIL is a result.
