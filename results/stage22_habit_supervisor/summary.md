# Stage 22: HABIT S7414 (donut), who-wants-which from the person's pointing

Gold k: 277 episodes (2 annotators agree, kappa 0.990), K = 4, chance 25%. Leave-one-block-out (5 blocks), balanced accuracy, 95% CI = block-stratified bootstrap over episodes. Anchor = end of pointing (DEVIATIONS 10). Shortened windows (start clipped at frame 0, front_view): {'S': 0, 'M_end-2s': 0, 'M_end-1s': 0, 'M_end': 0}.

| feature | view | S | M_end-2s | M_end-1s | M_end |
|---|---|---:|---:|---:|---:|
| videomae | front_view | 18.7 (14–23) | 23.8 (19–29) | 66.7 (62–71) | 80.9 (77–85) |
| videomae | human_front_view | 27.2 (22–33) | 42.8 (37–48) | 73.3 (69–77) | 74.5 (70–78) |
| siglip | front_view | 27.8 (23–33) | 23.1 (19–28) | 26.3 (22–31) | 32.5 (28–37) |
| siglip | human_front_view | 27.4 (23–33) | 31.8 (27–37) | 47.0 (42–52) | 67.9 (63–72) |

Rules (VideoMAE, front_view):

- R0 S ≤ 35%: S = 18.7% → PASS
- R1: dropped (DEVIATIONS 10)
- R2 M(end−1 s) − S > 0, CI lower > 0: +48.0 (+41.5 … +54.1) → PASS
- R3 M(end−1 s) ≥ 0.8 × M(end): 66.7 vs 80.9 (ratio 0.82) → PASS

S8789 (descriptive only, no model; DEVIATIONS 11): 208 episodes; pointing lasts to the episode end in 208/208; pointing length 17.1 / 28.9 / 61.3 s (min / median / max).

