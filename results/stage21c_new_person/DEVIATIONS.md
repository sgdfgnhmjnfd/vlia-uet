# Stage 21C deviations and notes

1. **Feature extraction device.**
   - s4 features were extracted on CPU (4 threads, `torch.set_num_threads(4)`, OMP/MKL = 4).
   - The s1–s3 training features are the Stage 21A cache, extracted on GPU, and are reused read-only.
   - Check before the prereg commit: s1_01_G08 was re-extracted on CPU and compared with the 21A GPU cache.
     - tren: `sig_z` relative L2 difference 0.10%, cosine 1.000000; `vm_*` windows relative ≤ 0.22%, cosine ≥ 0.999998.
     - ego: `sig_z` relative 0.14%, cosine 0.999999; `vm_*` relative ≤ 0.10%, cosine 1.000000.
     - `sig_times` and `duration_s` are identical.
   - The two caches are treated as the same representation.
2. **Alignment method re-implemented.**
   - The Stage 21A repository has no alignment code, only `alignment_tren_ego.csv`.
   - Stage 21C re-implements it: motion energy at 10 fps (grey 64×64 mean absolute frame difference after rotation and padding), with the Pearson-r peak over ±2 s.
   - On s1–s3 it reproduces 21A exactly for 111/120 clips and within 0.1 s for 119/120; median |lag| is 0.4 s in both.
   - Lags are reported only. No anchor was shifted.
3. **Speed test on two s4 clips, run before the PREREG_21C commit.**
   - The CPU speed test ran on s4_01 and s4_02 (both views) with `cache=False`: nothing was written and no feature was read or inspected.
   - Only the elapsed time was kept (67.5 s per video).
   - Those features were not reused; the main s4 cache was extracted from scratch.
   - The speed test ran before the PREREG_21C commit. No s4 feature or prediction was looked at before that commit.
4. **Process priority.**
   - Extraction and evaluation ran under `nice -n 10`, so that the concurrent Part B job (B1, worktree `vlia-goal-partb`) was not slowed.
   - Priority does not affect the numbers.
