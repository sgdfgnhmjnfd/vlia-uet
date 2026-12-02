# Stage 27b deviations

1. **G0 cell mapping fixed after the first full run (02/12), before any interpretation.** Stage 19 (`variant_X`) names
   the raw VideoMAE window token V "S+M" and the difference V − S "M". The PREREG and the first run mapped Stage 19 "M" to
   our `videomae` row (V) and Stage 19 "S+M" to our `videomae_SM` row ([S, V]); G0 therefore failed (max 8.6 pp)
   although our `videomae` row equals Stage 19 "S+M" exactly at p25/p50/p100 (79.0 / 75.3 / 91.4). The fix compares
   V with Stage 19 "S+M", computes V − S and S with the same LogReg path for Stage 19 "M" and "S", and keeps
   `videomae_SM` ([S, V], concatenation) as a descriptive row with no Stage 19 counterpart. Rows, tests (H1–H3) and NC
   are computed exactly as before; the run was repeated in full. The summary layout (gate block placed inside the
   donut section) was also fixed.
