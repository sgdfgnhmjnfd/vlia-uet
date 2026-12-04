# Stage 24c PREREG: SigLIP + VideoMAE fusion, Breakfast Part A (exploratory)
Same videos, splits, classifier and bootstrap as Stage 23b (8bebb10, prereg ea8b0214) and Stage 24 part 2 (bb92a12):
492 videos (one camera per recording), 4 official splits, stage23_core.fit_linear (C by GroupKFold over people),
balanced accuracy, person bootstrap 10,000 seed 0. Chance 0.10.
VideoMAE-SSv2 (Stage 19 encoder: 16 frames, 224 centre crop, fc_norm(mean token), L2), 5 clips per video:
S = first SigLIP grid frame x16; p = 16 frames evenly from that frame to the last observed frame (prefix_n(T, p)).
Rows at p10/p25/p50/p100: siglip S+M, i3d S+M (both = G0), vm S+M = [S_vm, V_p - S_vm], cat = [siglip S+M, vm S+M].
G0: siglip and i3d rows reproduce Stage 23b accuracy_partA.csv S+M within 0.002 (else stop, no interpretation).
HB-V (primary, p25): cat − siglip > 0 and 95% CI lower bound > 0. Everything else descriptive
(vm vs siglip, vm vs i3d, other p levels).
Expectation written before analysis: SigLIP + I3D did not help (−0.035 [−0.084, +0.014], bb92a12), so a FAIL is
plausible; a FAIL is reported as a result. Note the VideoMAE clip spans the whole observed prefix (frames several
seconds apart at p25), unlike the 2 s windows of Stage 22; this is a known difference, not tuned.
