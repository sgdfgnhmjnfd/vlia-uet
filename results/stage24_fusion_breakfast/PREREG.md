# Stage 24 part 2 PREREG: SigLIP + I3D fusion, Breakfast Part A (exploratory)
Same as Stage 23b (8bebb10, prereg ea8b0214): 492 videos (one camera per recording), 32 grid frames, 4 official
splits, S+M vector (first frame + mean change of observed frames), stage23_core.fit_linear (C by GroupKFold over
people), person bootstrap 10,000 seed 0. Rows at p10/p25/p50/p100: siglip S+M, i3d S+M, cat = [siglip S+M, i3d S+M].
G0: siglip and i3d rows reproduce Stage 23b accuracy_partA.csv S+M within 0.002 (else stop, no interpretation).
HB-F (primary, p25): cat − siglip > 0 and 95% CI lower bound > 0. Other p levels descriptive.
Expectation: SigLIP S+M p25 0.409 vs I3D 0.258, so the gain may be small; a FAIL is reported.
