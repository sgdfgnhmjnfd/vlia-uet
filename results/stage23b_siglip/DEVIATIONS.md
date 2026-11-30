# Stage 23b deviations from the prompt

1. Prompt file is `prompt_2026-11-29_stage23b_siglip_breakfast.md` (prompt said `PROMPT_23b.md`, which does not exist).
2. SigLIP weights read from `~/.cache/huggingface/hub/models--google--siglip-so400m-patch14-384` (snapshot 9fdffc58), not `/data/hf_cache`; loaded with local_files_only, HF_HUB_OFFLINE=1.
3. 11 recordings excluded (video vs ground-truth frame-count mismatch > 15); 492 videos used, all 52 people. Most videos have +2 frames vs ground truth; frames beyond the ground-truth length are ignored.
4. Part B: butter_pan, take_cup, pour_oil dropped from A* (not enough test segments / dishes in the 492-video set); A*_23b = pour_milk, crack_egg, take_plate.
5. First speed measurement (5.886 s/frame, `speed_run1_contended.md`) ran while Stage 23 exploration used the CPU; re-measured idle (3.521 s/frame, `speed.md`). Both gave level 0 (> 14 h for level 1 and level 2) -> stopped and asked Trang.
6. **Threads 3 -> 6** (Trang's decision 29/11, before any accuracy): OMP/MKL/OPENBLAS/torch threads = 6 for all 23b steps (`S23B_THREADS=6` in `run23b.sh`). Level 2 (32 frames/video) fixed by Trang; speed re-measured end-to-end on 20 random videos (`speed_6threads.md`). Automatic level from the rule is kept in `level_auto.json`.
7. RAM rule "free < 1 GB": interpreted as `available` in `free -h` (the `free` column is low because of page cache).
8. Machine powered off / crashed several times during extract (29/11 ~16:00, 19:41 clean poweroff; 30/11 ~00:08 abrupt, CPU ~80 C). Extract resumes per video (cache skip), no effect on features. 30/11 00:40: threads 6 -> 4 (Trang) from video 203/492 to reduce heat; thread count does not change the features (same model, same frames; only float summation order).
9. One cache file pair (P21_cam01_P21_salat) was truncated by a hard crash; moved to /data/breakfast_siglip_cache/corrupt/ and re-extracted. All other 491 pairs load fully (checked).
