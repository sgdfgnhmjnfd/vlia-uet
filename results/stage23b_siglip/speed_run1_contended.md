# SigLIP speed (CPU, 3 threads, batch 8, inference_mode; Stage 23 explore was running concurrently)

- 5.886 s/frame over 64 real frames of P54_webcam01_P54_tea; emb dim 1152, norm 1.0000
- level 1 frames: grid 70337 + partB 4153 = 74490 -> 121.8 h
- level 2 frames: grid 15744 + partB 4153 = 19897 -> 32.5 h
- rule: level 1 if <= 14 h, else level 2 if <= 14 h, else stop -> level 0
