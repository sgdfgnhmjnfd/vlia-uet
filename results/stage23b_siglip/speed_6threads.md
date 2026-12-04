# SigLIP speed, 6 threads, end-to-end extract (decode + embed + I3D-matched + save, incl. model load)

- 20 random videos (seed 0, speed20_videos.txt): 814 frames, 3.389 s/frame
- level 2 total 19897 frames -> 18.7 h
- rule (Trang): <= 14 h run (b); > 14 h run (a) with 6 threads, no frame reduction -> (a); both = level 2, 32 frames, 6 threads
