#!/bin/bash
# Stage 23b level 2 pipeline, 6 threads (Trang 29/11). Logs to ~/vlia-nha/logs/stage23b_run.log
cd ~/vlia-nha
export S23B_THREADS=6
R=breakfast/results/stage23b_siglip
F() { grep -v -e Warning -e "\[transformers\]" -e Loading; }
set -o pipefail
echo "=== speed on 20 videos (real extract) $(date)"
t0=$(date +%s)
S23B_ONLY=$(cat $R/speed20_videos.txt) breakfast/scripts/run23b.sh extract 2>&1 | F || { echo "EXIT 1"; exit 1; }
t1=$(date +%s)
.venv/bin/python -I - "$t0" "$t1" <<'PY'
import sys, numpy as np, json
R = "/home/judyshin/vlia-nha/breakfast/results/stage23b_siglip"
vids = open(f"{R}/speed20_videos.txt").read().strip().split(",")
nf = 0
for v in vids:
    d = np.load(f"/data/breakfast_siglip_cache/{v}.npz")
    nf += len(np.unique(np.concatenate([d["grid_idx"], d["segB_idx"], d["ctx_idx"][d["ctx_idx"] >= 0]])))
dt = (int(sys.argv[2]) - int(sys.argv[1])) / nf
L = json.load(open(f"{R}/level.json")); tot = L["n2"] + L["nb"]
h = tot * dt / 3600
txt = (f"# SigLIP speed, 6 threads, end-to-end extract (decode + embed + I3D-matched + save, incl. model load)\n\n"
       f"- 20 random videos (seed 0, speed20_videos.txt): {nf} frames, {dt:.3f} s/frame\n"
       f"- level 2 total {tot} frames -> {h:.1f} h\n"
       f"- rule (Trang): <= 14 h run (b); > 14 h run (a) with 6 threads, no frame reduction -> "
       f"{'(b)' if h <= 14 else '(a)'}; both = level 2, 32 frames, 6 threads\n")
open(f"{R}/speed_6threads.md", "w").write(txt); print(txt)
PY
echo "=== extract all $(date)"
breakfast/scripts/run23b.sh extract 2>&1 | F || { echo "EXIT 1"; exit 1; }
for c in selftest partA partB table; do
  echo "=== $c $(date)"
  breakfast/scripts/run23b.sh $c 2>&1 | F || { echo "EXIT 1 ($c)"; exit 1; }
done
echo "EXIT 0 $(date)"
