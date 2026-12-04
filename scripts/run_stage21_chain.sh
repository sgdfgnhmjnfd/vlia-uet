#!/usr/bin/env bash
# Stage 21 Step 1: VLIA-Goal (empty instruction + token) then SmolVLA-Goal (instruction), 25k steps each,
# LIBERO-Goal 428 demos. Same command again after a power cut: each training resumes from its newest complete checkpoint.
S=$(cd "$(dirname "$0")" && pwd)
bash $S/run_stage21_train.sh vlia || exit 1
bash $S/run_stage21_train.sh smolvla || exit 1
echo "$(date '+%F %T') | stage21 | Step 1 done: VLIA-Goal and SmolVLA-Goal 25k | /media/dhqg/d3/vlia_outputs/stage21/train | -" >> /media/dhqg/d3/vlia_outputs/stage21/STATE.md
