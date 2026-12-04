#!/usr/bin/env bash
# Stage 21A Part B supplement: goal-conditioned support-task execution (PREREG_SUPPORT.md v3).
#   bash scripts/run_stage21b_support.sh    # gates -> frames (S0 3.3) -> 188 new rollouts on 2 workers -> analyze
# Resumable: finished episodes are skipped.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
OUT=/media/dhqg/d3/vlia_outputs/stage21b_support
LOG=/media/dhqg/d3/logs/stage21b_support.log
VPY=/home/dhqg/lerobot/.venv/bin/python
VLIA=/media/dhqg/d3/vlia_outputs/train_official/vlia/intention_only/seed_1000/checkpoint_025000/pretrained_model
RENAME='{"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}'
export HF_HOME=/media/dhqg/d3/hf_cache HF_HUB_OFFLINE=1 TMPDIR=/media/dhqg/d3/tmp VLIA_RECIPE=official MUJOCO_GL=egl
unset LD_LIBRARY_PATH  # ROS / conda libraries make LIBERO rollouts ~4x slower
mkdir -p $OUT /media/dhqg/d3/logs /media/dhqg/d3/tmp
say() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
# gates (PREREG_SUPPORT §5): no B2 / no GPU job, load < 8, RAM for 2 workers
if pgrep -f "stage21b_partb.py run" >/dev/null; then say "STOP: a Part B runner is still running"; exit 1; fi
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { say "STOP: GPU busy"; nvidia-smi; exit 1; }
LOAD=$(cut -d' ' -f1 /proc/loadavg); awk "BEGIN{exit !($LOAD < 8)}" || { say "STOP: load $LOAD >= 8"; exit 1; }
AVAIL=$(free -g | awk '/^Mem:/{print $7}'); [ "$AVAIL" -ge 10 ] || { say "STOP: only ${AVAIL} GB RAM available (< 10 GB for 2 workers)"; exit 1; }
say "start support at $(git -C $REPO rev-parse --short HEAD); load $LOAD; RAM avail ${AVAIL} GB"
venv() { (unset PYTHONPATH; SITEPKG=$($VPY -c 'import site; print(site.getsitepackages()[0])')
  export VLIA_ORACLE_ROOT=/media/dhqg/d3/datasets/libero_oracle/v0 HF_LEROBOT_HOME=/home/dhqg/.cache/huggingface/lerobot
  export PYTHONPATH="$SITEPKG:$REPO"; cd /home/dhqg/lerobot && $VPY "$@"); }
venv $REPO/scripts/stage21b_support.py frames >> $LOG 2>&1 || say "frames step failed (logged; continuing: B1 ran these env/init)"
for W in 0 1; do
  venv $REPO/scripts/stage21b_support.py run --worker $W --policy.path=$VLIA --env.type=libero --env.task=libero_goal \
    --eval.n_episodes=1 --eval.batch_size=1 --rename_map "$RENAME" > /media/dhqg/d3/logs/stage21b_support_w$W.log 2>&1 &
  PIDS[$W]=$!
done
RC=0; for W in 0 1; do wait ${PIDS[$W]} || { say "worker $W exited non-zero"; RC=1; }; done
N=$(ls $OUT/episodes/*.json 2>/dev/null | wc -l); say "rollouts on disk: $N / 188"
[ $RC -eq 0 ] && [ "$N" -eq 188 ] || { say "STOP: incomplete; re-run this script to resume"; exit 1; }
venv $REPO/scripts/stage21b_support.py analyze | tee -a $LOG
say "end support"
