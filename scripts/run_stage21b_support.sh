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
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
  # SUPPORT_SHARED_GPU=1 (resume 2026-12-04 20:45): share the GPU with the author's own non-B2 job, 1 worker only
  [ "${SUPPORT_SHARED_GPU:-0}" = 1 ] || { say "STOP: GPU busy"; nvidia-smi; exit 1; }
  say "GPU shared with: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | xargs -I{} ps -o args= -p {} | cut -c1-120)"
fi
# load gate (author 2026-12-04): wait up to 5 min for load < 8 (it lags after B2 ends); if still >= 8, go on only
# when every busy process (> 50% CPU now) is the author's own stage21c job; anything else -> STOP and report.
for _ in $(seq 30); do LOAD=$(cut -d' ' -f1 /proc/loadavg); awk "BEGIN{exit !($LOAD < 8)}" && break; sleep 10; done
if ! awk "BEGIN{exit !($LOAD < 8)}"; then
  BUSY=$(top -bn2 -d1 -w 512 | awk '/^top -/{n++} n==2 && $1 ~ /^[0-9]+$/ && $9+0 > 50 {print $1}')
  OTHER=""; for P in $BUSY; do ps -o args= -p $P | grep -q stage21c || OTHER="$OTHER $P"; done
  if [ -n "$OTHER" ]; then say "STOP: load $LOAD >= 8 from other jobs:"; for P in $OTHER; do ps -o pid=,user=,args= -p $P | cut -c1-200 | tee -a $LOG; done; exit 1; fi
  say "load $LOAD >= 8 but busy processes are only the author's stage21c job (author decision 2026-12-04): continue"
fi
NW=${SUPPORT_WORKERS:-2}; NEED=$((NW * 5))
AVAIL=$(free -g | awk '/^Mem:/{print $7}'); [ "$AVAIL" -ge $NEED ] || { say "STOP: only ${AVAIL} GB RAM available (< ${NEED} GB for ${NW} workers)"; exit 1; }
say "start support at $(git -C $REPO rev-parse --short HEAD); load $LOAD; RAM avail ${AVAIL} GB"
venv() { (unset PYTHONPATH; SITEPKG=$($VPY -c 'import site; print(site.getsitepackages()[0])')
  export VLIA_ORACLE_ROOT=/media/dhqg/d3/datasets/libero_oracle/v0 HF_LEROBOT_HOME=/home/dhqg/.cache/huggingface/lerobot
  export PYTHONPATH="$SITEPKG:$REPO"; cd /home/dhqg/lerobot && $VPY "$@"); }
if [ -f $REPO/results/stage21a_goal_recog/support/frames_s0_3_3.md ]; then say "frames already done; skipped"
else venv $REPO/scripts/stage21b_support.py frames >> $LOG 2>&1 || say "frames step failed (logged; continuing: B1 ran these env/init)"; fi
runw() { venv $REPO/scripts/stage21b_support.py run --worker $1 --policy.path=$VLIA --env.type=libero --env.task=libero_goal \
    --eval.n_episodes=1 --eval.batch_size=1 --rename_map "$RENAME" >> /media/dhqg/d3/logs/stage21b_support_w$1.log 2>&1; }
RC=0
if [ "$NW" = 1 ]; then  # one process at a time: worker 0's share, then worker 1's share (same keys, same inputs)
  runw 0 || { say "worker 0 exited non-zero"; RC=1; }; runw 1 || { say "worker 1 exited non-zero"; RC=1; }
else
  runw 0 & P0=$!; runw 1 & P1=$!
  wait $P0 || { say "worker 0 exited non-zero"; RC=1; }; wait $P1 || { say "worker 1 exited non-zero"; RC=1; }
fi
N=$(ls $OUT/episodes/*.json 2>/dev/null | wc -l); say "rollouts on disk: $N / 188"
[ $RC -eq 0 ] && [ "$N" -eq 188 ] || { say "STOP: incomplete; re-run this script to resume"; exit 1; }
venv $REPO/scripts/stage21b_support.py analyze | tee -a $LOG
say "end support"
