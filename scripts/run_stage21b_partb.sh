#!/usr/bin/env bash
# Stage 21A Part B launcher (PREREG_B_reviewed.md, locked). One stage per call; each call resumes what is missing.
#   bash scripts/run_stage21b_partb.sh B0     # 20 T-oracle episodes, timing + S0 projection
#   bash scripts/run_stage21b_partb.sh B1     # reuse-b0, L-oracle (baseline) + T-oracle/T-wrong (VLIA), Gate G1
#   bash scripts/run_stage21b_partb.sh B2     # only after G1 PASS and a separate go-ahead: E2E-person/E2E-scene/No-token
#   PARTB_SKIP=No-token bash scripts/run_stage21b_partb.sh B2   # author decision 2026-12-04: No-token deferred
set -euo pipefail
STAGE=${1:?B0|B1|B2}
REPO=$(cd "$(dirname "$0")/.." && pwd)
OUT=/media/dhqg/d3/vlia_outputs/stage21b_partb
RES=$REPO/results/stage21a_partB
LOG=/media/dhqg/d3/logs/stage21b_partb_$STAGE.log
VPY=/home/dhqg/lerobot/.venv/bin/python
APY=/home/dhqg/anaconda3/envs/lerobot/bin/python
VLIA=/media/dhqg/d3/vlia_outputs/train_official/vlia/intention_only/seed_1000/checkpoint_025000/pretrained_model
BASE=/media/dhqg/d3/vlia_outputs/train_official/baseline/baseline/seed_1000/checkpoint_025000/pretrained_model
RENAME='{"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}'
export HF_HOME=/media/dhqg/d3/hf_cache HF_HUB_OFFLINE=1 TMPDIR=/media/dhqg/d3/tmp VLIA_RECIPE=official MUJOCO_GL=egl
unset LD_LIBRARY_PATH  # ROS / conda libraries make LIBERO rollouts ~4x slower
mkdir -p $OUT /media/dhqg/d3/logs /media/dhqg/d3/tmp
say() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
gpu_free() { [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; }
gpu_free || { say "STOP: GPU busy"; nvidia-smi; exit 1; }
rollout() {  # stage checkpoint
  (unset PYTHONPATH; SITEPKG=$($VPY -c 'import site; print(site.getsitepackages()[0])')
   export VLIA_ORACLE_ROOT=/media/dhqg/d3/datasets/libero_oracle/v0 HF_LEROBOT_HOME=/home/dhqg/.cache/huggingface/lerobot
   export PYTHONPATH="$SITEPKG:$REPO"
   cd /home/dhqg/lerobot && $VPY $REPO/scripts/stage21b_partb.py run --stage $1 --out $OUT ${PARTB_SKIP:+--skip-cond $PARTB_SKIP} --policy.path=$2 \
     --env.type=libero --env.task=libero_goal --eval.n_episodes=1 --eval.batch_size=1 --rename_map "$RENAME") >> $LOG 2>&1
}
say "start $STAGE at $(git -C $REPO rev-parse --short HEAD)"
case $STAGE in
  B0) rollout B0 $VLIA; say "B0 done: $(ls $OUT/b0/episodes/*.json | wc -l) episodes"; cat $OUT/b0/b0_timing.json | tee -a $LOG ;;
  B1) (unset PYTHONPATH; $APY $REPO/scripts/stage21b_partb.py reuse-b0 --out $OUT --rename-map "$RENAME") >> $LOG 2>&1 \
        || say "B0 not reused (archived); B1 runs all 240 T-oracle units"
      rollout B1 $BASE; rollout B1 $VLIA
      (unset PYTHONPATH; $APY $REPO/scripts/stage21b_partb.py analyze --gate G1 --out $OUT --results $RES/gate_G1) | tee -a $LOG ;;
  B2) [ -f $RES/gate_G1/gate_G1.json ] && $APY -c "import json,sys; sys.exit(0 if json.load(open('$RES/gate_G1/gate_G1.json'))['ITT']['G1_pass'] else 1)" \
        || { say "STOP S2: Gate G1 not passed"; exit 2; }
      rollout B2 $VLIA
      (unset PYTHONPATH; $APY $REPO/scripts/stage21b_partb.py analyze --gate R3 --out $OUT ${PARTB_SKIP:+--skip-cond $PARTB_SKIP} --results $RES/gate_R3) | tee -a $LOG ;;
  *) echo "unknown stage $STAGE"; exit 1 ;;
esac
say "end $STAGE"
