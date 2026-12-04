#!/usr/bin/env bash
# Recipe R* on the lab (Trang 28/11): VLIA and baseline alternate in 5,000-step blocks (VLIA first) up to S = 25,000,
# G3 smoke (10 units) at each model's first checkpoint, then the Step 4 evaluation (300 units, seed 1000+e).
# Same command again after a power cut: every part skips what is already done.
#   tmux new -s official "bash /media/dhqg/d3/vlia-official/scripts/run_train_official_all.sh"
set -uo pipefail
REPO=/media/dhqg/d3/vlia-official; S=$REPO/scripts
O=/media/dhqg/d3/vlia_outputs/train_official; STATE=$O/STATE.md; LOG=/media/dhqg/d3/logs/train_official_all.log
VPY=/home/dhqg/lerobot/.venv/bin/python
REF=/media/dhqg/d3/vlia_outputs/harness_check/ref_lerobot_smolvla_libero
TABLE=/media/dhqg/d3/vlia_outputs/train_100k/eval_token_table.npz
UNITS=$REPO/results/train_100k/unit_sentences.json
RENAME='{"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}'
FREEZE=$(date -d '2026-12-03 12:00' +%s)
export HF_HOME=/media/dhqg/d3/hf_cache HF_HUB_OFFLINE=1 TMPDIR=/media/dhqg/d3/tmp VLIA_RECIPE=official MUJOCO_GL=egl
mkdir -p $O; touch $STATE
say() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
st() { echo "$(date '+%F %T') | train_official | $* | $O | -" >> $STATE; }
ckdir() { [ $1 = vlia ] && echo $O/vlia/intention_only/seed_1000 || echo $O/baseline/baseline/seed_1000; }
have() { [ -f "$(ckdir $1)/checkpoint_$(printf %06d $2)/pretrained_model/model.safetensors" ]; }
prep() {  # processors of the official checkpoint (same R* features and stats) next to the weights
  for f in $REF/policy_preprocessor* $REF/policy_postprocessor*; do [ -e "$1/$(basename $f)" ] || cp "$f" "$1/"; done; }
rollout() {  # name ckpt_pretrained cond ept [extra]
  local out=$O/eval/$1; mkdir -p $out; shift; local ck=$1 cond=$2 ept=$3; shift 3
  say "rollout $cond -> $out ($(ls $out/episodes 2>/dev/null | wc -l) done)"
  (unset PYTHONPATH; SITEPKG=$($VPY -c 'import site; print(site.getsitepackages()[0])')
   export VLIA_ORACLE_ROOT=/media/dhqg/d3/datasets/libero_oracle/v0 HF_LEROBOT_HOME=/home/dhqg/.cache/huggingface/lerobot PYTHONPATH="$SITEPKG:$REPO"
   cd /home/dhqg/lerobot && $VPY $S/libero_goal_ablation.py --out $out --conditions $cond --episodes-per-task $ept \
     --task-embeddings $TABLE --unit-sentences $UNITS "$@" --policy.path=$ck --env.type=libero --env.task=libero_10 \
     --eval.n_episodes=1 --eval.batch_size=1 --rename_map "$RENAME") >> $LOG 2>&1 || { say "FAILED rollout $cond"; st "FAILED rollout $cond"; exit 1; }
  say "done $cond: $(ls $out/episodes | wc -l) episode files"; }

say "start ($(git -C $REPO rev-parse --short HEAD))"
# ---- 1. training: alternate 5,000-step blocks, VLIA first
for B in 5000 10000 15000 20000 25000; do
  for M in vlia baseline; do
    have $M $B && continue
    [ "$(date +%s)" -ge $FREEZE ] && break 2
    say "block: $M -> $B"; STOP_AT=$B bash $S/run_train_official_chain.sh $M || { say "chain $M failed"; exit 1; }
    have $M $B || { say "$M did not reach $B (freeze?)"; break 2; }
    st "$M reached $B; next: $([ $M = vlia ] && echo "baseline -> $B" || echo "vlia -> $((B + 5000))")"
    # G3 smoke at each model's first checkpoint (2,500): loads (8-D state, no empty camera) and runs; not a result
    if [ $B = 5000 ] && [ ! -f $O/eval/G3_$M.done ]; then
      c=$(ckdir $M)/checkpoint_002500/pretrained_model; prep $c
      if [ $M = vlia ]; then rollout G3_$M $c I-only 1; else rollout G3_$M $c correct 1; fi
      touch $O/eval/G3_$M.done; st "G3 smoke $M done ($(ls $O/eval/G3_$M/episodes | wc -l) episodes)"
    fi
  done
done
# ---- 2. milestone: S, or the last 5,000 block both models have (freeze rule)
MS=""; for B in 25000 20000 15000 10000 5000; do have vlia $B && have baseline $B && { MS=$B; break; }; done
[ -z "$MS" ] && { say "no common milestone"; exit 1; }
say "evaluation milestone $MS"; st "evaluation milestone $MS"
V=$(ckdir vlia)/checkpoint_$(printf %06d $MS)/pretrained_model; Bk=$(ckdir baseline)/checkpoint_$(printf %06d $MS)/pretrained_model
prep $V; prep $Bk
# ---- 3. Step 4 order (later rows dropped first if time runs out)
rollout baseline_$MS $Bk correct 30
rollout vlia_$MS $V I-only 30
rollout vlia_$MS $V I-wrong 30
rollout baseline_$MS $Bk empty 30
rollout vlia_$MS $V I-para 30
rollout vlia_$MS $V I-goal 30
rollout baseline_$MS $Bk L-para 30
rollout baseline_$MS $Bk L-goal 30
st "evaluation done at $MS"; say "ALL DONE ($MS)"
