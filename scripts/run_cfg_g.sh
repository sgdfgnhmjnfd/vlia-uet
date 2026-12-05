#!/usr/bin/env bash
# cfg_official_300 row G: 20-unit generation check (Stage 14b code) -> rollout E2E-gen-p25 on 299 units (R* VLIA 25k).
set -uo pipefail
REPO=/media/dhqg/d3/vlia-cfg-official; S=$REPO/scripts; O=/media/dhqg/d3/vlia_outputs/cfg_official_300
PY=/home/dhqg/anaconda3/envs/lerobot/bin/python; VPY=/home/dhqg/lerobot/.venv/bin/python
TABLE=/media/dhqg/d3/vlia_outputs/train_100k/eval_token_table.npz
CK=/media/dhqg/d3/vlia_outputs/train_official/vlia/intention_only/seed_1000/checkpoint_025000/pretrained_model
RENAME='{"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}'
export HF_HOME=/media/dhqg/d3/hf_cache HF_HUB_OFFLINE=1 TMPDIR=/media/dhqg/d3/tmp
say() { echo "$(date '+%F %T') $*" | tee -a $O/STATE.md; }
run() { env -u LD_LIBRARY_PATH -u CONDA_PREFIX -u PYTHONPATH -u AMENT_PREFIX_PATH "$@"; }
if [ ! -f $O/G_CHECK_DONE ]; then
  cd $REPO; run $PY $S/cfg_g_check.py check > $O/g_check.log 2>&1 || { say "G CHECK FAIL: $(tail -1 $O/g_check.log) -> wait for Trang"; exit 2; }
  say "G CHECK PASS: $(tail -1 $O/g_check.log)"; touch $O/G_CHECK_DONE
fi
say "rollout E2E-gen-p25 ($(ls $O/rollouts/episodes | grep -c '^E2E-gen-p25_t') done)"
(cd /home/dhqg/lerobot && run env VLIA_RECIPE=official MUJOCO_GL=egl $VPY $S/libero_goal_ablation.py --out $O/rollouts \
   --conditions E2E-gen-p25 --episodes-per-task 30 --task-embeddings $TABLE --unit-sentences $REPO/results/train_100k/unit_sentences.json \
   --policy.path=$CK --env.type=libero --env.task=libero_10 --eval.n_episodes=1 --eval.batch_size=1 --rename_map "$RENAME") >> $O/rollouts_g.log 2>&1 \
   || { say "FAILED rollout E2E-gen-p25"; exit 1; }
say "done E2E-gen-p25: $(ls $O/rollouts/episodes | grep -c '^E2E-gen-p25_t') episode files"; touch $O/G_DONE
