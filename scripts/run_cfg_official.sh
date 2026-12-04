#!/usr/bin/env bash
# cfg_official_300 (PREREG results/cfg_official_300/PREREG.md): C rerun -> Gate C -> F rerun -> Gate F ->
# rollouts E2E-sup-p25-CL and E2E on the R* VLIA 25k -> STOP B. Waits until Part B / support jobs have left the machine.
# Same command again after a power cut: every step skips what is already done (done markers, finished episode files).
#   setsid nohup bash scripts/run_cfg_official.sh >> /media/dhqg/d3/logs/cfg_official.log 2>&1 &
set -uo pipefail
REPO=/media/dhqg/d3/vlia-cfg-official; S=$REPO/scripts
O=/media/dhqg/d3/vlia_outputs/cfg_official_300; LOG=/media/dhqg/d3/logs/cfg_official.log
PY=/home/dhqg/anaconda3/envs/lerobot/bin/python      # C / F (feature code)
VPY=/home/dhqg/lerobot/.venv/bin/python               # rollouts (harness env)
TABLE=/media/dhqg/d3/vlia_outputs/train_100k/eval_token_table.npz
CK=/media/dhqg/d3/vlia_outputs/train_official/vlia/intention_only/seed_1000/checkpoint_025000/pretrained_model
RENAME='{"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}'
export HF_HOME=/media/dhqg/d3/hf_cache HF_HUB_OFFLINE=1 TMPDIR=/media/dhqg/d3/tmp
export C_WORK=$O/c_rerun C_RES=$O/c F_WORK=$O/f_rerun F_RES=$O/f
mkdir -p $O $C_RES $F_RES
say() { echo "$(date '+%F %T') $*" | tee -a $O/STATE.md; }
run() { env -u LD_LIBRARY_PATH -u CONDA_PREFIX -u PYTHONPATH -u AMENT_PREFIX_PATH "$@"; }

# 0. wait: no Part B / support process, no compute process on the GPU
while pgrep -f "^[^ ]*python[^ ]* [^ ]*stage21b_|^bash [^ ]*run_stage21b" >/dev/null || [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 60; done
say "machine free (uptime: $(uptime | sed 's/.*load/load/'))"

# 1. C rerun (Stage 15 code 2e865a6, fresh work folder) + Gate C
if [ ! -f $O/C_DONE ]; then
  cd $REPO
  run $PY $S/bosung_c_rerun.py extract >> $O/c_extract.log 2>&1 || { say "FAILED C extract"; exit 1; }
  run $PY $S/bosung_c_rerun.py cv > $O/c_cv.log 2>&1 || { say "FAILED C cv"; exit 1; }
  run $PY $S/bosung_c_rerun.py predict > $O/c_predict.log 2>&1; rc=$?
  if [ $rc -ne 0 ]; then say "GATE C FAIL (rc $rc): $(tail -2 $O/c_predict.log) -> wait for Trang"; exit 2; fi
  cmp -s <(cut -d, -f1,2,6 $C_RES/c_predictions_p25.csv) <(cut -d, -f1,2,6 $REPO/results/bosung_2026-11-20/c_predictions_p25.csv) \
    || { say "GATE C FAIL: predictions differ from bosung c_predictions_p25.csv -> wait for Trang"; exit 2; }
  say "GATE C PASS: $(cat $C_RES/c_rerun_summary.json | tr -d '\n ')"; touch $O/C_DONE
fi

# 2. F rerun (Stage 12 code unchanged, fresh work folder) + Gate F
if [ ! -f $O/F_DONE ]; then
  cd $REPO
  run $PY $S/run_stage12_e2e.py extract >> $O/f_extract.log 2>&1 || { say "FAILED F extract"; exit 1; }
  run $PY $S/run_stage12_e2e.py score > $O/f_score.log 2>&1 || { say "FAILED F score: $(tail -1 $O/f_score.log)"; exit 2; }
  run $PY $S/run_stage12_e2e.py plan > $O/f_plan.log 2>&1 || { say "FAILED F plan: $(tail -1 $O/f_plan.log)"; exit 2; }
  run $PY - <<'EOF' >> $O/STATE.md 2>&1 || { say "GATE F FAIL -> wait for Trang"; exit 2; }
import json, os
new = json.load(open(os.environ["F_RES"] + "/e2e_tokens.json"))
old = json.load(open("/media/dhqg/d3/vlia-cfg-official/results/stage12_end_to_end/e2e_tokens.json"))
eq = {k: sum(new[k][u] == old[k][u] for u in old[k]) for k in ("tokens", "ask", "correct")}
print(f"Gate F: units {len(new['tokens'])}, equal {eq}, tau new {new['tau']!r} old {old['tau']!r}, F correct {sum(new['correct'].values())}, asks {sum(new['ask'].values())}")
assert set(new["tokens"]) == set(old["tokens"]) and all(v == len(old["tokens"]) for v in eq.values()) and abs(new["tau"] - old["tau"]) < 1e-9
EOF
  say "GATE F PASS"; touch $O/F_DONE
fi

# 3. rollouts on the R* VLIA 25k: closed-loop C, then F (all 299 units each, no reuse)
rollout() {  # condition tokens_json
  say "rollout $1 ($(ls $O/rollouts/episodes 2>/dev/null | grep -c "^$1_t") done)"
  (cd /home/dhqg/lerobot && run env VLIA_RECIPE=official MUJOCO_GL=egl $VPY $S/libero_goal_ablation.py --out $O/rollouts \
     --conditions $1 --episodes-per-task 30 --task-embeddings $TABLE --e2e-tokens $2 --policy.path=$CK --env.type=libero \
     --env.task=libero_10 --eval.n_episodes=1 --eval.batch_size=1 --rename_map "$RENAME") >> $O/rollouts.log 2>&1 \
     || { say "FAILED rollout $1"; exit 1; }
  say "done $1: $(ls $O/rollouts/episodes | grep -c "^$1_t") episode files"; }
mkdir -p $O/rollouts
rollout E2E-sup-p25-CL $C_RES/e2e_sup_cl_tokens.json
rollout E2E $F_RES/e2e_tokens.json
say "STOP B reached (C and F rolled out); G not started"
touch $O/STOP_B
