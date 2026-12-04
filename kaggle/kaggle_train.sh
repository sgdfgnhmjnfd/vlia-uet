#!/usr/bin/env bash
# Baseline SmolVLA, recipe R* (results/train_official/PREREG.md). Called by the Kaggle notebook from the unpacked code dir:
#   cd <code> && bash <pack>/kaggle_train.sh '<resume_dir or empty>'
# Reads VLIA_DATA_ROOT (local lerobot/libero snapshot) and VLIA_OUT; checkpoints go to $VLIA_OUT/checkpoints/<6 digits>/.
# STEPS / SAVE_FREQ / LOG_FREQ may be overridden only by the pack tests on the lab.
set -euo pipefail
: "${VLIA_DATA_ROOT:?}" "${VLIA_OUT:?}"
CODE=$(pwd)
STEPS=${STEPS:-25000}; SAVE_FREQ=${SAVE_FREQ:-2500}; LOG_FREQ=${LOG_FREQ:-10}
export VLIA_RECIPE=official VLIA_FLAT_CKPT=1 TOKENIZERS_PARALLELISM=false
export HF_LEROBOT_HOME=$VLIA_OUT/lerobot_home
mkdir -p "$HF_LEROBOT_HOME/lerobot" "$VLIA_OUT/checkpoints"
ln -sfn "$VLIA_DATA_ROOT" "$HF_LEROBOT_HOME/lerobot/libero"
if [ "${HF_HUB_OFFLINE:-0}" != 1 ]; then   # base policy + VLM weights into HF_HOME (no-op when cached)
  python -c "from huggingface_hub import snapshot_download as s; s('lerobot/smolvla_base'); s('HuggingFaceTB/SmolVLM2-500M-Video-Instruct')"
fi
export HF_HUB_OFFLINE=1
export PYTHONPATH="$CODE:${PYTHONPATH:-}"
R=(); [ -n "${1:-}" ] && R=(--resume "$1")
exec python "$CODE/scripts/train_matched_oracle_LIBERO7D_FIXED.py" --condition baseline --steps "$STEPS" --batch-size 32 \
  --lr 1e-4 --min-lr 2.5e-6 --warmup-steps 1000 --weight-decay 1e-10 --save-freq "$SAVE_FREQ" --log-freq "$LOG_FREQ" --seed 1000 \
  --output-root "$VLIA_OUT/checkpoints" "${R[@]}"
