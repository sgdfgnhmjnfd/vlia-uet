#!/bin/bash
cd ~/vlia-nha
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=${S23B_THREADS:-3} MKL_NUM_THREADS=${S23B_THREADS:-3} OPENBLAS_NUM_THREADS=${S23B_THREADS:-3} S23B_THREADS=${S23B_THREADS:-3} HF_HOME=/data/hf_cache HF_HUB_OFFLINE=1
exec systemd-inhibit --what=sleep:idle:handle-lid-switch:handle-suspend-key:shutdown --who=s23b --why="stage23b $1" nice -n 10 .venv/bin/python -I -u breakfast/scripts/stage23b_siglip.py "$@"
