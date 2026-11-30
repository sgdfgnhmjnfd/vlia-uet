#!/bin/bash
# log CPU temp + available RAM every 60 s while Stage 23b runs
while true; do
  t=$(cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | sort -n | tail -1)
  echo "$(date '+%d/%m %H:%M:%S') maxtemp $((t/1000)) availMB $(free -m | awk '/Mem/{print $7}') n=$(ls /data/breakfast_siglip_cache | grep -c npz$)"
  sync
  tail -1 logs/stage23b_run.log | grep -q "^EXIT" && exit 0
  sleep 60
done
