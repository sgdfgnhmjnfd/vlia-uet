#!/usr/bin/env bash
# Gate K1: 20 steps of recipe R* from smolvla_base, seed 1000; writes {"loss": [20 values]} to <out.json>.
set -euo pipefail
OUTJ=$1; CODE=$(pwd)
: "${VLIA_DATA_ROOT:?}"
P=$(mktemp -d)
export VLIA_OUT=$P
STEPS=20 SAVE_FREQ=100000 LOG_FREQ=1 bash "$(dirname "$0")/kaggle_train.sh" "" > "$P/k1.log" 2>&1 || true
python - "$P/k1.log" "$OUTJ" <<'PY'
import json, re, sys
txt = open(sys.argv[1]).read()
loss = [float(m.group(2)) for m in re.finditer(r"^step (\d+) \|.*?\| loss ([0-9.]+)", txt, re.M)]
assert len(loss) >= 2, "no loss lines (see k1.log)\n" + txt[-3000:]
json.dump({"loss": loss}, open(sys.argv[2], "w"))
print("K1 losses", loss)
PY
rm -rf "$P"
