#!/usr/bin/env bash
# exit 0 only if <ckpt> loads: pretrained_model/{model.safetensors,config.json} read in full, training_state.pt loads.
set -euo pipefail
python - "$1" <<'PY'
import json, sys, torch
from pathlib import Path
from safetensors.torch import load_file
c = Path(sys.argv[1]); m = c / "pretrained_model"
w = load_file(str(m / "model.safetensors"))
assert len(w) > 0 and all(torch.isfinite(v).all() for v in w.values() if v.is_floating_point()), "bad weights"
cfg = json.loads((m / "config.json").read_text())
assert cfg["input_features"]["observation.state"]["shape"] == [8] and cfg["empty_cameras"] == 0, "not recipe R*"
st = torch.load(c / "training_state.pt", map_location="cpu", weights_only=False)
assert "optimizer" in st and "scheduler" in st, "incomplete training state"
print("verified", c)
PY
