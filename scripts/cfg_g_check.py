#!/usr/bin/env python3
"""cfg_official_300, row G (PREREG results/cfg_official_300/PREREG.md, row 4).

score : sentence correctness of the registered G2 p=25 sentences on the 299 units (nearest_task == true_task),
        and check that unit_sentences.json E2E-gen-p25 rows equal those sentences.
check : regenerate 20 units (2 per task, seed 0) with the Stage 14b code (a469873, unchanged, imported) into a fresh
        work folder, list step included; all 20 must equal the stored sentence byte for byte. Exit 3 otherwise.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
O = Path("/media/dhqg/d3/vlia_outputs/cfg_official_300")
RES = ROOT / "results/cfg_official_300"
UNITS = [(t, e) for t in range(10) for e in range(30) if (t, e) != (8, 29)]


def stored() -> dict:
    rows = csv.DictReader(open(ROOT / "results/stage14b_generate_variants/sentences_G2.csv"))
    return {(int(r["task"]), int(r["demo"])): r for r in rows if int(r["p"]) == 25}


def cmd_score() -> int:
    s = stored()
    us = json.loads((ROOT / "results/train_100k/unit_sentences.json").read_text())["rows"]["E2E-gen-p25"]
    same = sum(us[f"{t},{e}"]["token_text"] == s[(t, e)]["sentence"] and us[f"{t},{e}"]["reuse"] is None for t, e in UNITS)
    ok = {f"{t},{e}": int(s[(t, e)]["nearest_task"]) == int(s[(t, e)]["true_task"]) == t for t, e in UNITS}
    out = {"units": len(UNITS), "unit_sentences_equal_csv": same, "sentence_correct": sum(ok.values()), "correct": ok}
    (RES / "g_sentence_score.json").write_text(json.dumps(out, indent=1))
    print(f"G sentences: {len(UNITS)} units, unit_sentences == csv {same}, correct (nearest task) {sum(ok.values())}")
    return 0 if same == len(UNITS) else 3


def cmd_check() -> int:
    import run_stage14b_variants as V
    import run_stage14_generate as S

    V.WORK = O / "g_check"
    (V.WORK / "G2_lists").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    pick = []
    for t in range(10):
        es = [e for e in range(30) if (t, e) in UNITS]
        pick += [(t, int(e)) for e in sorted(rng.choice(es, 2, replace=False))]
    s, orig = stored(), S.originals()
    scenes = {t: V.scene_of(t, orig) for t in range(10)}
    w, rows = V.Writer(), []
    for t, e in pick:
        prompt, extra = V.prompt_for("G2", t, e, w, orig, scenes)
        raw = w(V.frames(t, e, 25), prompt)
        new = S.clean_sentence(raw)
        rows.append({"task": t, "demo": e, "equal": new == s[(t, e)]["sentence"], "new": new, "stored": s[(t, e)]["sentence"]})
        print(t, e, rows[-1]["equal"], new, flush=True)
    n = sum(r["equal"] for r in rows)
    (RES / "g_check.json").write_text(json.dumps({"units": pick, "equal": n, "rows": rows}, indent=1))
    print(f"G check: {n}/20 byte-equal")
    return 0 if n == 20 else 3


if __name__ == "__main__":
    sys.exit({"score": cmd_score, "check": cmd_check}[sys.argv[1]]())
