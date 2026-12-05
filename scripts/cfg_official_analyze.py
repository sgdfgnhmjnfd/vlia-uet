#!/usr/bin/env python3
"""cfg_official_300 analysis (PREREG results/cfg_official_300/PREREG.md, section Analysis). Run with the lerobot venv
python (imports paired_bootstrap from the harness). Writes summary.md/csv, paired.csv, per_task.csv, config.json."""
from __future__ import annotations

import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from libero_goal_ablation import paired_bootstrap  # noqa: E402

O = Path("/media/dhqg/d3/vlia_outputs/cfg_official_300")
EV = Path("/media/dhqg/d3/vlia_outputs/train_official/eval")
RES = ROOT / "results/cfg_official_300"
UNITS = [(t, e) for t in range(10) for e in range(30) if (t, e) != (8, 29)]
N = len(UNITS)
OLD = {"C": 51, "F": 35, "F-ask": 50, "G": 3}  # old-recipe VLIA 25k, Table 4.13 (/299)
NAMES = {"C": "E2E-sup-p25-CL-official", "F": "E2E-F-official", "F-ask": "E2E-F-ask-official", "G": "E2E-G-official",
         "I-only": "I-only-official", "I-wrong": "I-wrong-official", "correct": "correct-official (baseline)"}


def load(d: Path, c: str) -> dict:
    r = {}
    for f in glob.glob(str(d / f"{c}_t*_e*.json")):
        j = json.load(open(f))
        r[(j["task"], j["episode"])] = bool(j["success"])
    return r


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def main() -> int:
    ep = O / "rollouts/episodes"
    R = {"C": load(ep, "E2E-sup-p25-CL"), "F": load(ep, "E2E"), "G": load(ep, "E2E-gen-p25"),
         "I-only": load(EV / "vlia_25000/episodes", "I-only"), "I-wrong": load(EV / "vlia_25000/episodes", "I-wrong"),
         "correct": load(EV / "baseline_25000/episodes", "correct")}
    for k, v in R.items():
        miss = [u for u in UNITS if u not in v]
        assert not miss, (k, miss[:3])
    F = json.load(open(O / "f/e2e_tokens.json"))
    key = lambda u: f"{u[0]},{u[1]}"  # noqa: E731
    R["F-ask"] = {u: (R["I-only"][u] if F["ask"][key(u)] else R["F"][u]) for u in UNITS}
    right = {"C": {(int(r["t"]), int(r["e"])): r["correct"] == "1" for r in csv.DictReader(open(O / "c/c_predictions_p25.csv"))},
             "F": {u: bool(F["correct"][key(u)]) for u in UNITS},
             "G": {u: bool(v) for u, v in ((tuple(map(int, k.split(","))), v) for k, v in
                                           json.load(open(RES / "g_sentence_score.json"))["correct"].items())}}
    X = {k: np.array([R[k][u] for u in UNITS], float) for k in R}
    order = ["C", "F", "F-ask", "G", "I-only", "I-wrong", "correct"]

    summ = []
    for k in order:
        s = int(X[k].sum())
        lo, hi = wilson(s, N)
        summ.append({"row": NAMES[k], "short": k, "success": s, "n": N, "pct": round(100 * s / N, 1), "wilson_lo": round(lo, 1),
                     "wilson_hi": round(hi, 1), "old_25k": OLD.get(k, ""), "minus_old": (s - OLD[k]) if k in OLD else ""})
    paired = []
    for k in ["C", "F", "F-ask", "G"]:
        for ref in ["I-only", "I-wrong", "correct"]:
            d = X[k] - X[ref]
            m, lo, hi = paired_bootstrap(d)
            b = int(((X[k] == 1) & (X[ref] == 0)).sum())
            c = int(((X[k] == 0) & (X[ref] == 1)).sum())
            p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
            paired.append({"row": k, "vs": ref, "diff_pp": round(100 * m, 1), "ci_lo": round(100 * lo, 1), "ci_hi": round(100 * hi, 1),
                           "b_row_only": b, "c_ref_only": c, "mcnemar_p": float(f"{p:.3g}"), "tie_lt5pp": abs(100 * m) < 5})
    per_task = [{"task": t, "n": sum(1 for u in UNITS if u[0] == t), **{k: int(sum(R[k][u] for u in UNITS if u[0] == t)) for k in order}}
                for t in range(10)]
    split = {}
    for k in ["C", "F", "G"]:
        a = [R[k][u] for u in UNITS if right[k][u]]
        b = [R[k][u] for u in UNITS if not right[k][u]]
        split[k] = {"right_task_n": len(a), "right_task_success": int(sum(a)), "wrong_task_n": len(b), "wrong_task_success": int(sum(b))}
    two = {f"C{a}_Ionly{b}": int(((X['C'] == a) & (X['I-only'] == b)).sum()) for a in (1, 0) for b in (1, 0)}

    def wcsv(name, rows):
        with open(RES / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    wcsv("summary.csv", summ)
    wcsv("paired.csv", paired)
    wcsv("per_task.csv", per_task)
    gchk = json.load(open(RES / "g_check.json"))
    cfg = {"prereg_sha256": "d4798b2d7d908a1a6cef2544185bad6a6270515e10bf8f8330959fc29608e278", "units": N, "missing_unit": "8,29",
           "checkpoint": "train_official/vlia/intention_only/seed_1000/checkpoint_025000", "VLIA_RECIPE": "official",
           "token_table": "/media/dhqg/d3/vlia_outputs/train_100k/eval_token_table.npz",
           "episodes": str(ep), "controls": str(EV), "gate_C": "299/299 equal bosung, 298 correct",
           "gate_F": {"tau": F["tau"], "asks": int(sum(F["ask"].values())), "correct": int(sum(F["correct"].values()))},
           "g_check_equal": gchk["equal"], "g_sentence_correct": int(sum(right["G"].values())),
           "bootstrap": {"B": 10000, "seed": 0}, "split_by_route_choice": split, "c_vs_ionly_2x2": two}
    (RES / "config.json").write_text(json.dumps(cfg, indent=1))

    L = ["# cfg_official_300: C, F, F-ask and G on the official-recipe VLIA 25k", "",
         f"PREREG sha256 `{cfg['prereg_sha256']}`. {N} units (unit 8,29 has no demo). Descriptive; no pass/fail rule. "
         "Ties: |difference| < 5 points.", "",
         f"Gates: C 299/299 equal to bosung (298 correct). F tokens/asks/correct equal to Stage 12 (τ {F['tau']:.6f}, "
         f"{cfg['gate_F']['asks']} asks, {cfg['gate_F']['correct']} correct). G regeneration check {gchk['equal']}/20 byte-equal; "
         f"G sentences scored correct {cfg['g_sentence_correct']}/{N}.", "",
         "| Row | Success /299 | % [Wilson 95%] | Old 25k | Δ old |", "|---|---|---|---|---|"]
    for s in summ:
        L.append(f"| {s['row']} | {s['success']} | {s['pct']} [{s['wilson_lo']}, {s['wilson_hi']}] | {s['old_25k']} | {s['minus_old']} |")
    L += ["", "Paired differences (bootstrap 95%, exact McNemar; b = only the row succeeds, c = only the reference):", "",
          "| Row | vs | Δ pp [95%] | b / c | p | tie |", "|---|---|---|---|---|---|"]
    for p in paired:
        L.append(f"| {p['row']} | {p['vs']} | {p['diff_pp']:+.1f} [{p['ci_lo']}, {p['ci_hi']}] | {p['b_row_only']} / {p['c_ref_only']} | "
                 f"{p['mcnemar_p']} | {'yes' if p['tie_lt5pp'] else 'no'} |")
    L += ["", "Success by whether the route picked the right task:", ""]
    for k, v in split.items():
        L.append(f"- {k}: right task {v['right_task_success']}/{v['right_task_n']}, wrong task {v['wrong_task_success']}/{v['wrong_task_n']}")
    L += ["", f"C vs I-only 2×2: both succeed {two['C1_Ionly1']}, only C {two['C1_Ionly0']}, only I-only {two['C0_Ionly1']}, "
          f"neither {two['C0_Ionly0']}.", "", "Per task: `per_task.csv`. Interruptions: `DEVIATIONS.md`.",
          "", "Limitation (fixed in the PREREG): the input demo videos are episodes R* was trained on; only C/F/G read them."]
    (RES / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
