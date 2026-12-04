#!/usr/bin/env python3
"""train_official (PREREG 895ec17b): Step 4 evaluation at the 25k milestone -> results/train_official/.

summary.md / summary.csv (8 rows + earlier rows + official checkpoint 145/300), paired.csv (N1, N2, N3 pairs: paired
bootstrap B 10,000 seed 0 over the 300 units, exact McNemar), per_task.csv, learning_curve.csv; config.json updated.
  python scripts/analyze_train_official.py
"""
import csv
import glob
import json
import math
import re
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results/train_official"
O = Path("/media/dhqg/d3/vlia_outputs/train_official")
MS = 25000
UNITS = [(t, e) for t in range(10) for e in range(30)]
NEW = {"baseline correct": ("baseline", "correct"), "VLIA I-only": ("vlia", "I-only"), "VLIA I-wrong": ("vlia", "I-wrong"),
       "baseline empty": ("baseline", "empty"), "VLIA I-para": ("vlia", "I-para"), "VLIA I-goal": ("vlia", "I-goal"),
       "baseline L-para": ("baseline", "L-para"), "baseline L-goal": ("baseline", "L-goal")}
OLD = {"official checkpoint lerobot/smolvla_libero (correct)": "/media/dhqg/d3/vlia_outputs/harness_check/ref_eval/ref_smolvla_libero/episodes/*.json",
       "old recipe baseline 25k correct": "/media/dhqg/d3/vlia_outputs/libero_goal_ablation_v1/episodes/correct_t*_e*.json",
       "old recipe VLIA 25k I-only": "/media/dhqg/d3/vlia_outputs/libero_intention_only_v1/eval/episodes/I-only_t*_e*.json",
       "old recipe VLIA 100k I-only": "/media/dhqg/d3/vlia_outputs/train_100k/eval/vlia_100000/I-only/episodes/I-only_t*_e*.json"}


def load(pattern):
    d = {}
    for f in glob.glob(pattern):
        r = json.load(open(f))
        d[(r["task"], r["episode"])] = r
    bad = [k for k, r in d.items() if r.get("seed") != 1000 + k[1]]
    assert not bad, f"{pattern}: seed != 1000 + e on {len(bad)} units"
    return d


def wilson(k, n, z=1.959964):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar(a, b):
    n10, n01 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n = n10 + n01
    return n10, n01, (min(1.0, 2 * sum(math.comb(n, i) for i in range(min(n10, n01) + 1)) / 2 ** n) if n else 1.0)


def main():
    rows = {}
    for lab, (m, c) in NEW.items():
        rows[lab] = load(str(O / f"eval/{m}_{MS}/episodes/{c}_t*_e*.json"))
    for lab, p in OLD.items():
        rows[lab] = load(p)
    V = {}
    for lab, d in rows.items():
        miss = [u for u in UNITS if u not in d]
        assert not miss, f"{lab}: {len(miss)} units missing"
        V[lab] = np.array([int(d[u]["success"]) for u in UNITS])
    rng = np.random.default_rng(0)
    BI = rng.integers(0, len(UNITS), size=(10000, len(UNITS)))
    # summary
    with (RES / "summary.csv").open("w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["row", "success", "n", "rate", "wilson_lo", "wilson_hi"])
        for lab, v in V.items():
            lo, hi = wilson(v.sum(), len(v))
            w.writerow([lab, int(v.sum()), len(v), v.mean(), lo, hi])
    pairs = [("N1", "VLIA I-only", "VLIA I-wrong", "primary: CI lower > 0"),
             ("N2", "baseline correct", "old recipe baseline 25k correct", "primary: CI lower > 0"),
             ("N3", "VLIA I-only", "baseline correct", "descriptive, |diff| < 5 pp = tie"),
             ("N3", "VLIA I-para", "baseline L-para", "descriptive, |diff| < 5 pp = tie"),
             ("N3", "VLIA I-goal", "baseline L-goal", "descriptive, |diff| < 5 pp = tie"),
             ("N3", "VLIA I-only", "baseline empty", "descriptive, |diff| < 5 pp = tie"),
             ("N3", "VLIA I-only", "old recipe VLIA 25k I-only", "descriptive, |diff| < 5 pp = tie"),
             ("N3", "VLIA I-only", "old recipe VLIA 100k I-only", "descriptive, |diff| < 5 pp = tie"),
             ("N3", "baseline correct", "official checkpoint lerobot/smolvla_libero (correct)", "descriptive, |diff| < 5 pp = tie"),
             ("N3", "VLIA I-only", "official checkpoint lerobot/smolvla_libero (correct)", "descriptive, |diff| < 5 pp = tie")]
    P = []
    for rule, a, b, note in pairs:
        d = V[a][BI].mean(1) - V[b][BI].mean(1)
        lo, hi = np.percentile(d, [2.5, 97.5])
        n10, n01, p = mcnemar(V[a], V[b])
        diff = V[a].mean() - V[b].mean()
        if rule == "N3":
            verdict = "tie (< 5 pp)" if abs(diff) < 0.05 else ("A higher" if diff > 0 else "B higher")
        else:
            verdict = "PASS" if lo > 0 else "FAIL"
        P.append({"rule": rule, "A": a, "B": b, "A_succ": int(V[a].sum()), "B_succ": int(V[b].sum()), "diff_pp": 100 * diff,
                  "ci_lo_pp": 100 * lo, "ci_hi_pp": 100 * hi, "A_only": n10, "B_only": n01, "mcnemar_p": p, "verdict": verdict, "note": note})
    with (RES / "paired.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(P[0])); w.writeheader(); w.writerows(P)
    with (RES / "per_task.csv").open("w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["row"] + [f"t{t}" for t in range(10)])
        for lab, v in V.items():
            w.writerow([lab] + [int(v[t * 30:(t + 1) * 30].sum()) for t in range(10)])
    # learning curve: loss100 at every 2,500 steps from the training logs
    lc = []
    for m in ("vlia", "baseline"):
        seen = {}
        for line in open(f"/media/dhqg/d3/logs/train_official_{m}.log"):
            mm = re.match(r"step (\d+) \| .*loss100 ([0-9.]+) \| lr ([0-9.e-]+)", line)
            if mm and int(mm.group(1)) % 2500 == 0 and int(mm.group(1)) > 0:
                seen[int(mm.group(1))] = (float(mm.group(2)), float(mm.group(3)))
        lc += [{"model": m, "step": s, "loss100": l, "lr": r} for s, (l, r) in sorted(seen.items())]
    with (RES / "learning_curve.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "step", "loss100", "lr"]); w.writeheader(); w.writerows(lc)
    # markdown
    md = ["# train_official: recipe R* (VLM frozen), 25k, LIBERO-10, 300 units", "",
          "PREREG sha256 `895ec17b9ddcb11612874e5835bd7f2a6cde3b15e33efa5b00756602623e0a4f` (commit bdb9947). Units: task t × "
          "init state e (e < 30), seed 1000 + e, 520 steps, same harness for every row. Rows 1–8 = Step 4 order at the 25k "
          "milestone; other rows are earlier runs on the same units (not rerun).", "",
          "| row | success | rate | Wilson 95% |", "|---|---:|---:|---|"]
    for lab, v in V.items():
        lo, hi = wilson(v.sum(), len(v))
        md.append(f"| {lab} | {v.sum()}/{len(v)} | {100 * v.mean():.1f}% | {100 * lo:.1f}–{100 * hi:.1f} |")
    md += ["", "Paired comparisons (same 300 units; bootstrap B 10,000 seed 0; exact McNemar):", "",
           "| rule | A − B | diff (pp) | 95% CI | A-only / B-only | McNemar p | verdict |", "|---|---|---:|---|---:|---:|---|"]
    for r in P:
        md.append(f"| {r['rule']} | {r['A']} − {r['B']} | {r['diff_pp']:+.1f} | {r['ci_lo_pp']:+.1f} … {r['ci_hi_pp']:+.1f} | "
                  f"{r['A_only']} / {r['B_only']} | {r['mcnemar_p']:.3g} | {r['verdict']} |")
    md += ["", "Per task (successes of 30):", "", "| row | " + " | ".join(f"t{t}" for t in range(10)) + " |", "|---|" + "---:|" * 10]
    for lab, v in V.items():
        md.append(f"| {lab} | " + " | ".join(str(int(v[t * 30:(t + 1) * 30].sum())) for t in range(10)) + " |")
    md += ["", "Loss (mean of the last 100 steps):", "", "| step | " + " | ".join(str(s) for s in sorted({x['step'] for x in lc})) + " |",
           "|---|" + "---:|" * len({x['step'] for x in lc})]
    for m in ("vlia", "baseline"):
        d = {x["step"]: x["loss100"] for x in lc if x["model"] == m}
        md.append(f"| {m} | " + " | ".join(f"{d[s]:.3f}" if s in d else "" for s in sorted({x['step'] for x in lc})) + " |")
    (RES / "summary.md").write_text("\n".join(md) + "\n")
    cfg = json.loads((RES / "config.json").read_text())
    cfg["evaluation"] = {"milestone": MS, "units": 300, "rows": {k: int(v.sum()) for k, v in V.items()},
                         "N1": [r for r in P if r["rule"] == "N1"][0], "N2": [r for r in P if r["rule"] == "N2"][0]}
    (RES / "config.json").write_text(json.dumps(cfg, indent=1, default=float))
    print("\n".join(md))


if __name__ == "__main__":
    main()
