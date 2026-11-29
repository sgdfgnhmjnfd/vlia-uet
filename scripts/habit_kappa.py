#!/usr/bin/env python3
"""Stage 22: inter-annotator agreement on k (S7414, first pointing), Trang vs Hung.

Usable unit = both gave k in 1..4 and neither ticked unclear. Cohen's kappa (unweighted, 4 classes) with a bootstrap
95% CI (B = 10,000, seed 0) over episodes. Gold k = agreed units only (disagreements excluded, DEVIATIONS 2).
Writes kappa_S7414.json, confusion_S7414.csv, disagreements_S7414.csv, k_gold_S7414.csv.
  python3 scripts/habit_kappa.py
"""
import csv
import json
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[1] / "results/stage22_habit_supervisor"
SID = "S7414"


def load(who):
    return {int(r["episode_index"]): r for r in csv.DictReader(open(RES / f"label_{SID}_{who}.csv"))}


def kappa(a, b, K=4):
    m = np.zeros((K, K))
    for x, y in zip(a, b):
        m[x - 1, y - 1] += 1
    n = m.sum()
    po = np.trace(m) / n
    pe = (m.sum(1) @ m.sum(0)) / n ** 2
    return (po - pe) / (1 - pe), po, m


def main():
    T, H = load("trang"), load("hung")
    assert set(T) == set(H), "episode sets differ"
    eps = sorted(T)
    k = lambda r: int(r["k_from_robot_left"]) if r["k_from_robot_left"].strip() in "1234" and r["k_from_robot_left"].strip() else None
    unc = lambda r: bool(r["unclear"].strip())
    miss = {w: [e for e in eps if k(D[e]) is None and not unc(D[e])] for w, D in (("trang", T), ("hung", H))}
    use = [e for e in eps if k(T[e]) and k(H[e]) and not unc(T[e]) and not unc(H[e])]
    a, b = np.array([k(T[e]) for e in use]), np.array([k(H[e]) for e in use])
    kp, po, m = kappa(a, b)
    rng = np.random.default_rng(0)
    bs = [kappa(a[i], b[i])[0] for i in rng.integers(0, len(a), size=(10000, len(a)))]
    # sensitivity: unclear / blank as a 5th class, all 306 episodes
    c5 = lambda r: 0 if (unc(r) or k(r) is None) else k(r)
    a5, b5 = np.array([c5(T[e]) for e in eps]), np.array([c5(H[e]) for e in eps])
    k5 = kappa(a5 + 1, b5 + 1, K=5)[0]
    out = {"sid": SID, "episodes": len(eps), "unclear_trang": sum(unc(T[e]) for e in eps), "unclear_hung": sum(unc(H[e]) for e in eps),
           "unlabelled_not_unclear": {w: len(v) for w, v in miss.items()}, "usable_both": len(use),
           "agree": int((a == b).sum()), "agreement": po, "kappa": kp,
           "kappa_ci95_bootstrap": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
           "kappa_5class_unclear_as_class_all_episodes": k5,
           "abs_diff_hist": {str(d): int((np.abs(a - b) == d).sum()) for d in range(4)},
           "gold_n": int((a == b).sum()), "gold_k_counts": {str(c): int(((a == b) & (a == c)).sum()) for c in range(1, 5)}}
    (RES / f"kappa_{SID}.json").write_text(json.dumps(out, indent=1))
    with (RES / f"confusion_{SID}.csv").open("w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["trang\\hung", 1, 2, 3, 4])
        for i in range(4):
            w.writerow([i + 1] + [int(x) for x in m[i]])
    with (RES / f"disagreements_{SID}.csv").open("w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["episode_index", "k_trang", "k_hung", "unclear_trang", "unclear_hung", "note_trang", "note_hung"])
        for e in eps:
            if e in use and k(T[e]) == k(H[e]):
                continue
            w.writerow([e, k(T[e]) or "", k(H[e]) or "", int(unc(T[e])), int(unc(H[e])), T[e]["note"], H[e]["note"]])
    with (RES / f"k_gold_{SID}.csv").open("w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["episode_index", "k_from_robot_left"])
        for e in use:
            if k(T[e]) == k(H[e]):
                w.writerow([e, k(T[e])])
    print(json.dumps(out, indent=1)); print("confusion (rows Trang, cols Hung):\n", m.astype(int))


if __name__ == "__main__":
    main()
