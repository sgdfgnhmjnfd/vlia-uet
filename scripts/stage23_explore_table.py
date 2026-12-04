"""Stage 23 EXPLORATORY summary: TCN rows vs pre-registered rows (paired person bootstrap, same resamples)."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage23_breakfast as B  # noqa: E402
import stage23_core as C  # noqa: E402

EXP = os.path.join(B.RES, "explore")


def load(folder, prefix):
    return {f[:-5]: json.load(open(f"{folder}/{f}")) for f in os.listdir(folder) if f.startswith(prefix)}


def main():
    vids, m, dishes, people = C.meta_all()
    pix = {p: i for i, p in enumerate(people)}
    W = C.boot_weights(len(people))
    F = {**load(C.FOLDS, "A_"), **load(C.FOLDS, "B_"), **load(f"{EXP}/folds", "A_"), **load(f"{EXP}/folds", "B_")}

    def boot(keys, K):
        y, yh, pid = [], [], []
        for kk in keys:
            d = F[kk]; y += d["y"]; yh += d["yhat"]; pid += [pix[m[v][0]] for v in d["vids"]]
        y, yh, pid = np.array(y, int), np.array(yh, int), np.array(pid, int)
        tot = np.zeros((len(people), K)); cor = np.zeros((len(people), K))
        np.add.at(tot, (pid, y), 1); np.add.at(cor, (pid, y), (y == yh).astype(float))
        return C.metrics_point(y, yh, K)["bal_acc"], C.balacc_boot(W, tot, cor)

    def rowA(row, pn):
        if row in ("T", "T2"):
            r = [boot([f"A_{row}_0_{pn}_split{k}_seed{s}" for k in range(1, 5)], 10) for s in range(3)]
            return np.mean([a for a, _ in r]), np.mean([b for _, b in r], 0)
        return boot([f"A_{row}_0_{pn}_split{k}" for k in range(1, 5)], 10)

    astar = json.load(open(f"{B.RES}/astar.json"))

    def rowB(row):
        r = [boot([f"B_{row}_{c['action']}_split{k}" for k in range(1, 5)], c["K"]) for c in astar]
        return np.mean([a for a, _ in r]), np.mean([b for _, b in r], 0)

    ci = lambda b: f"[{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]"
    L = ["# Stage 23 EXPLORATORY (not pre-registered): causal dilated TCN\n",
         "TCN: 10 causal dilated layers, 64 ch, on 1-s PCA-256 I3D; multi-task (48 fine labels + dish), 25 epochs, 3 seeds.",
         "Balanced accuracy pooled over 4 splits; 95% CI and paired differences by person bootstrap (10,000, seed 0, same resamples).",
         "Exploratory only: chosen after seeing pre-registered results; do not use as confirmatory evidence.\n"]

    fc = [json.load(open(f"{EXP}/folds/frameclf2_split{k}.json"))["test_sec_acc_raw"] for k in range(1, 5)]
    L.append(f"Per-second fine-label acc on test (48 cls): TCN raw {np.mean(fc):.3f} (per split {', '.join(f'{x:.3f}' for x in fc)}); "
             "pre-registered frame classifier raw 0.314.\n")
    L.append("## Part A (chance 0.10)\n")
    L.append("| row | " + " | ".join(C.PNAMES) + " |"); L.append("|---|" + "---|" * len(C.PNAMES))
    R = {}
    for row in ("T", "T2", "T2ens", "H-pred", "H-pred2", "S+M+H-pred", "S+M+H-pred2"):
        cells = []
        for pn in C.PNAMES:
            R[(row, pn)] = rowA(row, pn)
            cells.append(f"{R[(row, pn)][0]:.3f} {ci(R[(row, pn)][1])}")
        L.append(f"| {row}{' (mean 3 seeds)' if row in ('T', 'T2') else ''} | " + " | ".join(cells) + " |")
    L.append("\nPaired differences:\n")
    for a, b in (("T2ens", "T"), ("T2", "T"), ("H-pred2", "H-pred"), ("S+M+H-pred2", "S+M+H-pred")):
        L.append(f"- {a} - {b}: " + "; ".join(
            f"{pn} {R[(a, pn)][0] - R[(b, pn)][0]:+.3f} {ci(R[(a, pn)][1] - R[(b, pn)][1])}" for pn in C.PNAMES))
    L.append("\n## Part B MACRO over 6 actions (chance 0.292)\n")
    RB = {row: rowB(row) for row in ("SEG", "HIST-pred", "HIST-pred2", "SEG+HIST-pred", "SEG+HIST-pred2", "HIST-oracle")}
    for row, (a, b) in RB.items():
        L.append(f"- {row}: {a:.3f} {ci(b)}")
    for a, b in (("HIST-pred2", "HIST-pred"), ("SEG+HIST-pred2", "SEG+HIST-pred"), ("HIST-pred2", "SEG")):
        L.append(f"- {a} - {b}: {RB[a][0] - RB[b][0]:+.3f} {ci(RB[a][1] - RB[b][1])}")
    open(f"{EXP}/explore_summary.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
