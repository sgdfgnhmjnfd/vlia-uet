#!/usr/bin/env python3
"""Stage 24 part 2 (exploratory, paper only, OPTIONAL): SigLIP + I3D fusion on Breakfast Part A (dish), Stage 23b cache.

No new extraction. Same 492 videos, same 32 grid frames, same 4 official splits, same S+M vector (partA_vecs),
same linear classifier (stage23_core.fit_linear), same person bootstrap (boot_weights seed 0, 10,000) as Stage 23b
(commit 8bebb10). Imports Stage 23/23b code read only; writes only to OUT.
  S24_BF_SCRIPTS=<dir with stage23b_siglip.py> python stage24_fusion_breakfast.py
"""
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.environ["S24_BF_SCRIPTS"])
import stage23_breakfast as B  # noqa: E402
import stage23_core as C  # noqa: E402
import stage23b_siglip as S  # noqa: E402

OUT = os.path.expanduser(os.environ.get("S24_OUT", "~/vlia-nha/breakfast/results/stage24_fusion"))
ROWS = {"siglip": ("siglip",), "i3d": ("i3d",), "cat": ("siglip", "i3d")}  # S+M of each, concatenated for "cat"


def main():
    t0 = time.time()
    assert os.path.exists(f"{OUT}/PREREG.md") and os.path.exists(f"{OUT}/prereg_hash.txt"), "write + hash PREREG.md first"
    uv = [r["vid"] for r in S.used_videos()]
    vids, m, dishes, people = C.meta_all()
    dix, pix = {d: i for i, d in enumerate(dishes)}, {p: i for i, p in enumerate(people)}
    sp = B.read_splits()
    W = C.boot_weights(len(people))
    res = {}  # (row, pn) -> lists y, yhat, pid
    for k in range(1, 5):
        tr = [v for v in sp[k]["train"] if v in set(uv)]
        te = [v for v in sp[k]["test"] if v in set(uv)]
        assert not ({m[v][0] for v in tr} & {m[v][0] for v in te})
        ytr = np.array([dix[m[v][2]] for v in tr]); yte = np.array([dix[m[v][2]] for v in te])
        gtr = np.array([m[v][0] for v in tr])
        D = {f: {v: S.load_feat_cache(f, v) for v in tr + te} for f in ("siglip", "i3d")}
        for v in tr + te:
            assert np.array_equal(D["siglip"][v]["grid_idx"], D["i3d"][v]["grid_idx"])
        for pi, pn in enumerate(C.PNAMES):
            def sm(f, v):
                d = D[f][v]
                Sv, md, _ = S.partA_vecs(d["grid_idx"], d["grid_z"].astype(np.float32), C.prefix_n(int(d["T"]), C.PS[pi]))
                return np.concatenate([Sv, md])
            for row, fs in ROWS.items():
                X = lambda vs: np.stack([np.concatenate([sm(f, v) for f in fs]) for v in vs])
                yhat, info = C.fit_linear(X(tr), ytr, gtr, X(te))
                r = res.setdefault((row, pn), {"y": [], "yhat": [], "pid": [], "C": []})
                r["y"] += yte.tolist(); r["yhat"] += list(map(int, yhat)); r["pid"] += [pix[m[v][0]] for v in te]
                r["C"].append(info["C"])
                print(time.strftime("%H:%M:%S"), f"split{k} {row} {pn} bal {C.metrics_point(yte, yhat, 10)['bal_acc']:.3f}", flush=True)
        del D
    point, bs = {}, {}
    for key, r in res.items():
        y, yh, pid = (np.array(r[x], int) for x in ("y", "yhat", "pid"))
        tot, cor = np.zeros((len(people), 10)), np.zeros((len(people), 10))
        np.add.at(tot, (pid, y), 1); np.add.at(cor, (pid, y), (y == yh).astype(float))
        point[key], bs[key] = C.metrics_point(y, yh, 10)["bal_acc"], C.balacc_boot(W, tot, cor)
    # G0: siglip and i3d rows must reproduce Stage 23b accuracy_partA.csv (S+M, same features) within 0.002
    ref = {(r["feature"], r["p"]): float(r["bal_acc"]) for r in csv.DictReader(open(f"{S.RES}/accuracy_partA.csv")) if r["row"] == "S+M"}
    g0 = {f"{f}|{pn}": (round(point[(f, pn)], 3), round(ref[(f, pn)], 3)) for f in ("siglip", "i3d") for pn in C.PNAMES}
    g0_pass = all(abs(point[(f, pn)] - ref[(f, pn)]) <= 0.002 for f in ("siglip", "i3d") for pn in C.PNAMES)
    d = bs[("cat", "p25")] - bs[("siglip", "p25")]
    hb = (point[("cat", "p25")] - point[("siglip", "p25")], *np.percentile(d, [2.5, 97.5]))
    hb_pass = hb[0] > 0 and hb[1] > 0
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/bang_ket_hop_breakfast.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["row", "p", "bal_acc", "ci_lo", "ci_hi", "C_per_split"])
        for (row, pn), v in point.items():
            w.writerow([row, pn, v, *np.percentile(bs[(row, pn)], [2.5, 97.5]), res[(row, pn)]["C"]])
    cell = lambda row, pn: f"{point[(row, pn)]:.3f} [{np.percentile(bs[(row, pn)], 2.5):.2f}, {np.percentile(bs[(row, pn)], 97.5):.2f}]"
    md = ["# Stage 24 part 2 (exploratory): SigLIP + I3D fusion, Breakfast Part A (S+M), 492 videos", "",
          f"Balanced accuracy, chance 0.10, 4 official splits pooled, 95% CI person bootstrap 10,000. PREREG sha256 "
          f"{open(f'{OUT}/prereg_hash.txt').read().split()[0]}.", "",
          "| row | " + " | ".join(C.PNAMES) + " |", "|---|" + "---|" * len(C.PNAMES)]
    md += [f"| {row} S+M | " + " | ".join(cell(row, pn) for pn in C.PNAMES) + " |" for row in ROWS]
    md += ["", f"- G0 reproduce Stage 23b S+M (±0.002): {'PASS' if g0_pass else 'FAIL ' + str(g0)}",
           f"- HB-F cat − siglip @p25: {hb[0]:+.3f} [{hb[1]:+.3f}, {hb[2]:+.3f}] → {'PASS' if hb_pass else 'FAIL'}", ""]
    open(f"{OUT}/summary.md", "w").write("\n".join(md) + "\n")
    json.dump({"g0": g0, "g0_pass": g0_pass, "HB-F": {"diff": hb[0], "ci": hb[1:], "pass": hb_pass},
               "seconds": time.time() - t0}, open(f"{OUT}/config.json", "w"), indent=1, default=float)
    print("\n".join(md))


if __name__ == "__main__":
    main()
