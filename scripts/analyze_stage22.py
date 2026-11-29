#!/usr/bin/env python3
"""Stage 22 Step 4 analysis (PREREG 987e52c6): S7414 gold k, leave-one-block-out LogReg (Stage 18 code path),
balanced accuracy, block-stratified bootstrap (B 10,000, seed 0); rules R0, R2, R3. Writes recog.csv, per_task.csv
(per class / block), summary.md, config.json.
  python scripts/analyze_stage22.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/media/dhqg/d3/vlia-ego/scripts")
import stage18_scene_motion as S18  # noqa: E402

ROOT = Path("/media/dhqg/d3/datasets/habit/full")
RES = Path(__file__).resolve().parents[1] / "results/stage22_habit_supervisor"
FE = Path("/media/dhqg/d3/vlia_outputs/stage22_features")
WIN = ["S", "M_end-2s", "M_end-1s", "M_end"]
VIEWS, FEATS, K, B = ("front_view", "human_front_view"), ("videomae", "siglip"), 4, 10000


def block(e):
    p = e["input_key"][1].split("/")
    return "/".join(p[-5:-2])  # date/id/block


def bal(y, p):
    return float(np.mean([np.mean(p[y == c] == c) for c in range(K) if (y == c).any()]))


def oof(X, y, g):
    pred, Cs = np.empty(len(y), int), {}
    for b in np.unique(g):
        tr, te = g != b, g == b
        C, *_ = S18.choose_C(X[tr], y[tr], g[tr], K, bal)
        Cs[b] = C
        pred[te] = S18.fit_predict(X[tr], y[tr], X[te], C, K).argmax(1)
    return pred, Cs


def boot_idx(g, rng):
    idx = [np.where(g == b)[0] for b in np.unique(g)]
    return np.concatenate([rng.choice(i, len(i)) for i in idx])


def main():
    gold = {int(r["episode_index"]): int(r["k_from_robot_left"]) - 1 for r in csv.DictReader(open(RES / "k_gold_S7414.csv"))}
    blk = {e["episode_index"]: block(e) for e in map(json.loads, open(ROOT / "meta/episodes.jsonl")) if e["sid"] == "S7414"}
    eps = sorted(e for e in gold if all((FE / f"{e:06d}_{v}.npz").exists() for v in VIEWS))
    assert len(eps) == len(gold), f"features missing for {len(gold) - len(eps)} gold episodes"
    y, g = np.array([gold[e] for e in eps]), np.array([blk[e] for e in eps])
    D = {(e, v): np.load(FE / f"{e:06d}_{v}.npz") for e in eps for v in VIEWS}
    short = {w: int(sum(D[(e, "front_view")]["short"][WIN.index(w)] for e in eps)) for w in WIN}
    P, rows = {}, []
    for f in FEATS:
        for v in VIEWS:
            for w in WIN:
                X = np.stack([D[(e, v)][f][WIN.index(w)] for e in eps]).astype(np.float64)
                p, Cs = oof(X, y, g)
                P[(f, v, w)] = p
                for e, yy, pp, gg in zip(eps, y, p, g):
                    rows.append({"feature": f, "view": v, "window": w, "episode_index": e, "block": gg, "k": yy + 1, "pred": pp + 1})
                print(f, v, w, f"bal_acc {bal(y, p):.3f}", Cs, flush=True)
    with (RES / "recog.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    rng = np.random.default_rng(0)
    BI = [boot_idx(g, rng) for _ in range(B)]
    ci = lambda fn: tuple(np.percentile([fn(i) for i in BI], [2.5, 97.5]))
    tab = {}
    for key, p in P.items():
        tab[key] = (bal(y, p), *ci(lambda i: bal(y[i], p[i])))
    m = ("videomae", "front_view")
    S, M1, ME = P[(*m, "S")], P[(*m, "M_end-1s")], P[(*m, "M_end")]
    d2 = [bal(y[i], M1[i]) - bal(y[i], S[i]) for i in BI]
    r = {"R0": {"S": tab[(*m, "S")][0], "threshold": 0.35, "pass": tab[(*m, "S")][0] <= 0.35},
         "R2": {"diff": bal(y, M1) - bal(y, S), "ci": list(np.percentile(d2, [2.5, 97.5])),
                "pass": bal(y, M1) - bal(y, S) > 0 and np.percentile(d2, 2.5) > 0},
         "R3": {"M_end-1s": bal(y, M1), "M_end": bal(y, ME), "ratio": bal(y, M1) / max(bal(y, ME), 1e-9),
                "pass": bal(y, M1) >= 0.8 * bal(y, ME)}}
    with (RES / "per_task.csv").open("w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(["feature", "view", "window", "group", "value", "n", "recall_or_acc"])
        for (f, v, w), p in P.items():
            for c in range(K):
                wr.writerow([f, v, w, "class", c + 1, int((y == c).sum()), float(np.mean(p[y == c] == c))])
            for b in np.unique(g):
                wr.writerow([f, v, w, "block", b, int((g == b).sum()), bal(y[g == b], p[g == b])])
    md = ["# Stage 22: HABIT S7414 (donut), who-wants-which from the person's pointing", "",
          f"Gold k: {len(eps)} episodes (2 annotators agree, kappa 0.990), K = 4, chance 25%. Leave-one-block-out (5 blocks), "
          "balanced accuracy, 95% CI = block-stratified bootstrap over episodes. Anchor = end of pointing (DEVIATIONS 10). "
          f"Shortened windows (start clipped at frame 0, front_view): {short}.", "",
          "| feature | view | " + " | ".join(WIN) + " |", "|---|---|" + "---:|" * len(WIN)]
    for f in FEATS:
        for v in VIEWS:
            md.append(f"| {f} | {v} | " + " | ".join(f"{100 * tab[(f, v, w)][0]:.1f} ({100 * tab[(f, v, w)][1]:.0f}–{100 * tab[(f, v, w)][2]:.0f})" for w in WIN) + " |")
    md += ["", "Rules (VideoMAE, front_view):", "",
           f"- R0 S ≤ 35%: S = {100 * r['R0']['S']:.1f}% → {'PASS' if r['R0']['pass'] else 'FAIL'}",
           "- R1: dropped (DEVIATIONS 10)",
           f"- R2 M(end−1 s) − S > 0, CI lower > 0: {100 * r['R2']['diff']:+.1f} ({100 * r['R2']['ci'][0]:+.1f} … {100 * r['R2']['ci'][1]:+.1f}) → {'PASS' if r['R2']['pass'] else 'FAIL'}",
           f"- R3 M(end−1 s) ≥ 0.8 × M(end): {100 * r['R3']['M_end-1s']:.1f} vs {100 * r['R3']['M_end']:.1f} (ratio {r['R3']['ratio']:.2f}) → {'PASS' if r['R3']['pass'] else 'FAIL'}", ""]
    a8 = [r for r in csv.DictReader(open(RES / "anchors.csv")) if r["sid"] == "S8789"]
    pl = np.array([int(r["point_end"]) for r in a8]) / 10
    md += ["S8789 (descriptive only, no model; DEVIATIONS 11): "
           f"{len(a8)} episodes; pointing lasts to the episode end in {sum(r['point_end'] == r['length'] for r in a8)}/{len(a8)}; "
           f"pointing length {pl.min():.1f} / {np.median(pl):.1f} / {pl.max():.1f} s (min / median / max).", ""]
    (RES / "summary.md").write_text("\n".join(md) + "\n")
    (RES / "config.json").write_text(json.dumps({"prereg_sha256": "987e52c640f023befe088bbe7d29da303e5edf0383d9da223daeba8a44fb35f2",
                                                 "n": len(eps), "blocks": {b: int((g == b).sum()) for b in np.unique(g)},
                                                 "C_grid": S18.C_GRID, "bootstrap": B, "rules": r, "short_windows": short,
                                                 "code_path": "vlia-ego 4942b23 stage18/19"}, indent=1, default=float))
    print("\n".join(md))


if __name__ == "__main__":
    main()
