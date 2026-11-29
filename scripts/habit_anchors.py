#!/usr/bin/env python3
"""Stage 22 Step 3: time anchors from the subtask (pedal) labels, as the prompt defines them.

t_point = first frame of the first human pointing subtask (human_role_subtask_index: S7414 44 "Point to one donut",
S8789 43 "points to an Airtight Container"); t_reach = first frame of the robot pick subtask (low_level_task_index:
S7414 40 "Pick up ... Donut pointed at", S8789 39 "Place the Butter Roll into the Airtight Container indicated").
Flag = pointing missing, t_reach missing, or t_reach <= t_point. Rule: > 10% flagged -> report at STOP C before modelling.
Writes anchors.csv (both sids) and prints the distribution of t_reach - t_point per task.
"""
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/media/dhqg/d3/datasets/habit/full")
RES = Path(__file__).resolve().parents[1] / "results/stage22_habit_supervisor"
IDX = {"S7414": (44, 40), "S8789": (43, 39)}
FPS = json.load(open(ROOT / "meta/info.json")).get("fps", 30)


def first(v, x):
    w = np.where(v == x)[0]
    return int(w[0]) if len(w) else None


def main():
    rows = []
    for e in map(json.loads, open(ROOT / "meta/episodes.jsonl")):
        if e["sid"] not in IDX:
            continue
        i = e["episode_index"]
        pq = ROOT / f"data/chunk-{i // 1000:03d}/episode_{i:06d}.parquet"
        if not pq.exists():
            continue
        d = pd.read_parquet(pq, columns=["human_role_subtask_index", "low_level_task_index"])
        hp, rp = IDX[e["sid"]]
        h, r = d["human_role_subtask_index"].to_numpy(), d["low_level_task_index"].to_numpy()
        tp, tr = first(h, hp), first(r, rp)
        pe = None if tp is None else next((int(t) for t in range(tp, len(h)) if h[t] != hp), len(h))
        flag = "no pointing" if tp is None else ("no reach" if tr is None else ("t_reach <= t_point" if tr <= tp else ""))
        rows.append({"sid": e["sid"], "episode_index": i, "length": len(h), "t_point": tp, "point_end": pe, "t_reach": tr,
                     "t_reach_minus_t_point": None if (tp is None or tr is None) else tr - tp, "flag": flag})
    with (RES / "anchors.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    out = {"fps": FPS}
    for sid in IDX:
        R = [x for x in rows if x["sid"] == sid]
        dd = np.array([x["t_reach_minus_t_point"] for x in R if x["t_reach_minus_t_point"] is not None])
        fl = {f: sum(x["flag"] == f for x in R) for f in ("no pointing", "no reach", "t_reach <= t_point")}
        pe = np.array([x["point_end"] for x in R if x["point_end"] is not None])
        out[sid] = {"episodes": len(R), "flags": fl, "flagged_frac": sum(fl.values()) / len(R),
                    "t_reach_minus_t_point_frames": {"min": int(dd.min()), "median": float(np.median(dd)), "max": int(dd.max()),
                                                     "eq0": int((dd == 0).sum())} if len(dd) else None,
                    "t_point_values": {str(k): int(v) for k, v in zip(*np.unique([x["t_point"] for x in R if x["t_point"] is not None], return_counts=True))} if len(R) < 0 else
                                      {"min": min(x["t_point"] for x in R if x["t_point"] is not None), "max": max(x["t_point"] for x in R if x["t_point"] is not None)},
                    "point_end_frames": {"min": int(pe.min()), "median": float(np.median(pe)), "max": int(pe.max())},
                    "rule_gt_10pct": sum(fl.values()) / len(R) > 0.10}
    (RES / "anchors_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
