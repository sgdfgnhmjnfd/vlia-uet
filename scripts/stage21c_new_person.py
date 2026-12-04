#!/usr/bin/env python3
"""Stage 21C: LIBERO-Goal goal recognition on a NEW person (train s1-s3 = Trang, test s4 = p4). CPU, 4 threads.

Reuses the Stage 21A reader unchanged (import `stage21a_goal`): same encoders, windows, preprocessing (rotate -> pad to
square, no centre crop), LogReg and C_GRID. Only the rotation table is extended for s4 (prompt §0 table).
  python scripts/stage21c_new_person.py inventory     # Step 0: geometry, contact sheets, tren-ego alignment (CPU)
  python scripts/stage21c_new_person.py speed         # extraction time estimate (2 clips)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import stage21a_goal as A  # noqa: E402  (Stage 21A reader, b8669f6)

DATA = Path("/media/dhqg/d3/datasets/own_libero_goal_2026-12-04/own_libero_goal")
WORK = Path("/media/dhqg/d3/vlia_outputs/stage21c")
RES = ROOT / "results/stage21c_new_person"
FPS_ALIGN = 10.0  # motion-energy sampling rate (21A alignment csv: 0.1 s lag steps)
MAX_LAG = 2.0


# ---------------------------------------------------------------- s4 rotation table (prompt §0), s1-s3 = 21A
def s4_rotation(clip_id: str, view: str) -> int:
    import cv2

    n = int(clip_id.split("_")[1])
    if view == "tren":
        return cv2.ROTATE_90_CLOCKWISE if n <= 24 else -1
    if view == "ego":
        if n <= 23:
            return cv2.ROTATE_180
        if n == 25:
            return cv2.ROTATE_90_COUNTERCLOCKWISE
        return -1
    raise ValueError(view)


_rot21a = A.rotation_for


def rotation_for(session: str, clip_id: str, view: str) -> int:
    return s4_rotation(clip_id, view) if session == "s4" else _rot21a(session, clip_id, view)


A.rotation_for = rotation_for  # prepare_frame() looks the name up at call time


def load_rows(data: Path = DATA) -> list[dict]:
    rows = []
    for r in csv.DictReader((data / "labels_all.csv").open(newline="", encoding="utf-8")):
        r["t_on_s"], r["t_end_s"] = float(r["t_on_s"]), float(r["t_end_s"])
        r["session"], r["goal"] = r["session"].lower(), r["goal"].upper()
        rows.append(r)
    return sorted(rows, key=lambda r: r["clip_id"])


def video_path(r: dict, view: str, data: Path = DATA) -> Path:
    return data / r["session"] / f"video_{view}" / f"{r['clip_id']}_{view}.mp4"


# ---------------------------------------------------------------- Step 0.4 alignment (motion energy, ±2 s)
def motion_energy(r: dict, view: str, data: Path) -> np.ndarray:
    """Mean absolute grey-level difference between consecutive 10 fps samples (rotated, padded, 64x64)."""
    import cv2

    cap = cv2.VideoCapture(str(video_path(r, view, data)))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = np.unique(np.clip(np.round(np.arange(0, (n - 1) / fps + 1e-9, 1 / FPS_ALIGN) * fps).astype(int), 0, n - 1))
    out, i, k = [], 0, 0
    while k < len(want):
        ok, fr = cap.read()
        if not ok:
            break
        if i == want[k]:
            g = cv2.cvtColor(A.prepare_frame(fr, r, view), cv2.COLOR_BGR2GRAY)
            out.append(cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32))
            k += 1
        i += 1
    cap.release()
    f = np.stack(out)
    return np.abs(np.diff(f, axis=0)).mean((1, 2))


def best_lag(e_tren: np.ndarray, e_ego: np.ndarray) -> tuple[float, float]:
    """lag (s) such that tren(t + lag) best matches ego(t); positive = tren later. Pearson r on the overlap."""
    a = (e_tren - e_tren.mean()) / (e_tren.std() + 1e-9)
    b = (e_ego - e_ego.mean()) / (e_ego.std() + 1e-9)
    best = (-np.inf, 0)
    L = int(round(MAX_LAG * FPS_ALIGN))
    for s in range(-L, L + 1):
        x, y = (a[s:], b[: len(a) - s]) if s >= 0 else (a[: len(a) + s], b[-s:])
        m = min(len(x), len(y))
        if m < 20:
            continue
        c = float(np.corrcoef(x[:m], y[:m])[0, 1])
        if c > best[0]:
            best = (c, s)
    return best[1] / FPS_ALIGN, best[0]


# ---------------------------------------------------------------- inventory
def cmd_inventory(_a) -> int:
    import cv2

    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "contact").mkdir(exist_ok=True)
    rows = load_rows()
    s4 = [r for r in rows if r["session"] == "s4"]
    geo = []
    for r in s4:
        for v in ("tren", "ego"):
            cap = cv2.VideoCapture(str(video_path(r, v)))
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            rot = {-1: "none", cv2.ROTATE_90_CLOCKWISE: "90_cw", cv2.ROTATE_90_COUNTERCLOCKWISE: "90_ccw", cv2.ROTATE_180: "180"}[rotation_for("s4", r["clip_id"], v)]
            geo.append({"clip_id": r["clip_id"], "view": v, "width": w, "height": h, "fps": round(fps, 3),
                        "duration_s": round((n - 1) / fps, 3), "rotation": rot, "batch": 1 if int(r["clip_id"].split("_")[1]) <= 24 else 2})
    RES.mkdir(parents=True, exist_ok=True)
    with (RES / "geometry_s4.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(geo[0])); w.writeheader(); w.writerows(geo)
    # contact sheets: first frame after rotation + padding, 8 x 5 per view
    for v in ("tren", "ego"):
        tiles = []
        for r in s4:
            cap = cv2.VideoCapture(str(video_path(r, v)))
            ok, fr = cap.read()
            cap.release()
            t = cv2.resize(A.prepare_frame(fr, r, v), (240, 240))
            cv2.putText(t, r["clip_id"][:5], (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            tiles.append(t)
        grid = np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, 40, 8)])
        cv2.imwrite(str(WORK / "contact" / f"s4_first_{v}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 80])
    # reference: one s1-s3 clip of each session, same layout, for the object layout comparison
    for v in ("tren", "ego"):
        tiles = []
        for s in ("s1", "s2", "s3"):
            r = [x for x in rows if x["session"] == s][0]
            cap = cv2.VideoCapture(str(video_path(r, v)))
            ok, fr = cap.read()
            cap.release()
            tiles.append(cv2.resize(A.prepare_frame(fr, r, v), (240, 240)))
        cv2.imwrite(str(WORK / "contact" / f"ref_s123_{v}.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 80])
    # alignment: validate the re-implementation on s1-s3 against 21A, then s4
    ref = {r["clip_id"]: float(r["lag_tren_minus_ego_s"]) for r in csv.DictReader(open(ROOT / "results/stage21a_goal_recog/alignment_tren_ego.csv"))}
    al = []
    for r in rows:
        lag, c = best_lag(motion_energy(r, "tren", DATA), motion_energy(r, "ego", DATA))
        al.append({"clip_id": r["clip_id"], "session": r["session"], "goal": r["goal"],
                   "batch": (1 if int(r["clip_id"].split("_")[1]) <= 24 else 2) if r["session"] == "s4" else "",
                   "lag_tren_minus_ego_s": lag, "peak_corr": round(c, 4), "lag_21a_s": ref.get(r["clip_id"], "")})
    with (RES / "alignment_s4.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(al[0])); w.writeheader(); w.writerows([x for x in al if x["session"] == "s4"])
    with (WORK / "alignment_s123_recheck.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(al[0])); w.writeheader(); w.writerows([x for x in al if x["session"] != "s4"])
    old = [x for x in al if x["session"] != "s4"]
    d = np.array([x["lag_tren_minus_ego_s"] - x["lag_21a_s"] for x in old])
    out = {"recheck_s123": {"n": len(old), "exact": int((np.abs(d) < 1e-6).sum()), "within_0.1s": int((np.abs(d) <= 0.1 + 1e-6).sum()),
                            "median_abs_lag_new": float(np.median([abs(x["lag_tren_minus_ego_s"]) for x in old])),
                            "median_abs_lag_21a": float(np.median([abs(x["lag_21a_s"]) for x in old]))}}
    for b in (1, 2):
        L = np.array([x["lag_tren_minus_ego_s"] for x in al if x["session"] == "s4" and x["batch"] == b])
        out[f"s4_batch{b}"] = {"n": len(L), "median_lag": float(np.median(L)), "median_abs_lag": float(np.median(np.abs(L))),
                               "iqr_abs": [float(np.percentile(np.abs(L), 25)), float(np.percentile(np.abs(L), 75))],
                               "n_abs_gt_1s": int((np.abs(L) > 1).sum())}
    (WORK / "inventory.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


def cmd_speed(_a) -> int:
    import torch

    torch.set_num_threads(4)
    A.FEAT = WORK / "features_speedtest"
    rows = [r for r in load_rows() if r["session"] == "s4"][:2]
    enc = A.Encoders("cpu")
    t0 = time.time()
    for r in rows:
        for v in ("tren", "ego"):
            A.extract_pair(enc, r, v, DATA, cache=False)
    dt = (time.time() - t0) / (2 * len(rows))
    out = {"sec_per_video": dt, "videos": 80, "estimate_min": dt * 80 / 60, "device": "cpu", "threads": 4}
    (WORK / "speed.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["inventory", "speed"])
    a = ap.parse_args()
    return {"inventory": cmd_inventory, "speed": cmd_speed}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
