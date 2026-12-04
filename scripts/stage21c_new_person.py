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


# ---------------------------------------------------------------- Step 4: train s1-s3 once, test s4 once
FEAT21A = Path("/media/dhqg/d3/vlia_outputs/stage21a/features")  # s1-s3, read only
FEAT21C = WORK / "features"  # s4 only (CPU)
TRAIN_SESSIONS = ("s1", "s2", "s3")
N_SHUF = 20
SHUF_CELLS = (("cat", "tren", "p50"), ("videomae", "ego", "p50"))
PRIMARY = {"P1": ("cat", "tren", "p50"), "P2": ("videomae", "ego", "p50")}
DELTA = 0.10


def set_threads() -> None:
    import torch

    torch.set_num_threads(4)
    assert os.environ.get("OMP_NUM_THREADS") == "4" and os.environ.get("MKL_NUM_THREADS") == "4", "set OMP/MKL_NUM_THREADS=4"


def matrix(rows: list[dict], reader: str, view: str, window: str) -> np.ndarray:
    """21A feature_matrix / _view_matrix with the cache chosen per session (s1-s3: 21A GPU cache, s4: 21C CPU cache)."""
    sess = {r["session"] for r in rows}
    assert sess <= set(TRAIN_SESSIONS) or sess == {"s4"}, sess
    A.FEAT = FEAT21C if sess == {"s4"} else FEAT21A
    return A._view_matrix(rows, reader, view, window)


def fit_test(Xtr: np.ndarray, ytr: np.ndarray, train_rows: list[dict], Xte: np.ndarray, test_rows: list[dict]) -> tuple[np.ndarray, dict]:
    """Choose C by inner leave-one-session-out over s1-s3 only, fit once on all training clips, score s4."""
    from stage18_scene_motion import choose_C, fit_predict, bal_acc

    inner = np.asarray([r["session"] for r in train_rows])
    assert set(inner) == set(TRAIN_SESSIONS), set(inner)
    assert all(r["session"] == "s4" for r in test_rows)
    assert not {r["clip_id"] for r in train_rows} & {r["clip_id"] for r in test_rows}
    C, ext, grid = choose_C(Xtr, ytr, inner, len(A.GOALS), lambda yy, pp: bal_acc(yy, pp, len(A.GOALS)))
    return fit_predict(Xtr, ytr, Xte, C, len(A.GOALS)), {"C": C, "edge_extension": ext, "inner_scores": grid}


def cmd_selftest(_a) -> int:
    import cv2

    rng = np.random.default_rng(0)
    # 1. fake data: train = s1-s3 only, C chosen from s1-s3 only, s4 never in train
    rows = [{"clip_id": f"{s}_{i:02d}_{A.GOALS[g]}", "session": s, "goal": A.GOALS[g]}
            for s in ("s1", "s2", "s3", "s4") for g in range(10) for i in range(4)]
    tr = [r for r in rows if r["session"] in TRAIN_SESSIONS]
    te = [r for r in rows if r["session"] == "s4"]
    y = np.array([A.y_code(r["goal"]) for r in rows])
    X = rng.normal(size=(len(rows), 12)) + np.eye(10)[y] @ rng.normal(size=(10, 12)) * 3
    seen = {}
    import stage18_scene_motion as S18

    orig = S18.choose_C

    def spy(Xc, yc, inner, k, metric):
        seen["inner"], seen["n"] = set(inner), len(yc)
        return orig(Xc, yc, inner, k, metric)

    S18.choose_C = spy
    try:
        itr = [i for i, r in enumerate(rows) if r["session"] != "s4"]
        ite = [i for i, r in enumerate(rows) if r["session"] == "s4"]
        p, ch = fit_test(X[itr], y[itr], tr, X[ite], te)
    finally:
        S18.choose_C = orig
    assert seen == {"inner": set(TRAIN_SESSIONS), "n": 120}, seen
    assert p.shape == (40, 10)
    for bad_train in (tr + te[:1], tr[:80]):  # s4 in train, or a missing session -> must refuse
        try:
            fit_test(np.zeros((len(bad_train), 12)), np.zeros(len(bad_train), int), bad_train, X[ite], te)
            raise AssertionError("fit_test accepted an invalid training set")
        except AssertionError as e:
            if "accepted" in str(e):
                raise
    try:
        fit_test(X[itr], y[itr], tr, X[itr[:40]], tr[:40])
        raise AssertionError("fit_test accepted non-s4 test rows")
    except AssertionError as e:
        if "accepted" in str(e):
            raise
    # 2. windows never pass the clip end nor their own endpoint; frames sampled are causal
    for ton, tend, dur in ((2.0, 8.0, 6.0), (0.3, 3.0, 9.0), (5.0, 5.2, 5.1), (1.0, 12.0, 12.5)):
        w = A.make_windows({"t_on_s": ton, "t_end_s": tend}, dur)
        assert all(0 <= v <= dur + 1e-9 for v in w.values()) and w["S"] == 0
        assert w["Pre"] <= w["On+0.5"] <= w["On+1"] <= w["On+2"] and w["p25"] <= w["p50"] <= w["p75"] <= w["p100"] <= min(tend, dur) + 1e-9
        for end in w.values():
            for fps in (29.97, 30.0, 59.94):
                assert np.all(A.source_frame_indices(end, fps) / fps <= end + 1e-8)
            t = np.arange(0, dur, 0.25)
            z = rng.normal(size=(len(t), 5)).astype(np.float32)
            _, m1 = A.feature_siglip(z, t, end)
            z2 = z.copy(); z2[t > end + 1e-8] = 99.0  # future frames must not change the feature
            _, m2 = A.feature_siglip(z2, t, end)
            assert np.array_equal(m1, m2)
    # 3. rotation for every real s4 clip id follows the prompt table (frame with a marked corner)
    real4 = [r for r in load_rows() if r["session"] == "s4"]
    assert len(real4) == 40
    base = np.zeros((4, 6, 3), np.uint8); base[0, 0] = 255
    table = {"tren": lambda n: cv2.ROTATE_90_CLOCKWISE if n <= 24 else None,
             "ego": lambda n: cv2.ROTATE_180 if n <= 23 else (cv2.ROTATE_90_COUNTERCLOCKWISE if n == 25 else None)}
    for r in real4:
        n = int(r["clip_id"].split("_")[1])
        for v in ("tren", "ego"):
            want = table[v](n)
            exp = base if want is None else cv2.rotate(base, want)
            side = 6
            h, w_ = exp.shape[:2]
            exp = cv2.copyMakeBorder(exp, (side - h) // 2, side - h - (side - h) // 2, (side - w_) // 2, side - w_ - (side - w_) // 2, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            assert np.array_equal(A.prepare_frame(base.copy(), r, v), exp), (r["clip_id"], v)
    # s1-s3 rotations untouched (21A table)
    for r in [x for x in load_rows() if x["session"] != "s4"]:
        for v in ("tren", "ego"):
            assert A.rotation_for(r["session"], r["clip_id"], v) == _rot21a(r["session"], r["clip_id"], v)
    # 4. cache routing: s4 never read from the 21A cache, s1-s3 never from the 21C cache
    try:
        matrix(tr[:1] + te[:1], "cat", "tren", "S")
        raise AssertionError("mixed sessions accepted")
    except AssertionError as e:
        if "accepted" in str(e):
            raise
    # 5. bootstrap statistic
    yy = np.repeat(np.arange(10), 4)
    assert np.allclose(A.score_boot(yy, yy, A.bootstrap_indices(yy, n=8)), 1.0)
    print("stage21c selftest PASS")
    return 0


def cmd_extract(_a) -> int:
    set_threads()
    A.FEAT = FEAT21C
    FEAT21C.mkdir(parents=True, exist_ok=True)
    rows = [r for r in load_rows() if r["session"] == "s4"]
    enc = A.Encoders("cpu")
    need = {"sig_times", "sig_z", "duration_s"} | {f"vm_{A.WINDOW_NAMES[w]}" for w in A.WINDOWS}
    t0, done = time.time(), 0
    pairs = [(r, v) for r in rows for v in ("tren", "ego")]
    for i, (r, v) in enumerate(pairs, 1):
        p = FEAT21C / f"{r['clip_id']}_{v}.npz"
        if p.exists():
            with np.load(p) as old:
                if need <= set(old.files):
                    continue
        A.extract_pair(enc, r, v, DATA, cache=True)
        done += 1
        el = time.time() - t0
        print(f"extract {i}/{len(pairs)} new={done} elapsed={el / 60:.1f}m ETA={el / done * (len(pairs) - i) / 60:.1f}m", flush=True)
    (WORK / "extract_done.json").write_text(json.dumps({"pairs": len(pairs), "new": done, "seconds": time.time() - t0}))
    return 0


def cmd_eval(_a) -> int:
    set_threads()
    lock = WORK / "eval_done.json"
    if lock.exists():
        raise SystemExit(f"s4 already predicted once ({lock}); refusing to predict again")
    rows = load_rows()
    tr = [r for r in rows if r["session"] in TRAIN_SESSIONS]
    te = [r for r in rows if r["session"] == "s4"]
    assert len(tr) == 120 and len(te) == 40
    for r in te:
        for v in ("tren", "ego"):
            assert (FEAT21C / f"{r['clip_id']}_{v}.npz").exists()
    ytr = np.array([A.y_code(r["goal"]) for r in tr])
    yte = np.array([A.y_code(r["goal"]) for r in te])
    batch = np.array([1 if int(r["clip_id"].split("_")[1]) <= 24 else 2 for r in te])
    idx = A.bootstrap_indices(yte)  # B 10,000, seed 0, shared by every paired comparison
    t0 = time.time()
    preds, summ, choices, boots = [], [], {}, {}
    for reader in A.READERS:
        for view in A.VIEWS:
            for window in A.WINDOWS:
                key = (reader, view, window)
                p, ch = fit_test(matrix(tr, reader, view, window), ytr, tr, matrix(te, reader, view, window), te)
                pred = p.argmax(1)
                boots[key] = A.score_boot(yte, pred, idx)
                choices["|".join(key)] = ch
                acc = A.balanced_accuracy(yte, pred, 10)
                lo, hi = A.ci(boots[key])
                summ.append({"reader": reader, "view": view, "window": window, "mode": "S" if window == "S" else "S+M",
                             "accuracy": acc, "ci95_low": lo, "ci95_high": hi, "group_accuracy": A.group_accuracy(yte, pred),
                             "acc_batch1": float(np.mean(pred[batch == 1] == yte[batch == 1])),
                             "acc_batch2": float(np.mean(pred[batch == 2] == yte[batch == 2])), "C": ch["C"]})
                for i, r in enumerate(te):
                    preds.append({"clip_id": r["clip_id"], "batch": int(batch[i]), "goal": r["goal"], "reader": reader, "view": view,
                                  "window": window, "predicted_goal": A.GOALS[int(pred[i])], "correct": int(pred[i] == yte[i]),
                                  "group_correct": int(A.GOAL_GROUP[A.GOALS[int(pred[i])]] == A.GOAL_GROUP[r["goal"]])})
                print(f"{reader}/{view}/{window} acc={acc:.3f} C={ch['C']} ({time.time() - t0:.0f}s)", flush=True)
    lock.write_text(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S")}))  # predictions made; never again
    RES.mkdir(parents=True, exist_ok=True)
    A._write_csv(RES / "recog_s4.csv", summ)
    A._write_csv(WORK / "predictions_s4.csv", preds)
    # paired S+M - S for every reader/view/window (95%), primary at 97.5%
    S = {(r["reader"], r["view"], r["window"]): r for r in summ}
    paired = []
    for (reader, view, window), b in boots.items():
        if window == "S":
            continue
        d = b - boots[(reader, view, "S")]
        diff = S[(reader, view, window)]["accuracy"] - S[(reader, view, "S")]["accuracy"]
        lo95, hi95 = A.ci(d, 0.95)
        lo975, hi975 = A.ci(d, 0.975)
        rule = next((k for k, v in PRIMARY.items() if v == (reader, view, window)), "")
        paired.append({"rule": rule, "reader": reader, "view": view, "window": window, "comparison": "S+M_minus_S", "diff": diff,
                       "boot_mean": float(np.mean(d)), "ci95_low": lo95, "ci95_high": hi95, "ci975_low": lo975, "ci975_high": hi975,
                       "verdict": ("PASS" if diff >= DELTA and lo975 > 0 else "FAIL") if rule else ""})
    A._write_csv(RES / "paired.csv", paired)
    # per goal, confusion
    pg = []
    for r in summ:
        sel = [p for p in preds if (p["reader"], p["view"], p["window"]) == (r["reader"], r["view"], r["window"])]
        for g in A.GOALS:
            pg.append({"reader": r["reader"], "view": r["view"], "window": r["window"], "goal": g, "group": A.GOAL_GROUP[g],
                       "recall": float(np.mean([p["correct"] for p in sel if p["goal"] == g]))})
    A._write_csv(RES / "per_goal.csv", pg)
    for reader, view in (("cat", "tren"), ("videomae", "ego"), ("cat", "ego"), ("cat", "tren+ego")):
        for window in ("S", "p50"):
            sel = [p for p in preds if (p["reader"], p["view"], p["window"]) == (reader, view, window)]
            A._write_csv(RES / f"confusion_{view}_{reader}_{window}.csv",
                         A._confusion(yte, np.array([A.y_code(p["predicted_goal"]) for p in sel])))
    # drop vs 21A LOSO
    ref = {}
    for r in csv.DictReader(open(ROOT / "results/stage21a_goal_recog/summary.csv")):
        if r["split"] == "LOSO" and (r["mode"] == "S+M" or r["window"] == "S"):
            ref[(r["reader"], r["view"], r["window"])] = float(r["accuracy"])
    drop = [{"reader": r["reader"], "view": r["view"], "window": r["window"], "mode": r["mode"], "loso_21a": ref[(r["reader"], r["view"], r["window"])],
             "s4": r["accuracy"], "drop_pp": 100 * (ref[(r["reader"], r["view"], r["window"])] - r["accuracy"])} for r in summ]
    A._write_csv(RES / "drop_vs_loso.csv", drop)
    # label shuffle x20 (training labels only; C reselected each time)
    shuf = []
    for reader, view, window in SHUF_CELLS:
        Xtr, Xte = matrix(tr, reader, view, window), matrix(te, reader, view, window)
        for rep in range(N_SHUF):
            ys = np.random.default_rng(rep).permutation(ytr)
            p, ch = fit_test(Xtr, ys, tr, Xte, te)
            shuf.append({"reader": reader, "view": view, "window": window, "rep": rep, "accuracy": A.balanced_accuracy(yte, p.argmax(1), 10), "C": ch["C"]})
        print(f"shuffle {reader}/{view}/{window} done ({time.time() - t0:.0f}s)", flush=True)
    A._write_csv(RES / "negative_control.csv", shuf)
    cfg = {"prereg_sha256": "c922d68bc6e00b1ad38982aa3bb5df385a56cf7f8ce62524c97b0e8ef4fc735b", "prereg_commit": "2b715b1",
           "reader": "scripts/stage21a_goal.py @ b8669f6 (imported)", "train": "s1-s3 (120 clips), 21A GPU feature cache",
           "test": "s4 (40 clips), CPU features", "C_selection": "inner leave-one-session-out over s1,s2,s3; balanced accuracy",
           "bootstrap": {"B": A.N_BOOT, "seed": A.SEED}, "delta": DELTA, "threads": 4, "seconds": time.time() - t0, "C": choices}
    (RES / "config.json").write_text(json.dumps(cfg, indent=1, default=float))
    report(summ, paired, drop, shuf, ref)
    return 0


def report(summ, paired, drop, shuf, ref) -> None:
    S = {(r["reader"], r["view"], r["window"]): r for r in summ}
    r0 = S[("cat", "tren", "S")]
    P = {p["rule"]: p for p in paired if p["rule"]}
    f = lambda x: f"{100 * x:.1f}"
    md = ["# Stage 21C: goal recognition on a different person (p4)", "",
          "PREREG_21C sha256 `c922d68b…735b` (commit 2b715b1). Train s1–s3 (Trang, 120 clips), test s4 (p4, 40 clips) once. "
          "Ten-goal accuracy, chance 10%. Bootstrap over the 40 s4 clips, B 10,000, seed 0.", "",
          "## Decisions", "",
          f"- **R0-p4** cat/tren/S = {f(r0['accuracy'])}% (95% CI {f(r0['ci95_low'])}–{f(r0['ci95_high'])}), limit ≤ 20%: "
          f"**{'PASS' if r0['accuracy'] <= 0.20 else 'FAIL'}**."]
    for k in ("P1", "P2"):
        p = P[k]
        md.append(f"- **{k}** {p['reader']}/{p['view']}/p50: S {f(S[(p['reader'], p['view'], 'S')]['accuracy'])}% → S+M "
                  f"{f(S[(p['reader'], p['view'], 'p50')]['accuracy'])}%, diff {100 * p['diff']:+.1f} pp, 97.5% CI "
                  f"[{100 * p['ci975_low']:+.1f}, {100 * p['ci975_high']:+.1f}]: **{p['verdict']}**"
                  + (" (R0-p4 failed: not claimed)" if k == "P1" and r0["accuracy"] > 0.20 else "") + ".")
    md += ["", "## Accuracy on s4 (%), S+M per window; column S = scene only", "",
           "| reader | view | " + " | ".join(A.WINDOWS) + " |", "|---|---|" + "---:|" * len(A.WINDOWS)]
    for reader in A.READERS:
        for view in A.VIEWS:
            md.append(f"| {reader} | {view} | " + " | ".join(f(S[(reader, view, w)]["accuracy"]) for w in A.WINDOWS) + " |")
    md += ["", "## Drop from 21A LOSO (Trang) to s4, p50 S+M and S (pp)", "", "| reader | view | S: LOSO → s4 | p50: LOSO → s4 | drop p50 |", "|---|---|---|---|---:|"]
    D = {(d["reader"], d["view"], d["window"]): d for d in drop}
    for reader in A.READERS:
        for view in A.VIEWS:
            a, b = D[(reader, view, "S")], D[(reader, view, "p50")]
            md.append(f"| {reader} | {view} | {f(a['loso_21a'])} → {f(a['s4'])} | {f(b['loso_21a'])} → {f(b['s4'])} | {b['drop_pp']:+.1f} |")
    md += ["", "## Batch 1 (s4_01–24: G01 G02 G04 G05 G06 G07) vs batch 2 (s4_25–40: G08 G09 G10 G03)", "",
           "Batches differ in goals as well as camera, so this is not a camera-only comparison.", "",
           "| reader | view | window | batch 1 | batch 2 |", "|---|---|---|---:|---:|"]
    for reader, view in (("cat", "tren"), ("videomae", "ego"), ("cat", "ego"), ("cat", "tren+ego")):
        for w in ("S", "p50"):
            r = S[(reader, view, w)]
            md.append(f"| {reader} | {view} | {w} | {f(r['acc_batch1'])} | {f(r['acc_batch2'])} |")
    md += ["", "## Label shuffle (training labels permuted, C reselected, 20 reps)", ""]
    for reader, view, window in SHUF_CELLS:
        a = np.array([s["accuracy"] for s in shuf if (s["reader"], s["view"], s["window"]) == (reader, view, window)])
        md.append(f"- {reader}/{view}/{window}: mean {f(a.mean())}%, max {f(a.max())}%; real {f(S[(reader, view, window)]['accuracy'])}%.")
    md += ["", "## Six-group accuracy (chance 16.7%)", "", "| reader | view | S | p50 |", "|---|---|---:|---:|"]
    for reader, view in (("cat", "tren"), ("videomae", "ego"), ("cat", "ego"), ("cat", "tren+ego")):
        md.append(f"| {reader} | {view} | {f(S[(reader, view, 'S')]['group_accuracy'])} | {f(S[(reader, view, 'p50')]['group_accuracy'])} |")
    md += ["", "Wording: results hold \"trên một người khác (p4)\"; gains after t_on mean \"nhận ra mục tiêu sau khi thấy một phần hành động\". "
           "Limitations: s4 goals were recorded in blocks; ego camera changed between batches; reported batch-2 tren lag 0.5–1 s "
           "(measured median |lag| 0.30 s). 21A H2 remains FAIL."]
    (RES / "summary.md").write_text("\n".join(md) + "\n")
    tex = ["% Stage 21C: s4 (p4) accuracy (%), trained on s1--s3", "\\begin{tabular}{llrrrr}", "\\toprule",
           "Reader & View & S & S+M p50 & $\\Delta$ [97.5\\% CI] & LOSO p50 (21A) \\\\", "\\midrule"]
    for reader, view in (("cat", "tren"), ("videomae", "ego"), ("cat", "ego"), ("siglip", "tren"), ("cat", "tren+ego")):
        p = next(x for x in paired if (x["reader"], x["view"], x["window"]) == (reader, view, "p50"))
        tex.append(f"{reader} & {view} & {f(S[(reader, view, 'S')]['accuracy'])} & {f(S[(reader, view, 'p50')]['accuracy'])} & "
                   f"{100 * p['diff']:+.1f} [{100 * p['ci975_low']:+.1f}, {100 * p['ci975_high']:+.1f}] & {f(ref[(reader, view, 'p50')])} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]
    (RES / "table_goal_p2.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(md))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["inventory", "speed", "selftest", "extract", "eval"])
    a = ap.parse_args()
    return {"inventory": cmd_inventory, "speed": cmd_speed, "selftest": cmd_selftest, "extract": cmd_extract, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
