#!/usr/bin/env python3
"""Stage 22 extension: ego and tren+ego views for frozen SigLIP vs frozen VideoMAE.

Leaves results/stage22_goal_recognition/ completely untouched and writes all outputs
to results/stage22_goal_recognition_ego_ext/. Reuses cached tren features and verifies
exact reproducibility against results/stage22_goal_recognition/summary.csv as a gate.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import stage22_goal_recognition as base  # noqa: E402

ROOT = base.ROOT
BASE_RES = base.RES
EXT_RES = ROOT / "results/stage22_goal_recognition_ego_ext"
FEAT = base.FEAT
GOALS = base.GOALS
POINTS = base.POINTS
ALL_VIEWS = ("tren", "ego", "tren+ego")
METHODS = ("SigLIP", "VideoMAE")
EXPECTED_LABELS_SHA = "64f923cb4b95f508bb318af29ab2cb2e4675584abdf43a8b76792ad96beb8747"


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def ext_state(msg: str) -> None:
    EXT_RES.mkdir(parents=True, exist_ok=True)
    with (EXT_RES / "STATE.md").open("a", encoding="utf-8") as f:
        f.write(f"- {time.strftime('%Y-%m-%d %H:%M')} | {msg}\n")


def extract_view(enc: base.Encoders, rows: list[dict], view: str) -> None:
    FEAT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    new_count = 0
    for n, row in enumerate(rows, 1):
        path = FEAT / f"{row['clip_id']}_{view}.npz"
        if path.exists():
            continue
        fps, duration, by_index, vm_indices, sig_indices = base.decode_video(row, view)
        sig_frames = [by_index[i] for i in sig_indices]
        sig_z = enc.siglip(sig_frames)
        sig_times = np.asarray([i / fps for i in sig_indices], dtype=np.float32)
        arrays = {
            "sig_times": sig_times,
            "sig_z": sig_z,
            "duration_s": np.asarray(duration, dtype=np.float32),
        }
        clips = []
        for point in POINTS:
            idx = vm_indices[point]
            mats = []
            for i in idx:
                image = cv2.resize(by_index[int(i)], (224, 224), interpolation=cv2.INTER_LINEAR)
                arr = image.astype(np.float32) / 255.0
                mats.append(((arr - base.MEAN) / base.STD).transpose(2, 0, 1))
            clips.append(np.stack(mats).astype(np.float32))
        vm_zs = enc.videomae_batch(np.stack(clips).astype(np.float32))
        for j, point in enumerate(POINTS):
            arrays[f"vm_p{point}"] = vm_zs[j]
            arrays[f"vm_frame_indices_p{point}"] = vm_indices[point].astype(np.int32)
        base.atomic_npz(path, arrays)
        new_count += 1
        if n % 10 == 0 or n == len(rows):
            elapsed = time.time() - t0
            rate = elapsed / new_count if new_count else 0.0
            rem = sum(1 for r in rows[n:] if not (FEAT / f"{r['clip_id']}_{view}.npz").exists())
            eta = rate * rem
            log(f"extract {view}: {n}/{len(rows)} (new={new_count}); elapsed {elapsed/60:.1f}m; ETA {eta/60:.1f}m")
            ext_state(f"extract {view}: {n}/{len(rows)} (new={new_count}, elapsed={elapsed:.0f}s)")


def view_matrix(rows: list[dict], method: str, view: str, point: int) -> np.ndarray:
    def single(side: str) -> np.ndarray:
        feats = []
        for r in rows:
            p = FEAT / f"{r['clip_id']}_{side}.npz"
            feats.append(base.sig_feature(p, point) if method == "SigLIP" else base.vm_feature_value(p, point))
        return np.stack(feats)

    if view == "tren+ego":
        return np.concatenate([single("tren"), single("ego")], axis=1)
    return single(view)


def verify_tren_gate(rows: list[dict]) -> dict[tuple[str, int], tuple[np.ndarray, np.ndarray, dict]]:
    ref_rows = list(csv.DictReader((BASE_RES / "summary.csv").open(newline="", encoding="utf-8")))
    ref = {(r["method"], r["observation"]): r for r in ref_rows}
    ref_pair_rows = list(csv.DictReader((BASE_RES / "paired_comparison.csv").open(newline="", encoding="utf-8")))
    ref_pair = {r["observation"]: r for r in ref_pair_rows}

    y = np.asarray([GOALS.index(r["goal"]) for r in rows], dtype=int)
    gate_cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, dict]] = {}
    for point in POINTS:
        for method in METHODS:
            X = view_matrix(rows, method, "tren", point)
            probs, choices = base.loso(rows, X, y)
            pred = probs.argmax(1)
            acc = float(np.mean(pred == y))
            bal = base.balanced_accuracy(y, pred)
            f1 = base.macro_f1(y, pred)
            expected = ref[(method, f"p{point}")]
            for k_name, got in (("accuracy", acc), ("balanced_accuracy", bal), ("macro_f1", f1)):
                exp_v = float(expected[k_name])
                if abs(got - exp_v) > 1e-12:
                    raise RuntimeError(
                        f"tren gate mismatch for {method} p{point} {k_name}: got={got:.12f}, expected={exp_v:.12f}"
                    )
            gate_cache[(method, point)] = (pred, probs, choices)
        ps = gate_cache[("SigLIP", point)][0]
        pv = gate_cache[("VideoMAE", point)][0]
        diff, lo, hi = base.bootstrap_compare(y, ps, pv)
        rp = ref_pair[f"p{point}"]
        for k_name, got in (("siglip_minus_videomae", diff), ("ci95_low", lo), ("ci95_high", hi)):
            exp_v = float(rp[k_name])
            if abs(got - exp_v) > 1e-12:
                raise RuntimeError(
                    f"tren paired bootstrap mismatch for p{point} {k_name}: got={got:.12f}, expected={exp_v:.12f}"
                )
    log("tren reproducibility gate PASS (exact match <= 1e-12 with results/stage22_goal_recognition)")
    return gate_cache


def evaluate_all(rows: list[dict]) -> None:
    y = np.asarray([GOALS.index(r["goal"]) for r in rows], dtype=int)
    sessions = np.asarray([r["session"] for r in rows])

    gate_cache = verify_tren_gate(rows)
    ext_state("tren reproducibility gate PASS")

    summaries: list[dict] = []
    per_session_rows: list[dict] = []
    allpred: list[dict] = []
    pergoal: list[dict] = []
    paired_methods: list[dict] = []
    paired_views: list[dict] = []
    c_choices_log: dict[str, dict] = {}
    cache: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray, dict]] = {}

    for view in ALL_VIEWS:
        for point in POINTS:
            for method in METHODS:
                if view == "tren":
                    pred, probs, choices = gate_cache[(method, point)]
                else:
                    X = view_matrix(rows, method, view, point)
                    probs, choices = base.loso(rows, X, y)
                    pred = probs.argmax(1)
                acc = float(np.mean(pred == y))
                bal = base.balanced_accuracy(y, pred)
                f1 = base.macro_f1(y, pred)
                sess_accs = {}
                for s in ("s1", "s2", "s3"):
                    m_s = sessions == s
                    s_acc = float(np.mean(pred[m_s] == y[m_s]))
                    s_bal = base.balanced_accuracy(y[m_s], pred[m_s])
                    s_f1 = base.macro_f1(y[m_s], pred[m_s])
                    sess_accs[s] = s_acc
                    per_session_rows.append({
                        "method": method,
                        "view": view,
                        "observation": f"p{point}",
                        "session": s,
                        "N": int(np.sum(m_s)),
                        "accuracy": s_acc,
                        "balanced_accuracy": s_bal,
                        "macro_f1": s_f1,
                        "selected_C": choices[s]["C"],
                    })
                summaries.append({
                    "method": method,
                    "view": view,
                    "observation": f"p{point}",
                    "N": len(y),
                    "accuracy": acc,
                    "balanced_accuracy": bal,
                    "macro_f1": f1,
                    "s1_accuracy": sess_accs["s1"],
                    "s2_accuracy": sess_accs["s2"],
                    "s3_accuracy": sess_accs["s3"],
                })
                for i, r in enumerate(rows):
                    allpred.append({
                        "video_id": r["clip_id"],
                        "session": r["session"],
                        "view": view,
                        "observation": f"p{point}",
                        "method": method,
                        "ground_truth": r["goal"],
                        "predicted_goal": GOALS[int(pred[i])],
                        "correct": int(pred[i] == y[i]),
                        "scores_json": json.dumps({g: float(probs[i, j]) for j, g in enumerate(GOALS)}),
                    })
                for row in base.per_class(y, pred):
                    row.update({"method": method, "view": view, "observation": f"p{point}"})
                    pergoal.append(row)
                m = base.confusion(y, pred)
                crows = [
                    {"actual_goal": g, **{f"pred_{h}": int(m[i, j]) for j, h in enumerate(GOALS)}}
                    for i, g in enumerate(GOALS)
                ]
                view_tag = view.replace("+", "_plus_")
                base.write_csv(EXT_RES / f"confusion_matrix_{method.lower()}_{view_tag}_p{point}.csv", crows)
                c_choices_log[f"{method}|{view}|p{point}"] = choices
                cache[(method, view, point)] = (pred, probs, choices)
                log(f"eval {view:8s} {method:8s} p{point:<3d}: acc={acc:.4f} f1={f1:.4f} (s1={sess_accs['s1']:.3f} s2={sess_accs['s2']:.3f} s3={sess_accs['s3']:.3f})")

    base.write_csv(EXT_RES / "summary_by_view.csv", summaries)
    base.write_csv(EXT_RES / "per_session.csv", per_session_rows)
    base.write_csv(EXT_RES / "per_goal.csv", pergoal)
    base.write_csv(EXT_RES / "predictions_siglip.csv", [r for r in allpred if r["method"] == "SigLIP"])
    base.write_csv(EXT_RES / "predictions_videomae.csv", [r for r in allpred if r["method"] == "VideoMAE"])
    (EXT_RES / "c_choices.json").write_text(json.dumps(c_choices_log, indent=2) + "\n", encoding="utf-8")

    # Paired bootstrap: SigLIP - VideoMAE within each view
    for view in ALL_VIEWS:
        for point in POINTS:
            ps = cache[("SigLIP", view, point)][0]
            pv = cache[("VideoMAE", view, point)][0]
            diff, lo, hi = base.bootstrap_compare(y, ps, pv)
            paired_methods.append({
                "view": view,
                "observation": f"p{point}",
                "siglip_accuracy": float(np.mean(ps == y)),
                "videomae_accuracy": float(np.mean(pv == y)),
                "siglip_minus_videomae": diff,
                "ci95_low": lo,
                "ci95_high": hi,
                "bootstrap_iterations": base.B,
                "seed": base.SEED,
                "bootstrap_unit": "video clip",
            })
    base.write_csv(EXT_RES / "paired_comparison_methods.csv", paired_methods)

    # Paired bootstrap: view comparisons within each method
    for method in METHODS:
        for point in POINTS:
            for va, vb in (("ego", "tren"), ("tren+ego", "tren"), ("tren+ego", "ego")):
                pa = cache[(method, va, point)][0]
                pb = cache[(method, vb, point)][0]
                diff, lo, hi = base.bootstrap_compare(y, pa, pb)
                paired_views.append({
                    "method": method,
                    "observation": f"p{point}",
                    "view_a": va,
                    "view_b": vb,
                    "acc_a": float(np.mean(pa == y)),
                    "acc_b": float(np.mean(pb == y)),
                    "a_minus_b": diff,
                    "ci95_low": lo,
                    "ci95_high": hi,
                    "bootstrap_iterations": base.B,
                    "seed": base.SEED,
                    "bootstrap_unit": "video clip",
                })
    base.write_csv(EXT_RES / "paired_comparison_views.csv", paired_views)
    ext_state("evaluate complete (tren gate + ego + tren+ego)")


def run_selftest() -> int:
    # 1. Dataset & cache checks
    sha = base.sha256(base.DATA / "labels_all.csv")
    assert sha == EXPECTED_LABELS_SHA, f"Unexpected labels SHA-256: {sha}"
    rows = base.load_labels()
    assert len(rows) == 120
    assert len({r["goal"] for r in rows}) == 10
    assert len({r["session"] for r in rows}) == 3
    for r in rows:
        tren_feat = FEAT / f"{r['clip_id']}_tren.npz"
        ego_mp4 = base.DATA / r["session"] / "video_ego" / f"{r['clip_id']}_ego.mp4"
        assert tren_feat.exists(), f"Missing tren feature: {tren_feat}"
        assert ego_mp4.exists(), f"Missing ego video: {ego_mp4}"
    # 2. Rotation sanity on known edge cases
    assert base.rotation_for({"session": "s1", "clip_id": "s1_01_G08"}, "ego") == cv2.ROTATE_90_COUNTERCLOCKWISE
    assert base.rotation_for({"session": "s2", "clip_id": "s2_20_G02"}, "ego") == -1
    assert base.rotation_for({"session": "s3", "clip_id": "s3_26_G03"}, "ego") == cv2.ROTATE_90_COUNTERCLOCKWISE
    assert base.rotation_for({"session": "s3", "clip_id": "s3_15_G10"}, "ego") == -1
    # 3. Synthetic LOSO + concatenation + bootstrap sanity
    rng = np.random.default_rng(42)
    syn_rows = []
    syn_y = []
    for s in ("s1", "s2", "s3"):
        for g_idx, g in enumerate(GOALS):
            for k in range(2):
                syn_rows.append({"clip_id": f"{s}_{g}_{k}", "session": s, "goal": g})
                syn_y.append(g_idx)
    syn_y = np.asarray(syn_y, dtype=int)
    centers = rng.normal(size=(len(GOALS), 8))
    X1 = centers[syn_y] + 0.3 * rng.normal(size=(len(syn_y), 8))
    X2 = centers[syn_y] + 0.3 * rng.normal(size=(len(syn_y), 8))
    Xcat = np.concatenate([X1, X2], axis=1)
    assert Xcat.shape == (len(syn_y), 16)
    probs, choices = base.loso(syn_rows, Xcat, syn_y)
    assert probs.shape == (len(syn_y), len(GOALS))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    assert base.balanced_accuracy(syn_y, probs.argmax(1)) > 0.85
    diff, lo, hi = base.bootstrap_compare(syn_y, probs.argmax(1), np.zeros_like(syn_y))
    assert lo <= diff <= hi and diff > 0.5
    # 4. Reproducibility gate on tren cached features
    verify_tren_gate(rows)
    print("Stage 22 ego extension selftest + tren gate PASS")
    return 0


def main() -> int:
    os.environ.setdefault("HF_HOME", "/media/dhqg/d3/hf_cache")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    cv2.setNumThreads(4)
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("selftest", "extract", "evaluate", "all"))
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = ap.parse_args()
    EXT_RES.mkdir(parents=True, exist_ok=True)
    if args.command == "selftest":
        return run_selftest()
    rows = base.load_labels()
    if args.command in ("extract", "all"):
        enc = base.Encoders(args.device)
        extract_view(enc, rows, "ego")
    if args.command in ("evaluate", "all"):
        evaluate_all(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
