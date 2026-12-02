"""Stage 21A: preregistered recognition of ten LIBERO-Goal targets from human videos."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/stage21a_goal_recog"
DATA = Path(
    "/home/dhqg/Downloads/full-20261202T053038Z-1-001/full/"
    "own_libero_goal_full_2026-12-01/own_libero_goal"
)
WORK = Path("/media/dhqg/d3/vlia_outputs/stage21a")
FEAT = WORK / "features"
ANALYSIS_CACHE = WORK / "analysis_cache"
SIGLIP = Path(
    "/media/dhqg/d3/hf_cache/hub/models--google--siglip-so400m-patch14-384/"
    "snapshots/9fdffc58afc957d1a03a25b10dba0329ab15c2a3"
)
VIDEOMAE = Path(
    "/media/dhqg/d3/hf_cache/hub/models--MCG-NJU--videomae-base-finetuned-ssv2/"
    "snapshots/e3f23b7a9bcc6f6b0bbf44da097c0f94548c6ec5"
)
WINDOWS = ("S", "Pre", "On+0.5", "On+1", "On+2", "p25", "p50", "p75", "p100")
READERS = ("siglip", "videomae", "cat")
VIEWS = ("tren", "ego", "tren+ego")
GOALS = tuple(f"G{i:02d}" for i in range(1, 11))
TOUCH_DISAMBIGUATED = frozenset(("G01", "G02", "G06", "G09", "G10"))
GOAL_GROUP = {
    "G01": "drawer", "G02": "drawer",
    "G03": "bowl", "G04": "bowl", "G05": "bowl",
    "G06": "cheese", "G07": "bottle", "G08": "bottle",
    "G09": "plate", "G10": "stove",
}
N_BOOT = 10_000
N_PERM = 20
SEED = 0
NF = 16
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
WINDOW_NAMES = {
    "S": "S",
    "Pre": "Pre",
    "On+0.5": "On05",
    "On+1": "On1",
    "On+2": "On2",
    "p25": "p25",
    "p50": "p50",
    "p75": "p75",
    "p100": "p100",
}


def log(*parts: Any) -> None:
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def state(line: str) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    with (RES / "STATE.md").open("a", encoding="utf-8") as f:
        f.write(f"- {time.strftime('%Y-%m-%d %H:%M:%S')} | {line}\n")


def atomic_npz(path: Path, values: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **values)
    os.replace(tmp, path)


def load_labels(data: Path = DATA) -> list[dict[str, Any]]:
    rows = []
    with (data / "labels_all.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row["t_on_s"] = float(row["t_on_s"])
            row["t_end_s"] = float(row["t_end_s"])
            row["session"] = row["session"].lower()
            row["goal"] = row["goal"].upper()
            if row["goal"] not in GOALS:
                raise ValueError(f"Unknown goal label {row['goal']!r} in {row['clip_id']}")
            rows.append(row)
    if len(rows) != 120 or len({r["clip_id"] for r in rows}) != 120:
        raise ValueError(f"Expected 120 unique labels; found {len(rows)}")
    if {r["goal"] for r in rows} != set(GOALS):
        raise ValueError("The labels do not contain exactly G01-G10")
    return sorted(rows, key=lambda r: r["clip_id"])


def rotation_for(session: str, clip_id: str, view: str) -> int:
    """Return OpenCV rotation code: 0, 90 clockwise, 90 counterclockwise, or 180."""
    import cv2

    if view == "tren":
        if session == "s1":
            return cv2.ROTATE_180
        if session == "s2" and clip_id == "s2_20_G02":
            return cv2.ROTATE_90_CLOCKWISE
        if session == "s3" and clip_id != "s3_26_G03":
            return cv2.ROTATE_90_CLOCKWISE
    elif view == "ego":
        if session == "s1" or (session == "s3" and clip_id == "s3_26_G03"):
            return cv2.ROTATE_90_COUNTERCLOCKWISE
    else:
        raise ValueError(f"Unknown camera view {view}")
    return -1


def prepare_frame(frame: np.ndarray, row: dict[str, Any], view: str) -> np.ndarray:
    import cv2

    rot = rotation_for(row["session"], row["clip_id"], view)
    if rot != -1:
        frame = cv2.rotate(frame, rot)
    h, w = frame.shape[:2]
    side = max(h, w)
    top = (side - h) // 2
    bottom = side - h - top
    left = (side - w) // 2
    right = side - w - left
    return cv2.copyMakeBorder(
        frame, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )


def decode_video(
    row: dict[str, Any], view: str, data: Path = DATA
) -> tuple[np.ndarray, list[np.ndarray], dict[int, np.ndarray], float, float]:
    import cv2

    video = data / row["session"] / f"video_{view}" / f"{row['clip_id']}_{view}.mp4"
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"Cannot open video {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or frame_count <= 0:
        cap.release()
        raise ValueError(f"Invalid FPS or frame count for {video}")
    duration = min(row["t_end_s"], max(0.0, (frame_count - 1) / fps))
    sig_times = np.arange(0.0, duration + 1e-8, 0.25)
    if not len(sig_times) or sig_times[-1] < duration - 1e-4:
        sig_times = np.append(sig_times, duration)
    sig_indices = np.clip(np.floor(sig_times * fps + 1e-8).astype(int), 0, frame_count - 1)
    ends = make_windows(row, duration)
    vm_indices = {
        name: np.clip(source_frame_indices(end, fps), 0, frame_count - 1)
        for name, end in ends.items()
    }
    wanted_set = set(int(i) for i in sig_indices)
    for indices in vm_indices.values():
        wanted_set.update(int(i) for i in indices)
    by_index: dict[int, np.ndarray] = {}
    last_index = max(wanted_set)
    for i in range(last_index + 1):
        ok, frame = cap.read()
        if not ok:
            break
        if i in wanted_set:
            by_index[i] = cv2.cvtColor(prepare_frame(frame, row, view), cv2.COLOR_BGR2RGB)
    cap.release()
    if not by_index:
        raise ValueError(f"No decodable sampled frames in {video}")
    missing = wanted_set - set(by_index)
    if missing:
        raise ValueError(f"Could not decode {len(missing)} requested source frames from {video}")
    times = np.asarray(sig_indices / fps, dtype=np.float32)
    frames = [by_index[int(i)] for i in sig_indices]
    return times, frames, by_index, float(fps), float(duration)


def make_windows(row: dict[str, Any], duration: float) -> dict[str, float]:
    ton = row["t_on_s"]
    span = max(0.0, row["t_end_s"] - ton)
    ends = {
        "S": 0.0,
        "Pre": ton,
        "On+0.5": ton + 0.5,
        "On+1": ton + 1.0,
        "On+2": ton + 2.0,
        "p25": ton + 0.25 * span,
        "p50": ton + 0.50 * span,
        "p75": ton + 0.75 * span,
        "p100": ton + span,
    }
    return {key: min(duration, max(0.0, value)) for key, value in ends.items()}


def source_frame_indices(end_s: float, fps: float) -> np.ndarray:
    return np.floor(np.linspace(0.0, max(0.0, end_s), NF) * fps + 1e-8).astype(int)


def feature_siglip(z: np.ndarray, times: np.ndarray, end_s: float) -> tuple[np.ndarray, np.ndarray]:
    chosen = np.flatnonzero(times <= end_s + 1e-8)
    if not len(chosen):
        chosen = np.array([0])
    scene = z[0].astype(np.float32)
    motion = (z[chosen].astype(np.float32) - scene).mean(axis=0)
    return scene, motion


def temporal_sample(frames_by_index: dict[int, np.ndarray], fps: float, end_s: float) -> np.ndarray:
    import cv2

    indices = source_frame_indices(end_s, fps)
    out = []
    for i in indices:
        image = cv2.resize(frames_by_index[int(i)], (224, 224), interpolation=cv2.INTER_LINEAR)
        arr = image.astype(np.float32) / 255.0
        out.append(((arr - MEAN) / STD).transpose(2, 0, 1))
    return np.stack(out).astype(np.float32)


def pooled_features(output: Any) -> Any:
    if hasattr(output, "pooler_output"):
        output = output.pooler_output
    return output


class Encoders:
    def __init__(self, device: str):
        import torch
        from transformers import AutoImageProcessor, AutoModel, VideoMAEForVideoClassification

        self.torch = torch
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        self.sig_processor = AutoImageProcessor.from_pretrained(
            SIGLIP, local_files_only=True
        )
        self.sig_model = AutoModel.from_pretrained(
            SIGLIP, local_files_only=True
        ).to(self.device).eval()
        self.vm_model = VideoMAEForVideoClassification.from_pretrained(
            VIDEOMAE, local_files_only=True
        ).to(self.device).eval()
        # Transformers 5.5.4 does not map the checkpoint's q_bias/v_bias names.
        state = torch.load(VIDEOMAE / "pytorch_model.bin", map_location="cpu", weights_only=True)
        with torch.no_grad():
            for i, layer in enumerate(self.vm_model.videomae.encoder.layer):
                att = layer.attention.attention
                prefix = f"videomae.encoder.layer.{i}.attention.attention."
                att.query.bias.copy_(state[prefix + "q_bias"].to(self.device))
                att.key.bias.zero_()
                att.value.bias.copy_(state[prefix + "v_bias"].to(self.device))

    def siglip(self, frames: list[np.ndarray]) -> np.ndarray:
        from PIL import Image

        pieces = []
        for start in range(0, len(frames), 8):
            batch = frames[start:start + 8]
            inp = self.sig_processor(
                images=[Image.fromarray(f) for f in batch], return_tensors="pt"
            )["pixel_values"].to(self.device)
            with self.torch.inference_mode():
                values = pooled_features(self.sig_model.get_image_features(pixel_values=inp))
                values = self.torch.nn.functional.normalize(values.float(), dim=-1)
            pieces.append(values.cpu().numpy().astype(np.float32))
        return np.concatenate(pieces, axis=0)

    def videomae(self, clip: np.ndarray) -> np.ndarray:
        x = self.torch.from_numpy(np.ascontiguousarray(clip[None])).to(self.device)
        with self.torch.inference_mode():
            seq = self.vm_model.videomae(pixel_values=x).last_hidden_state
            vec = self.vm_model.fc_norm(seq.mean(1)).float()
            vec = self.torch.nn.functional.normalize(vec, dim=-1)
        return vec[0].cpu().numpy().astype(np.float32)


def extract_pair(enc: Encoders, row: dict[str, Any], view: str, data: Path, cache: bool) -> dict[str, np.ndarray]:
    cache_path = FEAT / f"{row['clip_id']}_{view}.npz"
    existing: dict[str, np.ndarray] = {}
    frames_by_index: dict[int, np.ndarray] = {}
    fps = 0.0
    if cache and cache_path.exists():
        with np.load(cache_path) as loaded:
            existing = {k: loaded[k] for k in loaded.files}
    if "sig_times" not in existing or "sig_z" not in existing:
        times, frames, frames_by_index, fps, duration = decode_video(row, view, data)
        sig_z = enc.siglip(frames)
        existing.update(sig_times=times, sig_z=sig_z, duration_s=np.asarray(duration, dtype=np.float32))
        if cache:
            atomic_npz(cache_path, existing)
    duration = float(existing["duration_s"])
    ends = make_windows(row, duration)
    missing_windows = [name for name in WINDOWS if f"vm_{WINDOW_NAMES[name]}" not in existing]
    if missing_windows and not frames_by_index:
        _, _, frames_by_index, fps, _ = decode_video(row, view, data)
    for name in missing_windows:
        key = f"vm_{WINDOW_NAMES[name]}"
        clip = temporal_sample(frames_by_index, fps, ends[name])
        existing[key] = enc.videomae(clip)
        if cache:
            atomic_npz(cache_path, existing)
    return existing


def feature_matrix(rows: list[dict[str, Any]], view: str, reader: str, window: str) -> np.ndarray:
    feats = []
    vm_key = f"vm_{WINDOW_NAMES[window]}"
    for row in rows:
        arrays = np.load(FEAT / f"{row['clip_id']}_{view}.npz")
        z = arrays["sig_z"]
        scene, motion = feature_siglip(
            z, arrays["sig_times"], make_windows(row, float(arrays["duration_s"]))[window]
        )
        vm_s = arrays["vm_S"]
        vm_v = arrays[vm_key]
        if reader == "siglip":
            value = scene if window == "S" else np.concatenate([scene, motion])
        elif reader == "videomae":
            value = vm_s if window == "S" else np.concatenate([vm_s, vm_v - vm_s])
        elif reader == "cat":
            sig = scene if window == "S" else np.concatenate([scene, motion])
            vm = vm_s if window == "S" else np.concatenate([vm_s, vm_v - vm_s])
            value = np.concatenate([sig, vm])
        else:
            raise ValueError(reader)
        feats.append(value)
    return np.stack(feats).astype(np.float64)


def balanced_accuracy(y: np.ndarray, pred: np.ndarray, k: int) -> float:
    return float(np.mean([np.mean(pred[y == c] == c) for c in range(k)]))


def group_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    groups = np.asarray([GOAL_GROUP[GOALS[int(v)]] for v in y])
    pred_groups = np.asarray([GOAL_GROUP[GOALS[int(v)]] for v in pred])
    return float(np.mean(groups == pred_groups))


def inner_fold_ids(train_rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([r["session"] for r in train_rows])


def fit_loso(X: np.ndarray, y: np.ndarray, rows: list[dict[str, Any]]) -> tuple[np.ndarray, dict[str, Any]]:
    from stage18_scene_motion import C_GRID, choose_C, fit_predict, bal_acc

    sessions = np.asarray([r["session"] for r in rows])
    probs = np.zeros((len(rows), len(GOALS)), dtype=np.float64)
    choices: dict[str, Any] = {}
    for fold in sorted(set(sessions)):
        test = sessions == fold
        train = ~test
        train_rows = [r for r, keep in zip(rows, train) if keep]
        C, ext, grid = choose_C(
            X[train], y[train], inner_fold_ids(train_rows), len(GOALS),
            lambda yy, pp: bal_acc(yy, pp, len(GOALS)),
        )
        probs[test] = fit_predict(X[train], y[train], X[test], C, len(GOALS))
        choices[fold] = {"C": C, "edge_extension": ext, "inner_scores": grid}
    return probs, choices


def cached_loso(
    X: np.ndarray, y: np.ndarray, rows: list[dict[str, Any]], key: str
) -> tuple[np.ndarray, dict[str, Any]]:
    path = ANALYSIS_CACHE / f"loso_{key}.npz"
    if path.exists():
        with np.load(path) as cached:
            return cached["probs"], json.loads(str(cached["choices"].item()))
    probs, choices = fit_loso(X, y, rows)
    atomic_npz(path, {"probs": probs, "choices": np.asarray(json.dumps(choices))})
    state(f"cached LOSO predictions {key}")
    return probs, choices


def repeat_fold_ids(rows: list[dict[str, Any]]) -> np.ndarray:
    counts: dict[tuple[str, str], int] = {}
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["session"], rows[i]["goal"], int(rows[i]["order_idx"])))
    folds = np.empty(len(rows), dtype=int)
    for i in order:
        row = rows[i]
        key = (row["session"], row["goal"])
        rank = counts.get(key, 0)
        folds[i] = rank
        counts[key] = rank + 1
    if any(v != 4 for v in counts.values()):
        raise ValueError("Expected exactly four repetitions per goal/session")
    return folds


def fit_repeat_cv(X: np.ndarray, y: np.ndarray, rows: list[dict[str, Any]]) -> np.ndarray:
    from stage18_scene_motion import C_GRID, choose_C, fit_predict, bal_acc

    fold_ids = repeat_fold_ids(rows)
    sessions = np.asarray([r["session"] for r in rows])
    probs = np.zeros((len(rows), len(GOALS)), dtype=np.float64)
    for fold in range(4):
        test = fold_ids == fold
        train = ~test
        train_rows = [r for r, keep in zip(rows, train) if keep]
        C, _, _ = choose_C(
            X[train], y[train], inner_fold_ids(train_rows), len(GOALS),
            lambda yy, pp: bal_acc(yy, pp, len(GOALS)),
        )
        probs[test] = fit_predict(X[train], y[train], X[test], C, len(GOALS))
    return probs


def cached_repeat_cv(X: np.ndarray, y: np.ndarray, rows: list[dict[str, Any]], key: str) -> np.ndarray:
    path = ANALYSIS_CACHE / f"repeat4_{key}.npz"
    if path.exists():
        with np.load(path) as cached:
            return cached["probs"]
    probs = fit_repeat_cv(X, y, rows)
    atomic_npz(path, {"probs": probs})
    state(f"cached repeat4 predictions {key}")
    return probs


def bootstrap_indices(y: np.ndarray, n: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, len(y), size=(n, len(y)))


def ci(values: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    alpha = (1.0 - level) / 2.0
    return float(np.quantile(values, alpha)), float(np.quantile(values, 1.0 - alpha))


def score_boot(y: np.ndarray, pred: np.ndarray, idx: np.ndarray) -> np.ndarray:
    sampled_y, sampled_pred = y[idx], pred[idx]
    correct = sampled_pred == sampled_y
    recalls = []
    for goal in range(len(GOALS)):
        mask = sampled_y == goal
        with np.errstate(invalid="ignore", divide="ignore"):
            recalls.append(np.where(mask.sum(axis=1) > 0, (correct & mask).sum(axis=1) / mask.sum(axis=1), np.nan))
    return np.nanmean(np.stack(recalls, axis=1), axis=1)


def prediction_rows(
    rows: list[dict[str, Any]], probs: np.ndarray, reader: str, view: str,
    window: str, mode: str, split: str,
) -> list[dict[str, Any]]:
    pred = probs.argmax(axis=1)
    return [{
        "clip_id": row["clip_id"], "session": row["session"], "goal": row["goal"],
        "goal_group": GOAL_GROUP[row["goal"]], "reader": reader, "view": view,
        "window": window, "mode": mode, "split": split,
        "fold": row["session"] if split == "LOSO" else str(repeat_fold_ids(rows)[i]),
        "predicted_goal": GOALS[int(pred[i])],
        "correct": int(pred[i] == y_code(row["goal"])),
        "predicted_group": GOAL_GROUP[GOALS[int(pred[i])]],
        "group_correct": int(GOAL_GROUP[GOALS[int(pred[i])]] == GOAL_GROUP[row["goal"]]),
    } for i, row in enumerate(rows)]


def y_code(goal: str) -> int:
    return GOALS.index(goal)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty result: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def cmd_selftest(_args: argparse.Namespace) -> int:
    rows = [
        {"clip_id": f"{s}_{g}_{rep}", "session": s, "goal": GOALS[g], "order_idx": rep}
        for s in ("s1", "s2", "s3") for g in range(10) for rep in range(4)
    ]
    folds = np.asarray([r["session"] for r in rows])
    for fold in np.unique(folds):
        train_ids = {r["clip_id"] for r, f in zip(rows, folds) if f != fold}
        test_ids = {r["clip_id"] for r, f in zip(rows, folds) if f == fold}
        assert not train_ids & test_ids
        assert len(test_ids) == 40
    assert np.array_equal(repeat_fold_ids(rows), np.tile(np.arange(4), 30))
    fake = np.arange(3 * 7, dtype=np.float32).reshape(3, 7)
    s1, _ = feature_siglip(fake, np.array([0.0, .25, .5]), .5)
    s2, _ = feature_siglip(fake[[0, 2, 1]], np.array([0.0, .25, .5]), .5)
    assert np.array_equal(s1, s2), "S must be independent of frame order"
    for row in rows[:1]:
        windows = make_windows({"t_on_s": 2.0, "t_end_s": 8.0}, 6.0)
        assert all(0 <= end <= 6.0 for end in windows.values())
        assert windows["S"] == 0 and windows["p100"] <= 6.0
    for endpoint in (0.0, 0.5, 1.75, 4.0):
        frame_times = source_frame_indices(endpoint, 29.97) / 29.97
        assert np.all(frame_times <= endpoint + 1e-8)
    labels = np.repeat(np.arange(len(GOALS)), 12)
    idx = bootstrap_indices(labels, n=8)
    assert np.allclose(score_boot(labels, labels, idx), 1.0)
    # Inner selection receives only the two training sessions; the held-out session is absent.
    train_rows = [r for r in rows if r["session"] != "s3"]
    assert set(inner_fold_ids(train_rows)) == {"s1", "s2"}
    print("stage21a selftest PASS")
    return 0


def cmd_speed(args: argparse.Namespace) -> int:
    rows = load_labels(args.data)
    selected = [next(r for r in rows if r["clip_id"] == cid) for cid in
                ("s1_01_G08", "s1_40_G03", "s2_20_G02", "s3_26_G03", "s3_15_G10")]
    enc = Encoders(args.device)
    samples = []
    t0 = time.time()
    for i, row in enumerate(selected, 1):
        started = time.time()
        pair_times = {}
        for view in ("tren", "ego"):
            view_started = time.time()
            pair = extract_pair(enc, row, view, args.data, cache=False)
            pair_times[view] = {"siglip_frames": int(len(pair["sig_z"])),
                                "elapsed_seconds": time.time() - view_started}
        samples.append({"clip_id": row["clip_id"], "elapsed_seconds": time.time() - started, "views": pair_times})
        log(f"speed {i}/5 {row['clip_id']} elapsed={time.time() - started:.1f}s")
    result = {
        "device": args.device, "clips": samples, "total_seconds": time.time() - t0,
        "estimated_full_240_video_hours": (time.time() - t0) * 24 / 3600,
        "method": "five preregistered clips, both views, nine causal windows; encoder only",
    }
    out = WORK / "gpu_benchmark.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    state(f"GPU speed benchmark complete: {json.dumps(result, sort_keys=True)}")
    print(json.dumps(result, indent=2))
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    rows = load_labels(args.data)
    enc = Encoders(args.device)
    start = time.time()
    pairs = [(r, view) for r in rows for view in ("tren", "ego")]
    done = 0
    for i, (row, view) in enumerate(pairs, 1):
        path = FEAT / f"{row['clip_id']}_{view}.npz"
        required = {"sig_times", "sig_z", "duration_s"} | {f"vm_{WINDOW_NAMES[w]}" for w in WINDOWS}
        if path.exists():
            with np.load(path) as old:
                if required.issubset(old.files):
                    continue
        extract_pair(enc, row, view, args.data, cache=True)
        done += 1
        if done % 10 == 0 or i == len(pairs):
            elapsed = time.time() - start
            eta = elapsed / done * (len(pairs) - i) if done else 0
            log(f"extract {i}/{len(pairs)} pairs; new={done}; elapsed={elapsed/60:.1f}m; ETA={eta/60:.1f}m")
            state(f"extract progress {i}/{len(pairs)}; new={done}; elapsed={elapsed:.0f}s; ETA={eta:.0f}s")
    state(f"extraction complete in {time.time() - start:.0f}s")
    return 0


def _view_matrix(rows: list[dict[str, Any]], reader: str, view: str, window: str) -> np.ndarray:
    if view != "tren+ego":
        return feature_matrix(rows, view, reader, window)
    return np.concatenate(
        [feature_matrix(rows, side, reader, window) for side in ("tren", "ego")], axis=1
    )


def _confusion(y: np.ndarray, pred: np.ndarray) -> list[dict[str, Any]]:
    out = []
    for actual, goal in enumerate(GOALS):
        row: dict[str, Any] = {"actual": goal}
        row.update({f"pred_{g}": int(np.sum((y == actual) & (pred == j))) for j, g in enumerate(GOALS)})
        out.append(row)
    return out


def _save_analysis(all_preds: list[dict[str, Any]], summaries: list[dict[str, Any]]) -> None:
    _write_csv(RES / "recog.csv", all_preds)
    _write_csv(RES / "summary.csv", summaries)
    per_goal, per_session = [], []
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for p in all_preds:
        key = tuple(str(p[k]) for k in ("reader", "view", "window", "mode", "split"))
        grouped.setdefault(key, []).append(p)
    for key, values in grouped.items():
        reader, view, window, mode, split = key
        for goal in GOALS:
            for session in ("all", "s1", "s2", "s3"):
                selected = [r for r in values if r["goal"] == goal and
                            (session == "all" or r["session"] == session)]
                per_goal.append({
                    "reader": reader, "view": view, "window": window, "mode": mode, "split": split,
                    "goal": goal, "session": session, "n": len(selected),
                    "accuracy": float(np.mean([r["correct"] for r in selected])) if selected else "",
                })
        for session in ("s1", "s2", "s3"):
            selected = [r for r in values if r["session"] == session]
            per_session.append({
                "reader": reader, "view": view, "window": window, "mode": mode, "split": split,
                "session": session, "n": len(selected),
                "accuracy": float(np.mean([r["correct"] for r in selected])) if selected else "",
            })
        if split == "LOSO" and mode == "S+M":
            y = np.asarray([y_code(r["goal"]) for r in values])
            pred = np.asarray([y_code(r["predicted_goal"]) for r in values])
            _write_csv(RES / f"confusion_{view}_{reader}_{window}.csv", _confusion(y, pred))
    _write_csv(RES / "per_goal.csv", per_goal)
    _write_csv(RES / "per_session.csv", per_session)


def cmd_eval(_args: argparse.Namespace) -> int:
    rows = load_labels(_args.data)
    y = np.asarray([y_code(r["goal"]) for r in rows])
    boot_idx = bootstrap_indices(y)
    all_preds: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    paired: dict[tuple[str, str, str, str], np.ndarray] = {}
    principal: dict[tuple[str, str, str, str], np.ndarray] = {}

    # Scene-only classifiers are identical across temporal windows; fit them once.
    for reader in READERS:
        for view in VIEWS:
            Xs = _view_matrix(rows, reader, view, "S")
            p_s, _ = cached_loso(Xs, y, rows, f"{reader}_{view}_S")
            pred_s = p_s.argmax(1)
            for window in WINDOWS:
                all_preds.extend(prediction_rows(rows, p_s, reader, view, window, "S", "LOSO"))
                idx = boot_idx
                scores = score_boot(y, pred_s, idx)
                lo, hi = ci(scores)
                summaries.append({
                    "split": "LOSO", "reader": reader, "view": view, "window": window, "mode": "S",
                    "accuracy": float(np.mean(pred_s == y)), "ci95_low": lo, "ci95_high": hi,
                    "group_accuracy": group_accuracy(y, pred_s),
                })
                principal[(reader, view, window, "S")] = p_s

    for reader in READERS:
        for view in VIEWS:
            for window in WINDOWS:
                X = _view_matrix(rows, reader, view, window)
                probs, choices = cached_loso(X, y, rows, f"{reader}_{view}_{window}_SM")
                pred = probs.argmax(1)
                scores = score_boot(y, pred, boot_idx)
                lo, hi = ci(scores)
                summaries.append({
                    "split": "LOSO", "reader": reader, "view": view, "window": window, "mode": "S+M",
                    "accuracy": float(np.mean(pred == y)), "ci95_low": lo, "ci95_high": hi,
                    "group_accuracy": group_accuracy(y, pred),
                })
                all_preds.extend(prediction_rows(rows, probs, reader, view, window, "S+M", "LOSO"))
                principal[(reader, view, window, "S+M")] = probs
                if reader == "cat" and view == "tren" and window == "p50":
                    for fold, choice in choices.items():
                        state(f"LOSO cat/tren/p50 selected C {fold}: {json.dumps(choice, sort_keys=True)}")

    # Secondary repeat-stratified split is descriptive only.
    for window in ("S", "Pre", "On+1", "p25", "p50", "p75", "p100"):
        for mode in ("S", "S+M"):
            X = _view_matrix(rows, "cat", "tren", window)
            if mode == "S":
                X = _view_matrix(rows, "cat", "tren", "S")
            probs = cached_repeat_cv(X, y, rows, f"{window}_{mode}")
            all_preds.extend(prediction_rows(rows, probs, "cat", "tren", window, mode, "repeat4"))
            pred = probs.argmax(1)
            scores = score_boot(y, pred, boot_idx)
            lo, hi = ci(scores)
            summaries.append({
                "split": "repeat4", "reader": "cat", "view": "tren", "window": window, "mode": mode,
                "accuracy": float(np.mean(pred == y)), "ci95_low": lo, "ci95_high": hi,
                "group_accuracy": group_accuracy(y, pred),
            })

    # Paired comparisons use the same bootstrap draws for both predictions.
    for reader in READERS:
        for view in VIEWS:
            base = principal[(reader, view, "S", "S")].argmax(1)
            for window in WINDOWS:
                pred = principal[(reader, view, window, "S+M")].argmax(1)
                diff = score_boot(y, pred, boot_idx) - score_boot(y, base, boot_idx)
                lo, hi = ci(diff)
                paired[(reader, view, window, "S+M_minus_S")] = diff
                _ = lo, hi
    h1_probs = principal[("cat", "tren", "p50", "S+M")]
    h1_base = principal[("cat", "tren", "p50", "S")].argmax(1)
    h1_pred = h1_probs.argmax(1)
    h1_dist = score_boot(y, h1_pred, boot_idx) - score_boot(y, h1_base, boot_idx)
    h1_ci = ci(h1_dist, .95)
    h2_pre = principal[("cat", "tren", "Pre", "S+M")].argmax(1)
    h2_on = principal[("cat", "tren", "On+1", "S+M")].argmax(1)
    h2_dist = score_boot(y, h2_on, boot_idx) - score_boot(y, h2_pre, boot_idx)
    h2_ci = ci(h2_dist, .975)

    paired_rows = []
    for key, values in paired.items():
        reader, view, window, comparison = key
        level = .95
        lo, hi = ci(values, level)
        paired_rows.append({
            "reader": reader, "view": view, "window": window, "comparison": comparison,
            "mean_difference": float(np.mean(values)), "ci_level": level,
            "ci_low": lo, "ci_high": hi,
        })
    paired_rows.extend([
        {"reader": "cat", "view": "tren", "window": "p50", "comparison": "H1 S+M_minus_S",
         "mean_difference": float(np.mean(h1_dist)), "ci_level": .95,
         "ci_low": h1_ci[0], "ci_high": h1_ci[1]},
        {"reader": "cat", "view": "tren", "window": "On+1_vs_Pre", "comparison": "H2 On+1_minus_Pre",
         "mean_difference": float(np.mean(h2_dist)), "ci_level": .975,
         "ci_low": h2_ci[0], "ci_high": h2_ci[1]},
    ])
    _write_csv(RES / "paired.csv", paired_rows)

    touch_rows = []
    for reader in READERS:
        for view in VIEWS:
            for mode in ("S", "S+M"):
                pred = principal[(reader, view, "On+0.5", mode)].argmax(1)
                for subset, goals in (
                    ("disambiguated_at_t_on", TOUCH_DISAMBIGUATED),
                    ("requires_post_t_on", set(GOALS) - TOUCH_DISAMBIGUATED),
                ):
                    mask = np.asarray([row["goal"] in goals for row in rows])
                    touch_rows.append({
                        "reader": reader, "view": view, "window": "On+0.5", "mode": mode,
                        "subset": subset, "n": int(mask.sum()),
                        "accuracy": float(np.mean(pred[mask] == y[mask])),
                    })
    _write_csv(RES / "on05_resolvability.csv", touch_rows)

    # Negative control: shuffle training labels only, re-select C within each outer fold.
    from stage18_scene_motion import choose_C, fit_predict, bal_acc
    X = _view_matrix(rows, "cat", "tren", "p50")
    sessions = np.asarray([r["session"] for r in rows])
    perm_cache = ANALYSIS_CACHE / "negative_control"
    perm_cache.mkdir(parents=True, exist_ok=True)
    perm_rows = []
    for rep in range(N_PERM):
        perm_path = perm_cache / f"rep_{rep:02d}.npz"
        if perm_path.exists():
            with np.load(perm_path) as cached:
                pred = cached["pred"]
        else:
            pred = np.empty(len(rows), dtype=int)
            for fold_i, fold in enumerate(sorted(set(sessions))):
                test = sessions == fold
                train = ~test
                train_rows = [r for r, keep in zip(rows, train) if keep]
                shuffled = y[train].copy()
                fold_rng = np.random.default_rng(SEED + rep * 100 + fold_i)
                fold_rng.shuffle(shuffled)
                C, _, _ = choose_C(
                    X[train], shuffled, inner_fold_ids(train_rows), len(GOALS),
                    lambda yy, pp: bal_acc(yy, pp, len(GOALS)),
                )
                pred[test] = fit_predict(X[train], shuffled, X[test], C, len(GOALS)).argmax(1)
            atomic_npz(perm_path, {"pred": pred})
            state(f"cached negative-control prediction repeat {rep + 1}/{N_PERM}")
        perm_rows.append({"repeat": rep, "accuracy": float(np.mean(pred == y))})
    _write_csv(RES / "negative_control.csv", perm_rows)

    # Required out-of-fold predictions for gated Part B; no robot evaluation is run here.
    oof = []
    for window in ("S", "p50"):
        mode = "S" if window == "S" else "S+M"
        probs = principal[("cat", "tren", window, mode)]
        oof.extend(prediction_rows(rows, probs, "cat", "tren", window, mode, "LOSO"))
    _write_csv(RES / "oof_predictions.csv", oof)
    _save_analysis(all_preds, summaries)
    _copy_inventory_outputs()
    _write_report(summaries, h1_ci, h2_ci, principal, y, touch_rows)
    state("evaluation complete; summary and all per-clip outputs written")
    return 0


def _copy_inventory_outputs() -> None:
    for name in ("geometry.csv", "alignment_tren_ego.csv"):
        source = WORK / name
        if source.is_file():
            (RES / name).write_text(source.read_text(encoding="utf-8"), encoding="utf-8")


def _write_report(
    summaries: list[dict[str, Any]], h1_ci: tuple[float, float], h2_ci: tuple[float, float],
    principal: dict[tuple[str, str, str, str], np.ndarray], y: np.ndarray,
    touch_rows: list[dict[str, Any]],
) -> None:
    by_key = {(r["reader"], r["view"], r["window"], r["mode"], r["split"]): r for r in summaries}
    r0 = by_key[("cat", "tren", "S", "S", "LOSO")]["accuracy"]
    h1_diff = by_key[("cat", "tren", "p50", "S+M", "LOSO")]["accuracy"] - r0
    h2_diff = (
        by_key[("cat", "tren", "On+1", "S+M", "LOSO")]["accuracy"]
        - by_key[("cat", "tren", "Pre", "S+M", "LOSO")]["accuracy"]
    )
    r0_ok = r0 <= .20
    h1_ok = h1_diff >= .10 and h1_ci[0] > 0
    h2_ok = h2_diff >= .10 and h2_ci[0] > 0
    h1_status = "NOT CLAIMED (R0 FAIL)" if not r0_ok else ("PASS" if h1_ok else "FAIL")
    lines = [
        "# Stage 21A results",
        "",
        "All accuracies are out-of-fold over the three recording sessions; chance is 10% for ten goals and 1/6 for six goal groups.",
        "The camera, reader, windows, and analysis were fixed in `PREREG.md` before feature extraction.",
        "",
        "| Reader | View | Window | Mode | Accuracy | 95% clip-bootstrap CI | 6-group accuracy |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for row in summaries:
        if row["split"] != "LOSO":
            continue
        lines.append(
            f"| {row['reader']} | {row['view']} | {row['window']} | {row['mode']} | "
            f"{row['accuracy']:.3f} | [{row['ci95_low']:.3f}, {row['ci95_high']:.3f}] | "
            f"{row['group_accuracy']:.3f} |"
        )
    lines.extend([
        "",
        "## Preregistered gates",
        "",
        f"- **R0:** {'PASS' if r0_ok else 'FAIL'}; cat/tren/S = {r0:.3f} (limit 0.200).",
        f"- **H1:** {h1_status}; p50 (S+M) − S = {h1_diff:+.3f}, "
        f"95% paired CI [{h1_ci[0]:+.3f}, {h1_ci[1]:+.3f}].",
        f"- **H2:** {'PASS' if h2_ok else 'FAIL'}; On+1 − Pre = {h2_diff:+.3f}, "
        f"97.5% paired CI [{h2_ci[0]:+.3f}, {h2_ci[1]:+.3f}].",
        "",
        "## On+0.5 resolvability subgroup",
        "",
        "| Reader | View | Mode | Subset | n | Accuracy |",
        "|---|---|---|---|---:|---:|",
    ])
    for row in touch_rows:
        lines.append(
            f"| {row['reader']} | {row['view']} | {row['mode']} | {row['subset']} | "
            f"{row['n']} | {row['accuracy']:.3f} |"
        )
    lines.extend([
        "",
        "## Secondary repeat-stratified split",
        "",
        "Descriptive four-fold split; each test fold contains one repetition per goal/session. It is not the primary inference.",
        "",
        "| Window | Mode | Accuracy | 95% clip-bootstrap CI | 6-group accuracy |",
        "|---|---|---:|---|---:|",
    ])
    for row in summaries:
        if row["split"] != "repeat4":
            continue
        lines.append(
            f"| {row['window']} | {row['mode']} | {row['accuracy']:.3f} | "
            f"[{row['ci95_low']:.3f}, {row['ci95_high']:.3f}] | {row['group_accuracy']:.3f} |"
        )
    lines.extend([
        "",
        "All per-clip predictions, fold-level results, confidence intervals, negative controls, and confusion matrices are in the adjacent CSV files.",
        "The data contain recordings from one person only; any positive conclusion is limited to cross-session performance for that person.",
        "Part B robot rollouts were not run.",
        "",
    ])
    (RES / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    os.environ.setdefault("HF_HOME", "/media/dhqg/d3/hf_cache")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    import cv2
    import torch

    cv2.setNumThreads(4)
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("selftest", "speed", "extract", "eval"))
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.command == "selftest":
        return cmd_selftest(args)
    if args.command == "speed":
        return cmd_speed(args)
    if args.command == "extract":
        return cmd_extract(args)
    return cmd_eval(args)


if __name__ == "__main__":
    raise SystemExit(main())
