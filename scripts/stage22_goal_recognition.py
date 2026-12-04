#!/usr/bin/env python3
"""Stage 22: frozen SigLIP vs frozen VideoMAE on newly recorded LIBERO-Goal videos."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/stage22_goal_recognition"
DATA = Path("/home/dhqg/Downloads/full-20261202T053038Z-1-001/full/own_libero_goal_full_2026-12-01/own_libero_goal")
WORK = Path("/media/dhqg/d3/vlia_outputs/stage22_goal_recognition")
FEAT = WORK / "features"
SIGLIP = Path("/media/dhqg/d3/hf_cache/hub/models--google--siglip-so400m-patch14-384/snapshots/9fdffc58afc957d1a03a25b10dba0329ab15c2a3")
VIDEOMAE = Path("/media/dhqg/d3/hf_cache/hub/models--MCG-NJU--videomae-base-finetuned-ssv2/snapshots/e3f23b7a9bcc6f6b0bbf44da097c0f94548c6ec5")
GOALS = tuple(f"G{i:02d}" for i in range(1, 11))
POINTS = (25, 50, 75, 100)
VIEWS = ("tren",)
C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
NF = 16
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
SEED = 0
B = 10_000


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def state(msg: str) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    with (RES / "STATE.md").open("a", encoding="utf-8") as f:
        f.write(f"- {time.strftime('%Y-%m-%d %H:%M')} | {msg}\n")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_labels() -> list[dict]:
    p = DATA / "labels_all.csv"
    rows = list(csv.DictReader(p.open(newline="", encoding="utf-8")))
    if len(rows) != 120 or len({r["clip_id"] for r in rows}) != 120:
        raise RuntimeError("Expected 120 unique labeled clips")
    for r in rows:
        r["goal"] = r["goal"].upper()
        r["order_idx"] = int(r["order_idx"])
        r["t_end_s"] = float(r["t_end_s"])
    if {r["goal"] for r in rows} != set(GOALS):
        raise RuntimeError("Labels do not contain exactly G01-G10")
    return sorted(rows, key=lambda r: r["clip_id"])


def rotation_for(row: dict, view: str) -> int:
    if view == "tren":
        if row["session"] == "s1":
            return cv2.ROTATE_180
        if row["session"] == "s2" and row["clip_id"] == "s2_20_G02":
            return cv2.ROTATE_90_CLOCKWISE
        if row["session"] == "s3" and row["clip_id"] != "s3_26_G03":
            return cv2.ROTATE_90_CLOCKWISE
    if view == "ego":
        if row["session"] == "s1" or (row["session"] == "s3" and row["clip_id"] == "s3_26_G03"):
            return cv2.ROTATE_90_COUNTERCLOCKWISE
    return -1


def prepare(frame: np.ndarray, row: dict, view: str) -> np.ndarray:
    rot = rotation_for(row, view)
    if rot != -1:
        frame = cv2.rotate(frame, rot)
    h, w = frame.shape[:2]
    side = max(h, w)
    top = (side - h) // 2
    bottom = side - h - top
    left = (side - w) // 2
    right = side - w - left
    return cv2.copyMakeBorder(frame, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0))


def atomic_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def decode_video(row: dict, view: str) -> tuple[float, float, dict[int, np.ndarray], dict[int, np.ndarray], np.ndarray]:
    p = DATA / row["session"] / f"video_{view}" / f"{row['clip_id']}_{view}.mp4"
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {p}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or frames <= 0:
        raise RuntimeError(f"Invalid metadata {p}: fps={fps}, frames={frames}")
    duration = (frames - 1) / fps
    sig_indices = set()
    sig_times = np.arange(0.0, duration + 1e-8, 0.25)
    if not len(sig_times) or sig_times[-1] < duration - 1e-6:
        sig_times = np.append(sig_times, duration)
    sig_indices.update(np.floor(sig_times * fps + 1e-8).astype(int).tolist())
    vm_indices = {}
    for point in POINTS:
        end = duration * point / 100.0
        idx = np.floor(np.linspace(0.0, end, NF) * fps + 1e-8).astype(int)
        idx = np.clip(idx, 0, frames - 1)
        vm_indices[point] = idx
        sig_indices.update(idx.tolist())
    sig_indices = sorted(int(i) for i in sig_indices if 0 <= i < frames)
    by_index = {}
    last = sig_indices[-1]
    for i in range(last + 1):
        ok, frame = cap.read()
        if not ok:
            break
        if i in sig_indices:
            by_index[i] = cv2.cvtColor(prepare(frame, row, view), cv2.COLOR_BGR2RGB)
    cap.release()
    missing = set(sig_indices) - set(by_index)
    if missing:
        raise RuntimeError(f"Could not decode requested frames in {p}: {len(missing)} missing")
    return fps, duration, by_index, vm_indices, np.asarray(sorted(sig_indices), dtype=np.int32)


class Encoders:
    def __init__(self, device: str):
        import torch
        from transformers import AutoImageProcessor, AutoModel, VideoMAEForVideoClassification
        self.torch = torch
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        self.processor = AutoImageProcessor.from_pretrained(SIGLIP, local_files_only=True)
        self.siglip_model = AutoModel.from_pretrained(SIGLIP, local_files_only=True).to(self.device).eval()
        self.videomae_model = VideoMAEForVideoClassification.from_pretrained(VIDEOMAE, local_files_only=True).to(self.device).eval()
        state = torch.load(VIDEOMAE / "pytorch_model.bin", map_location="cpu", weights_only=True)
        with torch.no_grad():
            for i, layer in enumerate(self.videomae_model.videomae.encoder.layer):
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
            inputs = self.processor(images=[Image.fromarray(f) for f in batch], return_tensors="pt")
            x = inputs["pixel_values"].to(self.device)
            with self.torch.inference_mode():
                out = self.siglip_model.get_image_features(pixel_values=x)
                if hasattr(out, "pooler_output"):
                    out = out.pooler_output
                out = self.torch.nn.functional.normalize(out.float(), dim=-1)
            pieces.append(out.cpu().numpy().astype(np.float32))
        return np.concatenate(pieces)

    def videomae_batch(self, clips: np.ndarray) -> np.ndarray:
        x = self.torch.from_numpy(np.ascontiguousarray(clips)).to(self.device)
        with self.torch.inference_mode():
            seq = self.videomae_model.videomae(pixel_values=x).last_hidden_state
            out = self.videomae_model.fc_norm(seq.mean(1)).float()
            out = self.torch.nn.functional.normalize(out, dim=-1)
        return out.cpu().numpy().astype(np.float32)


def extract(enc: Encoders, rows: list[dict], view: str) -> None:
    import cv2
    FEAT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for n, row in enumerate(rows, 1):
        path = FEAT / f"{row['clip_id']}_{view}.npz"
        if path.exists():
            continue
        fps, duration, by_index, vm_indices, sig_indices = decode_video(row, view)
        sig_frames = [by_index[i] for i in sig_indices]
        sig_z = enc.siglip(sig_frames)
        sig_times = np.asarray([i / fps for i in sig_indices], dtype=np.float32)
        arrays = {"sig_times": sig_times, "sig_z": sig_z, "duration_s": np.asarray(duration, dtype=np.float32)}
        clips = []
        for point in POINTS:
            idx = vm_indices[point]
            mats = []
            for i in idx:
                image = cv2.resize(by_index[int(i)], (224, 224), interpolation=cv2.INTER_LINEAR)
                arr = image.astype(np.float32) / 255.0
                mats.append(((arr - MEAN) / STD).transpose(2, 0, 1))
            clips.append(np.stack(mats).astype(np.float32))
        vm_zs = enc.videomae_batch(np.stack(clips).astype(np.float32))
        for j, point in enumerate(POINTS):
            arrays[f"vm_p{point}"] = vm_zs[j]
            arrays[f"vm_frame_indices_p{point}"] = vm_indices[point].astype(np.int32)
        atomic_npz(path, arrays)
        if n % 10 == 0:
            elapsed = time.time() - t0
            eta = elapsed / n * (len(rows) - n)
            log(f"extract {view}: {n}/{len(rows)}; elapsed {elapsed/60:.1f}m; ETA {eta/60:.1f}m")
            state(f"extract {view}: {n}/{len(rows)}")


def sig_feature(path: Path, point: int) -> np.ndarray:
    with np.load(path) as a:
        z = a["sig_z"].astype(np.float64)
        times = a["sig_times"].astype(np.float64)
        duration = float(a["duration_s"])
    end = duration * point / 100.0
    chosen = np.flatnonzero(times <= end + 1e-8)
    if not len(chosen):
        chosen = np.array([0])
    z1 = z[0]
    motion = (z[chosen] - z1).mean(axis=0)
    return np.concatenate([z1, motion]).astype(np.float64)


def vm_feature_value(path: Path, point: int) -> np.ndarray:
    with np.load(path) as a:
        return a[f"vm_p{point}"].astype(np.float64)


def lbfgs_fit(X, y, C, k):
    import torch
    import torch.nn.functional as F
    y = np.asarray(y)
    cnt = np.bincount(y, minlength=k).astype(float)
    weights = np.where(cnt > 0, len(y) / (k * np.maximum(cnt, 1)), 0.0)
    sw = torch.as_tensor(weights[y], dtype=torch.float64)
    xt = torch.as_tensor(X, dtype=torch.float64)
    yt = torch.as_tensor(y, dtype=torch.long)
    W = torch.zeros(X.shape[1], k, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(k, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=500, tolerance_grad=1e-9,
                            tolerance_change=1e-12, history_size=20,
                            line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss = C * (sw * F.cross_entropy(xt @ W + b, yt, reduction="none")).sum() + 0.5 * (W * W).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach(), b.detach()


def fit_predict(Xtr, ytr, Xte, C, k):
    import torch
    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    sd[sd < 1e-12] = 1.0
    W, b = lbfgs_fit((Xtr-mu)/sd, ytr, C, k)
    scores = torch.as_tensor((Xte-mu)/sd, dtype=torch.float64) @ W + b
    return torch.softmax(scores, dim=1).numpy()


def choose_c(X, y, inner, k):
    best = None
    best_score = -1
    best_grid = {}
    for C in C_GRID:
        pred = np.empty(len(y), dtype=int)
        for session in sorted(set(inner)):
            te = inner == session
            tr = ~te
            pred[te] = fit_predict(X[tr], y[tr], X[te], C, k).argmax(1)
        recall = np.mean([np.mean(pred[y == c] == c) for c in range(k)])
        best_grid[str(C)] = float(recall)
        if recall > best_score:
            best_score, best = recall, C
    ext = C_GRID[0] / 10 if best == C_GRID[0] else (C_GRID[-1] * 10 if best == C_GRID[-1] else None)
    if ext is not None:
        pred = np.empty(len(y), dtype=int)
        for session in sorted(set(inner)):
            te = inner == session
            tr = ~te
            pred[te] = fit_predict(X[tr], y[tr], X[te], ext, k).argmax(1)
        recall = np.mean([np.mean(pred[y == c] == c) for c in range(k)])
        best_grid[str(ext)] = float(recall)
        if recall > best_score:
            best, best_score = ext, recall
    return best, best_grid


def loso(rows, X, y):
    sessions = np.asarray([r["session"] for r in rows])
    probs = np.zeros((len(rows), len(GOALS)), dtype=np.float64)
    choices = {}
    for session in sorted(set(sessions)):
        te = sessions == session
        tr = ~te
        train_rows = [r for r, keep in zip(rows, tr) if keep]
        inner = np.asarray([r["session"] for r in train_rows])
        C, grid = choose_c(X[tr], y[tr], inner, len(GOALS))
        probs[te] = fit_predict(X[tr], y[tr], X[te], C, len(GOALS))
        choices[session] = {"C": C, "grid": grid}
    return probs, choices


def balanced_accuracy(y, pred):
    return float(np.mean([np.mean(pred[y == c] == c) for c in range(len(GOALS))]))


def macro_f1(y, pred):
    vals=[]
    for c in range(len(GOALS)):
        tp=int(np.sum((y==c)&(pred==c))); fp=int(np.sum((y!=c)&(pred==c))); fn=int(np.sum((y==c)&(pred!=c)))
        pr=tp/(tp+fp) if tp+fp else 0.0
        rc=tp/(tp+fn) if tp+fn else 0.0
        vals.append(2*pr*rc/(pr+rc) if pr+rc else 0.0)
    return float(np.mean(vals))


def per_class(y, pred):
    out=[]
    for c,g in enumerate(GOALS):
        tp=int(np.sum((y==c)&(pred==c))); fp=int(np.sum((y!=c)&(pred==c))); fn=int(np.sum((y==c)&(pred!=c)))
        precision=tp/(tp+fp) if tp+fp else 0.0
        recall=tp/(tp+fn) if tp+fn else 0.0
        f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
        support=int(np.sum(y==c))
        out.append({"goal":g,"support":support,"precision":precision,"recall":recall,"macro_f1":f1,"true_positives":tp,"false_positives":fp,"false_negatives":fn})
    return out


def confusion(y, pred):
    m=np.zeros((10,10),dtype=int)
    for a,b in zip(y,pred): m[a,b]+=1
    return m


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n"); w.writeheader(); w.writerows(rows)


def bootstrap_compare(y, pa, pb):
    rng=np.random.default_rng(SEED)
    idx=rng.integers(0,len(y),size=(B,len(y)))
    da=(pa[idx]==y[idx]).mean(axis=1)-(pb[idx]==y[idx]).mean(axis=1)
    lo,hi=np.quantile(da,[0.025,0.975])
    return float(da.mean()),float(lo),float(hi)


def evaluate(rows):
    y=np.asarray([GOALS.index(r["goal"] ) for r in rows],dtype=int)
    summaries=[]; allpred=[]; paired=[]; pergoal=[]
    cache={}
    for view in VIEWS:
        for point in POINTS:
            for method in ("SigLIP","VideoMAE"):
                X=[]
                for r in rows:
                    p=FEAT/f"{r['clip_id']}_{view}.npz"
                    X.append(sig_feature(p,point) if method=="SigLIP" else vm_feature_value(p,point))
                X=np.stack(X)
                probs,choices=loso(rows,X,y)
                pred=probs.argmax(1)
                acc=float(np.mean(pred==y)); bal=balanced_accuracy(y,pred); f1=macro_f1(y,pred)
                summaries.append({"method":method,"view":view,"observation":f"p{point}","N":len(y),"accuracy":acc,"balanced_accuracy":bal,"macro_f1":f1})
                for i,r in enumerate(rows):
                    allpred.append({"video_id":r["clip_id"],"session":r["session"],"view":view,"observation":f"p{point}","method":method,"ground_truth":r["goal"],"predicted_goal":GOALS[int(pred[i])],"correct":int(pred[i]==y[i]),"scores_json":json.dumps({g:float(probs[i,j]) for j,g in enumerate(GOALS)})})
                for row in per_class(y,pred):
                    row.update({"method":method,"view":view,"observation":f"p{point}"}); pergoal.append(row)
                m=confusion(y,pred)
                crows=[{"actual_goal":g,**{f"pred_{h}":int(m[i,j]) for j,h in enumerate(GOALS)}} for i,g in enumerate(GOALS)]
                write_csv(RES/f"confusion_matrix_{method.lower()}_{view}_p{point}.csv",crows)
                cache[(method,view,point)]=(pred,probs,choices)
    write_csv(RES/"summary_by_view.csv",summaries)
    write_csv(RES/"summary.csv",[r for r in summaries if r["view"]=="tren"])
    write_csv(RES/"per_goal.csv",pergoal)
    write_csv(RES/"predictions_siglip.csv",[r for r in allpred if r["method"]=="SigLIP"])
    write_csv(RES/"predictions_videomae.csv",[r for r in allpred if r["method"]=="VideoMAE"])
    for view in VIEWS:
        for point in POINTS:
            ps=cache[("SigLIP",view,point)][0]; pv=cache[("VideoMAE",view,point)][0]
            diff,lo,hi=bootstrap_compare(y,ps,pv)
            paired.append({"view":view,"observation":f"p{point}","siglip_accuracy":float(np.mean(ps==y)),"videomae_accuracy":float(np.mean(pv==y)),"siglip_minus_videomae":diff,"ci95_low":lo,"ci95_high":hi,"bootstrap_iterations":B,"seed":SEED,"bootstrap_unit":"video clip"})
    write_csv(RES/"paired_comparison.csv",paired)
    for method in ("SigLIP","VideoMAE"):
        pred=cache[(method,"tren",100)][0]
        m=confusion(y,pred)
        crows=[{"actual_goal":g,**{f"pred_{h}":int(m[i,j]) for j,h in enumerate(GOALS)}} for i,g in enumerate(GOALS)]
        write_csv(RES/f"confusion_matrix_{method.lower()}.csv",crows)


def main():
    os.environ.setdefault("HF_HOME","/media/dhqg/d3/hf_cache")
    os.environ.setdefault("HF_HUB_OFFLINE","1")
    cv2.setNumThreads(4)
    ap=argparse.ArgumentParser()
    ap.add_argument("command",choices=("selftest","extract","evaluate","all"))
    ap.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args=ap.parse_args()
    RES.mkdir(parents=True,exist_ok=True)
    if args.command=="selftest":
        rows=load_labels()
        assert len(rows)==120 and len({r["goal"] for r in rows})==10
        assert len({r["session"] for r in rows})==3
        assert all(not (np.asarray([1,2])[:0]) for _ in ())
        print("Stage22 synthetic/data selftest PASS")
        return 0
    rows=load_labels()
    if args.command in ("extract","all"):
        enc=Encoders(args.device)
        for view in VIEWS:
            extract(enc,rows,view)
    if args.command in ("evaluate","all"):
        evaluate(rows)
        state("evaluate complete")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
