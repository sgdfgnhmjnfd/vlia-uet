#!/usr/bin/env python3
"""Stage 22 Step 4 features (CPU, PREREG 987e52c6): S7414, both views, windows S / M(end-2s) / M(end-1s) / M(end).

VideoMAE-SSv2 (Stage 19 Encoder: 16 frames evenly in the window, 224 centre crop, fc_norm(mean token), L2; S = first frame
x16) and SigLIP so400m-384 (get_image_features, L2 per frame, mean over the same 16 frames; S = first frame).
Cache: one npz per (episode, view) in OUT; resumable. CPU only (GPU is training): torch threads from VLIA_THREADS (6).
  python scripts/habit_features.py [--limit N]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(int(os.environ.get("VLIA_THREADS", 6)))
sys.path.insert(0, "/media/dhqg/d3/vlia-ego/scripts")  # Stage 19 code path, read only (commit 4942b23)
import stage19_temporal as S19  # noqa: E402

ROOT = Path("/media/dhqg/d3/datasets/habit/full")
RES = Path(__file__).resolve().parents[1] / "results/stage22_habit_supervisor"
OUT = Path("/media/dhqg/d3/vlia_outputs/stage22_features")
VIEWS = ("front_view", "human_front_view")
FPS = 10
SIG = "google/siglip-so400m-patch14-384"


def windows(end):
    w = {"S": np.zeros(16, int)}
    for name, e in (("M_end-2s", end - 2 * FPS), ("M_end-1s", end - FPS), ("M_end", end)):
        e = max(e, 0)
        w[name] = np.round(np.linspace(max(0, e - 2 * FPS), e, 16)).astype(int)
    return w


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    import csv
    import cv2
    from transformers import AutoModel, AutoProcessor

    anc = {int(r["episode_index"]): int(r["point_end"]) for r in csv.DictReader(open(RES / "anchors.csv")) if r["sid"] == "S7414"}
    gold = {int(r["episode_index"]) for r in csv.DictReader(open(RES / "k_gold_S7414.csv"))}
    eps = sorted(e for e in anc if e in gold)[: a.limit or None]  # gold episodes only (277)
    vm = S19.Encoder()
    sg, sp = AutoModel.from_pretrained(SIG).eval(), AutoProcessor.from_pretrained(SIG)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for n, i in enumerate(eps):
        end = anc[i] - 1  # last frame of the pointing subtask
        W = windows(end)
        for v in VIEWS:
            f = OUT / f"{i:06d}_{v}.npz"
            if f.exists():
                continue
            path = str(ROOT / f"videos/chunk-{i // 1000:03d}/observation.images.{v}/episode_{i:06d}.mp4")
            need = sorted({int(x) for w in W.values() for x in w})
            pre = S19.read_frames(path, need)  # VideoMAE-preprocessed (3, 224, 224)
            cap, raw, k = cv2.VideoCapture(path), {}, 0
            while k <= max(need):
                ok, fr = cap.read()
                if not ok:
                    break
                if k in need:
                    raw[k] = np.ascontiguousarray(fr[:, :, ::-1])
                k += 1
            cap.release()
            last = raw[max(raw)]
            for x in need:
                raw.setdefault(x, last)
            vmf = vm(np.stack([np.stack([pre[x] for x in W[w]]) for w in W]))
            with torch.inference_mode():
                px = sp(images=[raw[x] for x in need], return_tensors="pt")["pixel_values"]
                z = sg.get_image_features(pixel_values=px)
                z = getattr(z, "pooler_output", z)
                z = torch.nn.functional.normalize(z.float(), dim=-1).numpy()
            pos = {x: j for j, x in enumerate(need)}
            sgf = np.stack([z[[pos[x] for x in (W[w][:1] if w == "S" else W[w])]].mean(0) for w in W])
            np.savez(f, names=np.array(list(W)), videomae=vmf.astype(np.float32), siglip=sgf.astype(np.float32),
                     frames=np.stack(list(W.values())), end=end, short=np.array([w != "S" and W[w][0] == 0 and W[w][-1] - W[w][0] < 2 * FPS for w in W]))
        print(f"{n + 1}/{len(eps)} ep {i} {(time.time() - t0) / (n + 1):.1f}s/ep", flush=True)


if __name__ == "__main__":
    main()
