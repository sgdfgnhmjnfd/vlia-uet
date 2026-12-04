#!/usr/bin/env python3
import argparse
import os
import sys
import time

import numpy as np

try:
    import torch
    from torch import nn
except ImportError:
    torch = None
    nn = None

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
VM_PATH = os.path.join(SCRIPTS, "..", "..", "scripts")
sys.path.insert(0, SCRIPTS)
sys.path.insert(0, os.path.abspath(VM_PATH))
import stage23_core as C
import stage23b_siglip as S

CACHE = os.environ.get("S26_VMC", "/data/breakfast_videomae_win2s_cache")
LIMIT_SPEED = 5
FPS = 15
WINDOW = 16
STRIDE = 30


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def make_starts(n50):
    starts = list(range(0, n50 - WINDOW + 1, STRIDE))
    return np.asarray(starts, dtype=np.int64)


def cmd_extract(args):
    os.makedirs(CACHE, exist_ok=True)
    import cv2
    sys.path.insert(0, os.path.abspath(VM_PATH))
    import stage24_videomae_breakfast as VM

    encoder = VM.Encoder()
    used = S.used_videos()
    todo = [row for row in used if not os.path.exists(os.path.join(CACHE, row["vid"] + ".npz"))]
    todo = todo[: args.limit]
    log(f"{len(used)} used; {len(todo)} to extract")

    t0 = time.time()
    total_windows = 0
    for i, row in enumerate(todo):
        vid = row["vid"]
        siglip = S.load_feat_cache("siglip", vid)
        n50 = C.prefix_n(int(siglip["T"]), 0.50)
        starts = make_starts(n50)
        ends = starts + WINDOW - 1
        if len(starts) == 0:
            z = np.zeros((0, 768), dtype=np.float32)
        else:
            wanted = sorted(set(
                int(x)
                for s in starts
                for x in range(int(s), int(s + WINDOW))
            ))
            fr = VM.read_frames(row["path"], wanted)
            chunks = []
            for b in range(0, len(starts), 8):
                bs = starts[b:b + 8]
                clips = np.stack([
                    np.stack([fr[int(s + j)] for j in range(WINDOW)])
                    for s in bs
                ])
                chunks.append(encoder(clips))
            z = np.concatenate(chunks).astype(np.float32)
        tmp = os.path.join(CACHE, vid + ".npz.tmp")
        with open(tmp, "wb") as fh:
            np.savez(fh, start=starts, end=ends, z=z)
        os.replace(tmp, os.path.join(CACHE, vid + ".npz"))
        total_windows += len(starts)
        elapsed = time.time() - t0
        clip_s = elapsed / max(1, total_windows)
        remaining_windows = 0
        remaining_videos = len(todo) - i - 1
        if remaining_videos:
            remaining_windows = remaining_videos * (total_windows / (i + 1))
        eta = remaining_windows * clip_s
        log(f"{i+1}/{len(todo)} {vid} windows={len(starts)} "
            f"{clip_s:.3f} s/window ETA={time.strftime('%H:%M', time.localtime(time.time()+eta))}")

    elapsed = time.time() - t0
    log(f"extract complete videos={len(todo)} elapsed={elapsed:.1f}s")


class TimeFourier(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(2, 256)

    def forward(self, pos, n, fps=15):
        if pos.shape[0] == 0:
            return pos.new_zeros((0, 256))
        x = torch.stack([pos.float() / float(n), (n - pos).float() / fps], dim=1)
        return self.lin(x)


class ACFFusion(nn.Module):
    def __init__(self, t_mode="mean", g_mode="const", classes=10):
        super().__init__()
        self.t_mode = t_mode
        self.g_mode = g_mode
        self.ln_s, self.ln_m = nn.LayerNorm(1152), nn.LayerNorm(768)
        self.proj_s = nn.Linear(1152, 256)
        self.proj_m = nn.Linear(768, 256)
        self.time_s, self.time_m = TimeFourier(), TimeFourier()
        self.mean_m = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 256))
        self.cross = nn.MultiheadAttention(256, 4, dropout=0.0, batch_first=True)
        self.ln_h = nn.LayerNorm(256)
        self.class_s = nn.Linear(256, classes)
        self.class_m = nn.Linear(256, classes)
        if t_mode == "causal":
            layer = nn.TransformerEncoderLayer(
                d_model=256, nhead=4, dim_feedforward=512, dropout=0.3,
                batch_first=True, norm_first=True,
            )
            self.temporal_s = nn.TransformerEncoder(layer, num_layers=1)
            self.temporal_m = nn.TransformerEncoder(layer, num_layers=1)
            self.lambda_attn = nn.Parameter(torch.tensor(0.1))
        else:
            self.temporal_s = self.temporal_m = None
            self.lambda_attn = None
        if g_mode == "const":
            self.gate = nn.Parameter(torch.zeros(classes))
            self.gate_mlp = None
        else:
            self.gate_mlp = nn.Sequential(
                nn.Linear(256 * 2 + 2 + 1, 64), nn.ReLU(), nn.Linear(64, classes),
            )

    def summarize(self, z, pos, n, branch):
        if z.shape[0] == 0:
            if branch == "s":
                return z.new_zeros(256)
            return z.new_zeros(256)
        ln = self.ln_s if branch == "s" else self.ln_m
        proj = self.proj_s if branch == "s" else self.proj_m
        tm = self.time_s if branch == "s" else self.time_m
        x = proj(ln(z)) + tm(pos, n)
        if self.t_mode == "mean":
            h = x.mean(dim=0)
        else:
            mask = torch.ones((1, len(x)), dtype=torch.bool, device=x.device)
            temporal = self.temporal_s if branch == "s" else self.temporal_m
            y = temporal(x.unsqueeze(0), src_key_padding_mask=~mask).squeeze(0)
            bias = -torch.relu(self.lambda_attn) * ((n - pos).float() / 15)
            weights = torch.softmax(bias, dim=0)
            h = (weights[:, None] * y).sum(dim=0)
        return h

    def entropy(self, probs):
        return -(probs * torch.clamp(probs, min=1e-8).log()).sum(dim=-1) / np.log(probs.shape[-1])

    def forward(self, zs, ps, zm, pm, n, p_ratio):
        h_s = self.summarize(zs, ps, n, "s")
        h_m = self.summarize(zm, pm, n, "m")
        if zm.shape[0]:
            m_in = self.proj_m(self.ln_m(zm))
            xm = m_in
        else:
            xm = h_m.new_zeros((1, 256))
        hx, _ = self.cross(h_s.unsqueeze(0).unsqueeze(0), xm.unsqueeze(0),
                           xm.unsqueeze(0), need_weights=False)
        h_m = self.ln_h(hx.squeeze(0).squeeze(0) + h_m)
        p_s = torch.softmax(self.class_s(h_s), dim=-1)
        p_m = torch.softmax(self.class_m(h_m), dim=-1)
        if self.g_mode == "const":
            g = torch.sigmoid(self.gate)
        else:
            entropy = torch.cat([self.entropy(p_s).unsqueeze(0),
                                 self.entropy(p_m).unsqueeze(0)])
            inp = torch.cat([h_s, h_m, entropy, p_ratio.new_tensor([p_ratio])])
            g = torch.sigmoid(self.gate_mlp(inp))
        p = torch.clamp(g * p_s + (1 - g) * p_m, min=1e-8)
        return p / p.sum(), p_s, p_m, g


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    ext = sub.add_parser("extract")
    ext.add_argument("--limit", type=int, default=492)
    args = parser.parse_args()
    if args.cmd == "extract":
        cmd_extract(args)


if __name__ == "__main__":
    main()
