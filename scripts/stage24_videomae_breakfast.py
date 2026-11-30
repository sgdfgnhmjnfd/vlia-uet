#!/usr/bin/env python3
"""Stage 24c (exploratory, paper only): SigLIP + VideoMAE fusion on Breakfast Part A (dish), laptop, CPU.

extract : VideoMAE-SSv2 (Stage 19 encoder: 16 frames, 224 centre crop, fc_norm(mean token), L2) on the 492 Stage 23b
          videos. Per video 5 clips: S = first SigLIP grid frame x16; p10/p25/p50/p100 = 16 frames evenly from that
          first grid frame to the last observed frame (prefix_n). Cache {VMC}/{vid}.npz, atomic, resumable.
analyze : same 492 videos, 4 official splits, stage23_core.fit_linear, person bootstrap (boot_weights seed 0, 10,000)
          as Stage 23b (8bebb10). Rows: siglip S+M (G0), i3d S+M (G0), vm S+M = [S_vm, V_p - S_vm], cat = [siglip S+M,
          vm S+M]. Imports Stage 23/23b code read only; writes only to OUT and VMC.
  S24_BF_SCRIPTS=<dir with stage23b_siglip.py> python stage24_videomae_breakfast.py extract [--limit N]
  S24_BF_SCRIPTS=... python stage24_videomae_breakfast.py analyze
"""
import argparse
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

OUT = os.path.expanduser(os.environ.get("S24_OUT", "~/vlia-nha/vlia-fusion-vm/results/stage24_videomae_breakfast"))
VMC = os.environ.get("S24_VMC", "/data/breakfast_videomae_cache")
MODEL = "MCG-NJU/videomae-base-finetuned-ssv2"
NF = 16
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
ROWS = {"siglip": ("siglip",), "i3d": ("i3d",), "vm": ("vm",), "cat": ("siglip", "vm")}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ extraction (Stage 19 encoder, copied)
def prep(frame_bgr):
    import cv2
    h, w = frame_bgr.shape[:2]
    s = 224 / min(h, w)
    img = cv2.resize(frame_bgr, (max(224, round(w * s)), max(224, round(h * s))), interpolation=cv2.INTER_LINEAR)
    h, w = img.shape[:2]
    y0, x0 = (h - 224) // 2, (w - 224) // 2
    img = img[y0:y0 + 224, x0:x0 + 224, ::-1].astype(np.float32) / 255.0
    return ((img - MEAN) / STD).transpose(2, 0, 1)


def read_frames(path, wanted):
    import cv2
    need, out, i, last = set(wanted), {}, 0, None
    cap = cv2.VideoCapture(path)
    while i <= max(wanted):
        ok = cap.grab()
        if not ok:
            break
        if i in need:
            ok, fr = cap.retrieve()
            out[i] = prep(fr)
            last = out[i]
        i += 1
    cap.release()
    for w in wanted:  # past the real end -> last decoded wanted frame
        out.setdefault(w, last)
    return out


class Encoder:
    def __init__(self):
        import torch
        from transformers import VideoMAEForVideoClassification
        torch.set_num_threads(int(os.environ.get("S24_THREADS", 3)))
        self.torch = torch
        self.m = VideoMAEForVideoClassification.from_pretrained(MODEL).eval()
        att0 = self.m.videomae.encoder.layer[0].attention.attention
        self.fixed = False
        if not hasattr(att0, "q_bias"):  # transformers 5.x: q_bias/v_bias not mapped -> copy by hand (Stage 19)
            from huggingface_hub import hf_hub_download
            sd = torch.load(hf_hub_download(MODEL, "pytorch_model.bin"), map_location="cpu", weights_only=True)
            with torch.no_grad():
                for i, layer in enumerate(self.m.videomae.encoder.layer):
                    att, pre = layer.attention.attention, f"videomae.encoder.layer.{i}.attention.attention."
                    att.query.bias.copy_(sd[pre + "q_bias"]); (att.key.bias.zero_() if att.key.bias is not None else None); att.value.bias.copy_(sd[pre + "v_bias"])
            self.fixed = True

    def __call__(self, clips):
        with self.torch.inference_mode():
            seq = self.m.videomae(pixel_values=self.torch.from_numpy(np.ascontiguousarray(clips))).last_hidden_state
            f = self.m.fc_norm(seq.mean(1)).double().numpy()
        return f / np.linalg.norm(f, axis=1, keepdims=True)


def plan(v):
    d = S.load_feat_cache("siglip", v)
    T, g0 = int(d["T"]), int(d["grid_idx"][0])
    W = {"S": np.full(NF, g0)}
    for pi, pn in enumerate(C.PNAMES):
        n = C.prefix_n(T, C.PS[pi])
        W[pn] = np.round(np.linspace(g0, max(g0, n - 1), NF)).astype(int)
    return W


def cmd_extract(a):
    os.makedirs(VMC, exist_ok=True)
    used = S.used_videos()
    todo = [r for r in used if not os.path.exists(f"{VMC}/{r['vid']}.npz")][: a.limit or None]
    log(f"{len(used)} videos, {len(todo)} to do")
    enc = Encoder(); log(f"model loaded, q/v bias hand-copied: {enc.fixed}")
    t0 = time.time()
    for i, r in enumerate(todo):
        v, W = r["vid"], plan(r["vid"])
        fr = read_frames(r["path"], sorted({int(x) for w in W.values() for x in w}))
        Z = enc(np.stack([np.stack([fr[int(x)] for x in W[k]]) for k in W]))
        with open(f"{VMC}/{v}.npz.tmp", "wb") as f:
            np.savez(f, names=np.array(list(W)), z=Z.astype(np.float32), frames=np.stack(list(W.values())))
        os.replace(f"{VMC}/{v}.npz.tmp", f"{VMC}/{v}.npz")
        el = time.time() - t0
        eta = el / (i + 1) * (len(todo) - i - 1)
        log(f"{i + 1}/{len(todo)} {v} | {el / (i + 1) / len(W):.2f} s/clip | ETA {time.strftime('%H:%M', time.localtime(time.time() + eta))} (+{eta / 3600:.1f} h)")
    log("extract complete")


# ------------------------------------------------------------------ analysis
def cmd_analyze(a):
    t0 = time.time()
    assert os.path.exists(f"{OUT}/PREREG.md") and os.path.exists(f"{OUT}/prereg_hash.txt"), "write + hash PREREG.md first"
    uv = [r["vid"] for r in S.used_videos()]
    miss = [v for v in uv if not os.path.exists(f"{VMC}/{v}.npz")]
    assert not miss, f"{len(miss)} videos without VideoMAE cache"
    vids, m, dishes, people = C.meta_all()
    dix, pix = {d: i for i, d in enumerate(dishes)}, {p: i for i, p in enumerate(people)}
    sp = B.read_splits()
    W = C.boot_weights(len(people))
    res = {}
    for k in range(1, 5):
        tr = [v for v in sp[k]["train"] if v in set(uv)]
        te = [v for v in sp[k]["test"] if v in set(uv)]
        assert not ({m[v][0] for v in tr} & {m[v][0] for v in te})
        ytr = np.array([dix[m[v][2]] for v in tr]); yte = np.array([dix[m[v][2]] for v in te])
        gtr = np.array([m[v][0] for v in tr])
        D = {f: {v: S.load_feat_cache(f, v) for v in tr + te} for f in ("siglip", "i3d")}
        VM = {}
        for v in tr + te:
            d = np.load(f"{VMC}/{v}.npz"); VM[v] = dict(zip(d["names"].tolist(), d["z"].astype(np.float64)))
            assert np.array_equal(D["siglip"][v]["grid_idx"], D["i3d"][v]["grid_idx"])
        for pi, pn in enumerate(C.PNAMES):
            def sm(f, v):
                if f == "vm":
                    return np.concatenate([VM[v]["S"], VM[v][pn] - VM[v]["S"]])
                d = D[f][v]
                Sv, md, _ = S.partA_vecs(d["grid_idx"], d["grid_z"].astype(np.float32), C.prefix_n(int(d["T"]), C.PS[pi]))
                return np.concatenate([Sv, md])
            for row, fs in ROWS.items():
                X = lambda vs: np.stack([np.concatenate([sm(f, v) for f in fs]) for v in vs])
                yhat, info = C.fit_linear(X(tr), ytr, gtr, X(te))
                r = res.setdefault((row, pn), {"y": [], "yhat": [], "pid": [], "C": []})
                r["y"] += yte.tolist(); r["yhat"] += list(map(int, yhat)); r["pid"] += [pix[m[v][0]] for v in te]
                r["C"].append(info["C"])
                log(f"split{k} {row} {pn} bal {C.metrics_point(yte, yhat, 10)['bal_acc']:.3f}")
        del D, VM
    point, bs = {}, {}
    for key, r in res.items():
        y, yh, pid = (np.array(r[x], int) for x in ("y", "yhat", "pid"))
        tot, cor = np.zeros((len(people), 10)), np.zeros((len(people), 10))
        np.add.at(tot, (pid, y), 1); np.add.at(cor, (pid, y), (y == yh).astype(float))
        point[key], bs[key] = C.metrics_point(y, yh, 10)["bal_acc"], C.balacc_boot(W, tot, cor)
    ref = {(r["feature"], r["p"]): float(r["bal_acc"]) for r in csv.DictReader(open(f"{S.RES}/accuracy_partA.csv")) if r["row"] == "S+M"}
    g0 = {f"{f}|{pn}": (round(point[(f, pn)], 3), round(ref[(f, pn)], 3)) for f in ("siglip", "i3d") for pn in C.PNAMES}
    g0_pass = all(abs(point[(f, pn)] - ref[(f, pn)]) <= 0.002 for f in ("siglip", "i3d") for pn in C.PNAMES)

    def diff(a_, b_, pn):
        d = bs[(a_, pn)] - bs[(b_, pn)]
        return (point[(a_, pn)] - point[(b_, pn)], *np.percentile(d, [2.5, 97.5]))
    hb = diff("cat", "siglip", "p25")
    hb_pass = hb[0] > 0 and hb[1] > 0
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/bang_ket_hop_breakfast.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["row", "p", "bal_acc", "ci_lo", "ci_hi", "C_per_split"])
        for (row, pn), v in point.items():
            w.writerow([row, pn, v, *np.percentile(bs[(row, pn)], [2.5, 97.5]), res[(row, pn)]["C"]])
    cell = lambda row, pn: f"{point[(row, pn)]:.3f} [{np.percentile(bs[(row, pn)], 2.5):.2f}, {np.percentile(bs[(row, pn)], 97.5):.2f}]"
    md = ["# Stage 24c (exploratory): SigLIP + VideoMAE fusion, Breakfast Part A (S+M), 492 videos", "",
          f"Balanced accuracy, chance 0.10, 4 official splits pooled, 95% CI person bootstrap 10,000. PREREG sha256 "
          f"{open(f'{OUT}/prereg_hash.txt').read().split()[0]}.", "",
          "| row | " + " | ".join(C.PNAMES) + " |", "|---|" + "---|" * len(C.PNAMES)]
    md += [f"| {row} S+M | " + " | ".join(cell(row, pn) for pn in C.PNAMES) + " |" for row in ROWS]
    md += ["", f"- G0 reproduce Stage 23b S+M (±0.002): {'PASS' if g0_pass else 'FAIL ' + str(g0)}",
           f"- HB-V cat − siglip @p25: {hb[0]:+.3f} [{hb[1]:+.3f}, {hb[2]:+.3f}] → {'PASS' if hb_pass else 'FAIL'}"]
    for a_, b_ in (("cat", "siglip"), ("vm", "siglip"), ("vm", "i3d")):
        md.append(f"- (descr.) {a_} − {b_}: " + ", ".join(f"{pn} {diff(a_, b_, pn)[0]:+.3f} [{diff(a_, b_, pn)[1]:+.3f}, {diff(a_, b_, pn)[2]:+.3f}]" for pn in C.PNAMES))
    open(f"{OUT}/summary.md", "w").write("\n".join(md) + "\n")
    json.dump({"g0": g0, "g0_pass": g0_pass, "HB-V": {"diff": hb[0], "ci": hb[1:], "pass": hb_pass},
               "vm_cache": VMC, "seconds": time.time() - t0}, open(f"{OUT}/config.json", "w"), indent=1, default=float)
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["extract", "analyze"]); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cmd_extract(a) if a.cmd == "extract" else cmd_analyze(a)


if __name__ == "__main__":
    main()
