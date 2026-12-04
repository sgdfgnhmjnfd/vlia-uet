#!/usr/bin/env python
"""Stage 23b: SigLIP so400m-patch14-384 on raw Breakfast videos vs I3D on the same frames.

Subcommands: inventory, speed, extract, selftest, partA, partB, table.
Imports Stage 23 code read-only (stage23_breakfast, stage23_core); never modifies Stage 23 files.
SigLIP extraction follows VLIA ~/vlia-nha/code/scripts/score_own_videos.py @1e35290:
  load_model (l.111-117: AutoProcessor/AutoModel, local_files_only), _features (l.120-123: pooler_output if present,
  F.normalize fp32), frames BGR->RGB (l.85), processor(images=[PIL]) -> get_image_features(pixel_values).
"""
import argparse
import collections
import csv
import json
import os
import sys
import time
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage23_breakfast as B  # noqa: E402
import stage23_core as C  # noqa: E402

VID = "/data/breakfast_video/videos"
SC = "/data/breakfast_siglip_cache"
RES = os.path.expanduser("~/vlia-nha/breakfast/results/stage23b_siglip")
FOLDS = os.path.join(RES, "folds")
MODEL_DIR = os.path.expanduser(
    "~/.cache/huggingface/hub/models--google--siglip-so400m-patch14-384/snapshots/9fdffc58afc957d1a03a25b10dba0329ab15c2a3")
FPS = 15
FEATS = ("siglip", "i3d")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ video set
def onecam_set():
    vids, m, dishes, people = C.meta_all()
    rec = {}
    for x in vids:
        p, c, d = m[x]
        if (p, d) not in rec or C.CAM_PREF.index(c) < C.CAM_PREF.index(m[rec[(p, d)]][1]):
            rec[(p, d)] = x
    return sorted(rec.values()), m


def video_candidates(vid, m):
    p, c, d = m[vid]
    if c == "stereo01":
        return [f"{VID}/{p}/stereo/{p}_{d}_ch0.avi", f"{VID}/{p}/stereo/{p}_{d}_ch1.avi"]
    return [f"{VID}/{p}/{c}/{p}_{d}.avi"]


def count_frames(path):
    import cv2
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n, fps, w, h


def used_videos():
    rows = list(csv.DictReader(open(f"{RES}/videos_used.csv")))
    return [r for r in rows if r["used"] == "1"]


# ------------------------------------------------------------------ frame plans (pure)
def grid_frames(T, level, ngrid=32):
    if level == 1:
        return np.array([15 * k + 7 for k in range((T + 14) // 15) if 15 * k + 7 < T], np.int64)
    return np.array([int((i + 0.5) * T / ngrid) for i in range(ngrid)], np.int64)


def segB_frames(s, e):
    n = int(min(8, max(1, np.floor((e - s) / FPS * 4))))
    return (s + ((np.arange(n) + 0.5) * (e - s) / n)).astype(np.int64)


def ctx_frame(s):
    return s - 4 if s - 4 >= 0 else -1


def astar_segments(segs, astar_actions, idx):
    """indices j of segments (label in A*, length >= 1 s)."""
    ids = {idx[a] for a in astar_actions}
    return [j for j, (l, s, e) in enumerate(segs) if l in ids and e - s >= FPS]


def plan(vid, T, segs, level, astar_actions, idx):
    g = grid_frames(T, level)
    js = astar_segments(segs, astar_actions, idx)
    sb = [segB_frames(int(segs[j][1]), int(segs[j][2])) for j in js]
    cx = [ctx_frame(int(segs[j][1])) for j in js]
    return g, js, sb, cx


# ------------------------------------------------------------------ features from cached frame embeddings (pure)
def partA_vecs(grid_idx, grid_z, n):
    """S = z at first grid frame; M-delta = mean over observed grid frames (idx < n) of (z - S)."""
    obs = grid_idx < n
    assert obs[0], "first grid frame must be observed"
    S = grid_z[0]
    md = (grid_z[obs] - S).mean(0)
    return S, md, int(obs.sum())


def partB_vecs(grid_idx, grid_z, sb_z, ctx_z, s):
    seg = sb_z.mean(0)
    ctx = ctx_z if ctx_z is not None else np.zeros_like(seg)
    pre_m = grid_idx < s
    pre = grid_z[pre_m].mean(0) if pre_m.any() else np.zeros_like(seg)
    return seg, ctx, pre


# ------------------------------------------------------------------ inventory
def cmd_inventory(args):
    os.makedirs(RES, exist_ok=True)
    one, m = onecam_set()
    names, idx = C.mapping()
    out = []
    P = lambda *s: (out.append(" ".join(str(x) for x in s)), print(*s, flush=True))
    rows = []
    diffs = []
    for i, v in enumerate(one):
        Tgt = len(B.read_gt(v))
        best = None
        for path in video_candidates(v, m):
            if not os.path.exists(path):
                continue
            n, fps, w, h = count_frames(path)
            d = n - Tgt
            if best is None or abs(d) < abs(best[1]):
                best = (path, d, n, fps, w, h)
        p, c, dish = m[v]
        if best is None:
            rows.append(dict(vid=v, person=p, cam=c, dish=dish, path="", n_video=0, n_gt=Tgt, diff="", fps="", wh="",
                             used=0, reason="missing file"))
            continue
        path, d, n, fps, w, h = best
        ok = abs(d) <= 15 and abs(fps - 15) < 0.01
        diffs.append(d)
        rows.append(dict(vid=v, person=p, cam=c, dish=dish, path=path, n_video=n, n_gt=Tgt, diff=d, fps=round(fps, 3),
                         wh=f"{w}x{h}", used=int(ok),
                         reason=("onecam rule cam01>webcam01>webcam02>stereo01>cam02" + (
                             f"; stereo channel {os.path.basename(path)[-7:-4]} (closest frame count)" if c == "stereo01" else ""))
                         if ok else f"excluded: diff={d} fps={fps}"))
        if (i + 1) % 100 == 0:
            log(f"inventory {i+1}/{len(one)}")
    with open(f"{RES}/videos_used.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    used = [r for r in rows if r["used"] == 1]
    d = np.array(diffs)
    P("# Stage 23b inventory\n")
    P(f"- source: HF dataset CVML-TueAI/Breakfast-Actions (third-party copy), files in {VID}")
    P(f"- onecam set from Stage 23 list: {len(one)} videos; used {len(used)}; excluded {len(rows)-len(used)}")
    P(f"- excluded: {[r['vid'] + ' ' + r['reason'] for r in rows if r['used'] != 1]}")
    P(f"- frame diff (video - groundTruth): {dict(sorted(collections.Counter(d.tolist()).items()))}")
    P(f"- fps values: {dict(collections.Counter(r['fps'] for r in rows))}; sizes: {dict(collections.Counter(r['wh'] for r in rows))}")
    P(f"- people: {len({r['person'] for r in used})}; dishes: {len({r['dish'] for r in used})}; cams: {dict(collections.Counter(r['cam'] for r in used))}")
    sp = B.read_splits()
    usedv = {r["vid"] for r in used}
    for k, dd in sp.items():
        tr = {m[v][0] for v in dd["train"] if v in usedv}
        te = {m[v][0] for v in dd["test"] if v in usedv}
        P(f"- split{k}: train {sum(v in usedv for v in dd['train'])} vids/{len(tr)} people, test {sum(v in usedv for v in dd['test'])} vids/{len(te)} people, overlap {sorted(tr & te)}")
    # A* check on the 503 videos
    astar = json.load(open(f"{B.RES}/astar.json"))
    st = collections.defaultdict(lambda: [0, set()])
    secs = 0
    nsegB = 0
    for r in used:
        segs = B.segments(B.read_gt(r["vid"]))
        secs += len(B.read_gt(r["vid"]))
        for l, s, e in segs:
            if e - s >= FPS:
                st[(l, r["dish"])][0] += 1
                st[(l, r["dish"])][1].add(r["person"])
    kept = []
    P("\n## A* (Stage 23) re-checked on these videos (each kept dish >= 20 segs from >= 8 people)")
    for c in astar:
        ok_d = [d for d in c["dishes"] if st[(c["action"], d)][0] >= 20 and len(st[(c["action"], d)][1]) >= 8]
        det = ", ".join(f"{d} {st[(c['action'], d)][0]}seg/{len(st[(c['action'], d)][1])}p" for d in c["dishes"])
        keep = len(ok_d) >= 3
        if keep:
            kept.append(dict(action=c["action"], K=len(ok_d), dishes=sorted(ok_d)))
            nsegB += sum(st[(c["action"], d)][0] for d in ok_d)
        P(f"- {c['action']}: {det} -> {'keep K=' + str(len(ok_d)) + ' ' + str(sorted(ok_d)) if keep else 'DROP'}")
    json.dump(kept, open(f"{RES}/astar_23b.json", "w"), indent=1)
    P(f"\n- total frames (gt) {secs}, seconds ~{secs/15:.0f}; A* segments (>=1 s, kept dishes) {nsegB}")
    excl = len(rows) - len(used)
    gate = excl <= 0.05 * len(rows) and len(kept) >= 3
    P(f"\n## Gate D0: excluded {excl}/{len(rows)} (<=5%: {excl <= 0.05*len(rows)}), |A*_23b|={len(kept)}>=3 -> {'PASS' if gate else 'FAIL'}")
    with open(f"{RES}/inventory.md", "w") as f:
        f.write("\n".join(out) + "\n")


# ------------------------------------------------------------------ SigLIP
def load_siglip():
    import torch
    from transformers import AutoModel, AutoProcessor
    torch.set_num_threads(int(os.environ.get("S23B_THREADS", "3")))
    proc = AutoProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL_DIR, local_files_only=True).eval()
    return model, proc


def embed(model, proc, frames_rgb, bs=8):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    out = []
    for i in range(0, len(frames_rgb), bs):
        px = proc(images=[Image.fromarray(f) for f in frames_rgb[i:i + bs]], return_tensors="pt")["pixel_values"]
        with torch.inference_mode():
            o = model.get_image_features(pixel_values=px)
        if hasattr(o, "pooler_output"):
            o = o.pooler_output
        out.append(F.normalize(o.float(), dim=-1).numpy())
    return np.concatenate(out) if out else np.zeros((0, 1152), np.float32)


def read_frames(path, wanted):
    import cv2
    wanted = sorted(set(int(w) for w in wanted if w >= 0))
    ws = set(wanted)
    cap = cv2.VideoCapture(path)
    got = {}
    i = 0
    last = wanted[-1] if wanted else -1
    while i <= last:
        ok = cap.grab()
        if not ok:
            break
        if i in ws:
            ok, fr = cap.retrieve()
            got[i] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()
    return got


def cmd_speed(args):
    used = used_videos()
    model, proc = load_siglip()
    r = used[0]
    T = min(int(r["n_video"]), int(r["n_gt"]))
    fr = read_frames(r["path"], np.linspace(0, T - 1, 64).astype(int))
    frames = [fr[k] for k in sorted(fr)]
    embed(model, proc, frames[:8])  # warmup
    t0 = time.time()
    z = embed(model, proc, frames)
    dt = (time.time() - t0) / len(frames)
    names, idx = C.mapping()
    kept = [c["action"] for c in json.load(open(f"{RES}/astar_23b.json"))]
    n1 = n2 = nb = 0
    for r in used:
        T = min(int(r["n_video"]), int(r["n_gt"]))
        segs = np.array([(idx[l], s, e) for l, s, e in B.segments(B.read_gt(r["vid"])[:T])])
        g1, js, sb, cx = plan(r["vid"], T, segs, 1, kept, idx)
        n1 += len(g1)
        n2 += 32
        nb += sum(len(x) for x in sb) + sum(c >= 0 for c in cx)
    h1 = (n1 + nb) * dt / 3600
    h2 = (n2 + nb) * dt / 3600
    lvl = 1 if h1 <= 14 else (2 if h2 <= 14 else 0)
    txt = (f"# SigLIP speed (CPU, 3 threads, batch 8, inference_mode; Stage 23 explore was running concurrently)\n\n"
           f"- {dt:.3f} s/frame over {len(frames)} real frames of {r['vid']}; emb dim {z.shape[1]}, norm {np.linalg.norm(z,axis=1).mean():.4f}\n"
           f"- level 1 frames: grid {n1} + partB {nb} = {n1+nb} -> {h1:.1f} h\n"
           f"- level 2 frames: grid {n2} + partB {nb} = {n2+nb} -> {h2:.1f} h\n"
           f"- rule: level 1 if <= 14 h, else level 2 if <= 14 h, else stop -> level {lvl}\n")
    open(f"{RES}/speed.md", "w").write(txt)
    json.dump(dict(level=lvl, s_per_frame=dt, n1=n1, n2=n2, nb=nb, h1=h1, h2=h2), open(f"{RES}/level.json", "w"))
    print(txt)


def cmd_extract(args):
    level = json.load(open(f"{RES}/level.json"))["level"]
    assert level in (1, 2)
    used = used_videos()
    names, idx = C.mapping()
    kept = [c["action"] for c in json.load(open(f"{RES}/astar_23b.json"))]
    os.makedirs(SC, exist_ok=True)
    os.makedirs(f"{SC}/i3d", exist_ok=True)
    z = zipfile.ZipFile(B.ZIP)
    model = proc = None
    t0 = time.time()
    done = nfr = 0
    only = os.environ.get("S23B_ONLY")
    if only:
        used = [r for r in used if r["vid"] in set(only.split(","))]
    todo = [r for r in used if not (os.path.exists(f"{SC}/{r['vid']}.npz") and os.path.exists(f"{SC}/i3d/{r['vid']}.npz"))]
    for i, r in enumerate(todo):
        v = r["vid"]
        T = min(int(r["n_video"]), int(r["n_gt"]))
        segs = np.array([(idx[l], s, e) for l, s, e in B.segments(B.read_gt(v)[:T])], np.int32)
        g, js, sb, cx = plan(v, T, segs, level, kept, idx)
        allf = np.concatenate([g] + sb + [np.array([c for c in cx if c >= 0], np.int64)])
        x = B.load_feat(z, v)[:T]
        uniq = np.unique(allf)
        assert uniq.max() < T and uniq.min() >= 0
        ptr = np.cumsum([0] + [len(a) for a in sb])
        sbi = np.concatenate(sb) if sb else np.zeros(0, np.int64)
        cxi = np.array(cx, np.int64)
        I = dict(grid_idx=g, grid_z=x[g].astype(np.float16), segj=np.array(js, np.int64), segB_ptr=ptr, segB_idx=sbi,
                 segB_z=x[sbi].astype(np.float16), ctx_idx=cxi,
                 ctx_z=np.stack([x[c] if c >= 0 else np.zeros(2048, np.float32) for c in cxi]).astype(np.float16)
                 if len(cxi) else np.zeros((0, 2048), np.float16), segs=segs, T=T)
        if not os.path.exists(f"{SC}/{v}.npz"):
            if model is None:
                model, proc = load_siglip()
            fr = read_frames(r["path"], uniq)
            assert len(fr) == len(uniq), (v, len(fr), len(uniq))
            Z = embed(model, proc, [fr[k] for k in uniq])
            pos = {k: j for j, k in enumerate(uniq)}
            S = dict(I)
            S["grid_z"] = Z[[pos[k] for k in g]].astype(np.float16)
            S["segB_z"] = Z[[pos[k] for k in sbi]].astype(np.float16) if len(sbi) else np.zeros((0, 1152), np.float16)
            S["ctx_z"] = np.stack([Z[pos[c]] if c >= 0 else np.zeros(1152, np.float32) for c in cxi]).astype(np.float16) \
                if len(cxi) else np.zeros((0, 1152), np.float16)
            with open(f"{SC}/{v}.npz.tmp", "wb") as f:
                np.savez(f, **S)
            os.replace(f"{SC}/{v}.npz.tmp", f"{SC}/{v}.npz")
            nfr += len(uniq)
        with open(f"{SC}/i3d/{v}.npz.tmp", "wb") as f:
            np.savez(f, **I)
        os.replace(f"{SC}/i3d/{v}.npz.tmp", f"{SC}/i3d/{v}.npz")
        done += 1
        if done % 20 == 0 or done == len(todo):
            el = time.time() - t0
            eta = el / done * (len(todo) - done)
            log(f"extract {done}/{len(todo)} | {el/max(nfr,1):.3f} s/frame | ETA {time.strftime('%H:%M', time.localtime(time.time()+eta))} (+{eta/3600:.1f} h)")
    log("extract complete")


# ------------------------------------------------------------------ data loading for parts
def load_feat_cache(feat, v):
    p = f"{SC}/{v}.npz" if feat == "siglip" else f"{SC}/i3d/{v}.npz"
    d = np.load(p)
    return {k: d[k] for k in d.files}


def save_fold(name, obj):
    os.makedirs(FOLDS, exist_ok=True)
    with open(f"{FOLDS}/{name}.json.tmp", "w") as f:
        json.dump(obj, f)
    os.replace(f"{FOLDS}/{name}.json.tmp", f"{FOLDS}/{name}.json")


def have_fold(name):
    return os.path.exists(f"{FOLDS}/{name}.json")


def pca_fit(Zs, nmax=40000, seed=0):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    X = np.concatenate(Zs).astype(np.float32)
    rng = np.random.default_rng(seed)
    if len(X) > nmax:
        X = X[rng.choice(len(X), nmax, replace=False)]
    ss = StandardScaler().fit(X)
    return ss, PCA(256, random_state=0, svd_solver="randomized").fit(ss.transform(X))


def lab_for_grid(v, grid_idx, T):
    """Per-second majority label (Stage 23 rule) for the second containing each grid frame."""
    names, idx = C.mapping()
    lab = np.array([idx[l] for l in B.read_gt(v)[:T]], np.int64)
    out = []
    for g in grid_idx:
        k = g // FPS
        out.append(np.bincount(lab[k * FPS:min(k * FPS + FPS, T)], minlength=C.NLAB).argmax())
    return np.array(out, np.int64)


def frame_preds(feat, k, tr, te, m, D, level):
    """Level 1 only: smoothed per-second predictions (test: full-train clf; train: 3-group cross-fit)."""
    fp = f"{SC}/framepred_{feat}_split{k}.npz"
    if os.path.exists(fp):
        d = np.load(fp, allow_pickle=True)
        return d["sm"].item(), d["info"].item()
    L = {v: lab_for_grid(v, D[v]["grid_idx"], int(D[v]["T"])) for v in tr + te}

    def run(fit_v, pred_v):
        ss, pca = pca_fit([D[v]["grid_z"] for v in fit_v])
        Z = {v: pca.transform(ss.transform(D[v]["grid_z"].astype(np.float32))).astype(np.float32) for v in fit_v + pred_v}
        clf = C.train_frame_clf(Z, L, fit_v)
        return {v: clf.predict(Z[v]).astype(np.int64) for v in pred_v}

    raw = run(tr, te)
    sm = {v: C.smooth_causal(raw[v]) for v in te}
    trp = sorted({m[v][0] for v in tr})
    grp = {p: i % 3 for i, p in enumerate(trp)}
    for g in range(3):
        o = run([v for v in tr if grp[m[v][0]] != g], [v for v in tr if grp[m[v][0]] == g])
        for v, pr in o.items():
            sm[v] = C.smooth_causal(pr)
    info = dict(test_sec_acc_raw=float(np.mean([(raw[v] == L[v]).mean() for v in te])),
                test_sec_acc_smoothed=float(np.mean([(sm[v] == L[v]).mean() for v in te])))
    np.savez(fp + ".tmp.npz", sm=np.array(sm, dtype=object), info=np.array(info, dtype=object))
    os.replace(fp + ".tmp.npz", fp)
    return sm, info


def hist_pred(sm, grid_idx, nframes):
    """Seconds k fully observed (15k+15 <= nframes), grid is 1 per second at 15k+7 (level 1)."""
    K = int((grid_idx + 8 <= nframes).sum())
    return C.hist_vec(C.runs_nonsil(sm[:K]))


ROWS_A = ["S", "M-delta", "S+M", "H-oracle", "H-pred", "S+M+H-pred"]
ROWS_B = ["SEG", "CTX-S", "HIST-oracle", "HIST-pred", "PRE", "SEG+HIST-pred", "SEG+CTX-S"]


def cmd_partA(args):
    level = json.load(open(f"{RES}/level.json"))["level"]
    used = used_videos()
    uv = [r["vid"] for r in used]
    vids, m, dishes, people = C.meta_all()
    dix = {d: i for i, d in enumerate(dishes)}
    sp = B.read_splits()
    rowsA = ROWS_A if level == 1 else ["S", "M-delta", "S+M"]
    for k in [int(s) for s in args.splits.split(",")]:
        tr = [v for v in sp[k]["train"] if v in set(uv)]
        te = [v for v in sp[k]["test"] if v in set(uv)]
        assert not ({m[v][0] for v in tr} & {m[v][0] for v in te})
        ytr = np.array([dix[m[v][2]] for v in tr]); yte = np.array([dix[m[v][2]] for v in te])
        gtr = np.array([m[v][0] for v in tr])
        for feat in FEATS:
            t0 = time.time()
            D = {v: load_feat_cache(feat, v) for v in tr + te}
            for v in tr + te:
                assert np.array_equal(D[v]["grid_idx"], load_feat_cache("i3d" if feat == "siglip" else "siglip", v)["grid_idx"])
            sm = frame_preds(feat, k, tr, te, m, D, level)[0] if level == 1 else None
            for pi, pn in enumerate(C.PNAMES):
                def f(v, row):
                    T = int(D[v]["T"]); n = C.prefix_n(T, C.PS[pi])
                    S, md, _ = partA_vecs(D[v]["grid_idx"], D[v]["grid_z"].astype(np.float32), n)
                    if row == "S": return S
                    if row == "M-delta": return md
                    if row == "S+M": return np.concatenate([S, md])
                    if row == "H-oracle": return C.hist_oracle_prefix(D[v]["segs"], n)
                    if row == "H-pred": return hist_pred(sm[v], D[v]["grid_idx"], n)
                    if row == "S+M+H-pred": return np.concatenate([S, md, hist_pred(sm[v], D[v]["grid_idx"], n)])
                rr = rowsA + (["S+M-shuffled"] if pn == "p25" else [])
                for row in rr:
                    name = f"A_{feat}_{row}_{pn}_split{k}"
                    if have_fold(name) or (row == "H-oracle" and feat == "i3d"):
                        continue
                    base = "S+M" if row == "S+M-shuffled" else row
                    Xtr = np.stack([f(v, base) for v in tr]); Xte = np.stack([f(v, base) for v in te])
                    y = ytr
                    if row == "S+M-shuffled":
                        rng = np.random.default_rng(0); y = ytr.copy()
                        for p in sorted(set(gtr)):
                            ii = np.nonzero(gtr == p)[0]; y[ii] = y[rng.permutation(ii)]
                    yhat, info = C.fit_linear(Xtr, y, gtr, Xte)
                    nm1 = sum(partA_vecs(D[v]["grid_idx"], D[v]["grid_z"], C.prefix_n(int(D[v]["T"]), C.PS[pi]))[2] == 1 for v in te)
                    info["n_test_single_frame"] = int(nm1)
                    save_fold(name, dict(vids=te, y=yte.tolist(), yhat=yhat.tolist(), info=info,
                                         majority=int(np.bincount(ytr).argmax())))
                    log(name, f"bal {C.metrics_point(yte, yhat, 10)['bal_acc']:.3f} C={info['C']}")
            # T
            ss, pca = pca_fit([D[v]["grid_z"] for v in tr])
            Z = {v: pca.transform(ss.transform(D[v]["grid_z"].astype(np.float32))).astype(np.float32) for v in tr + te}
            for pi, pn in enumerate(C.PNAMES):
                cnt = lambda v: int((D[v]["grid_idx"] < C.prefix_n(int(D[v]["T"]), C.PS[pi])).sum())
                for seed in (0, 1, 2):
                    name = f"A_{feat}_T_{pn}_split{k}_seed{seed}"
                    if have_fold(name):
                        continue
                    # C.train_T slices Z[v][:max(1, n//15)]; pass n = 15*count so it takes exactly the observed grid frames
                    yhat, info = C.train_T(Z, tr, ytr, list(gtr), te, [15 * cnt(v) for v in tr], [15 * cnt(v) for v in te], seed)
                    save_fold(name, dict(vids=te, y=yte.tolist(), yhat=yhat.tolist(), info=info, majority=0))
                    log(name, f"bal {C.metrics_point(yte, yhat, 10)['bal_acc']:.3f}")
            log(f"split{k} {feat} partA done {time.time()-t0:.0f}s")
            del D, Z


def cmd_partB(args):
    level = json.load(open(f"{RES}/level.json"))["level"]
    used = used_videos(); uv = set(r["vid"] for r in used)
    vids, m, dishes, people = C.meta_all()
    astar = json.load(open(f"{RES}/astar_23b.json"))
    sp = B.read_splits()
    rows = ROWS_B if level == 1 else ["SEG", "CTX-S", "HIST-oracle", "PRE", "SEG+CTX-S"]
    for k in [int(s) for s in args.splits.split(",")]:
        tr = [v for v in sp[k]["train"] if v in uv]; te = [v for v in sp[k]["test"] if v in uv]
        for feat in FEATS:
            D = {v: load_feat_cache(feat, v) for v in tr + te}
            sm = frame_preds(feat, k, tr, te, m, D, level)[0] if level == 1 else None

            def index(vs):
                out = []
                for v in vs:
                    d = D[v]
                    for jj, j in enumerate(d["segj"]):
                        l, s, e = d["segs"][j]
                        for c in astar:
                            if C.mapping()[0][l] == c["action"] and m[v][2] in c["dishes"]:
                                out.append((c["action"], v, jj, m[v][2]))
                return out
            itr, ite = index(tr), index(te)
            for c in astar:
                a = c["action"]; cix = {d: i for i, d in enumerate(c["dishes"])}
                Rtr = [r for r in itr if r[0] == a]; Rte = [r for r in ite if r[0] == a]
                ytr = np.array([cix[r[3]] for r in Rtr]); yte = np.array([cix[r[3]] for r in Rte])
                gtr = np.array([m[r[1]][0] for r in Rtr])

                def fb(r, row):
                    d = D[r[1]]; jj = r[2]; j = int(d["segj"][jj]); s = int(d["segs"][j][1]); e = int(d["segs"][j][2])
                    sbi = d["segB_idx"][d["segB_ptr"][jj]:d["segB_ptr"][jj + 1]]
                    assert (sbi >= s).all() and (sbi < e).all()
                    ci = int(d["ctx_idx"][jj]); assert ci < s
                    seg, ctx, pre = partB_vecs(d["grid_idx"], d["grid_z"].astype(np.float32),
                                               d["segB_z"][d["segB_ptr"][jj]:d["segB_ptr"][jj + 1]].astype(np.float32),
                                               d["ctx_z"][jj].astype(np.float32) if ci >= 0 else None, s)
                    if row == "SEG": return seg
                    if row == "CTX-S": return ctx
                    if row == "PRE": return pre
                    if row == "HIST-oracle": return C.hist_oracle_before(d["segs"], s)
                    if row == "HIST-pred": return hist_pred(sm[r[1]], d["grid_idx"], s)
                    if row == "SEG+HIST-pred": return np.concatenate([seg, hist_pred(sm[r[1]], d["grid_idx"], s)])
                    if row == "SEG+CTX-S": return np.concatenate([seg, ctx])
                for row in rows:
                    name = f"B_{feat}_{row}_{a}_split{k}"
                    if have_fold(name) or (row == "HIST-oracle" and feat == "i3d"):
                        continue
                    if len(Rte) == 0:
                        save_fold(name, dict(vids=[], segj=[], y=[], yhat=[], info={"empty_test": True}, K=len(cix), majority=0))
                        continue
                    Xtr = np.stack([fb(r, row) for r in Rtr]); Xte = np.stack([fb(r, row) for r in Rte])
                    yhat, info = C.fit_linear(Xtr, ytr, gtr, Xte)
                    save_fold(name, dict(vids=[r[1] for r in Rte], segj=[int(D[r[1]]["segj"][r[2]]) for r in Rte],
                                         y=yte.tolist(), yhat=yhat.tolist(), info=info, K=len(cix),
                                         majority=int(np.bincount(ytr, minlength=len(cix)).argmax())))
                    log(name, f"n_tr {len(Rtr)} n_te {len(Rte)} bal {C.metrics_point(yte, yhat, len(cix))['bal_acc']:.3f}")
            del D


# ------------------------------------------------------------------ selftest
def cmd_selftest(args):
    rng = np.random.default_rng(0)
    one, m = onecam_set()
    sp = B.read_splits()
    for k, d in sp.items():
        assert not ({m[v][0] for v in d["train"]} & {m[v][0] for v in d["test"]})
    # grid
    g = grid_frames(100, 1)
    assert list(g) == [7, 22, 37, 52, 67, 82, 97]
    assert len(grid_frames(1000, 2)) == 32 and grid_frames(1000, 2).max() < 1000
    # M-delta = 0 for identical frames; S independent of p
    gz = np.tile(rng.normal(size=(1, 1152)), (7, 1))
    S, md, _ = partA_vecs(g, gz, 100)
    assert np.allclose(md, 0)
    gz = rng.normal(size=(7, 1152))
    assert np.array_equal(partA_vecs(g, gz, 15)[0], partA_vecs(g, gz, 100)[0])
    # prefix: no grid frame with idx >= n
    gz2 = gz.copy(); gz2[g >= 40] = np.nan
    assert np.isfinite(partA_vecs(g, gz2, 40)[1]).all()
    # segB frames inside [s,e); ctx < s; PRE only < s
    for s, e in [(15, 30), (100, 400), (3, 200)]:
        f = segB_frames(s, e); assert (f >= s).all() and (f < e).all() and len(f) <= 8
        assert ctx_frame(s) < s
    gz3 = gz.copy(); gz3[g >= 50] = np.nan
    _, _, pre = partB_vecs(g, gz3, rng.normal(size=(3, 1152)), None, 50)
    assert np.isfinite(pre).all()
    # HIST-pred uses only fully observed seconds before s
    sm = rng.integers(0, 48, 7); sm2 = sm.copy(); sm2[3:] = rng.integers(0, 48, 4)
    assert np.array_equal(hist_pred(sm, g, 45), hist_pred(sm2, g, 45))
    # scaler/C only train
    Xtr = rng.normal(size=(120, 5)); ytr = (Xtr[:, 0] > 0).astype(int); gtr = np.repeat(np.arange(12), 10)
    _, _, ss, _ = C.fit_linear(Xtr, ytr, gtr, Xtr + 50, return_model=True)
    assert np.allclose(ss.mean_, Xtr.mean(0))
    # PCA only on what it is given
    ss2, _ = pca_fit([rng.normal(size=(300, 300))])
    # same samples / frame indices for both features
    used = used_videos()
    for r in used:
        a = load_feat_cache("siglip", r["vid"]); b = load_feat_cache("i3d", r["vid"])
        for key in ("grid_idx", "segj", "segB_ptr", "segB_idx", "ctx_idx"):
            assert np.array_equal(a[key], b[key]), (r["vid"], key)
        assert a["grid_z"].shape[1] == 1152 and b["grid_z"].shape[1] == 2048
    print(f"selftest OK ({len(used)} videos: siglip/i3d frame indices identical)")


# ------------------------------------------------------------------ table
def cmd_table(args):
    level = json.load(open(f"{RES}/level.json"))["level"]
    used = used_videos(); uv = set(r["vid"] for r in used)
    vids, m, dishes, people = C.meta_all()
    pix = {p: i for i, p in enumerate(people)}
    W = C.boot_weights(len(people))
    F = {f[:-5]: json.load(open(f"{FOLDS}/{f}")) for f in os.listdir(FOLDS)}
    S23 = {f[:-5]: json.load(open(f"{C.FOLDS}/{f}")) for f in os.listdir(C.FOLDS)}

    def pooled(keys, src, subset=None, segkeys=None):
        y, yh, pid = [], [], []
        for kk in keys:
            d = src[kk]
            for i, v in enumerate(d["vids"]):
                if subset is not None and v not in subset:
                    continue
                y.append(d["y"][i]); yh.append(d["yhat"][i]); pid.append(pix[m[v][0]])
        return np.array(y, int), np.array(yh, int), np.array(pid, int)

    def boot(y, yh, pid, K):
        tot = np.zeros((len(people), K)); cor = np.zeros((len(people), K))
        np.add.at(tot, (pid, y), 1); np.add.at(cor, (pid, y), (y == yh).astype(float))
        return C.balacc_boot(W, tot, cor)

    recs = []
    bootd = {}

    def add(feat, row, pn, keys, src, K=10, subset=None, seed=""):
        if not all(kk in src for kk in keys):
            return None
        y, yh, pid = pooled(keys, src, subset)
        bb = boot(y, yh, pid, K)
        mp = C.metrics_point(y, yh, K)
        recs.append(dict(feature=feat, row=row, p=pn, n=len(y), **mp, ci_lo=float(np.percentile(bb, 2.5)),
                         ci_hi=float(np.percentile(bb, 97.5)), chance=1 / K, seed=seed))
        return bb

    rowsA = (ROWS_A if level == 1 else ["S", "M-delta", "S+M"])
    for pn in C.PNAMES:
        for feat in FEATS:
            for row in rowsA + (["S+M-shuffled"] if pn == "p25" else []):
                bb = add(feat, row, pn, [f"A_{feat}_{row}_{pn}_split{k}" for k in range(1, 5)], F)
                if bb is not None: bootd[(feat, row, pn)] = bb
            seeds = [add(feat, "T", pn, [f"A_{feat}_T_{pn}_split{k}_seed{s}" for k in range(1, 5)], F, seed=str(s)) for s in (0, 1, 2)]
            if all(s is not None for s in seeds):
                bb = np.mean(seeds, 0); bootd[(feat, "T", pn)] = bb
                last = recs[-3:]
                recs.append(dict(feature=feat, row="T", p=pn, n=last[0]["n"], acc=np.mean([r["acc"] for r in last]),
                                 bal_acc=np.mean([r["bal_acc"] for r in last]), macro_f1=np.mean([r["macro_f1"] for r in last]),
                                 ci_lo=float(np.percentile(bb, 2.5)), ci_hi=float(np.percentile(bb, 97.5)), chance=0.1, seed="mean3"))
        # Stage 23 reference restricted to the used videos
        for row in ["S", "M-delta", "M-flow", "S+M", "H-oracle", "H-pred"]:
            bb = add("i3d_stage23", row, pn, [f"A_{row}_0_{pn}_split{k}" for k in range(1, 5)], S23, subset=uv)
            if bb is not None: bootd[("i3d_stage23", row, pn)] = bb
        seeds = [add("i3d_stage23", "T", pn, [f"A_T_0_{pn}_split{k}_seed{s}" for k in range(1, 5)], S23, subset=uv, seed=str(s)) for s in (0, 1, 2)]
        if all(s is not None for s in seeds):
            bootd[("i3d_stage23", "T", pn)] = np.mean(seeds, 0)
            last = recs[-3:]
            recs.append(dict(feature="i3d_stage23", row="T", p=pn, n=last[0]["n"], acc=np.mean([r["acc"] for r in last]),
                             bal_acc=np.mean([r["bal_acc"] for r in last]), macro_f1=np.mean([r["macro_f1"] for r in last]),
                             ci_lo=float(np.percentile(bootd[("i3d_stage23", "T", pn)], 2.5)),
                             ci_hi=float(np.percentile(bootd[("i3d_stage23", "T", pn)], 97.5)), chance=0.1, seed="mean3"))
    with open(f"{RES}/accuracy_partA.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys())); w.writeheader(); w.writerows(recs)

    def get(feat, row, pn):
        for r in recs:
            if r["feature"] == feat and r["row"] == row and r["p"] == pn and (row != "T" or r["seed"] == "mean3"):
                return r

    def dstr(a, b, pn, fa="siglip", fb="i3d"):
        if (fa, a, pn) not in bootd or (fb, b, pn) not in bootd:
            return "-", None
        db = bootd[(fa, a, pn)] - bootd[(fb, b, pn)]
        d = get(fa, a, pn)["bal_acc"] - get(fb, b, pn)["bal_acc"]
        lo, hi = np.percentile(db, [2.5, 97.5])
        return f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]", (d, lo, hi)

    L = ["# Stage 23b: SigLIP vs I3D on the same Breakfast videos and frames\n",
         f"Level {level}. {len(uv)} videos (one camera per recording), 4 official splits, balanced accuracy, 95% CI person bootstrap 10,000.",
         "Cell = SigLIP | I3D-matched (same frame indices, full 2048-d) | SigLIP - I3D [CI]. Chance 0.10.\n",
         "## Part A\n", "| row | " + " | ".join(C.PNAMES) + " |", "|---|" + "---|" * 4]
    for row in rowsA + ["T"]:
        cells = []
        for pn in C.PNAMES:
            a, b = get("siglip", row, pn), get("i3d", row, pn)
            if a and b:
                cells.append(f"{a['bal_acc']:.3f} [{a['ci_lo']:.2f},{a['ci_hi']:.2f}] \\| {b['bal_acc']:.3f} \\| {dstr(row, row, pn)[0]}")
            elif a:
                cells.append(f"{a['bal_acc']:.3f} [{a['ci_lo']:.2f},{a['ci_hi']:.2f}]")
            else:
                cells.append("-")
        L.append(f"| {row} | " + " | ".join(cells) + " |")
    L.append("\n### I3D Stage 23 predictions restricted to these videos (reference, descriptive)\n")
    L.append("| row | " + " | ".join(C.PNAMES) + " |"); L.append("|---|" + "---|" * 4)
    for row in ["S", "M-delta", "M-flow", "S+M", "T", "H-pred", "H-oracle"]:
        L.append(f"| {row} | " + " | ".join((lambda r: f"{r['bal_acc']:.3f} [{r['ci_lo']:.2f},{r['ci_hi']:.2f}]" if r else "-")(get("i3d_stage23", row, pn)) for pn in C.PNAMES) + " |")
    for feat in FEATS:
        r = get(feat, "S+M-shuffled", "p25")
        if r: L.append(f"- label-shuffle check {feat} S+M p25: {r['bal_acc']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]")
    # hypotheses
    L.append("\n### Hypotheses (p25)\n")
    sS = get("siglip", "S", "p25"); sM = get("siglip", "M-delta", "p25")
    L.append(f"- HS-1: SigLIP S = {sS['bal_acc']:.3f} -> {'>= 0.80: scene sufficient' if sS['bal_acc'] >= 0.8 else '< 0.80'}")
    t, v = dstr("S", "S", "p25"); hs2 = v[1] > 0
    L.append(f"- HS-2: SigLIP S - I3D-matched S = {t} -> {'SigLIP sees more scene (PASS)' if hs2 else 'not shown (FAIL)'}")
    hs3 = sM["ci_lo"] > 0.10
    L.append(f"- HS-3: SigLIP M-delta = {sM['bal_acc']:.3f} [{sM['ci_lo']:.3f}, {sM['ci_hi']:.3f}] -> {'PASS' if hs3 else 'FAIL'}")
    t, v = dstr("S+M", "S", "p25", "siglip", "siglip"); hs4 = v[1] > 0
    L.append(f"- HS-4: SigLIP (S+M) - SigLIP S = {t} -> {'PASS' if hs4 else 'FAIL'}")
    for pn in C.PNAMES:
        L.append(f"- HS-5 {pn}: S+M SigLIP-I3D {dstr('S+M', 'S+M', pn)[0]}; T SigLIP-I3D {dstr('T', 'T', pn)[0]}")
    if level == 1:
        for pn in C.PNAMES:
            L.append(f"- (descr.) SigLIP H-oracle - H-pred {pn}: {dstr('H-oracle', 'H-pred', pn, 'siglip', 'siglip')[0]}; "
                     f"H-pred SigLIP-I3D {dstr('H-pred', 'H-pred', pn)[0]}")
        for feat in FEATS:
            fi = [np.load(f"{SC}/framepred_{feat}_split{k}.npz", allow_pickle=True)["info"].item() for k in range(1, 5)
                  if os.path.exists(f"{SC}/framepred_{feat}_split{k}.npz")]
            if fi: L.append(f"- (descr.) {feat} frame classifier per-second test acc: raw {np.mean([x['test_sec_acc_raw'] for x in fi]):.3f}")

    # Part B
    astar = json.load(open(f"{RES}/astar_23b.json"))
    rb = ROWS_B if level == 1 else ["SEG", "CTX-S", "HIST-oracle", "PRE", "SEG+CTX-S"]
    recB, bootB = [], {}
    for feat in FEATS:
        for row in rb:
            per = []
            for c in astar:
                ff = "siglip" if row == "HIST-oracle" else feat
                keys = [f"B_{ff}_{row}_{c['action']}_split{k}" for k in range(1, 5)]
                if not all(kk in F for kk in keys):
                    continue
                y, yh, pid = pooled(keys, F)
                bb = boot(y, yh, pid, c["K"]); per.append(bb)
                recB.append(dict(feature=feat, row=row, action=c["action"], n=len(y), **C.metrics_point(y, yh, c["K"]),
                                 ci_lo=float(np.percentile(bb, 2.5)), ci_hi=float(np.percentile(bb, 97.5)), chance=1 / c["K"], seed=""))
            if len(per) == len(astar):
                bb = np.mean(per, 0); bootB[(feat, row)] = bb
                sub = [r for r in recB if r["feature"] == feat and r["row"] == row]
                recB.append(dict(feature=feat, row=row, action="MACRO", n=sum(r["n"] for r in sub), acc=np.mean([r["acc"] for r in sub]),
                                 bal_acc=np.mean([r["bal_acc"] for r in sub]), macro_f1=np.mean([r["macro_f1"] for r in sub]),
                                 ci_lo=float(np.percentile(bb, 2.5)), ci_hi=float(np.percentile(bb, 97.5)),
                                 chance=np.mean([1 / c["K"] for c in astar]), seed=""))
    if recB:
        with open(f"{RES}/accuracy_partB.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(recB[0].keys())); w.writeheader(); w.writerows(recB)
        ch = np.mean([1 / c["K"] for c in astar])
        gb = lambda feat, row, a="MACRO": next((r for r in recB if r["feature"] == feat and r["row"] == row and r["action"] == a), None)
        L.append(f"\n## Part B (macro over {len(astar)} actions, chance {ch:.3f})\n")
        L.append("| row | " + " | ".join(c["action"] + f" (K={c['K']})" for c in astar) + " | MACRO SigLIP | MACRO I3D-matched | SigLIP - I3D [CI] |")
        L.append("|---|" + "---|" * (len(astar) + 3))
        for row in rb:
            cells = [f"{gb('siglip', row, c['action'])['bal_acc']:.3f}" if gb('siglip', row, c['action']) else "-" for c in astar]
            a, b = gb("siglip", row), gb("i3d", row)
            dd = "-"
            if ("siglip", row) in bootB and ("i3d", row) in bootB and row != "HIST-oracle":
                db = bootB[("siglip", row)] - bootB[("i3d", row)]
                dd = f"{a['bal_acc']-b['bal_acc']:+.3f} [{np.percentile(db,2.5):+.3f}, {np.percentile(db,97.5):+.3f}]"
            L.append(f"| {row} | " + " | ".join(cells) + f" | {a['bal_acc']:.3f} [{a['ci_lo']:.3f},{a['ci_hi']:.3f}] | "
                     f"{format(b['bal_acc'], '.3f') if b else '-'} | {dd} |")
        seg = gb("siglip", "SEG")
        L.append(f"\n- HS-6: SigLIP SEG = {seg['bal_acc']:.3f} [{seg['ci_lo']:.3f}, {seg['ci_hi']:.3f}] vs {ch:.3f} -> {'PASS' if seg['ci_lo'] > ch else 'FAIL'}")
        other = "HIST-pred" if level == 1 else "PRE"
        db = bootB[("siglip", other)] - bootB[("siglip", "SEG")]
        lo = np.percentile(db, 2.5)
        L.append(f"- HS-7{'' if level == 1 else ' (descr., level 2: PRE)'}: SigLIP {other} - SEG = "
                 f"{gb('siglip', other)['bal_acc']-seg['bal_acc']:+.3f} [{lo:+.3f}, {np.percentile(db,97.5):+.3f}] -> {'PASS' if lo > 0 else 'FAIL'}")
    if hs3 and hs4:
        concl = "1. With VLIA's SigLIP features, the temporal change still carries dish information beyond the scene on Breakfast; Stage 23 does not depend on I3D alone."
    elif hs3:
        concl = "2. With SigLIP, the temporal change carries dish information but adds nothing beyond the scene."
    else:
        concl = "3. With SigLIP, no evidence that the temporal change carries dish information on Breakfast; Stage 23 is tied to I3D (built-in motion)."
    L.append(f"\n**Conclusion (by rule):** {concl}")
    L.append(f"**HS-2:** {'SigLIP S carries more scene/dish information than I3D S.' if hs2 else 'No evidence SigLIP S carries more scene information than I3D S.'}")
    open(f"{RES}/bang_so_sanh.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    # per person, confusion, plot
    from sklearn.metrics import confusion_matrix
    pp = []
    for feat in FEATS:
        for row in ("S", "M-delta", "S+M"):
            y, yh, pid = pooled([f"A_{feat}_{row}_p25_split{k}" for k in range(1, 5)], F)
            for p in sorted(set(pid)):
                mk = pid == p
                pp.append(dict(feature=feat, row=row, p="p25", person=people[p], n=int(mk.sum()), acc=float((y[mk] == yh[mk]).mean())))
    with open(f"{RES}/per_person.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pp[0].keys())); w.writeheader(); w.writerows(pp)
    y, yh, _ = pooled([f"A_siglip_S+M_p25_split{k}" for k in range(1, 5)], F)
    cm = confusion_matrix(y, yh, labels=list(range(10)))
    with open(f"{RES}/confusion_siglip_p25.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["true\\pred"] + dishes)
        for i, d in enumerate(dishes): w.writerow([d] + cm[i].tolist())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    xs = [10, 25, 50, 100]
    for ax, feat, title in ((axs[0], "siglip", "SigLIP so400m"), (axs[1], "i3d", "I3D (same frames)")):
        for row in ["S", "M-delta", "S+M", "T"] + (["H-pred"] if level == 1 else []):
            rr = [get(feat, row, pn) for pn in C.PNAMES]
            if all(rr):
                ax.errorbar(xs, [r["bal_acc"] for r in rr], yerr=[[r["bal_acc"] - r["ci_lo"] for r in rr], [r["ci_hi"] - r["bal_acc"] for r in rr]],
                            marker="o", capsize=3, label=row)
        ax.axhline(0.1, ls=":", c="gray"); ax.set_title(title); ax.set_xlabel("% of video observed")
    axs[0].set_ylabel("balanced accuracy"); axs[1].legend(fontsize=8)
    fig.suptitle(f"Stage 23b Part A ({len(uv)} videos)"); fig.tight_layout(); fig.savefig(f"{RES}/curve_siglip_vs_i3d.png", dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--splits", default="1,2,3,4")
    args = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    {"inventory": cmd_inventory, "speed": cmd_speed, "extract": cmd_extract, "selftest": cmd_selftest,
     "partA": cmd_partA, "partB": cmd_partB, "table": cmd_table}[args.cmd](args)


if __name__ == "__main__":
    main()
