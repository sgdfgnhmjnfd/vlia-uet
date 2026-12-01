#!/usr/bin/env python3
"""Stage 27 (exploratory): Adaptive Causal Fusion (ACF) on HABIT S7414 donut, CPU only, Stage 22 feature cache.

PREREG: results/stage27_acf_donut/PREREG.md (sha256 in prereg_hash.txt). Spec: Stage 27 prompt §2-§4.
  python scripts/stage27_acf.py selftest            # §6 checks (causality, overfit, permuted labels)
  python scripts/stage27_acf.py run [--epochs 150] [--out DIR]
Reads only: stage22_features/*.npz, habit meta episodes.jsonl, results/stage22_habit_supervisor/, vlia-ego stage18.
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
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

torch.set_num_threads(4)
sys.path.insert(0, "/media/dhqg/d3/vlia-ego/scripts")
import stage18_scene_motion as S18  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
S22 = REPO / "results/stage22_habit_supervisor"
OUT0 = REPO / "results/stage27_acf_donut"
FE = Path("/media/dhqg/d3/vlia_outputs/stage22_features")
META = Path("/media/dhqg/d3/datasets/habit/full/meta/episodes.jsonl")
K, B, FPS = 4, 10000, 10
WIN = ["S", "M_end-2s", "M_end-1s", "M_end"]
POINTS = ["end-2s", "end-1s", "end"]  # point j uses tokens 0..j+1
VIEWS = {"robot": "front_view", "head": "human_front_view"}
CONFIGS = [("T-mean", "G-const"), ("T-mean", "G-adapt"), ("T-recent", "G-const"), ("T-recent", "G-adapt")]  # simple -> complex
VARIANTS = {"ACF-both": ("robot", "head"), "ACF-robot": ("robot",)}
LOG = None


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    if LOG:
        with open(LOG, "a") as fh:
            fh.write(s + "\n")


# ---------------------------------------------------------------- data (as analyze_stage22.py @ f25a16a)
def block(e):
    p = e["input_key"][1].split("/")
    return "/".join(p[-5:-2])


def load():
    gold = {int(r["episode_index"]): int(r["k_from_robot_left"]) - 1 for r in csv.DictReader(open(S22 / "k_gold_S7414.csv"))}
    blk = {e["episode_index"]: block(e) for e in map(json.loads, open(META)) if e["sid"] == "S7414"}
    eps = sorted(gold)
    assert len(eps) == 277
    y, g = np.array([gold[e] for e in eps]), np.array([blk[e] for e in eps])
    D = {}
    for v, vn in VIEWS.items():
        z = [np.load(FE / f"{e:06d}_{vn}.npz") for e in eps]
        assert all(list(x["names"]) == WIN for x in z)
        D[("videomae", v)] = np.stack([x["videomae"] for x in z]).astype(np.float32)  # (N, 4, 768)
        D[("siglip", v)] = np.stack([x["siglip"] for x in z]).astype(np.float32)  # (N, 4, 1152)
        if v == "robot":
            tok_end = np.stack([x["frames"][:, -1] for x in z]).astype(np.float32)  # (N, 4) last frame of each token
            end = np.array([int(x["end"]) for x in z], dtype=np.float32)
    # point frames: end-20, end-10, end; distance (s) of each token to each point (S: from frame 0)
    pt = np.stack([np.maximum(end - 20, 0), np.maximum(end - 10, 0), end], 1)  # (N, 3)
    dist = (pt[:, :, None] - tok_end[:, None, :]) / FPS  # (N, 3, 4)
    return eps, y, g, D, np.maximum(dist, 0).astype(np.float32)


def bal(y, p):
    return float(np.mean([np.mean(p[y == c] == c) for c in range(K) if (y == c).any()]))


# ---------------------------------------------------------------- logreg baselines (Stage 18 path, as Stage 22)
def oof_logreg(X, y, g):
    P = np.zeros((len(y), K))
    for b in np.unique(g):
        tr, te = g != b, g == b
        C, *_ = S18.choose_C(X[tr], y[tr], g[tr], K, bal)
        P[te] = S18.fit_predict(X[tr], y[tr], X[te], C, K)
    return P


def baselines(y, g, D):
    rows = {}
    singles = [("videomae", "robot"), ("videomae", "head"), ("siglip", "robot"), ("siglip", "head")]
    for w in range(4):
        for f, v in singles:
            rows[(f"{f}_{v}", w)] = oof_logreg(D[(f, v)][:, w].astype(np.float64), y, g)
            log(f"  {f}_{v} {WIN[w]} {100 * bal(y, rows[(f'{f}_{v}', w)].argmax(1)):.2f}")
        rows[("cat_all", w)] = oof_logreg(np.concatenate([D[s][:, w] for s in singles], 1).astype(np.float64), y, g)
        rows[("cat_robot", w)] = oof_logreg(np.concatenate([D[("videomae", "robot")][:, w], D[("siglip", "robot")][:, w]], 1).astype(np.float64), y, g)
        rows[("late_all", w)] = np.mean([rows[(f"{f}_{v}", w)] for f, v in singles], 0)
        log(f"  cat_all {WIN[w]} {100 * bal(y, rows[('cat_all', w)].argmax(1)):.2f}  cat_robot {100 * bal(y, rows[('cat_robot', w)].argmax(1)):.2f}"
            f"  late_all {100 * bal(y, rows[('late_all', w)].argmax(1)):.2f}")
    return rows


# ---------------------------------------------------------------- ACF model (§3)
class Pool(nn.Module):
    def __init__(self, recent):
        super().__init__()
        self.recent = recent
        if recent:
            self.q = nn.Parameter(torch.zeros(128))
            self.lam = nn.Parameter(torch.tensor(0.5))

    def forward(self, x, mask, dist):  # x (B,4,128), mask (B,4) True = available, dist (B,4) s
        if not self.recent:
            m = mask.float().unsqueeze(-1)
            return (x * m).sum(1) / m.sum(1)
        s = (x @ self.q) / 128 ** 0.5 - self.lam * dist
        s = s.masked_fill(~mask, float("-inf"))
        return (torch.softmax(s, 1).unsqueeze(-1) * x).sum(1)


class ACF(nn.Module):
    def __init__(self, d_obj, d_mot, T, G):
        super().__init__()
        self.po, self.pm = nn.Linear(d_obj, 128), nn.Linear(d_mot, 128)
        self.eo, self.em = nn.Embedding(4, 128), nn.Embedding(4, 128)
        self.drop = nn.Dropout(0.3)
        self.pool_o, self.pool_m = Pool(T == "T-recent"), Pool(T == "T-recent")
        self.xatt = nn.MultiheadAttention(128, 2, batch_first=True)
        self.ln = nn.LayerNorm(128)
        self.hs, self.hm = nn.Linear(128, K), nn.Linear(128, K)
        self.G = G
        if G == "G-const":
            self.w = nn.Parameter(torch.zeros(K))
        else:
            self.mlp = nn.Sequential(nn.Linear(128 * 2 + 3, 32), nn.ReLU(), nn.Linear(32, K))

    def forward(self, xo, xm, mask, dist, pt):
        pos = torch.arange(4)
        to = self.drop(self.po(xo) + self.eo(pos))
        tm = self.drop(self.pm(xm) + self.em(pos))
        h_s = self.pool_o(to, mask, dist)
        m_sum = self.pool_m(tm, mask, dist)
        h_x, _ = self.xatt(h_s.unsqueeze(1), tm, tm, key_padding_mask=~mask)
        h_m = self.ln(h_x.squeeze(1) + m_sum)
        ls, lm = self.hs(h_s), self.hm(h_m)
        ps, pm = torch.softmax(ls, -1), torch.softmax(lm, -1)
        if self.G == "G-const":
            gt = torch.sigmoid(self.w).expand_as(ps)
        else:
            ent = lambda p: (-(p * torch.log(p + 1e-12)).sum(-1, keepdim=True)) / np.log(K)
            gt = torch.sigmoid(self.mlp(torch.cat([h_s, h_m, ent(ps), ent(pm), pt.unsqueeze(-1)], -1)))
        p = gt * ps + (1 - gt) * pm
        p = p / p.sum(-1, keepdim=True)
        return p, ls, lm, gt


def samples(idx, Xo, Xm, dist, points=(0, 1, 2)):
    """episode x point samples: tokens 0..j+1 available at point j."""
    e = np.repeat(idx, len(points))
    j = np.tile(np.array(points), len(idx))
    mask = np.arange(4)[None, :] <= (j + 1)[:, None]
    return (torch.from_numpy(Xo[e]), torch.from_numpy(Xm[e]), torch.from_numpy(mask), torch.from_numpy(dist[e, j]),
            torch.from_numpy((j / 2).astype(np.float32)), e, j)


def zfit(X, idx):
    a = X[idx].reshape(-1, X.shape[-1])
    mu, sd = a.mean(0), a.std(0)
    sd[sd < 1e-6] = 1.0
    return lambda Z: ((Z - mu) / sd).astype(np.float32)


def train_predict(cfg, Xo, Xm, y, dist, tr, te, seed, epochs, return_model=False):
    zo, zm = zfit(Xo, tr), zfit(Xm, tr)
    Xo, Xm = zo(Xo), zm(Xm)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = ACF(Xo.shape[-1], Xm.shape[-1], *cfg)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
    cnt = np.bincount(y[tr], minlength=K).astype(np.float32)
    cw = torch.from_numpy(np.where(cnt > 0, len(tr) / (K * np.maximum(cnt, 1)), 0).astype(np.float32))
    xo, xm, mk, ds, pt, e, _ = samples(tr, Xo, Xm, dist)
    yt = torch.from_numpy(y[e]).long()
    n = len(yt)
    for _ in range(epochs):
        m.train()
        for b in np.array_split(rng.permutation(n), max(1, int(np.ceil(n / 32)))):
            p, ls, lm, _ = m(xo[b], xm[b], mk[b], ds[b], pt[b])
            loss = F.nll_loss(torch.log(p + 1e-12), yt[b], weight=cw) + 0.5 * (F.cross_entropy(ls, yt[b], weight=cw)
                                                                                + F.cross_entropy(lm, yt[b], weight=cw))
            opt.zero_grad()
            loss.backward()
            opt.step()
    m.eval()
    xo, xm, mk, ds, pt, e, j = samples(te, Xo, Xm, dist)
    with torch.no_grad():
        p, _, _, gt = m(xo, xm, mk, ds, pt)
    P = p.numpy().reshape(len(te), 3, K)
    Gt = gt.numpy().reshape(len(te), 3, K)
    return (P, Gt, m, (zo, zm)) if return_model else (P, Gt)


def acf_inputs(D, views):
    Xo = np.concatenate([D[("siglip", v)] for v in views], -1)
    Xm = np.concatenate([D[("videomae", v)] for v in views], -1)
    return Xo, Xm


def run_acf(name, D, y, g, dist, epochs, inner_rows, chosen_out, ylab=None, fixed=None):
    """Nested CV. ylab: labels used for training (permuted for NC). fixed: {block: cfg} -> skip inner selection."""
    ylab = y if ylab is None else ylab
    Xo, Xm = acf_inputs(D, VARIANTS[name])
    P, Gt, chosen = np.zeros((len(y), 3, K)), np.zeros((len(y), 3, K)), {}
    for b in np.unique(g):
        tr_all, te = np.where(g != b)[0], np.where(g == b)[0]
        if fixed is None:
            sc = {}
            for cfg in CONFIGS:
                pp = np.zeros((len(tr_all), K))
                for ib in np.unique(g[tr_all]):
                    itr, ite = tr_all[g[tr_all] != ib], tr_all[g[tr_all] == ib]
                    pr, _ = train_predict(cfg, Xo, Xm, ylab, dist, itr, ite, 0, epochs)
                    pp[np.searchsorted(tr_all, ite)] = pr[:, 1]
                sc[cfg] = bal(ylab[tr_all], pp.argmax(1))
                inner_rows.append({"variant": name, "outer_block": b, "T": cfg[0], "G": cfg[1], "inner_bal_acc_end-1s": sc[cfg]})
                log(f"  {name} outer {b} inner {cfg}: {100 * sc[cfg]:.1f}")
            best = max(CONFIGS, key=lambda c: (round(sc[c], 10), -CONFIGS.index(c)))
        else:
            best = fixed[b]
        chosen[b] = best
        outs = [train_predict(best, Xo, Xm, ylab, dist, tr_all, te, s, epochs) for s in (0, 1, 2)]
        P[te] = np.mean([o[0] for o in outs], 0)
        Gt[te] = np.mean([o[1] for o in outs], 0)
        log(f"  {name} outer {b}: chosen {best}, test end-1s {100 * bal(y[te], P[te, 1].argmax(1)):.1f}")
    if chosen_out is not None:
        chosen_out[name] = {b: list(c) for b, c in chosen.items()}
    return P, Gt, chosen


# ---------------------------------------------------------------- self tests (§6)
def selftest():
    eps, y, g, D, dist = load()
    Xo, Xm = acf_inputs(D, VARIANTS["ACF-both"])
    rng = np.random.default_rng(0)
    tr, te = np.arange(0, 200), np.arange(200, 277)
    ok = True
    for cfg in CONFIGS:  # causality: change tokens after point t -> prediction at t unchanged
        P, Gt, m, (zo, zm) = train_predict(cfg, Xo, Xm, y, dist, tr, te, 0, 3, return_model=True)
        A, Bm = zo(Xo), zm(Xm)
        A2, B2 = A.copy(), Bm.copy()
        A2[:, 3] += rng.normal(0, 5, A2[:, 3].shape).astype(np.float32)
        B2[:, 3] += rng.normal(0, 5, B2[:, 3].shape).astype(np.float32)
        A2[:, 2] += 7.0
        B2[:, 2] -= 7.0  # W-1 changes too: affects only points end-1s / end
        outs = []
        for a, bb in ((A, Bm), (A2, B2)):
            xo, xm, mk, ds, pt, _, _ = samples(te, a, bb, dist, points=(0,))
            with torch.no_grad():
                outs.append(m(xo, xm, mk, ds, pt)[0].numpy())
        dmax = float(np.abs(outs[0] - outs[1]).max())
        ok &= dmax < 1e-5
        log(f"causality {cfg}: max |Δp| at end-2s after changing W-1/W0 = {dmax:.2e}")
    idx = np.where(np.isin(g, np.unique(g)))[0][:40]  # overfit 40 real episodes
    P, _ = train_predict(CONFIGS[3], Xo, Xm, y, dist, idx, idx, 0, 150)
    acc = float((P.argmax(-1) == y[idx, None]).mean())
    ok &= acc > 0.9
    log(f"overfit 40 episodes (T-recent/G-adapt, 150 ep): train acc {acc:.3f}")
    yp = y.copy()
    for b in np.unique(g):
        w = np.where(g == b)[0]
        yp[w] = rng.permutation(yp[w])
    P, _ = train_predict(CONFIGS[0], Xo, Xm, yp, dist, tr, te, 0, 150)
    pb = bal(yp[te], P[:, 1].argmax(1))
    log(f"permuted labels (T-mean/G-const, 150 ep, 200/77 split): bal acc end-1s {100 * pb:.1f}%")
    log("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# ---------------------------------------------------------------- main run
def boot_idx(g, rng):
    idx = [np.where(g == b)[0] for b in np.unique(g)]
    return np.concatenate([rng.choice(i, len(i)) for i in idx])


def run(epochs, out: Path):
    global LOG
    out.mkdir(parents=True, exist_ok=True)
    LOG = out / "run.log"
    t0 = time.time()
    eps, y, g, D, dist = load()
    log(f"data: {len(eps)} episodes, blocks {dict(zip(*np.unique(g, return_counts=True)))}, epochs {epochs}")
    log("baselines (logreg, Stage 18 path)")
    BL = baselines(y, g, D)
    # G0: reproduce Stage 22 single cells from its recog.csv
    ref = {}
    for r in csv.DictReader(open(S22 / "recog.csv")):
        ref.setdefault((r["feature"], r["view"], r["window"]), []).append((int(r["k"]) - 1, int(r["pred"]) - 1))
    g0 = []
    for (f, vn, w), v in ref.items():
        v = np.array(v)
        a = 100 * bal(v[:, 0], v[:, 1])
        vk = [k for k, x in VIEWS.items() if x == vn][0]
        b_ = 100 * bal(y, BL[(f"{f}_{vk}", WIN.index(w))].argmax(1))
        g0.append({"cell": f"{f}_{vk} {w}", "stage22": a, "stage27": b_, "diff": b_ - a})
    g0_pass = all(abs(x["diff"]) <= 0.15 for x in g0)
    log(f"G0: {len(g0)} cells, max |diff| {max(abs(x['diff']) for x in g0):.3f} pp -> {'PASS' if g0_pass else 'FAIL'}")
    if not g0_pass:
        (out / "G0_FAIL.json").write_text(json.dumps(g0, indent=1))
        log("G0 FAIL: stop without interpretation")
        return 1
    inner, chosen = [], {}
    A = {}
    for name in VARIANTS:
        log(f"ACF {name}: nested CV")
        A[name] = run_acf(name, D, y, g, dist, epochs, inner, chosen)
    log("NC: permuted labels within block, chosen ACF-both configs")
    rng = np.random.default_rng(0)
    yp = y.copy()
    for b in np.unique(g):
        w = np.where(g == b)[0]
        yp[w] = rng.permutation(yp[w])
    Pnc, _, _ = run_acf("ACF-both", D, y, g, dist, epochs, [], None, ylab=yp, fixed=A["ACF-both"][2])
    nc = bal(yp, Pnc[:, 1].argmax(1))
    # ---- rows at the 3 points: single/cat/late use the window ending at the point; ACF uses all tokens <= point
    R = {}
    for name in ("videomae_robot", "videomae_head", "siglip_robot", "siglip_head", "cat_robot", "cat_all", "late_all"):
        R[name] = np.stack([BL[(name, w)] for w in (1, 2, 3)], 1)  # (N, 3, K)
    for name in VARIANTS:
        R[name] = A[name][0]
    rngb = np.random.default_rng(0)
    BI = [boot_idx(g, rngb) for _ in range(B)]
    pr = {(n, j): R[n][:, j].argmax(1) for n in R for j in range(3)}
    score = {k: bal(y, v) for k, v in pr.items()}
    ci = {k: np.percentile([bal(y[i], v[i]) for i in BI], [2.5, 97.5]) for k, v in pr.items()}

    def paired(a, b, j):
        d = np.array([bal(y[i], pr[(a, j)][i]) - bal(y[i], pr[(b, j)][i]) for i in BI])
        return score[(a, j)] - score[(b, j)], np.percentile(d, [1.25, 98.75]), np.percentile(d, [2.5, 97.5])

    h1, h2 = paired("ACF-both", "videomae_head", 1), paired("ACF-both", "cat_all", 1)
    H1 = h1[0] > 0 and h1[1][0] > 0
    H2 = h2[0] > 0 and h2[1][0] > 0
    desc = {"ACF-robot - videomae_robot": paired("ACF-robot", "videomae_robot", 1), "ACF-robot - cat_robot": paired("ACF-robot", "cat_robot", 1)}
    # ---- files
    with (out / "inner_cv.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(inner[0])); w.writeheader(); w.writerows(inner)
    (out / "chosen.json").write_text(json.dumps(chosen, indent=1))
    with (out / "pred.csv").open("w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["episode_index", "block", "k", "row", "point", "pred"] + [f"p{c + 1}" for c in range(K)])
        for n in R:
            for j in range(3):
                for i, e in enumerate(eps):
                    w.writerow([e, g[i], y[i] + 1, n, POINTS[j], int(pr[(n, j)][i]) + 1] + [f"{x:.5f}" for x in R[n][i, j]])
    with (out / "gate.csv").open("w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["variant", "point", "by", "value", "mean_g_siglip_branch"])
        for name in VARIANTS:
            Gt = A[name][1]
            for j in range(3):
                w.writerow([name, POINTS[j], "all", "", f"{Gt[:, j].mean():.4f}"])
                for c in range(K):
                    w.writerow([name, POINTS[j], "class_gate_dim", c + 1, f"{Gt[:, j, c].mean():.4f}"])
                for c in range(K):
                    w.writerow([name, POINTS[j], "true_class", c + 1, f"{Gt[y == c, j].mean():.4f}"])
    rows_show = ["videomae_robot", "videomae_head", "siglip_robot", "siglip_head", "cat_robot", "cat_all", "late_all", "ACF-robot", "ACF-both"]
    with (out / "bang_acf.csv").open("w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["row", "point", "bal_acc", "ci_lo", "ci_hi"])
        for n in rows_show:
            for j in range(3):
                w.writerow([n, POINTS[j], f"{100 * score[(n, j)]:.2f}", f"{100 * ci[(n, j)][0]:.2f}", f"{100 * ci[(n, j)][1]:.2f}"])
    with (out / "per_block.csv").open("w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["row", "block", "n", "bal_acc_end-1s"])
        for n in rows_show:
            for b in np.unique(g):
                s = g == b
                w.writerow([n, b, int(s.sum()), f"{100 * bal(y[s], pr[(n, 1)][s]):.2f}"])
    # ---- summary
    md = ["# Stage 27: Adaptive Causal Fusion (ACF) on HABIT S7414 donut (exploratory)", "",
          f"PREREG sha256 `{(OUT0 / 'prereg_hash.txt').read_text().split()[0]}`. 277 gold episodes, K = 4 (chance 25%), "
          "leave-one-block-out (5 blocks), balanced accuracy %, 95% CI = block-stratified bootstrap (B 10,000, seed 0, same "
          "indices for all rows). Single / cat / late rows use the one window ending at the point; ACF uses every token "
          f"ending at or before it. Epochs {epochs}.", "",
          "| row | " + " | ".join(POINTS) + " |", "|---|" + "---:|" * 3]
    for n in rows_show:
        md.append(f"| {n} | " + " | ".join(f"{100 * score[(n, j)]:.1f} ({100 * ci[(n, j)][0]:.0f}–{100 * ci[(n, j)][1]:.0f})" for j in range(3)) + " |")
    f = lambda h: f"{100 * h[0]:+.1f} pp, 97.5% CI {100 * h[1][0]:+.1f} … {100 * h[1][1]:+.1f}"
    md += ["", "Gates and tests (end-1s):", "",
           f"- **G0** (16 single cells vs Stage 22, ±0.15 pp): max |diff| {max(abs(x['diff']) for x in g0):.3f} pp → {'PASS' if g0_pass else 'FAIL'}",
           f"- **H-ACF1** ACF-both − videomae_head: {f(h1)} → {'PASS' if H1 else 'FAIL'}",
           f"- **H-ACF2** ACF-both − cat_all: {f(h2)} → {'PASS' if H2 else 'FAIL'}",
           f"- **NC** permuted labels within block (chosen configs): {100 * nc:.1f}% → {'FLAG (>= 40%)' if nc >= 0.4 else 'ok (< 40%)'}",
           "- Descriptive: " + "; ".join(f"{k}: {100 * v[0]:+.1f} pp (95% CI {100 * v[2][0]:+.1f} … {100 * v[2][1]:+.1f})" for k, v in desc.items()), "",
           "Chosen config per outer block:", "", "| block | ACF-both | ACF-robot |", "|---|---|---|"]
    for b in np.unique(g):
        md.append(f"| {b} | {'/'.join(chosen['ACF-both'][b])} | {'/'.join(chosen['ACF-robot'][b])} |")
    md += ["", "Mean gate g (weight on the SigLIP / object branch; 1 − g on VideoMAE / motion):", "", "| variant | " + " | ".join(POINTS) + " |", "|---|" + "---:|" * 3]
    for name in VARIANTS:
        md.append(f"| {name} | " + " | ".join(f"{A[name][1][:, j].mean():.3f}" for j in range(3)) + " |")
    md += ["", "Per block, end-1s:", "", "| row | " + " | ".join(f"{b} (n {int((g == b).sum())})" for b in np.unique(g)) + " |", "|---|" + "---:|" * len(np.unique(g))]
    for n in rows_show:
        md.append(f"| {n} | " + " | ".join(f"{100 * bal(y[g == b], pr[(n, 1)][g == b]):.1f}" for b in np.unique(g)) + " |")
    md += ["", "Wording: \"nhận ra bánh được chọn từ cử chỉ chỉ tay (gần xong)\", never \"đoán trước\". Exploratory; a FAIL is a result.", ""]
    (out / "summary.md").write_text("\n".join(md))
    (out / "config.json").write_text(json.dumps({
        "prereg_sha256": (OUT0 / "prereg_hash.txt").read_text().split()[0], "base_commit": "f25a16a", "epochs": epochs,
        "seeds_final": [0, 1, 2], "inner_seed": 0, "configs": CONFIGS, "threads": 4, "bootstrap": B,
        "G0": g0, "G0_pass": g0_pass, "H_ACF1": {"diff": h1[0], "ci97.5": list(h1[1]), "pass": H1},
        "H_ACF2": {"diff": h2[0], "ci97.5": list(h2[1]), "pass": H2}, "NC": nc, "runtime_min": (time.time() - t0) / 60}, indent=1, default=float))
    log(f"done in {(time.time() - t0) / 60:.1f} min")
    print("\n".join(md))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "run"])
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--out", default=str(OUT0))
    a = ap.parse_args()
    return selftest() if a.cmd == "selftest" else run(a.epochs, Path(a.out))


if __name__ == "__main__":
    raise SystemExit(main())
