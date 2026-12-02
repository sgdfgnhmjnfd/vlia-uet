#!/usr/bin/env python3
"""Stage 27b (exploratory, one round): ACF fixes on HABIT S7414 donut and own videos. CPU only, 4 threads.

PREREG: results/stage27b_acf/PREREG.md (sha256 in prereg_hash.txt). Main method ACF-stack: LogReg branches (object =
SigLIP tokens S..t, motion = VideoMAE tokens S..t), per-class gate fitted on inner out-of-fold probabilities only.
  python scripts/stage27b_acf.py run [--out DIR] [--quick]     (--quick: pipeline test, 1 outer fold per dataset)
Reads only Stage 22 / 19 / 16 caches, habit meta, own-video labels, vlia-ego stage18/19 code (read only).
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
import torch.nn.functional as F  # noqa: E402

torch.set_num_threads(4)
sys.path.insert(0, "/media/dhqg/d3/vlia-ego/scripts")
import stage18_scene_motion as S18  # noqa: E402
import stage19_temporal as S19  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage27_acf as A27  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT0 = REPO / "results/stage27b_acf"
S19_ACC = Path("/media/dhqg/d3/vlia-ego/results/stage19_temporal/accuracy.csv")
OWN_VM = Path("/media/dhqg/d3/vlia_outputs/stage19/feat/own")
OWN_SG = Path("/media/dhqg/d3/vlia_outputs/stage16/emb")
B = 10000
LOG = None


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    if LOG:
        with open(LOG, "a") as fh:
            fh.write(s + "\n")


def bal(y, p, k):
    return float(np.mean([np.mean(p[y == c] == c) for c in range(k) if (y == c).any()]))


# ---------------------------------------------------------------- datasets
def donut():
    eps, y, g, D, dist = A27.load()
    feats = {f"{f}_{v}": D[(f, v)] for f in ("videomae", "siglip") for v in ("robot", "head")}
    return {"name": "donut", "ids": eps, "probs": [{"idx": np.arange(len(y)), "y": y, "k": 4, "outer": g, "inner": g}],
            "strata": g, "feats": feats, "points": ["end-2s", "end-1s", "end"], "metric": "bal_acc", "dist": dist,
            "acf": {"ACF-stack-both": (["siglip_robot", "siglip_head"], ["videomae_robot", "videomae_head"]),
                    "ACF-stack-robot": (["siglip_robot"], ["videomae_robot"])},
            "singles": ["videomae_robot", "videomae_head", "siglip_robot", "siglip_head"]}


def own():
    meta = {v: m for v, m in S19.own_meta().items() if m["table"] in S19.SHARED}
    ids = list(meta)
    vm = np.stack([np.stack([np.load(OWN_VM / f"{v}.npz")[k] for k in ("S", "V25", "V50", "V100")]) for v in ids]).astype(np.float32)
    sg = []
    for v in ids:
        e = np.load(OWN_SG / f"{v}.npz")
        t, z = e["times"], e["z"].astype(np.float32)
        tok = [z[int(np.argmin(np.abs(t)))]]
        for p in (25, 50, 100):
            a, b = S19.own_window(meta[v], p)
            obs = np.where((t >= a - 1e-9) & (t <= b + 1e-9))[0]
            if len(obs) > 16:
                obs = obs[np.round(np.linspace(0, len(obs) - 1, 16)).astype(int)]
            tok.append(z[obs].mean(0))
        sg.append(np.stack(tok))
    probs = []
    for t in S19.SHARED:
        idx = np.array([i for i, v in enumerate(ids) if meta[v]["table"] == t])
        tasks = sorted({meta[ids[i]]["task"] for i in idx})
        probs.append({"idx": idx, "y": np.array([tasks.index(meta[ids[i]]["task"]) for i in idx]), "k": len(tasks),
                      "outer": np.array([meta[ids[i]]["person"] for i in idx]),
                      "inner": np.array([meta[ids[i]]["rep"] for i in idx]), "table": t})
    strata = np.array([meta[v]["table"] for v in ids])
    return {"name": "own", "ids": ids, "probs": probs, "strata": strata, "feats": {"videomae": vm, "siglip": np.stack(sg)},
            "points": ["p25", "p50", "p100"], "metric": "acc", "acf": {"ACF-stack": (["siglip"], ["videomae"])},
            "singles": ["videomae", "siglip"]}


# ---------------------------------------------------------------- LogReg branch with inner OOF probabilities
def choose(ds, X, y, inner, k):
    if ds == "donut":
        return S18.choose_C(X, y, inner, k, lambda a, b: bal(a, b, k))[0]
    return S19.choose_C_reps(X, y, inner, k)[0]


def branch(ds, X, y, inner, tr, te, k, want_inner=False):
    C = choose(ds, X[tr], y[tr], inner[tr], k)
    pte = S18.fit_predict(X[tr], y[tr], X[te], C, k)
    if not want_inner:
        return pte, None, C
    pin = np.zeros((len(tr), k))
    for ig in np.unique(inner[tr]):
        a, b = tr[inner[tr] != ig], tr[inner[tr] == ig]
        pin[np.searchsorted(tr, b)] = S18.fit_predict(X[a], y[a], X[b], C, k)
    return pte, pin, C


def ent(p):
    return -(p * np.log(p + 1e-12)).sum(1) / np.log(p.shape[1])


def fit_gate(po, pm, y, k, adapt):
    cnt = np.bincount(y, minlength=k).astype(float)
    sw = torch.as_tensor(np.where(cnt > 0, len(y) / (k * np.maximum(cnt, 1)), 0)[y])
    PO, PM, yt = torch.as_tensor(po), torch.as_tensor(pm), torch.as_tensor(y).long()
    dH = torch.as_tensor(ent(pm) - ent(po)).unsqueeze(1)
    w = torch.zeros(k, dtype=torch.float64, requires_grad=True)
    v = torch.zeros(1, dtype=torch.float64, requires_grad=adapt)

    def gate(PO_, PM_, dH_):
        g = torch.sigmoid(w + (v * dH_ if adapt else 0))
        p = g * PO_ + (1 - g) * PM_
        return p / p.sum(1, keepdim=True), g

    S18._lbfgs([w, v] if adapt else [w], lambda: -(sw * torch.log(gate(PO, PM, dH)[0].gather(1, yt[:, None]).squeeze(1) + 1e-12)).sum())

    def apply(po2, pm2):
        with torch.no_grad():
            p, g = gate(torch.as_tensor(po2), torch.as_tensor(pm2), torch.as_tensor(ent(pm2) - ent(po2)).unsqueeze(1))
        return p.numpy(), g.expand(len(po2), k).numpy()
    return apply


# ---------------------------------------------------------------- ACF-neural-reg (donut, descriptive)
def pca_fit(X, tr, d=64):
    a = X[tr].reshape(-1, X.shape[-1]).astype(np.float64)
    mu, sd = a.mean(0), a.std(0)
    sd[sd < 1e-6] = 1
    a = (a - mu) / sd
    _, _, vt = np.linalg.svd(a - a.mean(0), full_matrices=False)
    W = vt[:d].T
    return lambda Z: (((Z - mu) / sd) @ W).astype(np.float32)


def neural_tp(Xo, Xm, y, dist, tr, te, j, ep, wd, seed):
    fo, fm = pca_fit(Xo, tr), pca_fit(Xm, tr)
    Xo, Xm = fo(Xo), fm(Xm)
    zo, zm = A27.zfit(Xo, tr), A27.zfit(Xm, tr)
    Xo, Xm = zo(Xo), zm(Xm)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = A27.ACF(64, 64, "T-recent", "G-adapt")
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=wd)
    cnt = np.bincount(y[tr], minlength=4).astype(np.float32)
    cw = torch.from_numpy(np.where(cnt > 0, len(tr) / (4 * np.maximum(cnt, 1)), 0).astype(np.float32))
    xo, xm, mk, ds, pt, e, _ = A27.samples(tr, Xo, Xm, dist, points=(j,))
    yt = torch.from_numpy(y[e]).long()
    for _ in range(ep):
        m.train()
        for b in np.array_split(rng.permutation(len(yt)), max(1, int(np.ceil(len(yt) / 32)))):
            p, ls, lm, _ = m(xo[b], xm[b], mk[b], ds[b], pt[b])
            loss = F.nll_loss(torch.log(p + 1e-12), yt[b], weight=cw) + 0.5 * (F.cross_entropy(ls, yt[b], weight=cw) + F.cross_entropy(lm, yt[b], weight=cw))
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    xo, xm, mk, ds, pt, _, _ = A27.samples(te, Xo, Xm, dist, points=(j,))
    with torch.no_grad():
        return m(xo, xm, mk, ds, pt)[0].numpy()


GRID = [(e, w) for e in (2, 5, 10, 20, 50) for w in (1e-2, 1e-1)]


def neural(Dd, y, g, quick):
    Xo = np.concatenate([Dd["feats"]["siglip_robot"], Dd["feats"]["siglip_head"]], -1)
    Xm = np.concatenate([Dd["feats"]["videomae_robot"], Dd["feats"]["videomae_head"]], -1)
    P, chosen = np.zeros((len(y), 3, 4)), {}
    for b in np.unique(g)[: 1 if quick else None]:
        tr, te = np.where(g != b)[0], np.where(g == b)[0]
        for j in range(3):
            sc = {}
            for ep, wd in (GRID[:2] if quick else GRID):
                pp = np.zeros((len(tr), 4))
                for ib in np.unique(g[tr]):
                    a, c = tr[g[tr] != ib], tr[g[tr] == ib]
                    pp[np.searchsorted(tr, c)] = neural_tp(Xo, Xm, y, Dd["dist"], a, c, j, ep, wd, 0)
                sc[(ep, wd)] = bal(y[tr], pp.argmax(1), 4)
            best = max(sc, key=lambda c: (round(sc[c], 10), -c[0], -c[1]))
            chosen[f"{b}|{j}"] = list(best)
            P[te, j] = np.mean([neural_tp(Xo, Xm, y, Dd["dist"], tr, te, j, *best, s) for s in (0, 1, 2)], 0)
            log(f"  neural outer {b} point {j}: chosen {best}, test {100 * bal(y[te], P[te, j].argmax(1), 4):.1f}")
    return P, chosen


# ---------------------------------------------------------------- one dataset
def run_dataset(Dd, quick, label_perm=False):
    N, npts = len(Dd["ids"]), 3
    kmax = max(p["k"] for p in Dd["probs"])
    R, gates, Cs = {}, {}, {}
    rows = list(Dd["singles"]) + ["cat_all"] + (["videomae_SM"] if Dd["name"] == "own" else []) + list(Dd["acf"]) + \
        [n + "-adapt" for n in Dd["acf"]]
    if label_perm:
        rows = list(Dd["acf"])[:1]
    for r in rows:
        R[r] = np.full((N, npts, kmax), np.nan)
    for n in Dd["acf"]:
        gates[n] = np.full((N, npts, kmax), np.nan)
    rng = np.random.default_rng(0)
    for pr in Dd["probs"]:
        idx, y, k, og, ig = pr["idx"], pr["y"].copy(), pr["k"], pr["outer"], pr["inner"]
        if label_perm:
            for b in np.unique(og if Dd["name"] == "donut" else np.zeros(len(y))):
                w = np.where((og == b) if Dd["name"] == "donut" else np.ones(len(y), bool))[0]
                y[w] = rng.permutation(y[w])
            pr["y_perm"] = y
        F_ = {n: Dd["feats"][n][idx] for n in Dd["feats"]}
        for b in np.unique(og)[: 1 if quick else None]:
            tr, te = np.where(og != b)[0], np.where(og == b)[0]
            for j in range(npts):
                tok = j + 1
                if not label_perm:
                    for s in Dd["singles"]:
                        R[s][idx[te], j, :k] = branch(Dd["name"], F_[s][:, tok].astype(np.float64), y, ig, tr, te, k)[0]
                    Xc = np.concatenate([F_[s][:, tok] for s in Dd["singles"]], 1).astype(np.float64)
                    R["cat_all"][idx[te], j, :k] = branch(Dd["name"], Xc, y, ig, tr, te, k)[0]
                    if Dd["name"] == "own":
                        Xs = np.concatenate([F_["videomae"][:, 0], F_["videomae"][:, tok]], 1).astype(np.float64)
                        R["videomae_SM"][idx[te], j, :k] = branch("own", Xs, y, ig, tr, te, k)[0]
                for n, (obj, mot) in Dd["acf"].items():
                    if label_perm and n != rows[0]:
                        continue
                    Xo = np.concatenate([F_[s][:, : tok + 1].reshape(len(y), -1) for s in obj], 1).astype(np.float64)
                    Xm = np.concatenate([F_[s][:, : tok + 1].reshape(len(y), -1) for s in mot], 1).astype(np.float64)
                    po, po_in, co = branch(Dd["name"], Xo, y, ig, tr, te, k, True)
                    pm, pm_in, cm = branch(Dd["name"], Xm, y, ig, tr, te, k, True)
                    p, gg = fit_gate(po_in, pm_in, y[tr], k, False)(po, pm)
                    R[n][idx[te], j, :k], gates[n][idx[te], j, :k] = p, gg
                    if not label_perm:
                        R[n + "-adapt"][idx[te], j, :k] = fit_gate(po_in, pm_in, y[tr], k, True)(po, pm)[0]
                    Cs[f"{n}|{pr.get('table', '')}|{b}|{j}"] = [co, cm]
            log(f"  {Dd['name']} {pr.get('table', '')} outer {b} done" + (" (permuted)" if label_perm else ""))
    return R, gates, Cs, rows


def pooled(Dd, R, j, ys=None):
    """per-episode prediction at point j and the metric (donut: bal acc over all; own: pooled accuracy)."""
    N = len(Dd["ids"])
    y, pred, kk = np.zeros(N, int), np.zeros(N, int), np.zeros(N, int)
    for pr in Dd["probs"]:
        y[pr["idx"]] = pr["y_perm"] if ys == "perm" else pr["y"]
        pred[pr["idx"]] = np.nan_to_num(R[pr["idx"], j, : pr["k"]], nan=-1).argmax(1)
        kk[pr["idx"]] = pr["k"]
    return y, pred


def metric(Dd, y, p, i=None):
    i = np.arange(len(y)) if i is None else i
    return bal(y[i], p[i], 4) if Dd["metric"] == "bal_acc" else float(np.mean(y[i] == p[i]))


def boot(strata, rng):
    return [np.concatenate([rng.choice(np.where(strata == s)[0], (strata == s).sum()) for s in np.unique(strata)]) for _ in range(B)]


def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--out", default=str(OUT0))
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    LOG = out / "run.log"
    t0 = time.time()
    sha = (OUT0 / "prereg_hash.txt").read_text().split()[0]
    res = {}
    md = ["# Stage 27b: ACF fixes on HABIT S7414 donut and own videos (exploratory, one round)", "",
          f"PREREG sha256 `{sha}`. Bootstrap B 10,000 seed 0, same indices for all rows of a dataset (paired). "
          "Tests: Bonferroni over 3, 98.33% CI. Single / cat / late rows use the one token ending at the point; ACF-stack "
          "uses every token ending at or before it.", ""]
    G0_all, tests, ncs = [], {}, {}
    for Dd in (donut(), own()):
        log(f"dataset {Dd['name']}: {len(Dd['ids'])} units")
        R, gates, Cs, rows = run_dataset(Dd, a.quick)
        R["late_all"] = np.mean([R[s] for s in Dd["singles"]], 0)
        rows = rows[: len(Dd["singles"]) + 1] + ["late_all"] + rows[len(Dd["singles"]) + 1:]
        if Dd["name"] == "donut":
            P_nn, ch_nn = neural(Dd, Dd["probs"][0]["y"], Dd["probs"][0]["outer"], a.quick)
            R["ACF-neural-reg"] = P_nn
            rows.append("ACF-neural-reg")
        pr = {(r, j): pooled(Dd, R[r], j) for r in rows for j in range(3)}
        y = pr[(rows[0], 0)][0]
        sc = {kj: metric(Dd, *v) for kj, v in pr.items()}
        BI = boot(Dd["strata"], np.random.default_rng(0))
        ci = {kj: np.percentile([metric(Dd, v[0], v[1], i) for i in BI], [2.5, 97.5]) for kj, v in pr.items()}

        def paired(r1, r2, j):
            d = np.array([metric(Dd, y, pr[(r1, j)][1], i) - metric(Dd, y, pr[(r2, j)][1], i) for i in BI])
            return sc[(r1, j)] - sc[(r2, j)], np.percentile(d, [100 / 120, 100 - 100 / 120]), np.percentile(d, [2.5, 97.5])
        # G0
        if Dd["name"] == "donut":
            ref = {}
            for r in csv.DictReader(open(A27.S22 / "recog.csv")):
                ref.setdefault((r["feature"], r["view"], r["window"]), []).append((int(r["k"]) - 1, int(r["pred"]) - 1))
            pr0 = Dd["probs"][0]
            for (f, vn, w), v in ref.items():
                v = np.array(v)
                vk = {"front_view": "robot", "human_front_view": "head"}[vn]
                if w == "S":  # S token single (not a row of the tables): own oof run for G0 only
                    PS = np.zeros((len(y), 4))
                    for b in np.unique(pr0["outer"])[: 1 if a.quick else None]:
                        tr, te = np.where(pr0["outer"] != b)[0], np.where(pr0["outer"] == b)[0]
                        PS[te] = branch("donut", Dd["feats"][f"{f}_{vk}"][:, 0].astype(np.float64), pr0["y"], pr0["inner"], tr, te, 4)[0]
                    new_ = 100 * bal(pr0["y"], PS.argmax(1), 4)
                else:
                    new_ = 100 * sc[(f"{f}_{vk}", ["M_end-2s", "M_end-1s", "M_end"].index(w))]
                G0_all.append({"cell": f"donut {f}_{vk} {w}", "ref": 100 * bal(v[:, 0], v[:, 1], 4), "new": new_})
        else:
            ref = {(r["variant"], int(r["p"])): 100 * float(r["acc"]) for r in csv.DictReader(open(S19_ACC))
                   if r["dataset"] == "own" and r["method"] == "B"}
            # Stage 19 naming (variant_X): "S" = S token, "S+M" = the window token V itself, "M" = V - S.
            def own_cell(Xfull):
                hit = np.zeros(len(Dd["ids"]))
                for pr_ in Dd["probs"]:
                    X_ = Xfull[pr_["idx"]].astype(np.float64)
                    for b in np.unique(pr_["outer"]):
                        tr, te = np.where(pr_["outer"] != b)[0], np.where(pr_["outer"] == b)[0]
                        p_ = branch("own", X_, pr_["y"], pr_["inner"], tr, te, pr_["k"])[0]
                        hit[pr_["idx"][te]] = p_.argmax(1) == pr_["y"][te]
                return 100 * hit.mean()
            vmF = Dd["feats"]["videomae"]
            G0_all.append({"cell": "own videomae S", "ref": ref[("S", 0)], "new": own_cell(vmF[:, 0])})
            for p, j in ((25, 0), (50, 1), (100, 2)):
                G0_all.append({"cell": f"own videomae S+M{p} (= V)", "ref": ref[("S+M", p)], "new": 100 * sc[("videomae", j)]})
                G0_all.append({"cell": f"own videomae M{p} (= V - S)", "ref": ref[("M", p)], "new": own_cell(vmF[:, j + 1] - vmF[:, 0])})
        # NC
        Rp, _, _, rp = run_dataset(Dd, a.quick, label_perm=True)
        jm = 1
        ncs[Dd["name"]] = metric(Dd, *pooled(Dd, Rp[rp[0]], jm, ys="perm"))
        main_row = list(Dd["acf"])[0]
        if Dd["name"] == "donut":
            tests["H1"] = paired(main_row, "cat_all", 1)
            tests["H2"] = paired(main_row, "videomae_head", 1)
        else:
            tests["H3"] = paired(main_row, "cat_all", 1)
        res[Dd["name"]] = {"rows": rows, "sc": sc, "ci": ci, "gates": gates, "Cs": Cs, "pred": pr,
                           "desc": {f"{r} − cat_all": paired(r, "cat_all", 1) for r in rows if r.startswith("ACF") and r != main_row}}
        # files
        with (out / f"pred_{Dd['name']}.csv").open("w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["unit", "stratum", "y", "row", "point", "pred"])
            for (r, j), (yy, pp) in pr.items():
                for i, u in enumerate(Dd["ids"]):
                    w.writerow([u, Dd["strata"][i], yy[i] + 1, r, Dd["points"][j], pp[i] + 1])
        md += [f"## {Dd['name']} ({len(Dd['ids'])} units, metric {Dd['metric']}, %; chance {'25' if Dd['name'] == 'donut' else '44.4'})", "",
               "| row | " + " | ".join(Dd["points"]) + " |", "|---|" + "---:|" * 3]
        for r in rows:
            md.append(f"| {r} | " + " | ".join(f"{100 * sc[(r, j)]:.1f} ({100 * ci[(r, j)][0]:.0f}–{100 * ci[(r, j)][1]:.0f})" for j in range(3)) + " |")
        md += ["", f"Mean gate g of {main_row} (weight on SigLIP / object branch), by point: " +
               ", ".join(f"{Dd['points'][j]} {np.nanmean(gates[main_row][:, j]):.3f}" for j in range(3)), "",
               "Descriptive (point 2, 95% CI): " + "; ".join(f"{k}: {100 * v[0]:+.1f} ({100 * v[2][0]:+.1f} … {100 * v[2][1]:+.1f})" for k, v in res[Dd['name']]["desc"].items()), ""]
        if Dd["name"] == "donut":
            md += ["Per block, end-1s:", "", "| row | " + " | ".join(np.unique(Dd["strata"])) + " |", "|---|" + "---:|" * len(np.unique(Dd["strata"]))]
            for r in rows:
                md.append(f"| {r} | " + " | ".join(f"{100 * metric(Dd, y, pr[(r, 1)][1], np.where(Dd['strata'] == s)[0]):.1f}" for s in np.unique(Dd["strata"])) + " |")
            md += ["", f"ACF-neural-reg chosen (epochs, wd) per block|point: {json.dumps(ch_nn)}", ""]
        else:
            md += ["Per table, p50:", "", "| row | " + " | ".join(S19.SHARED) + " |", "|---|" + "---:|" * 4]
            for r in rows:
                md.append(f"| {r} | " + " | ".join(f"{100 * metric(Dd, y, pr[(r, 1)][1], np.where(Dd['strata'] == s)[0]):.1f}" for s in S19.SHARED) + " |")
            md.append("")
    g0_pass = all(abs(x["new"] - x["ref"]) <= 0.15 for x in G0_all)
    f = lambda h: f"{100 * h[0]:+.1f} pp, 98.33% CI {100 * h[1][0]:+.1f} … {100 * h[1][1]:+.1f} → {'PASS' if (h[0] > 0 and h[1][0] > 0) else 'FAIL'}"
    md[4:4] = ["## Gates and tests", "",
               f"- **G0** ({len(G0_all)} cells vs Stage 22 / Stage 19, ±0.15 pp): max |diff| {max(abs(x['new'] - x['ref']) for x in G0_all):.3f} → {'PASS' if g0_pass else 'FAIL'}",
               f"- **H1** donut end-1s, ACF-stack-both − cat_all: {f(tests['H1'])}",
               f"- **H2** donut end-1s, ACF-stack-both − videomae_head: {f(tests['H2'])}",
               f"- **H3** own p50, ACF-stack − cat_all: {f(tests['H3'])}",
               f"- **NC** permuted labels, ACF-stack: donut {100 * ncs['donut']:.1f}% ({'FLAG' if ncs['donut'] >= 0.4 else 'ok'}), "
               f"own {100 * ncs['own']:.1f}% ({'FLAG' if ncs['own'] >= 0.594 else 'ok'})", ""]
    if not g0_pass:
        md.insert(4, "**G0 FAIL: results below are not interpreted.**\n")
    md += ["Wording: donut = \"nhận ra bánh được chọn từ cử chỉ chỉ tay (gần xong)\", never \"đoán trước\". One pre-registered round; a FAIL is a result.", ""]
    (out / "summary.md").write_text("\n".join(md))
    (out / "config.json").write_text(json.dumps({"prereg_sha256": sha, "quick": a.quick, "G0": G0_all, "G0_pass": g0_pass,
        "tests": {k: {"diff": v[0], "ci98.33": list(v[1])} for k, v in tests.items()}, "NC": ncs,
        "C": {d: res[d]["Cs"] for d in res}, "runtime_min": (time.time() - t0) / 60, "threads": 4}, indent=1, default=float))
    log(f"done in {(time.time() - t0) / 60:.1f} min")
    print("\n".join(md))


if __name__ == "__main__":
    raise SystemExit(main())
