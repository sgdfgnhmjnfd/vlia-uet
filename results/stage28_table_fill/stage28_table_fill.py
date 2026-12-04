#!/usr/bin/env python3
"""Stage 28 (exploratory table completion): fill missing cells in PreludeVLA Table II (tab:readers).

CPU only, 4 threads, existing feature caches ONLY. No feature extraction, no GPU, no edits to prior
stage results, no contact with HARMONIC / Stage 25, no edits to main.tex.

Usage:
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
      python results/stage28_table_fill/stage28_table_fill.py selftest
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
      python results/stage28_table_fill/stage28_table_fill.py run
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

torch.set_num_threads(4)

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[1]

# External read-only caches & labels (verified on disk)
LIBERO_LABELS = Path(
    "/home/dhqg/Downloads/full-20261202T053038Z-1-001/full/"
    "own_libero_goal_full_2026-12-01/own_libero_goal/labels_all.csv"
)
LIBERO_FEAT = Path("/media/dhqg/d3/vlia_outputs/stage21a/features")
OWN_LABELS = Path("/media/dhqg/d3/datasets/own_libero10/labels_all.csv")
OWN_VM = Path("/media/dhqg/d3/vlia_outputs/stage19/feat/own")
OWN_SG = Path("/media/dhqg/d3/vlia_outputs/stage16/emb")
DONUT_FEAT = Path("/media/dhqg/d3/vlia_outputs/stage22_features")
DONUT_META = Path("/media/dhqg/d3/datasets/habit/full/meta/episodes.jsonl")

C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
NN_GRID = [(e, w) for e in (2, 5, 10, 20, 50) for w in (1e-2, 1e-1)]
B = 10_000
N_PERM_LIBERO = 20
GOALS = tuple(f"G{i:02d}" for i in range(1, 11))
SHARED_TABLES = ("A", "B", "C", "D")
DONUT_WIN = ["S", "M_end-2s", "M_end-1s", "M_end"]
DONUT_POINTS = ["end-2s", "end-1s", "end"]
DONUT_VIEWS = {"robot": "front_view", "head": "human_front_view"}
LOG_PATH = OUT / "run.log"


def log(*parts: Any) -> None:
    line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in parts)
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def git_show(spec: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), "show", spec],
        capture_output=True,
        text=True,
        check=True,
    ).stdout


# ----------------------------------------------------------------------
# Core classifier & gate (verbatim from Stage 18 / Stage 19 / Stage 27b)
# ----------------------------------------------------------------------
def _lbfgs(params, closure_loss, max_iter: int = 500) -> None:
    opt = torch.optim.LBFGS(
        params,
        lr=1,
        max_iter=max_iter,
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
        history_size=20,
        line_search_fn="strong_wolfe",
    )

    def closure():
        opt.zero_grad()
        loss = closure_loss()
        loss.backward()
        return loss

    opt.step(closure)


class LogReg:
    def __init__(self, C: float, k: int):
        self.C, self.k = C, k

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogReg":
        y = np.asarray(y)
        cnt = np.bincount(y, minlength=self.k).astype(float)
        cw = np.where(cnt > 0, len(y) / (self.k * np.maximum(cnt, 1)), 0.0)
        sw = torch.as_tensor(cw[y], dtype=torch.float64)
        Xt = torch.as_tensor(X, dtype=torch.float64)
        yt = torch.as_tensor(y, dtype=torch.long)
        W = torch.zeros(Xt.shape[1], self.k, dtype=torch.float64, requires_grad=True)
        b = torch.zeros(self.k, dtype=torch.float64, requires_grad=True)
        _lbfgs(
            [W, b],
            lambda: self.C * (sw * F.cross_entropy(Xt @ W + b, yt, reduction="none")).sum()
            + 0.5 * (W * W).sum(),
        )
        self.W, self.b = W.detach(), b.detach()
        return self

    def scores(self, X: np.ndarray) -> np.ndarray:
        return torch.softmax(
            torch.as_tensor(X, dtype=torch.float64) @ self.W + self.b, dim=1
        ).numpy()


def fit_predict(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, C: float, k: int) -> np.ndarray:
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd < 1e-12] = 1.0
    return LogReg(C, k).fit((Xtr - mu) / sd, ytr).scores((Xte - mu) / sd)


def bal_acc(y: np.ndarray, yhat: np.ndarray, k: int) -> float:
    r = [np.mean(yhat[y == c] == c) for c in range(k) if (y == c).any()]
    return float(np.mean(r))


def choose_C(X: np.ndarray, y: np.ndarray, inner: np.ndarray, k: int, metric) -> tuple[float, float | None]:
    def score(C: float) -> float:
        pred = np.empty(len(y), int)
        for g in np.unique(inner):
            tr, te = inner != g, inner == g
            pred[te] = fit_predict(X[tr], y[tr], X[te], C, k).argmax(1)
        return float(metric(y, pred))

    grid = list(C_GRID)
    s = {C: score(C) for C in grid}
    best = min(grid, key=lambda C: (-s[C], C))
    ext = None
    if best == grid[0] or best == grid[-1]:
        ext = grid[0] / 10 if best == grid[0] else grid[-1] * 10
        s[ext] = score(ext)
        best = min(s, key=lambda C: (-s[C], C))
    return best, ext


def choose_C_reps(X: np.ndarray, y: np.ndarray, reps: np.ndarray, k: int) -> tuple[float, float | None]:
    def score(C: float) -> int:
        hit = 0
        for r in np.unique(reps):
            tr, te = reps != r, reps == r
            hit += int((fit_predict(X[tr], y[tr], X[te], C, k).argmax(1) == y[te]).sum())
        return hit

    grid = list(C_GRID)
    s = {C: score(C) for C in grid}
    best = min(grid, key=lambda C: (-s[C], C))
    ext = None
    if best == grid[0] or best == grid[-1]:
        ext = grid[0] / 10 if best == grid[0] else grid[-1] * 10
        s[ext] = score(ext)
        best = min(s, key=lambda C: (-s[C], C))
    return best, ext


def branch_logreg(
    ds: str,
    X: np.ndarray,
    y: np.ndarray,
    inner: np.ndarray,
    tr: np.ndarray,
    te: np.ndarray,
    k: int,
    want_inner: bool = False,
    y_train_override: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, float]:
    ytr = y[tr] if y_train_override is None else y_train_override
    if ds == "own":
        C, _ = choose_C_reps(X[tr], ytr, inner[tr], k)
    else:
        C, _ = choose_C(X[tr], ytr, inner[tr], k, lambda a, b: bal_acc(a, b, k))
    pte = fit_predict(X[tr], ytr, X[te], C, k)
    if not want_inner:
        return pte, None, C
    pin = np.zeros((len(tr), k), dtype=np.float64)
    in_tr = inner[tr]
    for ig in np.unique(in_tr):
        a = np.where(in_tr != ig)[0]
        b = np.where(in_tr == ig)[0]
        pin[b] = fit_predict(X[tr[a]], ytr[a], X[tr[b]], C, k)
    return pte, pin, C


def norm_entropy(p: np.ndarray) -> np.ndarray:
    return -(p * np.log(p + 1e-12)).sum(1) / np.log(p.shape[1])


def fit_gate(po: np.ndarray, pm: np.ndarray, y: np.ndarray, k: int, adapt: bool):
    cnt = np.bincount(y, minlength=k).astype(float)
    sw = torch.as_tensor(np.where(cnt > 0, len(y) / (k * np.maximum(cnt, 1)), 0.0)[y], dtype=torch.float64)
    PO = torch.as_tensor(po, dtype=torch.float64)
    PM = torch.as_tensor(pm, dtype=torch.float64)
    yt = torch.as_tensor(y, dtype=torch.long)
    dH = torch.as_tensor(norm_entropy(pm) - norm_entropy(po), dtype=torch.float64).unsqueeze(1)
    w = torch.zeros(k, dtype=torch.float64, requires_grad=True)
    v = torch.zeros(1, dtype=torch.float64, requires_grad=adapt)

    def gate(PO_, PM_, dH_):
        g = torch.sigmoid(w + (v * dH_ if adapt else 0))
        p = g * PO_ + (1.0 - g) * PM_
        return p / p.sum(1, keepdim=True), g

    _lbfgs(
        [w, v] if adapt else [w],
        lambda: -(sw * torch.log(gate(PO, PM, dH)[0].gather(1, yt[:, None]).squeeze(1) + 1e-12)).sum(),
    )

    def apply(po2: np.ndarray, pm2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            p, g = gate(
                torch.as_tensor(po2, dtype=torch.float64),
                torch.as_tensor(pm2, dtype=torch.float64),
                torch.as_tensor(norm_entropy(pm2) - norm_entropy(po2), dtype=torch.float64).unsqueeze(1),
            )
        return p.numpy(), g.expand(len(po2), k).numpy()

    return apply


# ----------------------------------------------------------------------
# Leak-free, double-softmax-free ACF end-to-end network (Stage 27b reg)
# ----------------------------------------------------------------------
class CausalPool(nn.Module):
    """Recency-weighted causal pooling using ONLY discrete relative token lag (zero clip duration T)."""

    def __init__(self, recent: bool = True):
        super().__init__()
        self.recent = recent
        if recent:
            self.q = nn.Parameter(torch.zeros(128))
            self.lam = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: torch.Tensor, mask: torch.Tensor, rel_lag: torch.Tensor) -> torch.Tensor:
        if not self.recent:
            m = mask.float().unsqueeze(-1)
            return (x * m).sum(1) / m.sum(1).clamp(min=1.0)
        s = (x @ self.q) / (128.0 ** 0.5) - self.lam * rel_lag
        s = s.masked_fill(~mask, float("-inf"))
        return (torch.softmax(s, 1).unsqueeze(-1) * x).sum(1)


class ACFNet(nn.Module):
    """End-to-end Adaptive Causal Fusion without clip-duration leakage or double-softmax."""

    def __init__(self, d_obj: int, d_mot: int, n_tokens: int, k: int):
        super().__init__()
        self.n_tokens = n_tokens
        self.k = k
        self.po = nn.Linear(d_obj, 128)
        self.pm = nn.Linear(d_mot, 128)
        self.eo = nn.Embedding(n_tokens, 128)
        self.em = nn.Embedding(n_tokens, 128)
        self.drop = nn.Dropout(0.3)
        self.pool_o = CausalPool(recent=True)
        self.pool_m = CausalPool(recent=True)
        self.xatt = nn.MultiheadAttention(128, 2, batch_first=True)
        self.ln = nn.LayerNorm(128)
        self.hs = nn.Linear(128, k)
        self.hm = nn.Linear(128, k)
        # Gate MLP takes [h_s (128), h_m (128), H(ps) (1), H(pm) (1)] -> NO pt, NO p_ratio, NO duration T
        self.mlp = nn.Sequential(nn.Linear(128 * 2 + 2, 32), nn.ReLU(), nn.Linear(32, k))

    def forward(self, xo: torch.Tensor, xm: torch.Tensor, mask: torch.Tensor, cur_tok: int):
        L = xo.shape[1]
        pos = torch.arange(L, device=xo.device)
        # Pure discrete relative token lag: 0 for current token, 1 for previous, etc. Identical for all clips!
        rel_lag = torch.clamp(cur_tok - pos, min=0).float().unsqueeze(0).expand(xo.shape[0], L)
        # Zero out masked positions BEFORE linear projection so masked future tokens can never leak
        m_in = mask.float().unsqueeze(-1)
        to = self.drop(self.po(xo * m_in) + self.eo(pos))
        tm = self.drop(self.pm(xm * m_in) + self.em(pos))
        h_s = self.pool_o(to, mask, rel_lag)
        m_sum = self.pool_m(tm, mask, rel_lag)
        h_x, _ = self.xatt(h_s.unsqueeze(1), tm, tm, key_padding_mask=~mask)
        h_m = self.ln(h_x.squeeze(1) + m_sum)
        ls, lm = self.hs(h_s), self.hm(h_m)
        ps, pm = torch.softmax(ls, -1), torch.softmax(lm, -1)
        log_k = float(np.log(self.k))
        ent_s = -(ps * torch.log(ps + 1e-12)).sum(-1, keepdim=True) / log_k
        ent_m = -(pm * torch.log(pm + 1e-12)).sum(-1, keepdim=True) / log_k
        gt = torch.sigmoid(self.mlp(torch.cat([h_s, h_m, ent_s, ent_m], -1)))
        p = gt * ps + (1.0 - gt) * pm
        p = p / p.sum(-1, keepdim=True)
        return p, ls, lm, gt


def causal_pca_zfit(X: np.ndarray, tr: np.ndarray, n_causal_tok: int, max_d: int = 64):
    """Fit z-score + PCA + post-PCA z-score strictly on training clips and causal tokens <= cur_tok."""
    a = X[tr, :n_causal_tok].reshape(-1, X.shape[-1]).astype(np.float64)
    mu1, sd1 = a.mean(0), a.std(0)
    sd1[sd1 < 1e-6] = 1.0
    a_std = (a - mu1) / sd1
    a_ctr = a_std - a_std.mean(0)
    _, _, vt = np.linalg.svd(a_ctr, full_matrices=False)
    d = min(max_d, vt.shape[0], max(1, a_ctr.shape[0] - 1))
    W = vt[:d].T  # (D, d)
    proj_tr = a_std @ W
    mu2, sd2 = proj_tr.mean(0), proj_tr.std(0)
    sd2[sd2 < 1e-6] = 1.0

    def transform(Z: np.ndarray) -> np.ndarray:
        z_std = (Z.astype(np.float64) - mu1) / sd1
        z_pca = z_std @ W
        return ((z_pca - mu2) / sd2).astype(np.float32)

    return transform, d


def acf_e2e_train_predict(
    Xo_raw: np.ndarray,
    Xm_raw: np.ndarray,
    y: np.ndarray,
    tr: np.ndarray,
    te: np.ndarray,
    cur_tok: int,
    k: int,
    epochs: int,
    wd: float,
    seed: int,
    return_model: bool = False,
):
    n_tok = cur_tok + 1
    fo, do = causal_pca_zfit(Xo_raw, tr, n_tok, max_d=64)
    fm, dm = causal_pca_zfit(Xm_raw, tr, n_tok, max_d=64)
    # Feed ONLY causal prefix 0..cur_tok (tokens beyond cur_tok are never even passed in during training/eval)
    Xo = fo(Xo_raw[:, :n_tok])
    Xm = fm(Xm_raw[:, :n_tok])

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = ACFNet(do, dm, n_tokens=n_tok, k=k)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=wd)

    cnt = np.bincount(y[tr], minlength=k).astype(np.float32)
    cw = torch.from_numpy(np.where(cnt > 0, len(tr) / (k * np.maximum(cnt, 1)), 0.0).astype(np.float32))

    xo_tr = torch.from_numpy(Xo[tr])
    xm_tr = torch.from_numpy(Xm[tr])
    mk_tr = torch.ones((len(tr), n_tok), dtype=torch.bool)
    yt = torch.from_numpy(y[tr]).long()

    n_batches = max(1, int(np.ceil(len(tr) / 32)))
    for _ in range(epochs):
        m.train()
        for b in np.array_split(rng.permutation(len(tr)), n_batches):
            p, ls, lm, _ = m(xo_tr[b], xm_tr[b], mk_tr[b], cur_tok)
            # CORRECT NLL: log(p) with F.nll_loss, NO double-softmax!
            loss = F.nll_loss(torch.log(p + 1e-12), yt[b], weight=cw) + 0.5 * (
                F.cross_entropy(ls, yt[b], weight=cw) + F.cross_entropy(lm, yt[b], weight=cw)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()

    m.eval()
    xo_te = torch.from_numpy(Xo[te])
    xm_te = torch.from_numpy(Xm[te])
    mk_te = torch.ones((len(te), n_tok), dtype=torch.bool)
    with torch.no_grad():
        p_te, _, _, g_te = m(xo_te, xm_te, mk_te, cur_tok)
    if return_model:
        return p_te.numpy(), g_te.numpy(), m, (fo, fm)
    return p_te.numpy(), g_te.numpy()


def run_acf_e2e_fold(
    ds: str,
    Xo_raw: np.ndarray,
    Xm_raw: np.ndarray,
    y: np.ndarray,
    inner: np.ndarray,
    tr: np.ndarray,
    te: np.ndarray,
    cur_tok: int,
    k: int,
) -> tuple[np.ndarray, np.ndarray, tuple[int, float]]:
    """Select (epochs, wd) via inner CV (seed 0), then average seeds (0, 1, 2) on outer test fold."""
    scores = {}
    in_tr = inner[tr]
    uniq_in = np.unique(in_tr)
    for ep, wd in NN_GRID:
        pp = np.zeros((len(tr), k), dtype=np.float64)
        for ig in uniq_in:
            a = tr[in_tr != ig]
            b = tr[in_tr == ig]
            loc_b = np.where(in_tr == ig)[0]
            pp[loc_b], _ = acf_e2e_train_predict(Xo_raw, Xm_raw, y, a, b, cur_tok, k, ep, wd, seed=0)
        if ds == "own":
            scores[(ep, wd)] = float(np.mean(pp.argmax(1) == y[tr]))
        else:
            scores[(ep, wd)] = bal_acc(y[tr], pp.argmax(1), k)
    best = max(scores, key=lambda c: (round(scores[c], 10), -c[0], -c[1]))
    outs = [acf_e2e_train_predict(Xo_raw, Xm_raw, y, tr, te, cur_tok, k, best[0], best[1], seed=s) for s in (0, 1, 2)]
    p_mean = np.mean([o[0] for o in outs], axis=0)
    g_mean = np.mean([o[1] for o in outs], axis=0)
    return p_mean, g_mean, best


# ----------------------------------------------------------------------
# Bootstrap utilities (B = 10,000, seed = 0)
# ----------------------------------------------------------------------
def boot_unstratified(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(B, n))


def boot_stratified(strata: np.ndarray, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    groups = [np.where(strata == s)[0] for s in np.unique(strata)]
    return np.stack([np.concatenate([rng.choice(g, len(g)) for g in groups]) for _ in range(B)])


def ci95_acc(y: np.ndarray, pred: np.ndarray, idx: np.ndarray) -> tuple[float, float]:
    vals = np.mean(pred[idx] == y[idx], axis=1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def paired_ci95_acc(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, idx: np.ndarray) -> tuple[float, float, float]:
    point = float(np.mean(pred_a == y) - np.mean(pred_b == y))
    diff = np.mean(pred_a[idx] == y[idx], axis=1) - np.mean(pred_b[idx] == y[idx], axis=1)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return point, float(lo), float(hi)


def ci95_bal(y: np.ndarray, pred: np.ndarray, idx: np.ndarray, k: int) -> tuple[float, float]:
    vals = np.array([bal_acc(y[i], pred[i], k) for i in idx])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def paired_ci95_bal(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, idx: np.ndarray, k: int) -> tuple[float, float, float]:
    point = bal_acc(y, pred_a, k) - bal_acc(y, pred_b, k)
    diff = np.array([bal_acc(y[i], pred_a[i], k) - bal_acc(y[i], pred_b[i], k) for i in idx])
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return float(point), float(lo), float(hi)


# ----------------------------------------------------------------------
# Benchmark 1: LIBERO-Goal (Stage 21A)
# ----------------------------------------------------------------------
def libero_make_windows(row: dict[str, Any], duration: float) -> dict[str, float]:
    ton = row["t_on_s"]
    span = max(0.0, row["t_end_s"] - ton)
    ends = {
        "S": 0.0,
        "p25": ton + 0.25 * span,
        "p50": ton + 0.50 * span,
    }
    return {k: min(duration, max(0.0, v)) for k, v in ends.items()}


def load_libero() -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, dict[str, dict[str, Any]]]:
    rows = []
    with LIBERO_LABELS.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            r["t_on_s"] = float(r["t_on_s"])
            r["t_end_s"] = float(r["t_end_s"])
            r["session"] = r["session"].lower()
            r["goal"] = r["goal"].upper()
            rows.append(r)
    rows = sorted(rows, key=lambda r: r["clip_id"])
    assert len(rows) == 120, len(rows)
    y = np.array([GOALS.index(r["goal"]) for r in rows], dtype=int)
    sessions = np.array([r["session"] for r in rows])

    data: dict[str, dict[str, Any]] = {}
    for view in ("ego", "tren"):
        # Stage 21A exact S+M feature matrices for G0 + late fusion
        sm_sig = {w: [] for w in ("p25", "p50")}
        sm_vm = {w: [] for w in ("p25", "p50")}
        sm_cat = {w: [] for w in ("p25", "p50")}
        # Causal token sequences [S, p25, p50] for ACF-stack & ACF-e2e
        tok_sig = []
        tok_vm = []
        for row in rows:
            z_file = np.load(LIBERO_FEAT / f"{row['clip_id']}_{view}.npz")
            sig_z = z_file["sig_z"].astype(np.float32)
            sig_t = z_file["sig_times"].astype(np.float32)
            dur = float(z_file["duration_s"])
            ends = libero_make_windows(row, dur)
            # Strict causality check: S <= p25 <= p50 <= dur
            assert 0.0 <= ends["S"] <= ends["p25"] <= ends["p50"] <= dur + 1e-6, (row["clip_id"], ends, dur)

            scene = sig_z[0]
            vm_s = z_file["vm_S"].astype(np.float32)

            s_toks = [scene]
            v_toks = [vm_s]
            for w in ("p25", "p50"):
                end_s = ends[w]
                chosen = np.flatnonzero(sig_t <= end_s + 1e-8)
                if not len(chosen):
                    chosen = np.array([0])
                assert float(sig_t[chosen].max()) <= end_s + 1e-6
                sig_mean = sig_z[chosen].mean(axis=0)
                sig_mot = (sig_z[chosen] - scene).mean(axis=0)
                vm_w = z_file[f"vm_{w}"].astype(np.float32)

                sig_sm = np.concatenate([scene, sig_mot]).astype(np.float64)
                vm_sm = np.concatenate([vm_s, vm_w - vm_s]).astype(np.float64)
                sm_sig[w].append(sig_sm)
                sm_vm[w].append(vm_sm)
                sm_cat[w].append(np.concatenate([sig_sm, vm_sm]))

                s_toks.append(sig_mean)
                v_toks.append(vm_w)
            tok_sig.append(np.stack(s_toks))  # (3, 1152)
            tok_vm.append(np.stack(v_toks))    # (3, 768)

        data[view] = {
            "sm_sig": {w: np.stack(v) for w, v in sm_sig.items()},
            "sm_vm": {w: np.stack(v) for w, v in sm_vm.items()},
            "sm_cat": {w: np.stack(v) for w, v in sm_cat.items()},
            "tok_sig": np.stack(tok_sig).astype(np.float32),  # (120, 3, 1152)
            "tok_vm": np.stack(tok_vm).astype(np.float32),    # (120, 3, 768)
        }
    return rows, y, sessions, data


def run_libero(g0_only: bool = False) -> dict[str, Any]:
    log("=== Benchmark 1: LIBERO-Goal (Stage 21A, 120 clips, LOSO 3 sessions) ===")
    rows, y, sessions, data = load_libero()
    K = 10
    pts = ("p25", "p50")
    folds = sorted(set(sessions))

    # Load Stage 21A reference summary.csv from git
    ref_csv = git_show("claude/stage21a-goal-recog:results/stage21a_goal_recog/summary.csv")
    ref_21a = {}
    for r in csv.DictReader(io.StringIO(ref_csv)):
        if r["split"] == "LOSO" and r["mode"] == "S+M":
            ref_21a[(r["reader"], r["view"], r["window"])] = 100.0 * float(r["accuracy"])

    probs: dict[tuple[str, str, str], np.ndarray] = {}  # (view, row_name, point) -> (120, 10)
    gates: dict[tuple[str, str, str], np.ndarray] = {}
    chosen_nn: dict[str, list[Any]] = {}
    chosen_C: dict[str, Any] = {}
    g0_cells: list[dict[str, Any]] = []

    # Step 1: G0 baselines (siglip, videomae, cat) + late_fusion
    for view in ("ego", "tren"):
        dv = data[view]
        for w in pts:
            for reader, X in (("siglip", dv["sm_sig"][w]), ("videomae", dv["sm_vm"][w]), ("cat", dv["sm_cat"][w])):
                P = np.zeros((len(y), K), dtype=np.float64)
                c_fold = {}
                for f in folds:
                    tr, te = np.where(sessions != f)[0], np.where(sessions == f)[0]
                    P[te], _, C = branch_logreg("libero", X, y, sessions, tr, te, K, want_inner=False)
                    c_fold[f] = C
                probs[(view, reader, w)] = P
                chosen_C[f"libero|{view}|{reader}|{w}"] = c_fold
                acc = 100.0 * float(np.mean(P.argmax(1) == y))
                ref = ref_21a[(reader, view, w)]
                g0_cells.append({
                    "benchmark": "libero_goal",
                    "cell": f"libero {reader} {view} {w}",
                    "ref": ref,
                    "new": acc,
                    "diff": acc - ref,
                })
                log(f"  G0 {reader:8s} {view:4s} {w}: new={acc:.2f}% ref={ref:.2f}% diff={acc - ref:+.3f} pp")
            # Late fusion (SigLIP + VideoMAE)
            probs[(view, "late_fusion", w)] = 0.5 * (probs[(view, "siglip", w)] + probs[(view, "videomae", w)])
            acc_late = 100.0 * float(np.mean(probs[(view, "late_fusion", w)].argmax(1) == y))
            log(f"  NEW late_fusion {view:4s} {w}: {acc_late:.2f}%")

    g0_pass = all(abs(c["diff"]) <= 0.15 for c in g0_cells)
    log(f"LIBERO-Goal G0: {len(g0_cells)} cells, max |diff|={max(abs(c['diff']) for c in g0_cells):.4f} pp -> {'PASS' if g0_pass else 'FAIL'}")
    if not g0_pass or g0_only:
        return {"g0": g0_cells, "g0_pass": g0_pass}

    # Step 2: ACF-stack (+ ACF-stack-adapt descriptive) & ACF-e2e
    for view in ("ego", "tren"):
        dv = data[view]
        Xo_all = dv["tok_sig"]  # (120, 3, 1152)
        Xm_all = dv["tok_vm"]   # (120, 3, 768)
        for j, w in enumerate(pts):
            cur_tok = j + 1  # p25 -> 1 ([S, p25]), p50 -> 2 ([S, p25, p50])
            Xo_cat = Xo_all[:, : cur_tok + 1].reshape(len(y), -1).astype(np.float64)
            Xm_cat = Xm_all[:, : cur_tok + 1].reshape(len(y), -1).astype(np.float64)

            P_acf = np.zeros((len(y), K), dtype=np.float64)
            G_acf = np.zeros((len(y), K), dtype=np.float64)
            P_adapt = np.zeros((len(y), K), dtype=np.float64)
            P_e2e = np.zeros((len(y), K), dtype=np.float64)
            G_e2e = np.zeros((len(y), K), dtype=np.float64)

            for f in folds:
                tr, te = np.where(sessions != f)[0], np.where(sessions == f)[0]
                po_te, po_in, co = branch_logreg("libero", Xo_cat, y, sessions, tr, te, K, want_inner=True)
                pm_te, pm_in, cm = branch_logreg("libero", Xm_cat, y, sessions, tr, te, K, want_inner=True)
                chosen_C[f"libero|{view}|ACF-stack|{w}|{f}"] = [co, cm]
                P_acf[te], G_acf[te] = fit_gate(po_in, pm_in, y[tr], K, adapt=False)(po_te, pm_te)
                P_adapt[te], _ = fit_gate(po_in, pm_in, y[tr], K, adapt=True)(po_te, pm_te)

                # ACF end-to-end (correct NLL, zero duration T leakage)
                P_e2e[te], G_e2e[te], best_hp = run_acf_e2e_fold(
                    "libero", Xo_all, Xm_all, y, sessions, tr, te, cur_tok, K
                )
                chosen_nn[f"libero|{view}|{w}|{f}"] = list(best_hp)

            probs[(view, "ACF-stack", w)] = P_acf
            gates[(view, "ACF-stack", w)] = G_acf
            probs[(view, "ACF-stack-adapt", w)] = P_adapt
            probs[(view, "ACF-e2e", w)] = P_e2e
            gates[(view, "ACF-e2e", w)] = G_e2e

            log(
                f"  NEW {view:4s} {w}: ACF-stack={100*np.mean(P_acf.argmax(1)==y):.2f}% (g={G_acf.mean():.3f}) | "
                f"ACF-stack-adapt={100*np.mean(P_adapt.argmax(1)==y):.2f}% | "
                f"ACF-e2e={100*np.mean(P_e2e.argmax(1)==y):.2f}% (g={G_e2e.mean():.3f})"
            )

    # Step 3: Negative Control for ACF-stack at p50 (permute train labels inside each outer fold, 20 repeats)
    nc_results: dict[str, dict[str, Any]] = {}
    for view in ("ego", "tren"):
        dv = data[view]
        Xo_cat = dv["tok_sig"][:, :3].reshape(len(y), -1).astype(np.float64)
        Xm_cat = dv["tok_vm"][:, :3].reshape(len(y), -1).astype(np.float64)
        rep_accs = []
        for rep in range(N_PERM_LIBERO):
            P_nc = np.zeros((len(y), K), dtype=np.float64)
            for fold_i, f in enumerate(folds):
                tr, te = np.where(sessions != f)[0], np.where(sessions == f)[0]
                y_shuf = y[tr].copy()
                np.random.default_rng(rep * 100 + fold_i).shuffle(y_shuf)
                po_te, po_in, _ = branch_logreg("libero", Xo_cat, y, sessions, tr, te, K, want_inner=True, y_train_override=y_shuf)
                pm_te, pm_in, _ = branch_logreg("libero", Xm_cat, y, sessions, tr, te, K, want_inner=True, y_train_override=y_shuf)
                P_nc[te], _ = fit_gate(po_in, pm_in, y_shuf, K, adapt=False)(po_te, pm_te)
            rep_accs.append(100.0 * float(np.mean(P_nc.argmax(1) == y)))
        nc_results[view] = {
            "n_perm": N_PERM_LIBERO,
            "mean_acc": float(np.mean(rep_accs)),
            "sd_acc": float(np.std(rep_accs)),
            "rep0_acc": float(rep_accs[0]),
            "min_acc": float(np.min(rep_accs)),
            "max_acc": float(np.max(rep_accs)),
            "all_reps": rep_accs,
        }
        log(
            f"  NC LIBERO ACF-stack {view:4s} p50 ({N_PERM_LIBERO} perms): "
            f"mean={nc_results[view]['mean_acc']:.2f}% ± {nc_results[view]['sd_acc']:.2f}% "
            f"(rep0={nc_results[view]['rep0_acc']:.2f}%, range [{nc_results[view]['min_acc']:.1f}, {nc_results[view]['max_acc']:.1f}])"
        )

    # Step 4: Bootstrap CIs and paired differences (B=10,000, seed 0)
    bidx = boot_unstratified(len(y), seed=0)
    row_order = ["siglip", "videomae", "cat", "late_fusion", "ACF-stack", "ACF-stack-adapt", "ACF-e2e"]
    scores: dict[tuple[str, str, str], float] = {}
    cis: dict[tuple[str, str, str], tuple[float, float]] = {}
    paired_rows: list[dict[str, Any]] = []

    for view in ("ego", "tren"):
        for w in pts:
            for r in row_order:
                pred = probs[(view, r, w)].argmax(1)
                scores[(view, r, w)] = 100.0 * float(np.mean(pred == y))
                lo, hi = ci95_acc(y, pred, bidx)
                cis[(view, r, w)] = (100.0 * lo, 100.0 * hi)
            for new_r in ("late_fusion", "ACF-stack", "ACF-stack-adapt", "ACF-e2e"):
                pred_new = probs[(view, new_r, w)].argmax(1)
                for base_r in ("videomae", "cat"):
                    pred_base = probs[(view, base_r, w)].argmax(1)
                    d, lo, hi = paired_ci95_acc(y, pred_new, pred_base, bidx)
                    paired_rows.append({
                        "benchmark": "libero_goal",
                        "view": view,
                        "point": w,
                        "metric": "acc_pct",
                        "method": new_r,
                        "baseline": base_r,
                        "method_score": round(scores[(view, new_r, w)], 4),
                        "baseline_score": round(scores[(view, base_r, w)], 4),
                        "diff_pp": round(100.0 * d, 4),
                        "ci95_lo_pp": round(100.0 * lo, 4),
                        "ci95_hi_pp": round(100.0 * hi, 4),
                    })

    # Save per-clip predictions
    with (OUT / "pred_libero.csv").open("w", newline="", encoding="utf-8") as fh:
        wtr = csv.writer(fh)
        wtr.writerow(["clip_id", "session", "goal", "view", "row", "point", "pred_goal", "correct"])
        for view in ("ego", "tren"):
            for r in row_order:
                for w in pts:
                    pred = probs[(view, r, w)].argmax(1)
                    for i, row in enumerate(rows):
                        wtr.writerow([row["clip_id"], row["session"], row["goal"], view, r, w, GOALS[pred[i]], int(pred[i] == y[i])])

    return {
        "g0": g0_cells,
        "g0_pass": g0_pass,
        "rows": row_order,
        "points": list(pts),
        "scores": {f"{v}|{r}|{w}": val for (v, r, w), val in scores.items()},
        "cis": {f"{v}|{r}|{w}": list(val) for (v, r, w), val in cis.items()},
        "gates": {f"{v}|{r}|{w}": float(val.mean()) for (v, r, w), val in gates.items()},
        "nc": nc_results,
        "paired": paired_rows,
        "chosen_nn": chosen_nn,
        "chosen_C": chosen_C,
    }


# ----------------------------------------------------------------------
# Benchmark 2: Own tables (Stage 19 / Stage 27b)
# ----------------------------------------------------------------------
def load_own() -> dict[str, Any]:
    inv_txt = git_show("e41e72c:results/stage16_scene_motion/inventory.csv")
    ton_txt = git_show("e41e72c:results/stage16_scene_motion/t_on_manual.csv")
    inv = {r["video_id"]: r for r in csv.DictReader(io.StringIO(inv_txt))}
    ton = {r["video_id"]: float(r["t_on_manual"]) for r in csv.DictReader(io.StringIO(ton_txt))}

    meta = {}
    for r in csv.DictReader(OWN_LABELS.open(encoding="utf-8")):
        v = r["video_id"]
        if r["scene"] not in SHARED_TABLES:
            continue
        dur = float(inv[v]["duration_s"])
        meta[v] = {
            "video_id": v,
            "table": r["scene"],
            "task": int(r["task"]),
            "person": r["person"],
            "rep": int(r["rep"]),
            "t_on": ton[v],
            "dur": dur,
            "t_end": dur - 1.0,
        }
    meta = dict(sorted(meta.items()))
    ids = list(meta)
    assert len(ids) == 81, len(ids)

    vm = np.stack(
        [np.stack([np.load(OWN_VM / f"{v}.npz")[k] for k in ("S", "V25", "V50", "V100")]) for v in ids]
    ).astype(np.float32)

    sg = []
    for v in ids:
        e = np.load(OWN_SG / f"{v}.npz")
        t, z = e["times"], e["z"].astype(np.float32)
        tok = [z[int(np.argmin(np.abs(t)))]]
        for p in (25, 50, 100):
            a = meta[v]["t_on"]
            b = a + p / 100.0 * (meta[v]["t_end"] - a)
            obs = np.where((t >= a - 1e-9) & (t <= b + 1e-9))[0]
            if len(obs) > 16:
                obs = obs[np.round(np.linspace(0, len(obs) - 1, 16)).astype(int)]
            tok.append(z[obs].mean(0))
        sg.append(np.stack(tok))
    sg_arr = np.stack(sg).astype(np.float32)

    probs_spec = []
    for tab in SHARED_TABLES:
        idx = np.array([i for i, v in enumerate(ids) if meta[v]["table"] == tab])
        tasks = sorted({meta[ids[i]]["task"] for i in idx})
        probs_spec.append({
            "idx": idx,
            "y": np.array([tasks.index(meta[ids[i]]["task"]) for i in idx], dtype=int),
            "k": len(tasks),
            "outer": np.array([meta[ids[i]]["person"] for i in idx]),
            "inner": np.array([meta[ids[i]]["rep"] for i in idx]),
            "table": tab,
        })
    strata = np.array([meta[v]["table"] for v in ids])
    return {"ids": ids, "probs": probs_spec, "strata": strata, "vm": vm, "sg": sg_arr}


def run_own(g0_only: bool = False) -> dict[str, Any]:
    log("=== Benchmark 2: Own tables (81 clips, LOPO, p25 & p50) ===")
    D = load_own()
    N = len(D["ids"])
    kmax = 3
    pts = ("p25", "p50")

    # Exact Stage 27b reference accuracy values (81 clips, exact fractions from Stage 27b summary.md)
    # Verify from Stage 27b pred_own.csv in git if present, else parse summary.md
    s27b_pred_txt = git_show("claude/stage27-acf-donut:results/stage27b_acf/pred_own.csv")
    ref_by_row: dict[tuple[str, str], list[int]] = {}
    for r in csv.DictReader(io.StringIO(s27b_pred_txt)):
        ref_by_row.setdefault((r["row"], r["point"]), []).append(int(r["y"] == r["pred"]))
    ref_27b = {k: 100.0 * float(np.mean(v)) for k, v in ref_by_row.items()}

    row_names = ["videomae", "siglip", "cat_all", "late_all", "ACF-stack", "ACF-e2e"]
    R = {r: np.full((N, 2, kmax), np.nan, dtype=np.float64) for r in row_names}
    G_acf = np.full((N, 2, kmax), np.nan, dtype=np.float64)
    G_e2e = np.full((N, 2, kmax), np.nan, dtype=np.float64)
    chosen_nn: dict[str, list[Any]] = {}

    for pr in D["probs"]:
        idx, y_t, k, og, ig, tab = pr["idx"], pr["y"], pr["k"], pr["outer"], pr["inner"], pr["table"]
        vm_t = D["vm"][idx]
        sg_t = D["sg"][idx]
        for person in np.unique(og):
            tr, te = np.where(og != person)[0], np.where(og == person)[0]
            for j, w in enumerate(pts):
                tok = j + 1  # p25 -> 1, p50 -> 2
                # Stage 27b exact G0 baselines
                R["videomae"][idx[te], j, :k] = branch_logreg("own", vm_t[:, tok].astype(np.float64), y_t, ig, tr, te, k)[0]
                R["siglip"][idx[te], j, :k] = branch_logreg("own", sg_t[:, tok].astype(np.float64), y_t, ig, tr, te, k)[0]
                Xc = np.concatenate([vm_t[:, tok], sg_t[:, tok]], axis=1).astype(np.float64)
                R["cat_all"][idx[te], j, :k] = branch_logreg("own", Xc, y_t, ig, tr, te, k)[0]

                # ACF-stack (exact Stage 27b)
                Xo_cat = sg_t[:, : tok + 1].reshape(len(y_t), -1).astype(np.float64)
                Xm_cat = vm_t[:, : tok + 1].reshape(len(y_t), -1).astype(np.float64)
                po_te, po_in, _ = branch_logreg("own", Xo_cat, y_t, ig, tr, te, k, want_inner=True)
                pm_te, pm_in, _ = branch_logreg("own", Xm_cat, y_t, ig, tr, te, k, want_inner=True)
                R["ACF-stack"][idx[te], j, :k], G_acf[idx[te], j, :k] = fit_gate(po_in, pm_in, y_t[tr], k, adapt=False)(po_te, pm_te)

                if not g0_only:
                    p_e2e, g_e2e, best_hp = run_acf_e2e_fold("own", sg_t, vm_t, y_t, ig, tr, te, tok, k)
                    R["ACF-e2e"][idx[te], j, :k] = p_e2e
                    G_e2e[idx[te], j, :k] = g_e2e
                    chosen_nn[f"own|{tab}|{person}|{w}"] = list(best_hp)

    R["late_all"] = 0.5 * (R["videomae"] + R["siglip"])

    def pooled_own(P_arr: np.ndarray, j: int) -> tuple[np.ndarray, np.ndarray]:
        yy, pp = np.zeros(N, int), np.zeros(N, int)
        for pr in D["probs"]:
            yy[pr["idx"]] = pr["y"]
            pp[pr["idx"]] = np.nan_to_num(P_arr[pr["idx"], j, : pr["k"]], nan=-1.0).argmax(1)
        return yy, pp

    g0_cells: list[dict[str, Any]] = []
    for r in ("videomae", "siglip", "cat_all", "late_all", "ACF-stack"):
        for j, w in enumerate(pts):
            yy, pp = pooled_own(R[r], j)
            acc = 100.0 * float(np.mean(yy == pp))
            ref = ref_27b[(r, w)]
            g0_cells.append({
                "benchmark": "own_tables",
                "cell": f"own {r} {w}",
                "ref": ref,
                "new": acc,
                "diff": acc - ref,
            })
            log(f"  G0 own {r:10s} {w}: new={acc:.2f}% ref={ref:.2f}% diff={acc - ref:+.3f} pp")

    g0_pass = all(abs(c["diff"]) <= 0.15 for c in g0_cells)
    log(f"Own tables G0: {len(g0_cells)} cells, max |diff|={max(abs(c['diff']) for c in g0_cells):.4f} pp -> {'PASS' if g0_pass else 'FAIL'}")
    if not g0_pass or g0_only:
        return {"g0": g0_cells, "g0_pass": g0_pass}

    # Evaluate ACF-e2e + bootstrap CIs & paired diffs
    bidx = boot_stratified(D["strata"], seed=0)
    scores: dict[tuple[str, str], float] = {}
    cis: dict[tuple[str, str], tuple[float, float]] = {}
    preds: dict[tuple[str, str], np.ndarray] = {}
    y_all = pooled_own(R["videomae"], 0)[0]

    for r in row_names:
        for j, w in enumerate(pts):
            yy, pp = pooled_own(R[r], j)
            preds[(r, w)] = pp
            scores[(r, w)] = 100.0 * float(np.mean(yy == pp))
            lo, hi = ci95_acc(yy, pp, bidx)
            cis[(r, w)] = (100.0 * lo, 100.0 * hi)
            if r == "ACF-e2e":
                log(f"  NEW own ACF-e2e {w}: {scores[(r, w)]:.2f}% (95% CI {cis[(r, w)][0]:.1f}–{cis[(r, w)][1]:.1f}), mean gate g={np.nanmean(G_e2e[:, j]):.3f}")

    paired_rows: list[dict[str, Any]] = []
    for w in pts:
        for base_r in ("videomae", "cat_all"):
            d, lo, hi = paired_ci95_acc(y_all, preds[("ACF-e2e", w)], preds[(base_r, w)], bidx)
            paired_rows.append({
                "benchmark": "own_tables",
                "view": "ego",
                "point": w,
                "metric": "acc_pct",
                "method": "ACF-e2e",
                "baseline": base_r,
                "method_score": round(scores[("ACF-e2e", w)], 4),
                "baseline_score": round(scores[(base_r, w)], 4),
                "diff_pp": round(100.0 * d, 4),
                "ci95_lo_pp": round(100.0 * lo, 4),
                "ci95_hi_pp": round(100.0 * hi, 4),
            })

    # Per-table p50 breakdown
    per_table = {}
    for r in row_names:
        per_table[r] = {
            tab: round(100.0 * float(np.mean(y_all[D["strata"] == tab] == preds[(r, "p50")][D["strata"] == tab])), 2)
            for tab in SHARED_TABLES
        }

    with (OUT / "pred_own.csv").open("w", newline="", encoding="utf-8") as fh:
        wtr = csv.writer(fh)
        wtr.writerow(["video_id", "table", "y", "row", "point", "pred"])
        for r in row_names:
            for w in pts:
                for i, vid in enumerate(D["ids"]):
                    wtr.writerow([vid, D["strata"][i], int(y_all[i]) + 1, r, w, int(preds[(r, w)][i]) + 1])

    return {
        "g0": g0_cells,
        "g0_pass": g0_pass,
        "rows": row_names,
        "points": list(pts),
        "scores": {f"{r}|{w}": val for (r, w), val in scores.items()},
        "cis": {f"{r}|{w}": list(val) for (r, w), val in cis.items()},
        "gates": {
            f"ACF-stack|{w}": float(np.nanmean(G_acf[:, j])) for j, w in enumerate(pts)
        } | {
            f"ACF-e2e|{w}": float(np.nanmean(G_e2e[:, j])) for j, w in enumerate(pts)
        },
        "per_table_p50": per_table,
        "paired": paired_rows,
        "chosen_nn": chosen_nn,
    }


# ----------------------------------------------------------------------
# Benchmark 3: HABIT donut (Stage 22 / Stage 27b)
# ----------------------------------------------------------------------
def donut_block(e: dict[str, Any]) -> str:
    p = e["input_key"][1].split("/")
    return "/".join(p[-5:-2])


def load_donut() -> tuple[list[int], np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    gold_txt = git_show("claude/stage27-acf-donut:results/stage22_habit_supervisor/k_gold_S7414.csv")
    gold = {int(r["episode_index"]): int(r["k_from_robot_left"]) - 1 for r in csv.DictReader(io.StringIO(gold_txt))}
    blk = {
        e["episode_index"]: donut_block(e)
        for e in map(json.loads, DONUT_META.open(encoding="utf-8"))
        if e["sid"] == "S7414"
    }
    eps = sorted(gold)
    assert len(eps) == 277, len(eps)
    y = np.array([gold[e] for e in eps], dtype=int)
    g = np.array([blk[e] for e in eps])
    feats: dict[str, np.ndarray] = {}
    for v, vn in DONUT_VIEWS.items():
        zs = [np.load(DONUT_FEAT / f"{e:06d}_{vn}.npz") for e in eps]
        assert all(list(x["names"]) == DONUT_WIN for x in zs)
        feats[f"videomae_{v}"] = np.stack([x["videomae"] for x in zs]).astype(np.float32)
        feats[f"siglip_{v}"] = np.stack([x["siglip"] for x in zs]).astype(np.float32)
    return eps, y, g, feats


def run_donut(g0_only: bool = False) -> dict[str, Any]:
    log("=== Benchmark 3: HABIT donut (277 episodes, LOBO 5 blocks) ===")
    eps, y, g, feats = load_donut()
    K = 4
    singles = ["videomae_robot", "videomae_head", "siglip_robot", "siglip_head"]

    # Reference Stage 27b predictions from git
    s27b_txt = git_show("claude/stage27-acf-donut:results/stage27b_acf/pred_donut.csv")
    ref_27b_raw: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for r in csv.DictReader(io.StringIO(s27b_txt)):
        ref_27b_raw.setdefault((r["row"], r["point"]), []).append((int(r["y"]) - 1, int(r["pred"]) - 1))
    ref_27b = {
        k: 100.0 * bal_acc(np.array([x[0] for x in v]), np.array([x[1] for x in v]), K)
        for k, v in ref_27b_raw.items()
    }
    # Reference Stage 27 cat_robot
    s27_txt = git_show("claude/stage27-acf-donut:results/stage27_acf_donut/pred.csv")
    ref_cat_robot_raw: dict[str, list[tuple[int, int]]] = {}
    for r in csv.DictReader(io.StringIO(s27_txt)):
        if r["row"] == "cat_robot":
            ref_cat_robot_raw.setdefault(r["point"], []).append((int(r["k"]) - 1, int(r["pred"]) - 1))
    for pt, v in ref_cat_robot_raw.items():
        ref_27b[("cat_robot", pt)] = 100.0 * bal_acc(np.array([x[0] for x in v]), np.array([x[1] for x in v]), K)

    R: dict[str, np.ndarray] = {
        name: np.zeros((len(y), 3, K), dtype=np.float64)
        for name in singles + ["cat_robot", "cat_all", "late_all", "late_robot"]
    }
    for b in np.unique(g):
        tr, te = np.where(g != b)[0], np.where(g == b)[0]
        for j in range(3):
            tok = j + 1  # M_end-2s=1, M_end-1s=2, M_end=3
            for s in singles:
                R[s][te, j] = branch_logreg("donut", feats[s][:, tok].astype(np.float64), y, g, tr, te, K)[0]
            X_cat_robot = np.concatenate([feats["videomae_robot"][:, tok], feats["siglip_robot"][:, tok]], axis=1).astype(np.float64)
            R["cat_robot"][te, j] = branch_logreg("donut", X_cat_robot, y, g, tr, te, K)[0]
            X_cat_all = np.concatenate([feats[s][:, tok] for s in singles], axis=1).astype(np.float64)
            R["cat_all"][te, j] = branch_logreg("donut", X_cat_all, y, g, tr, te, K)[0]

    R["late_all"] = np.mean([R[s] for s in singles], axis=0)
    R["late_robot"] = 0.5 * (R["siglip_robot"] + R["videomae_robot"])

    g0_cells: list[dict[str, Any]] = []
    for r in ("videomae_robot", "videomae_head", "siglip_robot", "siglip_head", "cat_robot", "cat_all", "late_all"):
        for j, pt in enumerate(DONUT_POINTS):
            score = 100.0 * bal_acc(y, R[r][:, j].argmax(1), K)
            ref = ref_27b[(r, pt)]
            g0_cells.append({
                "benchmark": "habit_donut",
                "cell": f"donut {r} {pt}",
                "ref": ref,
                "new": score,
                "diff": score - ref,
            })
            if pt == "end-1s" or r in ("late_all", "videomae_robot", "siglip_robot"):
                log(f"  G0 donut {r:14s} {pt:6s}: new={score:.2f}% ref={ref:.2f}% diff={score - ref:+.3f} pp")

    g0_pass = all(abs(c["diff"]) <= 0.15 for c in g0_cells)
    log(f"HABIT donut G0: {len(g0_cells)} cells, max |diff|={max(abs(c['diff']) for c in g0_cells):.4f} pp -> {'PASS' if g0_pass else 'FAIL'}")
    if not g0_pass or g0_only:
        return {"g0": g0_cells, "g0_pass": g0_pass}

    bidx = boot_stratified(g, seed=0)
    row_order = singles + ["cat_robot", "cat_all", "late_all", "late_robot"]
    scores: dict[tuple[str, str], float] = {}
    cis: dict[tuple[str, str], tuple[float, float]] = {}

    for r in row_order:
        for j, pt in enumerate(DONUT_POINTS):
            pred = R[r][:, j].argmax(1)
            scores[(r, pt)] = 100.0 * bal_acc(y, pred, K)
            lo, hi = ci95_bal(y, pred, bidx, K)
            cis[(r, pt)] = (100.0 * lo, 100.0 * hi)
            if r == "late_robot":
                log(f"  NEW donut late_robot {pt:6s}: {scores[(r, pt)]:.2f}% (95% CI {cis[(r, pt)][0]:.1f}–{cis[(r, pt)][1]:.1f})")

    paired_rows: list[dict[str, Any]] = []
    for j, pt in enumerate(DONUT_POINTS):
        pred_new = R["late_robot"][:, j].argmax(1)
        for base_r in ("videomae_robot", "cat_robot", "cat_all"):
            pred_base = R[base_r][:, j].argmax(1)
            d, lo, hi = paired_ci95_bal(y, pred_new, pred_base, bidx, K)
            paired_rows.append({
                "benchmark": "habit_donut",
                "view": "robot",
                "point": pt,
                "metric": "bal_acc_pct",
                "method": "late_robot",
                "baseline": base_r,
                "method_score": round(scores[("late_robot", pt)], 4),
                "baseline_score": round(scores[(base_r, pt)], 4),
                "diff_pp": round(100.0 * d, 4),
                "ci95_lo_pp": round(100.0 * lo, 4),
                "ci95_hi_pp": round(100.0 * hi, 4),
            })

    with (OUT / "pred_donut.csv").open("w", newline="", encoding="utf-8") as fh:
        wtr = csv.writer(fh)
        wtr.writerow(["episode_index", "block", "k", "row", "point", "pred"])
        for r in row_order:
            for j, pt in enumerate(DONUT_POINTS):
                pred = R[r][:, j].argmax(1)
                for i, ep in enumerate(eps):
                    wtr.writerow([ep, g[i], int(y[i]) + 1, r, pt, int(pred[i]) + 1])

    return {
        "g0": g0_cells,
        "g0_pass": g0_pass,
        "rows": row_order,
        "points": list(DONUT_POINTS),
        "scores": {f"{r}|{pt}": val for (r, pt), val in scores.items()},
        "cis": {f"{r}|{pt}": list(val) for (r, pt), val in cis.items()},
        "paired": paired_rows,
    }


# ----------------------------------------------------------------------
# Selftest: verify causality, zero duration leakage, correct NLL
# ----------------------------------------------------------------------
def cmd_selftest() -> int:
    log("=== Stage 28 selftest ===")
    rng = np.random.default_rng(0)
    # 1. Causality: perturbing masked future token leaves output strictly unchanged
    torch.manual_seed(0)
    m = ACFNet(d_obj=16, d_mot=16, n_tokens=3, k=4)
    m.eval()
    xo = torch.randn(8, 3, 16)
    xm = torch.randn(8, 3, 16)
    mask = torch.tensor([[True, True, False]] * 8)
    xo2, xm2 = xo.clone(), xm.clone()
    xo2[:, 2] += 100.0
    xm2[:, 2] -= 100.0
    with torch.no_grad():
        p1 = m(xo, xm, mask, cur_tok=1)[0]
        p2 = m(xo2, xm2, mask, cur_tok=1)[0]
    dmax = float((p1 - p2).abs().max())
    assert dmax < 1e-6, f"Causality violated: {dmax}"
    log(f"  [PASS] ACFNet causality: max |Δp| = {dmax:.2e}")

    # 2. Correct NLL (no double-softmax): exact probability distribution yields ~0 loss when confident
    p_perfect = torch.tensor([[0.999, 0.0005, 0.0005], [0.0005, 0.999, 0.0005]])
    y_true = torch.tensor([0, 1])
    nll_correct = float(F.nll_loss(torch.log(p_perfect + 1e-12), y_true))
    nll_double_sm = float(F.cross_entropy(p_perfect, y_true))
    assert nll_correct < 0.01 and nll_double_sm > 0.5
    log(f"  [PASS] NLL check: correct F.nll_loss(log(p))={nll_correct:.4f} vs buggy double-softmax={nll_double_sm:.4f}")

    # 3. Synthetic overfit sanity check
    Xo_syn = rng.normal(size=(40, 3, 32)).astype(np.float32)
    Xm_syn = rng.normal(size=(40, 3, 32)).astype(np.float32)
    y_syn = np.tile(np.arange(4), 10)
    Xm_syn[np.arange(40), 1, :4] += np.eye(4)[y_syn] * 4.0
    idx = np.arange(40)
    p_syn, _ = acf_e2e_train_predict(Xo_syn, Xm_syn, y_syn, idx, idx, cur_tok=1, k=4, epochs=50, wd=1e-2, seed=0)
    acc_syn = float(np.mean(p_syn.argmax(1) == y_syn))
    assert acc_syn > 0.95, f"Synthetic fit failed: {acc_syn}"
    log(f"  [PASS] Synthetic ACF-e2e fit acc = {acc_syn:.3f}")
    log("SELFTEST PASS")
    return 0


# ----------------------------------------------------------------------
# Main runner: produce summary.md, paired_diffs.csv, config.json
# ----------------------------------------------------------------------
def write_outputs(lib: dict[str, Any], own: dict[str, Any], don: dict[str, Any], prereg_sha: str, runtime_min: float) -> None:
    all_g0 = lib["g0"] + own["g0"] + don["g0"]
    g0_pass = all(abs(c["diff"]) <= 0.15 for c in all_g0)
    max_g0_diff = max(abs(c["diff"]) for c in all_g0)

    paired_all = lib.get("paired", []) + own.get("paired", []) + don.get("paired", [])
    if paired_all:
        with (OUT / "paired_diffs.csv").open("w", newline="", encoding="utf-8") as fh:
            wtr = csv.DictWriter(fh, fieldnames=list(paired_all[0]))
            wtr.writeheader()
            wtr.writerows(paired_all)

    cfg = {
        "stage": "stage28_table_fill",
        "type": "exploratory_table_completion",
        "prereg_sha256": prereg_sha,
        "cpu_only": True,
        "threads": 4,
        "bootstrap_B": B,
        "bootstrap_seed": 0,
        "g0_pass": g0_pass,
        "g0_max_abs_diff_pp": max_g0_diff,
        "g0_cells": all_g0,
        "libero_nc": lib.get("nc"),
        "libero_scores": lib.get("scores"),
        "libero_cis": lib.get("cis"),
        "libero_gates": lib.get("gates"),
        "own_scores": own.get("scores"),
        "own_cis": own.get("cis"),
        "own_gates": own.get("gates"),
        "own_per_table_p50": own.get("per_table_p50"),
        "donut_scores": don.get("scores"),
        "donut_cis": don.get("cis"),
        "chosen_nn": {**(lib.get("chosen_nn") or {}), **(own.get("chosen_nn") or {})},
        "runtime_min": runtime_min,
    }
    (OUT / "config.json").write_text(json.dumps(cfg, indent=2, default=float) + "\n", encoding="utf-8")

    # Build summary.md
    md = [
        "# Stage 28: Exploratory Table Completion for PreludeVLA Table II (`tab:readers`)",
        "",
        f"- **Type:** Exploratory table completion (PREREG sha256 `{prereg_sha}`)",
        f"- **Compute:** CPU only, 4 threads, existing feature caches only, runtime {runtime_min:.2f} min",
        f"- **Bootstrap:** B = {B:,}, seed = 0, paired indices within each benchmark",
        f"- **G0 Gate ({len(all_g0)} reference cells across LIBERO-Goal, Own tables, HABIT donut; tol ≤ 0.15 pp):** "
        f"max |diff| = {max_g0_diff:.4f} pp → **{'PASS' if g0_pass else 'FAIL'}**",
    ]
    if not g0_pass:
        md.append("\n**G0 FAIL: downstream results are NOT interpreted.**\n")
        (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        return

    nc_ego = lib["nc"]["ego"]
    nc_tren = lib["nc"]["tren"]
    nc_flag_ego = "FLAG" if nc_ego["mean_acc"] >= 25.0 else "PASS (near 10% chance)"
    nc_flag_tren = "FLAG" if nc_tren["mean_acc"] >= 25.0 else "PASS (near 10% chance)"
    md += [
        f"- **NC Gate (LIBERO-Goal `ACF-stack` at p50, {N_PERM_LIBERO} outer-fold train-label permutations; chance 10.0%):** "
        f"ego = {nc_ego['mean_acc']:.2f}% ± {nc_ego['sd_acc']:.2f}% (rep0 {nc_ego['rep0_acc']:.1f}%) → **{nc_flag_ego}**; "
        f"tren/exo = {nc_tren['mean_acc']:.2f}% ± {nc_tren['sd_acc']:.2f}% (rep0 {nc_tren['rep0_acc']:.1f}%) → **{nc_flag_tren}**",
        "",
        "## 1. LIBERO-Goal (Stage 21A, 120 clips, LOSO 3 sessions, accuracy %, chance 10.0%)",
        "",
        "| Reader | Ego p25 | Ego p50 | Tren/Exo p25 | Tren/Exo p50 |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in lib["rows"]:
        def fmt_l(v: str, w: str) -> str:
            s = lib["scores"][f"{v}|{r}|{w}"]
            lo, hi = lib["cis"][f"{v}|{r}|{w}"]
            return f"{s:.1f} ({lo:.0f}–{hi:.0f})"
        md.append(f"| {r} | {fmt_l('ego', 'p25')} | {fmt_l('ego', 'p50')} | {fmt_l('tren', 'p25')} | {fmt_l('tren', 'p50')} |")

    md += [
        "",
        "Mean SigLIP gate weight `g` (1 − g on VideoMAE): "
        + ", ".join(f"{k.replace('|', ' ')}={v:.3f}" for k, v in lib["gates"].items()),
        "",
        "## 2. Own tables (Stage 19 / Stage 27b, 81 clips, LOPO, accuracy %, chance 44.4%)",
        "",
        "| Reader | p25 | p50 |",
        "|---|---:|---:|",
    ]
    for r in own["rows"]:
        def fmt_o(w: str) -> str:
            s = own["scores"][f"{r}|{w}"]
            lo, hi = own["cis"][f"{r}|{w}"]
            return f"{s:.1f} ({lo:.0f}–{hi:.0f})"
        md.append(f"| {r} | {fmt_o('p25')} | {fmt_o('p50')} |")

    md += [
        "",
        "Mean SigLIP gate weight `g` on Own tables: "
        + ", ".join(f"{k.replace('|', ' ')}={v:.3f}" for k, v in own["gates"].items()),
        "",
        "## 3. HABIT donut (Stage 22 / Stage 27b, 277 episodes, LOBO 5 blocks, balanced accuracy %, chance 25.0%)",
        "",
        "*(Wording: nhận ra bánh được chọn từ cử chỉ chỉ tay (gần xong), never đoán trước.)*",
        "",
        "| Reader | end-2s | end-1s | end |",
        "|---|---:|---:|---:|",
    ]
    for r in don["rows"]:
        def fmt_d(pt: str) -> str:
            s = don["scores"][f"{r}|{pt}"]
            lo, hi = don["cis"][f"{r}|{pt}"]
            return f"{s:.1f} ({lo:.0f}–{hi:.0f})"
        md.append(f"| {r} | {fmt_d('end-2s')} | {fmt_d('end-1s')} | {fmt_d('end')} |")

    md += [
        "",
        "## 4. Paired Bootstrap Differences (95% CI, B = 10,000, seed 0)",
        "",
        "| Benchmark | View | Point | Method | Baseline | Method % | Base % | Δ (pp) | 95% CI (pp) |",
        "|---|---|---|---|---|---:|---:|---:|---:|",
    ]
    for row in paired_all:
        md.append(
            f"| {row['benchmark']} | {row['view']} | {row['point']} | {row['method']} | {row['baseline']} | "
            f"{row['method_score']:.1f} | {row['baseline_score']:.1f} | {row['diff_pp']:+.1f} | "
            f"[{row['ci95_lo_pp']:+.1f}, {row['ci95_hi_pp']:+.1f}] |"
        )
    md.append("")
    (OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "g0", "run"])
    args = ap.parse_args()
    if LOG_PATH.exists():
        LOG_PATH.unlink()

    if args.cmd == "selftest":
        return cmd_selftest()

    prereg_path = OUT / "PREREG.md"
    prereg_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    (OUT / "prereg_hash.txt").write_text(f"{prereg_sha}  PREREG.md\n", encoding="utf-8")

    t0 = time.time()
    g0_only = args.cmd == "g0"
    lib = run_libero(g0_only=g0_only)
    own = run_own(g0_only=g0_only)
    don = run_donut(g0_only=g0_only)
    runtime_min = (time.time() - t0) / 60.0

    all_g0 = lib["g0"] + own["g0"] + don["g0"]
    g0_pass = all(abs(c["diff"]) <= 0.15 for c in all_g0)
    log(f"ALL G0 ({len(all_g0)} cells): max |diff|={max(abs(c['diff']) for c in all_g0):.4f} pp -> {'PASS' if g0_pass else 'FAIL'}")

    if not g0_only:
        write_outputs(lib, own, don, prereg_sha, runtime_min)
        log(f"Stage 28 complete in {runtime_min:.2f} min. Outputs written to {OUT}")
    return 0 if g0_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
