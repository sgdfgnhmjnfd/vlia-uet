"""Example frames for the Stage 23b report (illustration only, no numbers).

fig_partB_same_action.png : for each Part B action (A*_23b), the middle frame of one segment per dish
                             -> "same action, different intent".
fig_partA_first_frame.png : first grid frame (what S sees) of one video per dish, same person if possible.
fig_partA_timeline.png    : 8 of the 32 grid frames of one video, with the ground-truth action at each frame.
Frames are read from the HF copy of the Breakfast videos; small JPEG-quality PNGs, 320x240.
"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage23_breakfast as B  # noqa: E402
import stage23b_siglip as S  # noqa: E402

OUT = os.path.join(S.RES, "figures")


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(OUT, exist_ok=True)
    used = [r for r in csv.DictReader(open(f"{S.RES}/videos_used.csv")) if r["used"] == "1"]
    byvid = {r["vid"]: r for r in used}
    astar = json.load(open(f"{S.RES}/astar_23b.json"))

    def gt(v):
        r = byvid[v]
        T = min(int(r["n_video"]), int(r["n_gt"]))
        return B.read_gt(v)[:T], T

    def frame(v, i):
        return S.read_frames(byvid[v]["path"], [i])[i]

    # --- Part B: same action, different dish (prefer one person per action; first match in sorted order)
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(len(astar), max(c["K"] for c in astar), figsize=(3.2 * 4, 2.6 * len(astar)))
    for i, c in enumerate(astar):
        a = c["action"]
        for j in range(ax.shape[1]):
            ax[i, j].axis("off")
        for j, d in enumerate(c["dishes"]):
            cand = [v for v in sorted(byvid) if byvid[v]["dish"] == d]
            rng.shuffle(cand)
            for v in cand:
                lab, T = gt(v)
                seg = [(s, e) for l, s, e in B.segments(lab) if l == a and e - s >= S.FPS]
                if seg:
                    s, e = seg[0]
                    im = frame(v, (s + e) // 2)
                    ax[i, j].imshow(im)
                    ax[i, j].set_title(f"{a} -> {d}\n{byvid[v]['person']} {byvid[v]['cam']} t={(s+e)//2/S.FPS:.0f}s", fontsize=9)
                    break
    fig.suptitle("Same action, different intent (Part B actions; middle frame of one segment per dish)", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_partB_same_action.png", dpi=90)
    plt.close(fig)

    # --- Part A: first grid frame per dish, one person with many dishes
    dishes = sorted({r["dish"] for r in used})
    cnt = {}
    for r in used:
        cnt.setdefault(r["person"], set()).add(r["dish"])
    p = sorted(cnt, key=lambda q: (-len(cnt[q]), q))[0]
    fig, ax = plt.subplots(2, 5, figsize=(16, 5.6))
    for k, d in enumerate(dishes):
        a_ = ax.flat[k]; a_.axis("off")
        vs = [v for v in sorted(byvid) if byvid[v]["dish"] == d and byvid[v]["person"] == p] or \
             [v for v in sorted(byvid) if byvid[v]["dish"] == d]
        v = vs[0]
        lab, T = gt(v)
        g0 = int(S.grid_frames(T, 2)[0])
        a_.imshow(frame(v, g0))
        a_.set_title(f"{d}\n{byvid[v]['person']} {byvid[v]['cam']} frame {g0} ({lab[g0]})", fontsize=9)
    fig.suptitle(f"What S sees: first grid frame of each dish (person {p} where available)", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_partA_first_frame.png", dpi=90)
    plt.close(fig)

    # --- Part A timeline: one video, 8 of 32 grid frames
    v = [v for v in sorted(byvid) if byvid[v]["dish"] == "pancake" and byvid[v]["person"] == p]
    v = v[0] if v else [v for v in sorted(byvid) if byvid[v]["dish"] == "pancake"][0]
    lab, T = gt(v)
    g = S.grid_frames(T, 2)
    pick = g[np.linspace(0, len(g) - 1, 8).astype(int)]
    fr = S.read_frames(byvid[v]["path"], pick)
    fig, ax = plt.subplots(1, 8, figsize=(22, 2.9))
    for a_, i in zip(ax, pick):
        a_.imshow(fr[int(i)]); a_.axis("off")
        a_.set_title(f"{i/S.FPS:.0f}s ({100*i/T:.0f}%)\n{lab[int(i)]}", fontsize=9)
    fig.suptitle(f"{v}: 8 of the 32 grid frames (level 2) with ground-truth action", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_partA_timeline.png", dpi=90)
    plt.close(fig)
    print(os.listdir(OUT))


if __name__ == "__main__":
    main()
