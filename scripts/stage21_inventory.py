#!/usr/bin/env python3
"""Stage 21 Step 0: LIBERO-Goal inventory.

  # LIBERO venv, cwd ~/lerobot, MUJOCO_GL=egl
  python scripts/stage21_inventory.py render   # task list, drawer / stove state in all init states, first frames of i = 0..29
  # analysis env, CPU
  python scripts/stage21_inventory.py scene    # SigLIP so400m first-frame features: pairwise cosine + 5-fold logreg over init states

First frame = the agent-view image the policy sees at step 0: after set_init_state and the 10 dummy settle steps of the
LeRobot LIBERO env, flipped 180 degrees as in LeRobot. Frames go to /media/dhqg/d3/vlia_outputs/stage21/first_frames/
(never committed). Tables go to results/stage21_libero_goal/.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/stage21_libero_goal"
FR = Path("/media/dhqg/d3/vlia_outputs/stage21/first_frames")
N_FRAMES = 30
SETTLE = 10


def render() -> int:
    from PIL import Image
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    b = benchmark.get_benchmark_dict()["libero_goal"]()
    FR.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    rows, tasks = [], []
    dummy = [0, 0, 0, 0, 0, 0, -1]
    for ti in range(b.n_tasks):
        t = b.get_task(ti)
        init = b.get_task_init_states(ti)
        tasks.append({"task": ti, "name": t.name, "language": t.language, "init_states_file": t.init_states_file,
                      "n_init": int(init.shape[0]), "bddl": t.bddl_file})
        env = OffScreenRenderEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file),
                                 camera_heights=256, camera_widths=256)
        env.seed(0)
        m = env.sim.model
        jn = {n: m.jnt_qposadr[m.joint_name2id(n)] for n in ("wooden_cabinet_1_top_level", "wooden_cabinet_1_middle_level",
                                                              "wooden_cabinet_1_bottom_level", "flat_stove_1_button")}
        cab, stove = env.env.get_object("wooden_cabinet_1"), env.env.get_object("flat_stove_1")
        for i in range(init.shape[0]):
            env.reset()
            obs = env.set_init_state(init[i])
            q = {k: float(env.sim.data.qpos[a]) for k, a in jn.items()}
            cq = [q["wooden_cabinet_1_top_level"], q["wooden_cabinet_1_middle_level"], q["wooden_cabinet_1_bottom_level"]]
            row = {"task": ti, "init_state": i, **{k: round(v, 5) for k, v in q.items()}}
            # LIBERO's own predicates (Close / TurnOff use these methods on the articulated objects)
            row["all_drawers_closed"] = int(all(cab.is_close(c) for c in cq)) if hasattr(cab, "is_close") else ""
            row["stove_off"] = int(stove.turn_off(q["flat_stove_1_button"])) if hasattr(stove, "turn_off") else ""
            if i < N_FRAMES:
                for _ in range(SETTLE):
                    obs, *_ = env.step(dummy)
                q2 = {k: float(env.sim.data.qpos[a]) for k, a in jn.items()}
                row.update({f"after_settle_{k}": round(v, 5) for k, v in q2.items()})
                Image.fromarray(obs["agentview_image"][::-1, ::-1]).save(FR / f"t{ti}_i{i:02d}.png")
            rows.append(row)
        env.close()
        print(f"task {ti} {t.name}: {init.shape[0]} init states", flush=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with (RES / "sim_init_states.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (RES / "sim_tasks.json").write_text(json.dumps(tasks, indent=1))
    return 0


def scene() -> int:
    import torch
    from PIL import Image
    sys.path.insert(0, "/media/dhqg/d3/vlia-sup/scripts")
    from run_stage15_supervised import LogReg  # torch L-BFGS multinomial logreg (no sklearn on this machine)
    from transformers import AutoModel, AutoProcessor

    torch.set_num_threads(4)
    name = "google/siglip-so400m-patch14-384"
    proc, model = AutoProcessor.from_pretrained(name), AutoModel.from_pretrained(name).eval()
    files = sorted(FR.glob("t*_i*.png"))
    y = np.array([int(f.stem.split("_")[0][1:]) for f in files])
    ii = np.array([int(f.stem.split("_")[1][1:]) for f in files])
    feats = []
    with torch.no_grad():
        for k in range(0, len(files), 16):
            ims = [Image.open(f).convert("RGB") for f in files[k:k + 16]]
            e = model.get_image_features(**proc(images=ims, return_tensors="pt"))
            e = e.pooler_output if hasattr(e, "pooler_output") else e
            feats.append(torch.nn.functional.normalize(e, dim=-1).numpy())
    X = np.concatenate(feats)
    np.savez(FR / "siglip_first_frames.npz", X=X, y=y, i=ii)
    mu = np.stack([X[y == t].mean(0) for t in range(10)])
    mu /= np.linalg.norm(mu, axis=1, keepdims=True)
    cos = mu @ mu.T
    within = [float(np.mean([X[a] @ X[b] for a in np.where(y == t)[0] for b in np.where(y == t)[0] if a < b])) for t in range(10)]
    # 5-fold CV over init states: fold = i % 5 (the same init index never in train and test)
    pred = np.zeros_like(y)
    for f in range(5):
        te, tr = ii % 5 == f, ii % 5 != f
        clf = LogReg(C=1.0, k=10).fit(X[tr], y[tr])
        pred[te] = clf.scores(X[te]).argmax(1)
    acc = float((pred == y).mean())
    rng = np.random.default_rng(0)
    boot = [float((pred[s] == y[s]).mean()) for s in (rng.integers(0, len(y), len(y)) for _ in range(10000))]
    off = cos[~np.eye(10, dtype=bool)]
    rows = [{"metric": "first_frame_task_accuracy_5fold", "value": round(acc, 4), "ci_lo": round(np.percentile(boot, 2.5), 4),
             "ci_hi": round(np.percentile(boot, 97.5), 4), "n": len(y), "chance": 0.1},
            {"metric": "between_task_cosine_of_means_min", "value": round(float(off.min()), 5)},
            {"metric": "between_task_cosine_of_means_max", "value": round(float(off.max()), 5)},
            {"metric": "within_task_pairwise_cosine_mean", "value": round(float(np.mean(within)), 5)}]
    with (RES / "sim_first_frame.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["metric", "value", "ci_lo", "ci_hi", "n", "chance"])
        w.writeheader()
        w.writerows(rows)
    np.savetxt(RES / "sim_first_frame_cosine.csv", cos, delimiter=",", fmt="%.5f")
    print(json.dumps(rows, indent=1))
    print("confusion (rows true):")
    print(np.array([[int(((y == a) & (pred == b)).sum()) for b in range(10)] for a in range(10)]))
    return 0


if __name__ == "__main__":
    raise SystemExit({"render": render, "scene": scene}[sys.argv[1]]())
