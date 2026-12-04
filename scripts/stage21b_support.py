"""Stage 21A Part B supplement: goal-conditioned support-task execution (PREREG_SUPPORT.md v3).

  keys     (CPU)  build the locked list of unique new rollouts (t, i, token) + worker split -> rollout_keys.csv
  frames   (GPU)  S0 3.3: first frames of each support task at init 0, 5, 23 + start-state predicate checks
  run      (GPU)  run this worker's share of the new rollouts with VLIA 25k R* (empty sentence, token of S(ĝ))
  analyze  (CPU)  recog_rollout.csv, per_task.csv, paired.csv, summary_support.md

Reused results (no rollout): S-oracle = B1 T-oracle of u′, L-support = B1 L-oracle of u′, and S-person / S-scene
units with S(ĝ) = t = B1 T-oracle of u′. ĝ = G02 -> failure, no rollout. See PREREG_SUPPORT.md §5.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from stage21b_partb import (CANONICAL, GOAL_TO_TASK, MAX_STEPS, N_CLIPS, N_INIT, N_TASKS,  # noqa: E402
                            make_intention_select, record_resets, rename_map_sha, sha256_file)

SUP = ROOT / "results/stage21a_goal_recog/support"
OUT = Path("/media/dhqg/d3/vlia_outputs/stage21b_support")
B1_EP = Path("/media/dhqg/d3/vlia_outputs/stage21b_partb/episodes")
OOF = "/media/dhqg/d3/vlia-goal-recog/results/stage21a_goal_recog/oof_predictions.csv"
EMB = "/media/dhqg/d3/vlia_outputs/stage21/task_embeddings_goal.npz"
SHA = {
    "units_support": "882e2db6d015d5384c1ca5753e7410ad02b77b7a44dfc8a212bfd0b25b693335",
    "prereg_support": "44c60a43b20c2396a95a6349bfdeaa12ddc4bf8746f87a94b6b77b3a2759c8e0",
    "oof": "e8d3e61cc40b4f19e628a2b54f537598c5c178687f9f0e4c2995f48223c6ac1a",
    "embeddings": "c5209f9deba36d69c0c3803ccd4c1f455e8ff87a6d70230ef21024efbf9f8d74",
    "vlia": "add43d0a56bd2422999ec2da95c391577948a28637237aa9a65fe2f3916d35f9",
}
N_WORKERS = 2
B_BOOT, BOOT_SEED = 10_000, 0
CONDS = ("L-support", "S-oracle", "S-person", "S-scene")
READER = {"S-person": "p50", "S-scene": "S"}
KEY_COLS = ["rollout_key", "t_task_id", "init_index", "token_task_id", "seed", "u_prime", "worker",
            "n_units_S-person", "n_units_S-scene"]


# ----------------------------------------------------------------------------------------------------------
# locked inputs
# ----------------------------------------------------------------------------------------------------------

def check_locked() -> None:
    for name, p in (("units_support", SUP / "units_support.csv"), ("prereg_support", SUP / "PREREG_SUPPORT.md"),
                    ("oof", OOF), ("embeddings", EMB)):
        if sha256_file(p) != SHA[name]:
            raise SystemExit(f"REFUSE: {name} sha256 differs from the locked value ({p})")


def read_units_support() -> list[dict]:
    rows = list(csv.DictReader(open(SUP / "units_support.csv", newline="")))
    assert len(rows) == 240
    return [r for r in rows if r["S(g)"] != "ngoai_bo"]  # the 216 units of the design


def support_map() -> dict[str, str]:
    """g -> S(g), read back from units_support.csv (itself read from the labels CSV)."""
    m: dict[str, set] = {}
    for r in csv.DictReader(open(SUP / "units_support.csv", newline="")):
        m.setdefault(r["g"], set()).add(r["S(g)"])
    assert all(len(v) == 1 for v in m.values()) and len(m) == 10
    return {g: next(iter(v)) for g, v in m.items()}


def read_preds() -> dict[str, dict[str, str]]:
    out = {}
    for cond, window in READER.items():
        p = {}
        for r in csv.DictReader(open(OOF, newline="")):
            if (r["reader"], r["view"], r["split"], r["window"]) == ("cat", "tren", "LOSO", window):
                p[r["clip_id"]] = r["predicted_goal"]
        assert len(p) == N_CLIPS
        out[cond] = p
    return out


def new_key(t: int, i: int, tok: int) -> str:
    return f"moi:t{t}_e{i}_z{tok}"


def plan(units: list[dict], S: dict, preds: dict) -> dict[tuple[str, str], dict]:
    """(u, cond) -> {nguon, rollout_key, ghat, S_ghat, token_task_id}. Pure function of locked inputs."""
    out = {}
    for r in units:
        t, up = int(r["t_task_id"]), int(r["u_prime"])
        out[(r["u"], "L-support")] = {"nguon": "B1_L-oracle", "rollout_key": f"B1_L-oracle:u{up}", "ghat": "",
                                      "S_ghat": "", "token_task_id": ""}
        out[(r["u"], "S-oracle")] = {"nguon": "B1_T-oracle", "rollout_key": f"B1_T-oracle:u{up}", "ghat": "",
                                     "S_ghat": r["S(g)"], "token_task_id": t}
        for cond in ("S-person", "S-scene"):
            gh = preds[cond][r["clip_id"]]
            sg = S[gh]
            if sg == "ngoai_bo":
                d = {"nguon": "G02_that_bai", "rollout_key": "", "token_task_id": ""}
            elif sg == r["S(g)"]:
                d = {"nguon": "B1_T-oracle", "rollout_key": f"B1_T-oracle:u{up}", "token_task_id": t}
            else:
                tok = GOAL_TO_TASK[sg]
                d = {"nguon": "moi", "rollout_key": new_key(t, int(r["init_index"]), tok), "token_task_id": tok}
            out[(r["u"], cond)] = {**d, "ghat": gh, "S_ghat": sg}
    return out


def build_keys(units: list[dict], pl: dict) -> list[dict]:
    keys: dict[str, dict] = {}
    for r in units:
        for cond in ("S-person", "S-scene"):
            d = pl[(r["u"], cond)]
            if d["nguon"] != "moi":
                continue
            k = keys.setdefault(d["rollout_key"], {
                "rollout_key": d["rollout_key"], "t_task_id": int(r["t_task_id"]), "init_index": int(r["init_index"]),
                "token_task_id": d["token_task_id"], "seed": int(r["seed"]), "u_prime": int(r["u_prime"]),
                "n_units_S-person": 0, "n_units_S-scene": 0})
            assert (k["seed"], k["u_prime"]) == (int(r["seed"]), int(r["u_prime"])), "same (t, i) must share u′"
            k[f"n_units_{cond}"] += 1
    rows = sorted(keys.values(), key=lambda k: (k["t_task_id"], k["init_index"], k["token_task_id"]))
    for n, k in enumerate(rows):
        k["worker"] = n % N_WORKERS
    return rows


def cmd_keys(a) -> int:
    check_locked()
    units, S, preds = read_units_support(), support_map(), read_preds()
    rows = build_keys(units, plan(units, S, preds))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=KEY_COLS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    p = SUP / "rollout_keys.csv"
    p.write_text(buf.getvalue())
    print(f"{len(rows)} unique new rollouts; per worker {dict(Counter(k['worker'] for k in rows))}; "
          f"S-person keys {sum(k['n_units_S-person'] > 0 for k in rows)}, "
          f"S-scene keys {sum(k['n_units_S-scene'] > 0 for k in rows)}")
    print(f"rollout_keys.csv sha256 {sha256_file(p)}")
    assert all(k["token_task_id"] != k["t_task_id"] for k in rows)
    return 0


def read_keys() -> list[dict]:
    rows = list(csv.DictReader(open(SUP / "rollout_keys.csv", newline="")))
    for k in rows:
        for c in ("t_task_id", "init_index", "token_task_id", "seed", "u_prime", "worker"):
            k[c] = int(k[c])
    return rows


# ----------------------------------------------------------------------------------------------------------
# GPU: frames (S0 3.3) and rollouts
# ----------------------------------------------------------------------------------------------------------

def cmd_frames(a) -> int:
    """First frames of each support task at init 0, 5, 23 and start-state predicates. Errors logged, not fatal."""
    assert os.environ.get("MUJOCO_GL") == "egl"
    from PIL import Image
    from lerobot.envs.libero import LiberoEnv, _get_suite

    units = read_units_support()
    seed_of = {(int(r["t_task_id"]), int(r["init_index"])): int(r["seed"]) for r in units}
    tasks = sorted({int(r["t_task_id"]) for r in units})
    fdir = OUT / "frames"
    fdir.mkdir(parents=True, exist_ok=True)
    suite = _get_suite("libero_goal")
    lines = ["| t | task | init | seed | init predicates true | drawers closed (top/middle/bottom) | stove off | "
             "goal already true | image |", "|---:|---|---:|---:|---|---|---|---|---|"]
    errors = []
    for t in tasks:
        for i in (0, 5, 23):
            try:
                env = LiberoEnv(task_suite=suite, task_id=t, task_suite_name="libero_goal", episode_index=i,
                                observation_width=256, observation_height=256)
                assert env.init_state_id == i
                env.reset(seed=seed_of[(t, i)])
                dom = env._env.env
                init_ok = [bool(dom._eval_predicate(s)) for s in dom.parsed_problem["initial_state"]]
                closed = [bool(dom._eval_predicate(["close", f"wooden_cabinet_1_{x}_region"]))
                          for x in ("top", "middle", "bottom")]
                stove_off = bool(dom._eval_predicate(["turnoff", "flat_stove_1_cook_region"]))
                goal_now = bool(dom._check_success())
                raw = dom._get_observations()
                img = np.concatenate([raw["agentview_image"][::-1, ::-1], raw["robot0_eye_in_hand_image"][::-1, ::-1]],
                                     axis=1)
                name = f"t{t}_e{i}.png"
                Image.fromarray(img).save(fdir / name)
                env.close()
                lines.append(f"| {t} | {CANONICAL[t]} | {i} | {seed_of[(t, i)]} | {sum(init_ok)}/{len(init_ok)} | "
                             f"{'/'.join('yes' if c else 'NO' for c in closed)} | {'yes' if stove_off else 'NO'} | "
                             f"{'YES' if goal_now else 'no'} | `{name}` |")
                if not (all(init_ok) and all(closed) and stove_off and not goal_now):
                    errors.append(f"t{t} e{i}: start state differs from the original scene (see table)")
            except Exception as e:  # noqa: BLE001  (author: log and continue; B1 ran these env/init)
                errors.append(f"t{t} e{i}: {type(e).__name__}: {e}")
                lines.append(f"| {t} | {CANONICAL[t]} | {i} | – | ERROR | | | | |")
    txt = "\n".join(lines) + "\n\n" + ("Errors / differences:\n" + "\n".join(f"- {x}" for x in errors)
                                        if errors else "No errors; every frame matches the original scene.") + "\n"
    (SUP / "frames_s0_3_3.md").write_text(f"# S0 3.3 first frames (images outside git: `{fdir}`)\n\n" + txt)
    print(txt)
    return 0


def cmd_run(a, rest) -> int:
    import subprocess

    import torch

    check_locked()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise SystemExit(f"REFUSE: tracked files modified; commit first\n{dirty}")
    git_commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
    keys_sha = sha256_file(SUP / "rollout_keys.csv")
    jobs = [k for k in read_keys() if k["worker"] == a.worker]
    assert os.environ.get("VLIA_RECIPE") == "official" and os.environ.get("MUJOCO_GL") == "egl"

    sys.argv = [sys.argv[0], *rest]
    sys.path.insert(0, str(ROOT))
    import policies.smolvla.configuration_smolvla  # noqa: F401
    from lerobot.configs import parser
    from lerobot.configs.eval import EvalPipelineConfig
    from lerobot.envs.factory import make_env, make_env_pre_post_processors
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.scripts.lerobot_eval import rollout
    from lerobot.utils.random_utils import set_seed

    ep_dir = OUT / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    dev_log = OUT / "DEVIATIONS_SUPPORT_runner.md"

    @parser.wrap()
    def main(cfg: EvalPipelineConfig):
        ck = Path(cfg.policy.pretrained_path)
        cj = json.loads((ck / "config.json").read_text())
        assert cj.get("type") == "vlia_smolvla" and cj["empty_cameras"] == 0
        ck_sha = sha256_file(ck / "model.safetensors")
        assert ck_sha == SHA["vlia"], ck_sha
        assert cfg.env.task == "libero_goal"
        set_seed(cfg.seed)
        envs = make_env(cfg.env, n_envs=1, use_async_envs=False, trust_remote_code=cfg.trust_remote_code)
        task_envs = envs[next(iter(envs))]
        assert sorted(task_envs) == list(range(N_TASKS))
        assert [task_envs[t].envs[0].task_description for t in range(N_TASKS)] == CANONICAL
        reset_log: list[int] = []
        for t in range(N_TASKS):
            sub = task_envs[t].envs[0]
            assert len(sub._init_states) == N_INIT and sub._max_episode_steps == MAX_STEPS
            sub.reset = record_resets(sub, reset_log)
        from policies.smolvla.modeling_smolvla import VLIASmolVLAPolicy
        policy = VLIASmolVLAPolicy.from_pretrained(str(ck))
        policy.to(cfg.policy.device)
        emb = np.load(EMB)
        assert [str(x) for x in emb["tasks"]] == CANONICAL
        table = [torch.tensor(e, dtype=torch.float32) for e in emb["emb"]]
        current = {"z": None}
        policy.select_action = make_intention_select(policy.select_action, current, policy.config.device)
        policy.eval()
        pre, post = make_pre_post_processors(
            policy_cfg=cfg.policy, pretrained_path=str(ck),
            preprocessor_overrides={"device_processor": {"device": str(policy.config.device)},
                                    "rename_observations_processor": {"rename_map": cfg.rename_map}})
        env_pre, env_post = make_env_pre_post_processors(env_cfg=cfg.env, policy_cfg=cfg.policy)
        rmap_sha = rename_map_sha(cfg.rename_map)
        (OUT / f"run_meta_worker{a.worker}.json").write_text(json.dumps({
            "worker": a.worker, "n_jobs": len(jobs), "checkpoint": str(ck), "checkpoint_sha256": ck_sha,
            "rollout_keys_sha256": keys_sha, "git_commit": git_commit, "rename_map_sha256": rmap_sha,
            "max_steps": MAX_STEPS, "started": time.strftime("%F %T")}, indent=2))
        n_done, secs_all = 0, []
        for k in jobs:
            path = ep_dir / (k["rollout_key"].replace(":", "_") + ".json")
            if path.exists():
                continue
            att = path.with_suffix(".attempts")
            n_att = int(att.read_text()) if att.exists() else 0
            if n_att >= 2:
                rec = {"rollout_key": k["rollout_key"], "crashed": True, "success": None}
                tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(rec)); tmp.replace(path)
                with dev_log.open("a") as f:
                    f.write(f"- {time.strftime('%F %T')} {k['rollout_key']}: crashed twice, counted as failure\n")
                continue
            if n_att == 1:
                with dev_log.open("a") as f:
                    f.write(f"- {time.strftime('%F %T')} {k['rollout_key']}: replay after an unfinished attempt\n")
            att.write_text(str(n_att + 1))
            t, i, tok, seed = k["t_task_id"], k["init_index"], k["token_task_id"], k["seed"]
            current["z"] = table[tok]
            env = task_envs[t]
            sub = env.envs[0]
            sub.init_state_id = i
            sub.task_description = ""
            assert list(env.call("task_description")) == [""]
            reset_log.clear()
            set_seed(seed)
            t0 = time.time()
            with torch.no_grad():
                ret = rollout(env, policy, env_pre, env_post, pre, post, seeds=[seed])
            secs = time.time() - t0
            assert reset_log and reset_log[0] == i, f"episode started from init state {reset_log}"
            done = ret["done"][0].numpy()
            rec = {"rollout_key": k["rollout_key"], "task_id": t, "init_state_id": i, "token_task_id": tok,
                   "z_int_task": CANONICAL[tok], "instruction": "", "seed": seed, "u_prime": k["u_prime"],
                   "success": bool(ret["success"][0].any()),
                   "n_steps": int(np.argmax(done) + 1) if done.any() else int(len(done)), "seconds": secs,
                   "checkpoint_sha256": ck_sha, "embeddings_sha256": SHA["embeddings"],
                   "rollout_keys_sha256": keys_sha, "git_commit": git_commit, "max_steps": MAX_STEPS,
                   "rename_map_sha256": rmap_sha, "vlia_recipe": os.environ.get("VLIA_RECIPE"),
                   "mujoco_gl": os.environ.get("MUJOCO_GL"), "worker": a.worker, "crashed": False,
                   "reset_init_state_ids": list(reset_log)}
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec))
            tmp.replace(path)
            att.unlink(missing_ok=True)
            n_done += 1
            secs_all.append(secs)
            print(f"[w{a.worker} {n_done}/{len(jobs)}] {k['rollout_key']} success={rec['success']} {secs:.1f}s "
                  f"(mean {np.mean(secs_all):.1f}s/ep)", flush=True)
        for e in task_envs.values():
            e.close()

    main()
    return 0


# ----------------------------------------------------------------------------------------------------------
# analysis (CPU)
# ----------------------------------------------------------------------------------------------------------

def load_outcomes(pl: dict) -> dict[str, dict]:
    """rollout_key -> {success, crashed}. B1 keys from B1 episode JSON; new keys from OUT/episodes."""
    res = {}
    for d in pl.values():
        key = d["rollout_key"]
        if not key or key in res:
            continue
        if key.startswith("B1_"):
            cond_b1, u = key[3:].split(":u")
            f = next(B1_EP.glob(f"{cond_b1}_u{int(u):03d}_t*_e*.json"))
        else:
            f = OUT / "episodes" / (key.replace(":", "_") + ".json")
        j = json.load(open(f))
        res[key] = {"success": bool(j.get("success")) if not j.get("crashed") else False,
                    "crashed": bool(j.get("crashed"))}
    return res


def ci(draws: np.ndarray) -> list[float]:
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return [float(lo), float(hi)]


def fmt(p: float, c: list[float]) -> str:
    return f"{100 * p:.1f}% [{100 * c[0]:.1f}, {100 * c[1]:.1f}]"


def cmd_analyze(a) -> int:
    check_locked()
    units, S, preds = read_units_support(), support_map(), read_preds()
    pl = plan(units, S, preds)
    keys = {k["rollout_key"]: k for k in read_keys()}
    assert {d["rollout_key"] for d in pl.values() if d["nguon"] == "moi"} == set(keys)
    oc = load_outcomes(pl)

    rows = []
    for r in units:
        for cond in CONDS:
            d = pl[(r["u"], cond)]
            o = oc.get(d["rollout_key"], {"success": False, "crashed": False})
            rows.append({"u": r["u"], "clip_id": r["clip_id"], "g": r["g"], "S(g)": r["S(g)"],
                         "t_task_id": r["t_task_id"], "init_index": r["init_index"], "seed": r["seed"],
                         "u_prime": r["u_prime"], "condition": cond, "ghat": d["ghat"], "S_ghat": d["S_ghat"],
                         "token_task_id": d["token_task_id"], "nguon": d["nguon"], "rollout_key": d["rollout_key"],
                         "success": int(o["success"]), "crashed": int(o["crashed"])})
    cols = list(rows[0].keys())
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    (SUP / "recog_rollout.csv").write_text(buf.getvalue())

    Y = {(r["u"], r["condition"]): r["success"] for r in rows}
    src = {(r["u"], r["condition"]): r["nguon"] for r in rows}
    clips = sorted({r["clip_id"] for r in units})
    uc = {c: [r["u"] for r in units if r["clip_id"] == c] for c in clips}
    assert all(len(v) == 2 for v in uc.values())
    rng = np.random.default_rng(BOOT_SEED)

    def sub_clips(keep):
        return [c for c in clips if any(keep(r) for r in units if r["clip_id"] == c)]

    def boot(clip_list, val):
        """val: function(u) -> value or None (excluded). Clip-cluster bootstrap of the mean over units."""
        s = np.array([sum(v for v in (val(u) for u in uc[c]) if v is not None) for c in clip_list], float)
        n = np.array([sum(1 for v in (val(u) for u in uc[c]) if v is not None) for c in clip_list], float)
        idx = rng.integers(0, len(clip_list), size=(B_BOOT, len(clip_list)))
        with np.errstate(invalid="ignore", divide="ignore"):
            draws = s[idx].sum(1) / n[idx].sum(1)
        draws = draws[np.isfinite(draws)]
        return float(s.sum() / n.sum()), ci(draws), int(n.sum()), int(s.sum()) if np.all(s == s.round()) else None

    gmap = {r["u"]: r for r in units}
    scopes = {
        "chính (216, G01 gần đúng)": lambda u: True,
        "bỏ G01 (192) — phạm vi kết luận chính": lambda u: gmap[u]["g"] != "G01",
    }
    out = ["# summary_support: goal-conditioned support-task execution (Stage 21A Phần B, nhánh bổ sung)", ""]
    out += ["Tên thí nghiệm: **goal-conditioned support-task execution**. Robot luôn bắt đầu từ cảnh gốc LIBERO-Goal, "
            "không quan sát trạng thái người vừa tạo ra; `support_action` là nhãn mức mục tiêu từ bảng cố định. "
            "Không phải \"robot hỗ trợ người\" hay \"collaborative assistance\". G02 không có task hỗ trợ "
            "(ngoài mẫu số 216); G01 chỉ gần đúng (ngoài câu kết luận chính).", "",
            "Mọi số là **mô tả** (không có luật PASS/FAIL). CI 95%: bootstrap cụm theo clip "
            f"(B = {B_BOOT}, seed = {BOOT_SEED}; 108 clip / 216 đơn vị, 96 clip / 192 đơn vị khi bỏ G01).", ""]
    paired_rows = []
    for scope, keep in scopes.items():
        cl = sub_clips(lambda r: keep(r["u"]))
        out += [f"## Tỉ lệ thành công: {scope}", "", "| điều kiện | thành công | tỉ lệ [CI 95%] |", "|---|---:|---|"]
        for cond in CONDS:
            p, c, n, k = boot(cl, lambda u, cond=cond: Y[(u, cond)] if keep(u) else None)
            out.append(f"| {cond} | {k}/{n} | {fmt(p, c)} |")
        out += ["", "| hiệu cặp theo đơn vị | điểm [CI 95%] |", "|---|---|"]
        for aa, bb in (("S-person", "S-scene"), ("S-oracle", "S-person")):
            p, c, n, _ = boot(cl, lambda u, aa=aa, bb=bb: (Y[(u, aa)] - Y[(u, bb)]) if keep(u) else None)
            out.append(f"| {aa} − {bb} | {100 * p:+.1f} pp [{100 * c[0]:+.1f}, {100 * c[1]:+.1f}] |")
            paired_rows.append({"scope": scope, "contrast": f"{aa} - {bb}", "n_units": n, "point": p,
                                "ci95_lo": c[0], "ci95_hi": c[1]})
        out.append("")

    out += ["## ĝ = G02 (tính thất bại, không rollout, trong mẫu số)", "", "| điều kiện | /216 | /192 bỏ G01 |",
            "|---|---:|---:|"]
    for cond in ("S-person", "S-scene"):
        n216 = sum(src[(r["u"], cond)] == "G02_that_bai" for r in units)
        n192 = sum(src[(r["u"], cond)] == "G02_that_bai" for r in units if r["g"] != "G01")
        out.append(f"| {cond} | {n216} ({100 * n216 / 216:.1f}%) | {n192} ({100 * n192 / 192:.1f}%) |")
    out.append("")

    out += ["## Phụ: chỉ các đơn vị có ĝ ≠ G02", "", "| điều kiện | mẫu số | tỉ lệ [CI 95%] | S-oracle trên cùng đơn vị |",
            "|---|---:|---|---|"]
    for cond in ("S-person", "S-scene"):
        keep = lambda u, cond=cond: src[(u, cond)] != "G02_that_bai"  # noqa: E731
        cl = sub_clips(lambda r: keep(r["u"]))
        p, c, n, _ = boot(cl, lambda u: Y[(u, cond)] if keep(u) else None)
        po, co, _, _ = boot(cl, lambda u: Y[(u, "S-oracle")] if keep(u) else None)
        out.append(f"| {cond} | {n} | {fmt(p, c)} | {fmt(po, co)} |")
        p, c, n, _ = boot(cl, lambda u: (Y[(u, 'S-oracle')] - Y[(u, cond)]) if keep(u) else None)
        out.append(f"| S-oracle − {cond} (ĝ ≠ G02) | {n} | {100 * p:+.1f} pp [{100 * c[0]:+.1f}, {100 * c[1]:+.1f}] | |")
    out.append("")

    pt = []
    out += ["## Phụ: theo task hỗ trợ t (S-oracle và L-support lấy lại từ B1)", "",
            "| S(g) | t | câu | đơn vị | S-oracle | L-support |", "|---|---:|---|---:|---:|---:|"]
    for sg in sorted({r["S(g)"] for r in units}):
        us = [r["u"] for r in units if r["S(g)"] == sg]
        t = GOAL_TO_TASK[sg]
        so = sum(Y[(u, "S-oracle")] for u in us)
        ls = sum(Y[(u, "L-support")] for u in us)
        out.append(f"| {sg} | {t} | {CANONICAL[t]} | {len(us)} | {so}/{len(us)} | {ls}/{len(us)} |")
        pt.append({"S(g)": sg, "t_task_id": t, "sentence": CANONICAL[t], "n_units": len(us),
                   "S-oracle_success": so, "L-support_success": ls, "p_oracle": so / len(us)})
    out += ["", "S-oracle (VLIA) và L-support (baseline) là hai model khác nhau: so sánh chỉ để mô tả, "
            "không dùng để kết luận về nhận diện.", ""]
    p_or = {GOAL_TO_TASK[x["S(g)"]]: x["p_oracle"] for x in pt}

    out += ["## Phép xấp xỉ (mô hình, không phải kiểm định)", "",
            "Dự báo = Σ_u 1[S(ĝ_u) = S(g_u)] × p_oracle(t_u) / N, với p_oracle(t) = thành công S-oracle trên task t.",
            "", "| điều kiện | phạm vi | dự báo | thật |", "|---|---|---:|---:|"]
    for cond in ("S-person", "S-scene"):
        for scope, keep in scopes.items():
            us = [r for r in units if keep(r["u"])]
            pred = sum((src[(r["u"], cond)] == "B1_T-oracle") * p_or[int(r["t_task_id"])] for r in us) / len(us)
            real = sum(Y[(r["u"], cond)] for r in us) / len(us)
            out.append(f"| {cond} | {scope} | {100 * pred:.1f}% | {100 * real:.1f}% |")
    newk = [k for k in keys]
    nk_succ = sum(oc[k]["success"] for k in newk)
    nk_crash = sum(oc[k]["crashed"] for k in newk)
    nu = [(r["u"], c) for r in units for c in ("S-person", "S-scene") if src[(r["u"], c)] == "moi"]
    nu_succ = sum(Y[x] for x in nu)
    out += ["", "Giả định: (a) token chọn sai task → không hoàn thành task đúng; (b) chọn đúng task → thành công "
            "không phụ thuộc ĝ đúng hay không; (c) bỏ qua dao động GPU.",
            f"**Kiểm (a)** trên rollout mới (chọn sai task): {nk_succ}/{len(newk)} khóa duy nhất thành công "
            f"({100 * nk_succ / len(newk):.1f}%); theo đơn vị × điều kiện: {nu_succ}/{len(nu)} "
            f"({100 * nu_succ / len(nu):.1f}%). Crash (2 lần) tính thất bại: {nk_crash}.", ""]

    out += ["## Ghi chú bắt buộc (PREREG_SUPPORT §7)", "",
            "- S-oracle và L-support **lấy lại từ B1**, nên không phải lần đo độc lập với G1. Không cộng chúng "
            "thành bằng chứng mới cho G1.",
            "- Ánh xạ nhiều-một và việc dùng lại kết quả làm nhiều đơn vị support dùng chung cùng một kết quả "
            "(cùng t, i, token, hoặc cùng u′). Bootstrap vẫn theo cụm clip (clip của đơn vị support), nên không "
            "tính đến sự phụ thuộc giữa các clip dùng chung một kết quả.",
            "- Ở các đơn vị chọn đúng task, S-person = S-oracle theo cách dựng. Hiệu S-oracle − S-person vì thế chỉ "
            "đến từ các đơn vị chọn sai task hoặc ĝ = G02; giả định (b) đúng theo cách dựng.",
            "- Câu chuẩn của task = câu suy ra từ tên file bddl (trùng npz, là câu B1 đã dùng); trường `:language` "
            "trong bddl khác ở 5 task (xem DEVIATIONS_SUPPORT.md).", ""]
    src_tab = Counter((r["condition"], r["nguon"]) for r in rows)
    out += ["## Nguồn kết quả", "", "| điều kiện | " + " | ".join(["B1_T-oracle", "B1_L-oracle", "moi", "G02_that_bai"])
            + " |", "|---|---:|---:|---:|---:|"]
    for cond in CONDS:
        out.append(f"| {cond} | " + " | ".join(str(src_tab[(cond, s)]) for s in
                                                 ("B1_T-oracle", "B1_L-oracle", "moi", "G02_that_bai")) + " |")
    out.append(f"\nRollout mới: {len(newk)} khóa duy nhất; crash {nk_crash}.")
    (SUP / "summary_support.md").write_text("\n".join(out) + "\n")
    for name, data in (("per_task.csv", pt), ("paired.csv", paired_rows)):
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(data[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(data)
        (SUP / name).write_text(buf.getvalue())
    print("\n".join(out))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("keys")
    sp.add_parser("frames")
    r = sp.add_parser("run")
    r.add_argument("--worker", type=int, required=True, choices=range(N_WORKERS))
    sp.add_parser("analyze")
    a, rest = ap.parse_known_args()
    if a.cmd == "run":
        return cmd_run(a, rest)
    if rest:
        ap.error(f"unknown args {rest}")
    return {"keys": cmd_keys, "frames": cmd_frames, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
