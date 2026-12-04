#!/usr/bin/env python3
"""Stage 21A Part B: closed-loop LIBERO-Goal rollouts of the frozen R* 25k policies.

Binding protocol: results/stage21a_partB/PREREG_B_reviewed.md (locked, sha256 c30c23e3...89ee).

Subcommands
  units     build results/stage21a_partB/units.csv (240 units) + units_sha256.txt from Participant 1 labels_all.csv
  tokens    build e2e_person_tokens.json / e2e_scene_tokens.json from the frozen Stage 21A OOF file
            (the converter only ever sees clip_id and predicted_goal)
  dry-run   print instruction and token of every condition for a few units (no env, no model)
  run       rollouts (lerobot venv, cwd ~/lerobot); --stage B0 | B1 | B2
  reuse-b0  B1 start: copy the 20 B0 T-oracle episodes into the main episode folder only if every
            provenance/config field matches the current run; otherwise move B0 to an archive folder
  analyze   Gate G1 (B1) or Gate R3 (B2): 120-clip-cluster paired bootstrap, B = 10,000, seed 0
  selftest  synthetic checks of the pure functions (no GPU)

Rollouts (lab):
  cd ~/lerobot && VLIA_RECIPE=official MUJOCO_GL=egl HF_HUB_OFFLINE=1 PYTHONPATH=$SITEPKG:$REPO \
    ~/lerobot/.venv/bin/python $REPO/scripts/stage21b_partb.py run --stage B0 --out $OUT \
    --policy.path=$VLIA --env.type=libero --env.task=libero_goal --eval.n_episodes=1 --eval.batch_size=1 \
    --rename_map "$RENAME"
"""

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PARTB = ROOT / "results/stage21a_partB"
N_TASKS = 10
N_INIT = 50
UNITS_PER_TASK = 24
N_UNITS = 240
N_CLIPS = 120
SEED0 = 1000
MAX_STEPS = 300  # lerobot TASK_SUITE_MAX_STEPS["libero_goal"]
B_BOOT, BOOT_SEED = 10_000, 0
PROJ_AFTER, PROJ_LIMIT_H = 20, 8.0  # B1/B2: stop if the first 20 episodes project the run past 8 h
CI975, CI95 = (1.25, 98.75), (2.5, 97.5)
STOP_HOURS = 8.0  # stop rule S0
N_EPISODES_TOTAL = 6 * N_UNITS

# PREREG_B_reviewed.md §2.1 (triple-verified canonical order)
CANONICAL = [
    "open the middle drawer of the cabinet",
    "put the bowl on the stove",
    "put the wine bottle on top of the cabinet",
    "open the top drawer and put the bowl inside",
    "put the bowl on top of the cabinet",
    "push the plate to the front of the stove",
    "put the cream cheese in the bowl",
    "turn on the stove",
    "put the bowl on the plate",
    "put the wine bottle on the rack",
]
GOAL_TO_TASK = {"G01": 0, "G04": 1, "G08": 2, "G02": 3, "G05": 4, "G09": 5, "G06": 6, "G10": 7, "G03": 8, "G07": 9}

# PREREG_B_reviewed.md §2 frozen artifacts
SHA = {
    "vlia": "add43d0a56bd2422999ec2da95c391577948a28637237aa9a65fe2f3916d35f9",
    "baseline": "b279f008fdba51e0031bb92aad42bcbb6ddf6b88fbc83547883f7c83d28d8c85",
    "embeddings": "c5209f9deba36d69c0c3803ccd4c1f455e8ff87a6d70230ef21024efbf9f8d74",
    "oof": "e8d3e61cc40b4f19e628a2b54f537598c5c178687f9f0e4c2995f48223c6ac1a",
    "labels": "64f923cb4b95f508bb318af29ab2cb2e4675584abdf43a8b76792ad96beb8747",
    "prereg": "c30c23e38fb66c14a2c552fa4b6a77d8cd7698645fd4f15c3c8fc2889f3d89ee",
}
DEFAULTS = {
    "labels": "/home/dhqg/Downloads/full-20261202T053038Z-1-001/full/own_libero_goal_full_2026-12-01/own_libero_goal/labels_all.csv",
    "oof": "/media/dhqg/d3/vlia-goal-recog/results/stage21a_goal_recog/oof_predictions.csv",
    "embeddings": "/media/dhqg/d3/vlia_outputs/stage21/task_embeddings_goal.npz",
    "out": "/media/dhqg/d3/vlia_outputs/stage21b_partb",
}

# condition -> (checkpoint kind, stage)
CONDITIONS = {
    "L-oracle": ("baseline", "B1"),
    "T-oracle": ("vlia", "B1"),
    "T-wrong": ("vlia", "B1"),
    "E2E-person": ("vlia", "B2"),
    "E2E-scene": ("vlia", "B2"),
    "No-token": ("vlia", "B2"),
}
G1_CONDS = ("L-oracle", "T-oracle", "T-wrong")
R3_CONDS = ("E2E-person", "E2E-scene", "No-token")
# fields that must be identical between B0 and B1 for B0 reuse (PREREG §6.1)
REUSE_FIELDS = ("condition", "task_id", "init_state_id", "seed", "unit_index", "checkpoint_sha256",
                "embeddings_sha256", "units_sha256", "git_commit", "max_steps", "rename_map_sha256",
                "vlia_recipe", "mujoco_gl")
UNIT_COLS = ["unit_index", "task_id", "goal", "clip_id", "session", "order_idx", "init_state_id", "seed", "wrong_task_id"]


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def rename_map_sha(rename_map: dict) -> str:
    return sha256_text(json.dumps(rename_map, sort_keys=True, separators=(",", ":")))


def wrong_task(t: int) -> int:
    """T-wrong = (task_id + 1) mod 10 (PREREG §4.2); depends on the true task id only."""
    return (int(t) + 1) % N_TASKS


# ----------------------------------------------------------------------
# units.csv
# ----------------------------------------------------------------------

def build_units(label_rows: list[dict]) -> list[dict]:
    """240 units: per goal, 12 valid clips sorted by (session, int(order_idx)); clip rank r -> init states 2r, 2r+1."""
    by_goal: dict[str, list[dict]] = {}
    for r in label_rows:
        if str(r["valid"]).strip() != "1":
            continue
        by_goal.setdefault(r["goal"], []).append(r)
    assert sorted(by_goal) == sorted(GOAL_TO_TASK), sorted(by_goal)
    units = []
    for g, rows in by_goal.items():
        t = GOAL_TO_TASK[g]
        rows = sorted(rows, key=lambda r: (r["session"], int(r["order_idx"])))
        keys = [(r["session"], int(r["order_idx"])) for r in rows]
        assert len(rows) == 12 and len(set(keys)) == 12, (g, len(rows))
        for rank, r in enumerate(rows):
            for e in (2 * rank, 2 * rank + 1):
                u = t * UNITS_PER_TASK + e
                units.append({"unit_index": u, "task_id": t, "goal": g, "clip_id": r["clip_id"], "session": r["session"],
                              "order_idx": int(r["order_idx"]), "init_state_id": e, "seed": SEED0 + u,
                              "wrong_task_id": wrong_task(t)})
    units.sort(key=lambda x: x["unit_index"])
    validate_units(units)
    return units


def validate_units(units: list[dict]) -> None:
    assert len(units) == N_UNITS, len(units)
    assert [int(u["unit_index"]) for u in units] == list(range(N_UNITS))
    per_task = np.bincount([int(u["task_id"]) for u in units], minlength=N_TASKS)
    assert (per_task == UNITS_PER_TASK).all(), per_task
    clips: dict[str, list[dict]] = {}
    for u in units:
        clips.setdefault(u["clip_id"], []).append(u)
    assert len(clips) == N_CLIPS and all(len(v) == 2 for v in clips.values())
    for v in clips.values():
        assert len({int(x["task_id"]) for x in v}) == 1
        assert sorted(int(x["init_state_id"]) for x in v)[1] - sorted(int(x["init_state_id"]) for x in v)[0] == 1
    assert len({(int(u["task_id"]), int(u["init_state_id"])) for u in units}) == N_UNITS
    assert all(0 <= int(u["init_state_id"]) < UNITS_PER_TASK < N_INIT for u in units)
    assert len({int(u["seed"]) for u in units}) == N_UNITS
    for u in units:
        assert int(u["unit_index"]) == int(u["task_id"]) * UNITS_PER_TASK + int(u["init_state_id"])
        assert int(u["seed"]) == SEED0 + int(u["unit_index"])
        assert int(u["wrong_task_id"]) == wrong_task(int(u["task_id"])) != int(u["task_id"])
        assert GOAL_TO_TASK[u["goal"]] == int(u["task_id"])


def units_csv_text(units: list[dict]) -> str:
    lines = [",".join(UNIT_COLS)] + [",".join(str(u[c]) for c in UNIT_COLS) for u in units]
    return "\n".join(lines) + "\n"


def read_units(path) -> list[dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for c in ("unit_index", "task_id", "order_idx", "init_state_id", "seed", "wrong_task_id"):
            r[c] = int(r[c])
    validate_units(rows)
    return rows


def b0_units(units: list[dict]) -> list[dict]:
    """PREREG §6.1: the 20 units with init_state_id in {0, 1} across tasks 0..9."""
    sel = [u for u in units if u["init_state_id"] in (0, 1)]
    assert len(sel) == 20 and sorted({u["task_id"] for u in sel}) == list(range(N_TASKS))
    return sel


def cmd_units(a) -> int:
    assert sha256_file(a.labels) == SHA["labels"], "labels_all.csv sha256 mismatch"
    with open(a.labels, newline="", encoding="utf-8") as f:
        units = build_units(list(csv.DictReader(f)))
    text = units_csv_text(units)
    out = Path(a.units_out)
    out.write_text(text)
    (out.parent / "units_sha256.txt").write_text(f"{sha256_text(text)}  {out.name}\n")
    print(f"wrote {out} ({len(units)} units) sha256 {sha256_text(text)}")
    return 0


# ----------------------------------------------------------------------
# E2E tokens (leak-proof: only clip_id and predicted_goal reach the converter)
# ----------------------------------------------------------------------

def load_predictions(oof_path, window: str) -> dict[str, str]:
    """Frozen Stage 21A OOF rows of reader cat / view tren / split LOSO / given window -> {clip_id: predicted_goal}.
    Every other column (goal, correct, groups) is dropped here and never returned."""
    out = {}
    with open(oof_path, newline="") as f:
        for r in csv.DictReader(f):
            if (r["reader"], r["view"], r["split"], r["window"]) == ("cat", "tren", "LOSO", window):
                assert r["clip_id"] not in out, r["clip_id"]
                out[r["clip_id"]] = r["predicted_goal"]
    assert len(out) == N_CLIPS, (window, len(out))
    return out


def tokens_from_predictions(units: list[dict], pred: dict[str, str]) -> dict[str, str]:
    """unit_index -> LIBERO-Goal sentence of the predicted task. Input: units and {clip_id: predicted_goal} only."""
    return {str(u["unit_index"]): CANONICAL[GOAL_TO_TASK[pred[u["clip_id"]]]] for u in units}


def cmd_tokens(a) -> int:
    assert sha256_file(a.oof) == SHA["oof"], "oof_predictions.csv sha256 mismatch"
    units = read_units(a.units)
    emb = np.load(a.embeddings)
    assert [str(x) for x in emb["tasks"]] == CANONICAL
    for name, window in (("e2e_person_tokens.json", "p50"), ("e2e_scene_tokens.json", "S")):
        tok = tokens_from_predictions(units, load_predictions(a.oof, window))
        assert set(tok.values()) <= set(CANONICAL) and len(tok) == N_UNITS
        doc = {"condition": "E2E-person" if window == "p50" else "E2E-scene",
               "reader": "cat/tren/LOSO", "window": window, "oof_sha256": SHA["oof"],
               "units_sha256": sha256_file(a.units), "embeddings_sha256": sha256_file(a.embeddings),
               "goal_to_task": GOAL_TO_TASK, "tokens": tok}
        Path(a.tokens_dir, name).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
        acc = np.mean([tok[str(u["unit_index"])] == CANONICAL[u["task_id"]] for u in units])
        print(f"wrote {name}: unit-level token accuracy {acc:.3f}")
    return 0


# ----------------------------------------------------------------------
# condition inputs
# ----------------------------------------------------------------------

def unit_inputs(cond: str, u: dict, tokens: dict | None) -> tuple[str, str | None]:
    """(text instruction, intention sentence or None) for condition cond on unit u. None = token omitted."""
    t = u["task_id"]
    if cond == "L-oracle":
        return CANONICAL[t], None
    if cond == "T-oracle":
        return "", CANONICAL[t]
    if cond == "T-wrong":
        assert u["wrong_task_id"] == wrong_task(t)
        return "", CANONICAL[u["wrong_task_id"]]
    if cond in ("E2E-person", "E2E-scene"):
        return "", tokens[cond][str(u["unit_index"])]
    if cond == "No-token":
        return "", None
    raise KeyError(cond)


def make_intention_select(inner_select, current: dict, device):
    """Wrap policy.select_action: inject current['z'] as batch['intention'], or omit the key when it is None
    (No-token: the token is removed from the prefix, never replaced by a zero vector)."""
    def select(batch, *a, **kw):
        batch = dict(batch)
        z = current["z"]
        if z is None:
            batch.pop("intention", None)
        else:
            batch["intention"] = z.to(device)[None, :]
        return inner_select(batch, *a, **kw)
    return select


def record_resets(sub, log: list):
    """Wrap a LiberoEnv.reset: append the init_state_id each reset uses (the episode's start state is log[0])."""
    inner = sub.reset

    def reset(*a, **kw):
        log.append(int(sub.init_state_id))
        return inner(*a, **kw)
    return reset


def episode_name(cond: str, u: dict) -> str:
    return f"{cond}_u{u['unit_index']:03d}_t{u['task_id']}_e{u['init_state_id']}.json"


def write_state(out: Path, stage: str, kind: str, git_commit: str, n_done: int, n_left: int,
                secs_all: list) -> float:
    """Write out/STATE.md after each episode; return the projected hours for this run (done + left)."""
    mean = float(np.mean(secs_all)) if secs_all else 0.0
    proj_h = mean * (n_done + n_left) / 3600
    counts = {}
    for p in (out / "episodes").glob("*.json"):
        c = p.name.split("_u")[0]
        counts[c] = counts.get(c, 0) + 1
    lines = [f"# Stage 21A Part B runner state", "",
             f"- updated: {time.strftime('%F %T')}", f"- stage: {stage} ({kind} checkpoint)",
             f"- git_commit: {git_commit}", f"- this run: {n_done} done, {n_left} left",
             f"- mean {mean:.1f} s/episode; projected run {proj_h:.2f} h; remaining {mean * n_left / 3600:.2f} h",
             f"- episodes on disk: " + ", ".join(f"{c} {n}" for c, n in sorted(counts.items())),
             f"- resume: bash scripts/run_stage21b_partb.sh {stage} (finished episodes are skipped)"]
    tmp = out / "STATE.md.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(out / "STATE.md")
    return proj_h


def git_commit_clean(root: Path = ROOT) -> str:
    dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise SystemExit(f"REFUSE: tracked files modified in {root}; commit first (provenance)\n{dirty}")
    return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()


def jobs_for_stage(stage: str, units: list[dict], kind: str, skip=()) -> list[tuple[str, dict]]:
    """Unit-major, condition-interleaved order so a partial run stays paired. skip: conditions deferred by the author."""
    if stage == "B0":
        conds, us = ("T-oracle",), b0_units(units)
    else:
        conds, us = (G1_CONDS if stage == "B1" else R3_CONDS), units
    conds = tuple(c for c in conds if CONDITIONS[c][0] == kind and c not in skip)
    return [(c, u) for u in us for c in conds]


def check_prereg() -> None:
    p = PARTB / "PREREG_B_reviewed.md"
    if sha256_file(p) != SHA["prereg"]:
        raise SystemExit("REFUSE: PREREG_B_reviewed.md does not match the locked sha256")


# ----------------------------------------------------------------------
# rollouts (lerobot venv)
# ----------------------------------------------------------------------

def run(a, rest) -> int:
    import torch

    check_prereg()
    git_commit = git_commit_clean()
    units_path = PARTB / "units.csv"
    units = read_units(units_path)
    units_sha = sha256_file(units_path)
    assert (PARTB / "units_sha256.txt").read_text().split()[0] == units_sha, "units.csv differs from units_sha256.txt"
    emb_sha = sha256_file(a.embeddings)
    assert emb_sha == SHA["embeddings"], "task embeddings sha256 mismatch"
    assert os.environ.get("VLIA_RECIPE") == "official", "export VLIA_RECIPE=official"
    assert os.environ.get("MUJOCO_GL") == "egl", "export MUJOCO_GL=egl"

    sys.argv = [sys.argv[0], *rest]
    sys.path.insert(0, str(ROOT))
    import policies.smolvla.configuration_smolvla  # noqa: F401  (registers vlia_smolvla)
    from lerobot.configs import parser
    from lerobot.configs.eval import EvalPipelineConfig
    from lerobot.envs.factory import make_env, make_env_pre_post_processors
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from lerobot.scripts.lerobot_eval import rollout
    from lerobot.utils.random_utils import set_seed

    out = Path(a.out)
    ep_dir = out / ("b0/episodes" if a.stage == "B0" else "episodes")
    ep_dir.mkdir(parents=True, exist_ok=True)
    dev_log = out / "DEVIATIONS_B.md"

    @parser.wrap()
    def main(cfg: EvalPipelineConfig):
        ck = Path(cfg.policy.pretrained_path)
        cj = json.loads((ck / "config.json").read_text())
        kind = "vlia" if cj.get("type") == "vlia_smolvla" else "baseline"
        assert cj["empty_cameras"] == 0, "R* checkpoints have empty_cameras = 0"
        assert cj["output_features"]["action"]["shape"] == [7]
        assert cj["input_features"]["observation.state"]["shape"] == [8]
        ck_sha = sha256_file(ck / "model.safetensors")
        assert ck_sha == SHA[kind], f"{kind} checkpoint sha256 mismatch: {ck_sha}"
        assert cfg.env.task == "libero_goal", cfg.env.task
        rmap_sha = rename_map_sha(cfg.rename_map)
        jobs = jobs_for_stage(a.stage, units, kind, a.skip_cond)
        if not jobs:
            raise SystemExit(f"no {a.stage} condition uses a {kind} checkpoint")
        tokens = None
        if any(c in ("E2E-person", "E2E-scene") for c, _ in jobs):
            tokens = {}
            for c, f in (("E2E-person", "e2e_person_tokens.json"), ("E2E-scene", "e2e_scene_tokens.json")):
                d = json.loads((PARTB / f).read_text())
                assert d["units_sha256"] == units_sha and d["oof_sha256"] == SHA["oof"]
                tokens[c] = d["tokens"]

        set_seed(cfg.seed)
        envs = make_env(cfg.env, n_envs=1, use_async_envs=False, trust_remote_code=cfg.trust_remote_code)
        task_envs = envs[next(iter(envs))]
        assert sorted(task_envs) == list(range(N_TASKS))
        original = [task_envs[t].envs[0].task_description for t in range(N_TASKS)]
        assert original == CANONICAL, original
        reset_log: list[int] = []
        for t in range(N_TASKS):
            sub = task_envs[t].envs[0]
            assert len(sub._init_states) == N_INIT and sub._max_episode_steps == MAX_STEPS
            sub.reset = record_resets(sub, reset_log)
        if kind == "vlia":
            from policies.smolvla.modeling_smolvla import VLIASmolVLAPolicy
            policy = VLIASmolVLAPolicy.from_pretrained(str(ck))
            policy.to(cfg.policy.device)
            emb = np.load(a.embeddings)
            assert [str(x) for x in emb["tasks"]] == CANONICAL
            table = {str(s): torch.tensor(e, dtype=torch.float32) for s, e in zip(emb["tasks"], emb["emb"])}
            current = {"z": None}
            policy.select_action = make_intention_select(policy.select_action, current, policy.config.device)
        else:
            policy = make_policy(cfg=cfg.policy, env_cfg=cfg.env, rename_map=cfg.rename_map)
        policy.eval()
        pre, post = make_pre_post_processors(
            policy_cfg=cfg.policy, pretrained_path=str(ck),
            preprocessor_overrides={"device_processor": {"device": str(policy.config.device)},
                                    "rename_observations_processor": {"rename_map": cfg.rename_map}})
        env_pre, env_post = make_env_pre_post_processors(env_cfg=cfg.env, policy_cfg=cfg.policy)
        meta = {"stage": a.stage, "kind": kind, "checkpoint": str(ck), "checkpoint_sha256": ck_sha,
                "embeddings_sha256": emb_sha, "units_sha256": units_sha, "git_commit": git_commit,
                "prereg_sha256": SHA["prereg"], "rename_map": cfg.rename_map, "rename_map_sha256": rmap_sha,
                "max_steps": MAX_STEPS, "started": time.strftime("%F %T")}
        (out / f"run_meta_{a.stage}_{kind}.json").write_text(json.dumps(meta, indent=2))

        t_start, n_done, secs_all = time.time(), 0, []
        for cond, u in jobs:
            path = ep_dir / episode_name(cond, u)
            if path.exists():
                continue
            att = path.with_suffix(".attempts")
            n_att = int(att.read_text()) if att.exists() else 0
            if n_att >= 2:  # second crash: unit marked crashed (PREREG §5.3)
                rec = {"unit_index": u["unit_index"], "condition": cond, "crashed": True, "success": None}
                tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(rec)); tmp.replace(path)
                with dev_log.open("a") as f:
                    f.write(f"- {time.strftime('%F %T')} {cond} u{u['unit_index']}: crashed twice, marked crashed\n")
                continue
            if n_att == 1:
                if a.stage == "B0":
                    raise SystemExit(f"STOP S1: {cond} u{u['unit_index']} crashed during B0; report to the author")
                with dev_log.open("a") as f:
                    f.write(f"- {time.strftime('%F %T')} {cond} u{u['unit_index']}: deterministic replay after crash\n")
            att.write_text(str(n_att + 1))
            instr, ztext = unit_inputs(cond, u, tokens)
            if kind == "vlia":
                current["z"] = None if ztext is None else table[ztext]
            t = u["task_id"]
            env = task_envs[t]
            sub = env.envs[0]
            sub.init_state_id = u["init_state_id"]
            sub.task_description = instr
            assert list(env.call("task_description")) == [instr]
            seed = u["seed"]
            reset_log.clear()
            set_seed(seed)
            t0 = time.time()
            with torch.no_grad():
                ret = rollout(env, policy, env_pre, env_post, pre, post, seeds=[seed])
            secs = time.time() - t0
            assert reset_log and reset_log[0] == u["init_state_id"], f"episode started from init state {reset_log}"
            done = ret["done"][0].numpy()
            rec = {"unit_index": u["unit_index"], "condition": cond, "task_id": t, "init_state_id": u["init_state_id"],
                   "seed": seed, "clip_id": u["clip_id"], "instruction": instr, "z_int_task": ztext,
                   "use_intention_token_step": bool(kind == "vlia" and ztext is not None),
                   "success": bool(ret["success"][0].any()),
                   "n_steps": int(np.argmax(done) + 1) if done.any() else int(len(done)), "seconds": secs,
                   "checkpoint_sha256": ck_sha, "embeddings_sha256": emb_sha, "units_sha256": units_sha,
                   "git_commit": git_commit, "max_steps": MAX_STEPS, "rename_map_sha256": rmap_sha,
                   "vlia_recipe": os.environ.get("VLIA_RECIPE"), "mujoco_gl": os.environ.get("MUJOCO_GL"),
                   "stage": a.stage, "crashed": False, "reset_init_state_ids": list(reset_log)}
            if "action" in ret:
                rec["first_actions"] = np.round(ret["action"][0, :3].float().numpy(), 6).tolist()
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec))
            tmp.replace(path)
            att.unlink(missing_ok=True)
            n_done += 1
            secs_all.append(secs)
            print(f"[{n_done}/{len(jobs)}] {cond} u{u['unit_index']} t{t} e{u['init_state_id']} "
                  f"success={rec['success']} {secs:.1f}s (mean {np.mean(secs_all):.1f}s/ep)", flush=True)
            proj_h = write_state(out, a.stage, kind, git_commit, n_done, sum(1 for c, v in jobs
                                 if not (ep_dir / episode_name(c, v)).exists()), secs_all)
            if a.stage != "B0" and n_done == PROJ_AFTER and proj_h > PROJ_LIMIT_H:
                with dev_log.open("a") as f:
                    f.write(f"- {time.strftime('%F %T')} STOP: {a.stage} {kind} projection {proj_h:.2f} h "
                            f"> {PROJ_LIMIT_H} h after {PROJ_AFTER} episodes\n")
                raise SystemExit(f"STOP: projected {proj_h:.2f} h > {PROJ_LIMIT_H} h; report to the author")
        wall = time.time() - t_start
        for e in task_envs.values():
            e.close()
        if a.stage == "B0":
            recs = [json.loads(p.read_text()) for p in sorted(ep_dir.glob("*.json"))]
            write_b0_timing(out, recs, wall)

    main()
    return 0


def b0_projection(seconds: list[float]) -> dict:
    m = float(np.mean(seconds))
    hours = N_EPISODES_TOTAL * m / 3600
    return {"n": len(seconds), "mean_s_per_episode": m, "median_s": float(np.median(seconds)),
            "projected_hours_1440": hours, "projected_hours_B1_720": 720 * m / 3600,
            "stop_rule_S0_hours": STOP_HOURS, "S0_stop": bool(hours > STOP_HOURS)}


def write_b0_timing(out: Path, recs: list[dict], wall: float) -> dict:
    assert len(recs) == 20, len(recs)
    proj = b0_projection([r["seconds"] for r in recs])
    proj["wall_seconds_incl_overhead"] = wall
    proj["successes"] = int(sum(bool(r["success"]) for r in recs))
    (out / "b0" / "b0_timing.json").write_text(json.dumps(proj, indent=2))
    print(json.dumps(proj, indent=2))
    return proj


# ----------------------------------------------------------------------
# B0 -> B1 reuse
# ----------------------------------------------------------------------

def reuse_check(b0_recs: list[dict], expected: dict, units: list[dict]) -> list[str]:
    """Mismatches between the 20 B0 episodes and the current B1 provenance (empty list = reusable)."""
    bad = []
    want = {u["unit_index"]: u for u in b0_units(units)}
    ids = [r.get("unit_index") for r in b0_recs]
    if len(ids) != len(want) or set(ids) != set(want):
        return ["B0 unit set differs from the 20 pre-fixed units"]
    for r in b0_recs:
        u = want[r["unit_index"]]
        exp = dict(expected, condition="T-oracle", task_id=u["task_id"], init_state_id=u["init_state_id"],
                   seed=u["seed"], unit_index=u["unit_index"])
        for f in REUSE_FIELDS:
            if r.get(f) != exp[f]:
                bad.append(f"u{r['unit_index']} {f}: B0={r.get(f)!r} now={exp[f]!r}")
        if r.get("crashed"):
            bad.append(f"u{r['unit_index']} crashed in B0")
    return bad


def cmd_reuse_b0(a) -> int:
    out = Path(a.out)
    units = read_units(PARTB / "units.csv")
    recs = [json.loads(p.read_text()) for p in sorted((out / "b0/episodes").glob("*.json"))]
    expected = {"checkpoint_sha256": SHA["vlia"], "embeddings_sha256": sha256_file(a.embeddings),
                "units_sha256": sha256_file(PARTB / "units.csv"), "git_commit": git_commit_clean(),
                "max_steps": MAX_STEPS, "rename_map_sha256": rename_map_sha(json.loads(a.rename_map)),
                "vlia_recipe": "official", "mujoco_gl": "egl"}
    bad = reuse_check(recs, expected, units)
    if bad:
        arch = out / f"b0_archive_{time.strftime('%Y%m%d_%H%M%S')}"
        shutil.move(str(out / "b0"), str(arch))
        print(f"B0 NOT reused ({len(bad)} mismatches); moved to {arch}:\n" + "\n".join(bad[:20]))
        return 1
    dst = out / "episodes"
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted((out / "b0/episodes").glob("*.json")):
        if not (dst / p.name).exists():
            shutil.copy2(p, dst / p.name)
    print(f"B0 reused: {len(recs)} T-oracle episodes copied to {dst}")
    return 0


# ----------------------------------------------------------------------
# statistics (PREREG §5.2)
# ----------------------------------------------------------------------

def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided exact McNemar p on paired 0/1 vectors (unit level; secondary only)."""
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def cluster_index(units: list[dict]) -> np.ndarray:
    """(120, 2) unit indices: clips ordered lexicographically by clip_id, units by init_state_id."""
    by: dict[str, list[dict]] = {}
    for u in units:
        by.setdefault(u["clip_id"], []).append(u)
    return np.array([[x["unit_index"] for x in sorted(by[c], key=lambda x: x["init_state_id"])] for c in sorted(by)])


def boot_idx() -> np.ndarray:
    return np.random.default_rng(BOOT_SEED).integers(0, N_CLIPS, size=(B_BOOT, N_CLIPS))


def cluster_scores(y: np.ndarray, cidx: np.ndarray) -> np.ndarray:
    """s[c] = mean of the 2 outcomes of clip c (y indexed by unit_index)."""
    return y[cidx].mean(axis=1)


def cluster_contrast(sa: np.ndarray, sb: np.ndarray, idx: np.ndarray, wb: float = 1.0) -> dict:
    d = sa - wb * sb
    draws = d[idx].mean(axis=1)
    lo975, hi975 = np.percentile(draws, CI975)
    lo95, hi95 = np.percentile(draws, CI95)
    return {"point": float(d.mean()), "ci975": [float(lo975), float(hi975)], "ci95": [float(lo95), float(hi95)]}


def margin_rule(c: dict, margin: float) -> bool:
    return bool(c["point"] >= margin - 1e-12 and c["ci975"][0] > 0)


def outcomes(recs: list[dict], conds, itt: bool) -> tuple[dict, list[int]]:
    """{cond: y[240]} and the list of excluded units (complete case) or ITT (crash = failure)."""
    by = {(r["condition"], r["unit_index"]): r for r in recs}
    missing = [(c, u) for c in conds for u in range(N_UNITS) if (c, u) not in by]
    if missing:
        raise SystemExit(f"missing {len(missing)} episodes, e.g. {missing[:5]}")
    crashed = sorted({u for c in conds for u in range(N_UNITS) if by[(c, u)].get("crashed")})
    y = {c: np.array([float(bool(by[(c, u)]["success"])) if not by[(c, u)].get("crashed") else 0.0
                      for u in range(N_UNITS)]) for c in conds}
    return y, ([] if itt else crashed)


def gate_g1(y: dict, cidx: np.ndarray, idx: np.ndarray) -> dict:
    s = {c: cluster_scores(y[c], cidx) for c in G1_CONDS}
    rate = {c: float(y[c].mean()) for c in G1_CONDS}
    g1a = cluster_contrast(s["T-oracle"], s["L-oracle"], idx, wb=0.5)
    g1b = cluster_contrast(s["T-oracle"], s["T-wrong"], idx)
    g1a_pass = bool(rate["T-oracle"] >= 0.5 * rate["L-oracle"])
    g1b_pass = margin_rule(g1b, 0.20)
    return {"rates": rate,
            "G1a": {"rule": "point estimate rate(T-oracle) >= 0.5 * rate(L-oracle); CI diagnostic only",
                    "delta_G1a": g1a, "pass": g1a_pass},
            "G1b": {"rule": "T-oracle - T-wrong >= 0.20 AND 97.5% 120-clip-cluster CI lower bound > 0",
                    **g1b, "mcnemar_p_unit_level_secondary": mcnemar_exact(y["T-oracle"], y["T-wrong"]),
                    "pass": g1b_pass},
            "G1_pass": bool(g1a_pass and g1b_pass)}


def gate_r3(y: dict, cidx: np.ndarray, idx: np.ndarray) -> dict:
    conds = tuple(c for c in R3_CONDS + G1_CONDS if c in y)  # No-token may be deferred (DEVIATIONS_B.md)
    s = {c: cluster_scores(y[c], cidx) for c in conds}
    r3a = cluster_contrast(s["E2E-person"], s["E2E-scene"], idx)
    r3b = cluster_contrast(s["E2E-person"], s["T-wrong"], idx)
    desc = {f"{a} - {b}": cluster_contrast(s[a], s[b], idx) for a, b in
            (("E2E-person", "T-oracle"), ("E2E-scene", "No-token"), ("T-wrong", "No-token"), ("T-oracle", "L-oracle")) if a in s and b in s}
    out = {"rates": {c: float(y[c].mean()) for c in conds},
           "R3a": {"rule": "E2E-person - E2E-scene >= 0.10 AND 97.5% cluster CI lower bound > 0", **r3a,
                   "mcnemar_p_unit_level_secondary": mcnemar_exact(y["E2E-person"], y["E2E-scene"]),
                   "pass": margin_rule(r3a, 0.10)},
           "R3b": {"rule": "E2E-person - T-wrong >= 0.10 AND 97.5% cluster CI lower bound > 0", **r3b,
                   "mcnemar_p_unit_level_secondary": mcnemar_exact(y["E2E-person"], y["T-wrong"]),
                   "pass": margin_rule(r3b, 0.10)},
           "descriptive": desc}
    out["R3_pass"] = bool(out["R3a"]["pass"] and out["R3b"]["pass"])
    return out


def cmd_analyze(a) -> int:
    units = read_units(PARTB / "units.csv")
    recs = [json.loads(p.read_text()) for p in sorted((Path(a.out) / "episodes").glob("*.json"))]
    gate = a.gate
    conds = G1_CONDS if gate == "G1" else R3_CONDS + G1_CONDS
    if a.skip_cond:
        assert gate == "R3" and set(a.skip_cond) <= {"No-token"}, "only No-token may be deferred, and only for R3"
        conds = tuple(c for c in conds if c not in a.skip_cond)
    cidx, idx = cluster_index(units), boot_idx()
    res = {"prereg_sha256": SHA["prereg"], "bootstrap": {"B": B_BOOT, "seed": BOOT_SEED, "clusters": N_CLIPS},
           "deferred_conditions": list(a.skip_cond)}
    for mode in ("ITT", "complete_case"):
        y, excl = outcomes(recs, conds, itt=(mode == "ITT"))
        if excl:  # complete case (PREREG §5.3): crashed units dropped from every condition; rates only
            keep = np.array([u not in set(excl) for u in range(N_UNITS)])
            res[mode] = {"excluded_units": excl, "note": "complete-case with crashed units; see DEVIATIONS_B.md",
                         "rates": {c: float(y[c][keep].mean()) for c in conds}}
            continue
        res[mode] = gate_g1(y, cidx, idx) if gate == "G1" else gate_r3(y, cidx, idx)
        res[mode]["wilson95"] = {c: wilson(int(y[c].sum()), N_UNITS) for c in conds}
    Path(a.results).mkdir(parents=True, exist_ok=True)
    Path(a.results, f"gate_{gate}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res["ITT"], indent=2))
    verdict = res["ITT"]["G1_pass" if gate == "G1" else "R3_pass"]
    if gate == "G1" and not verdict:
        print("STOP S2: Gate G1 FAIL; do not run Stage B2")
        return 2
    return 0


# ----------------------------------------------------------------------
# dry-run
# ----------------------------------------------------------------------

def cmd_dry_run(a) -> int:
    units = read_units(PARTB / "units.csv")
    tokens = {}
    for c, f in (("E2E-person", "e2e_person_tokens.json"), ("E2E-scene", "e2e_scene_tokens.json")):
        p = PARTB / f
        if p.exists():
            tokens[c] = json.loads(p.read_text())["tokens"]
    emb = np.load(a.embeddings)
    table = dict(zip(map(str, emb["tasks"]), emb["emb"]))
    print(f"[dry-run] B0 units: {[u['unit_index'] for u in b0_units(units)]}")
    for c in CONDITIONS:
        if c.startswith("E2E") and c not in tokens:
            print(f"[dry-run] {c}: tokens file missing")
            continue
        for u in (units[0], units[25], units[239]):
            instr, z = unit_inputs(c, u, tokens)
            tok = "None (token omitted)" if z is None else f"{z!r} |z|={np.linalg.norm(table[z]):.4f}"
            print(f"[dry-run] {c:10s} u{u['unit_index']:03d} t{u['task_id']} e{u['init_state_id']} seed={u['seed']} "
                  f"instr={instr!r} z={tok}")
    return 0


# ----------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("units"); p.add_argument("--labels", default=DEFAULTS["labels"])
    p.add_argument("--units-out", default=str(PARTB / "units.csv"))
    p = sub.add_parser("tokens"); p.add_argument("--oof", default=DEFAULTS["oof"])
    p.add_argument("--units", default=str(PARTB / "units.csv")); p.add_argument("--embeddings", default=DEFAULTS["embeddings"])
    p.add_argument("--tokens-dir", default=str(PARTB))
    p = sub.add_parser("dry-run"); p.add_argument("--embeddings", default=DEFAULTS["embeddings"])
    p = sub.add_parser("run"); p.add_argument("--stage", choices=("B0", "B1", "B2"), required=True)
    p.add_argument("--out", default=DEFAULTS["out"]); p.add_argument("--embeddings", default=DEFAULTS["embeddings"])
    p.add_argument("--skip-cond", action="append", default=[], choices=("No-token",))
    p = sub.add_parser("reuse-b0"); p.add_argument("--out", default=DEFAULTS["out"])
    p.add_argument("--embeddings", default=DEFAULTS["embeddings"]); p.add_argument("--rename-map", required=True)
    p = sub.add_parser("analyze"); p.add_argument("--gate", choices=("G1", "R3"), required=True)
    p.add_argument("--out", default=DEFAULTS["out"]); p.add_argument("--results", required=True)
    p.add_argument("--skip-cond", action="append", default=[], choices=("No-token",))
    sub.add_parser("selftest")
    a, rest = ap.parse_known_args()
    if a.cmd == "run":
        return run(a, rest)
    if rest:
        ap.error(f"unknown arguments {rest}")
    if a.cmd == "selftest":
        sys.path.insert(0, str(ROOT / "scripts"))
        import test_stage21b_partb as t
        return t.main()
    return {"units": cmd_units, "tokens": cmd_tokens, "dry-run": cmd_dry_run, "reuse-b0": cmd_reuse_b0,
            "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
