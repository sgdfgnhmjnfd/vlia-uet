"""Stage 21A Part B supplement: goal-conditioned support-task execution, STOP S0 (CPU only, no rollout, no env).

Checks 3.1 (task sentences), 3.2 (init-state counts), 3.3-text (bddl objects/regions identical), builds
units_support.csv (3.4-3.5), and prints the support-task selection table from the frozen OOF predictions (3.6).
Run with CUDA_VISIBLE_DEVICES="" (no GPU). Writes only into --out.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from stage21b_partb import CANONICAL, GOAL_TO_TASK, N_CLIPS  # noqa: E402

NEW_LABELS = "/media/dhqg/d3/datasets/own_libero_goal_2026-12-04/own_libero_goal/labels_all.csv"
OLD_LABELS = ("/home/dhqg/Downloads/full-20261202T053038Z-1-001/full/own_libero_goal_full_2026-12-01/"
              "own_libero_goal/labels_all.csv")
UNITS = ROOT / "results/stage21a_partB/units.csv"
OOF = "/media/dhqg/d3/vlia-goal-recog/results/stage21a_goal_recog/oof_predictions.csv"
EMB = "/media/dhqg/d3/vlia_outputs/stage21/task_embeddings_goal.npz"
SHA = {
    "units": "cac7db05dfcbe81258cc511e52d9949acf8f357a645f19ab1f887f22b4746361",
    "oof": "e8d3e61cc40b4f19e628a2b54f537598c5c178687f9f0e4c2995f48223c6ac1a",
    "embeddings": "c5209f9deba36d69c0c3803ccd4c1f455e8ff87a6d70230ef21024efbf9f8d74",
    "old_labels": "64f923cb4b95f508bb318af29ab2cb2e4675584abdf43a8b76792ad96beb8747",
}
# Prompt section 2 table, used ONLY to cross-check what is read from the CSV (never as the source).
PROMPT_SUPPORT = {
    "G01": ("G02", "open the top drawer and put the bowl inside", "gan_dung"),
    "G02": ("ngoai_bo", None, "khong"),
    "G03": ("G06", "put the cream cheese in the bowl", "co"),
    "G04": ("G10", "turn on the stove", "co"),
    "G05": ("G08", "put the wine bottle on top of the cabinet", "co"),
    "G06": ("G03", "put the bowl on the plate", "co"),
    "G07": ("G05", "put the bowl on top of the cabinet", "co"),
    "G08": ("G05", "put the bowl on top of the cabinet", "co"),
    "G09": ("G03", "put the bowl on the plate", "co"),
    "G10": ("G04", "put the bowl on the stove", "co"),
}
STATUS = {"co": "co", "co_gan_dung": "gan_dung", "khong": "khong"}
MIN_INIT = 24
OUT_COLS = ["u", "clip_id", "session", "g", "S(g)", "t_task_id", "mapping_status", "init_index", "seed", "u_prime",
            "seed_u_prime"]
B1_EPISODES = "/media/dhqg/d3/vlia_outputs/stage21b_partb/episodes"


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Log:
    def __init__(self):
        self.lines: list[str] = []
        self.fail: list[str] = []

    def __call__(self, s: str = "") -> None:
        print(s)
        self.lines.append(s)

    def check(self, ok: bool, what: str) -> bool:
        self(f"- [{'OK' if ok else 'FAIL'}] {what}")
        if not ok:
            self.fail.append(what)
        return ok


def bddl_sections(text: str) -> dict[str, str]:
    """Top-level '(:name ...)' blocks of a bddl problem, by balanced parentheses."""
    out = {}
    for m in re.finditer(r"\(:([A-Za-z_]+)", text):
        i, depth = m.start(), 0
        for j in range(i, len(text)):
            depth += {"(": 1, ")": -1}.get(text[j], 0)
            if depth == 0:
                break
        name = m.group(1)
        if name not in out:  # first occurrence = top level (nested ':' blocks come later inside)
            out[name] = text[i:j + 1]
    return out


def read_support_table(rows: list[dict], log: Log) -> dict[str, tuple[str, str, str]]:
    table: dict[str, set] = {}
    for r in rows:
        table.setdefault(r["goal"], set()).add((r["support_goal"], r["support_action"], r["support_chay_duoc_libero"]))
    ok = all(len(v) == 1 for v in table.values()) and sorted(table) == [f"G{i:02d}" for i in range(1, 11)]
    log.check(ok, "support_goal/support_action/support_chay_duoc_libero constant within each goal (160 rows)")
    return {g: next(iter(v)) for g, v in sorted(table.items())}


def section1_labels(log: Log) -> list[dict]:
    log("## 1. Data: new labels_all.csv vs 01/12")
    log(f"- new: `{NEW_LABELS}` sha256 `{sha256_file(NEW_LABELS)}`")
    log.check(sha256_file(OLD_LABELS) == SHA["old_labels"], f"old 01/12 labels sha256 = {SHA['old_labels'][:16]}…")
    new = list(csv.DictReader(open(NEW_LABELS, newline="")))
    old = list(csv.DictReader(open(OLD_LABELS, newline="")))
    old_cols = list(old[0].keys())
    new_cols = list(new[0].keys())
    log.check(len(new) == 160, f"new file has {len(new)} rows (expect 160)")
    log(f"- sessions in new file: {dict(Counter(r['session'] for r in new))}")
    log.check(new_cols == old_cols + ["support_goal", "support_action", "support_chay_duoc_libero", "support_tu_s"],
              "new columns = old columns + 4 support columns at the end, same order")
    new_s13 = [r for r in new if r["session"] in ("s1", "s2", "s3")]
    log.check(len(new_s13) == 120 and len(old) == 120, f"s1–s3 rows: new {len(new_s13)}, old {len(old)}")
    by_id = {r["clip_id"]: r for r in new_s13}
    diffs = [(o["clip_id"], c) for o in old for c in old_cols
             if o["clip_id"] not in by_id or by_id[o["clip_id"]][c] != o[c]]
    log.check(not diffs and [r["clip_id"] for r in new_s13] == [r["clip_id"] for r in old],
              f"120 s1–s3 rows: every old column identical cell by cell, same row order "
              f"({120 * len(old_cols)} cells compared, {len(diffs)} differ)")
    for d in diffs[:10]:
        log(f"    diff: {d}")
    return new


def section31(log: Log, support: dict) -> None:
    log("\n## 3.1 Task sentences: bddl file, bddl `:language`, task_embeddings_goal.npz")
    from libero.libero import benchmark, get_libero_path

    bddl_root = Path(get_libero_path("bddl_files"))
    log(f"- libero bddl_files (as the runner resolves it via ~/.libero/config.yaml): `{bddl_root}`")
    bench = benchmark.get_benchmark_dict()["libero_goal"]()
    log.check(sha256_file(EMB) == SHA["embeddings"], f"embeddings sha256 = {SHA['embeddings'][:16]}…")
    emb_tasks = [str(x) for x in np.load(EMB)["tasks"]]
    task_of_goal = {g: t for g, t in GOAL_TO_TASK.items()}
    log("\n| t | G | bddl file | bddl :language | npz tasks[t] | benchmark .language | match |")
    log("|---:|---|---|---|---|---|---|")
    all_ok = True
    for g, t in sorted(task_of_goal.items(), key=lambda kv: kv[1]):
        task = bench.get_task(t)
        f = bddl_root / task.problem_folder / task.bddl_file
        m = re.search(r"\(:language\s+([^)]*)\)", f.read_text())
        lang = m.group(1).strip() if m else None
        ok = (lang is not None and lang.lower() == CANONICAL[t] and emb_tasks[t] == CANONICAL[t]
              and task.language == CANONICAL[t])
        all_ok &= ok
        log(f"| {t} | {g} | {task.bddl_file} | {lang} | {emb_tasks[t]} | {task.language} | {'OK' if ok else 'FAIL'} |")
    log("")
    log("  (bddl `:language` is stored capitalised, e.g. `Open the middle drawer of the cabinet`; LIBERO lowercases it "
        "for `task.language`. Match = lowercased bddl text, benchmark text and npz text all equal the canonical "
        "sentence character by character.)")
    log.check(all_ok, "all 10 tasks: bddl :language (lowercased) == npz == benchmark == canonical, char by char")

    log("\nSupport table read from CSV vs prompt section 2 vs canonical sentence of S(g):")
    log("\n| g | S(g) (CSV) | support_action (CSV) | status (CSV) | task id of S(g) | canonical sentence of S(g) | match |")
    log("|---|---|---|---|---:|---|---|")
    ok_all = True
    for g, (sg, act, st) in support.items():
        pg, pact, pst = PROMPT_SUPPORT[g]
        if sg == "ngoai_bo":
            ok = (pg == sg and STATUS.get(st) == pst == "khong" and sg not in GOAL_TO_TASK)
            log(f"| {g} | {sg} | {act} | {st} | – | (no LIBERO-Goal task) | {'OK' if ok else 'FAIL'} |")
        else:
            t = GOAL_TO_TASK[sg]
            ok = (sg == pg and act == pact == CANONICAL[t] == emb_tasks[t] and STATUS.get(st) == pst)
            log(f"| {g} | {sg} | {act} | {st} | {t} | {CANONICAL[t]} | {'OK' if ok else 'FAIL'} |")
        ok_all &= ok
    log.check(ok_all, "S(g) from CSV == prompt table, support_action == canonical/npz sentence of S(g), char by char")
    log(f"- G01 status in CSV is `co_gan_dung`; written as `gan_dung` in units_support.csv (prompt's name).")


def section32(log: Log, support: dict) -> None:
    log("\n## 3.2 Init states per task")
    from libero.libero import benchmark, get_libero_path

    bench = benchmark.get_benchmark_dict()["libero_goal"]()
    init_root = Path(get_libero_path("init_states"))
    log(f"- init_states root: `{init_root}`")
    used = {GOAL_TO_TASK[sg] for sg, _, _ in support.values() if sg != "ngoai_bo"}
    log("\n| t | G | init file | sha256[:16] | n init states | used as S(g) | ≥24 |")
    log("|---:|---|---|---|---:|---|---|")
    ok_all = True
    task_goal = {t: g for g, t in GOAL_TO_TASK.items()}
    for t in range(10):
        task = bench.get_task(t)
        f = init_root / task.problem_folder / task.init_states_file
        n = len(bench.get_task_init_states(t))
        ok = n >= MIN_INIT
        if t in used:
            ok_all &= ok
        log(f"| {t} | {task_goal[t]} | {task.init_states_file} | {sha256_file(f)[:16]} | {n} | "
            f"{'yes' if t in used else 'no'} | {'OK' if ok else 'FAIL'} |")
    log.check(ok_all, f"every task used as S(g) ({len(used)} tasks: {sorted(used)}) has ≥ {MIN_INIT} init states")


def section33(log: Log) -> None:
    log("\n## 3.3 Same scene: bddl object and region declarations")
    from libero.libero import benchmark, get_libero_path

    bench = benchmark.get_benchmark_dict()["libero_goal"]()
    roots = {"config (runner)": Path(get_libero_path("bddl_files")),
             "venv package": Path("/home/dhqg/lerobot/.venv/lib/python3.12/site-packages/libero/libero/bddl_files")}
    texts = {}
    for name, root in roots.items():
        texts[name] = {t: (root / bench.get_task(t).problem_folder / bench.get_task(t).bddl_file).read_text()
                       for t in range(10)}
    same_copy = all(texts["config (runner)"][t] == texts["venv package"][t] for t in range(10))
    log.check(same_copy, "the two installed copies of the 10 libero_goal bddl files are byte-identical")
    secs = {t: bddl_sections(texts["config (runner)"][t]) for t in range(10)}
    for key in ("regions", "fixtures", "objects", "obj_of_interest", "init", "goal"):
        vals = [secs[t].get(key) for t in range(10)]
        n_distinct = len(set(vals))
        if key in ("regions", "fixtures", "objects", "init"):
            log.check(n_distinct == 1 and vals[0] is not None,
                      f"`(:{key} …)` identical byte for byte across 10 tasks "
                      f"(sha256 {hashlib.sha256((vals[0] or '').encode()).hexdigest()[:16]})")
        else:
            log(f"- `(:{key} …)`: {n_distinct} distinct across 10 tasks (expected to differ per task)")
    log("- Env build and first-frame images (init 0, 5, 23 of each S(g)) NOT done: MUJOCO_GL=osmesa is not available "
        "on this machine (PyOpenGL cannot load libOSMesa) and the run instruction forbids GPU/EGL during B2. "
        "Drawer-closed / stove-off / object-position checks on the rendered/initialised scenes are therefore pending.")


def section345(log: Log, support: dict, out: Path) -> list[dict]:
    log("\n## 3.4–3.5 units_support.csv (v3: u′ = B1 unit with goal S(g) and the same init index; seed of u′)")
    log.check(sha256_file(UNITS) == SHA["units"], f"Part B units.csv sha256 = {SHA['units'][:16]}…")
    units = list(csv.DictReader(open(UNITS, newline="")))
    idx: dict[tuple[str, int], list[dict]] = {}
    for u in units:
        idx.setdefault((u["goal"], int(u["init_state_id"])), []).append(u)
    targets = sorted({sg for sg, _, _ in support.values() if sg != "ngoai_bo"})
    bad = [(t, i, len(idx.get((t, i), []))) for t in targets for i in range(24) if len(idx.get((t, i), [])) != 1]
    log.check(not bad, f"for every support task t in {targets} and every i in 0..23 there is exactly one B1 unit u′ "
                       f"(goal t, init i) in units.csv ({len(targets) * 24} pairs checked; bad: {bad[:5]})")
    if bad:
        raise SystemExit("STOP: u′ missing or duplicated")
    rows = []
    for u in units:
        sg, _, st = support[u["goal"]]
        up = idx[(sg, int(u["init_state_id"]))][0] if sg != "ngoai_bo" else None
        rows.append({"u": u["unit_index"], "clip_id": u["clip_id"], "session": u["session"], "g": u["goal"],
                     "S(g)": sg, "t_task_id": "" if up is None else up["task_id"],
                     "mapping_status": STATUS[st], "init_index": u["init_state_id"],
                     "seed": "" if up is None else up["seed"],
                     "u_prime": "" if up is None else up["unit_index"],
                     "seed_u_prime": "" if up is None else up["seed"]})
        if up is not None:
            assert up["init_state_id"] == u["init_state_id"] and up["goal"] == sg
            assert int(up["task_id"]) == GOAL_TO_TASK[sg]
    ok = len(rows) == 240 and [int(r["u"]) for r in rows] == list(range(240))
    log.check(ok, "240 rows, u = 0..239 in order; G02 rows have empty t/u_prime/seed (no rollout)")
    # B1 episodes of u′ must exist with matching task/init/seed (success NOT read here)
    ep = Path(B1_EPISODES)
    miss = []
    for r in rows:
        if r["u_prime"] == "":
            continue
        for cond in ("T-oracle", "L-oracle"):
            f = ep / f"{cond}_u{int(r['u_prime']):03d}_t{r['t_task_id']}_e{r['init_index']}.json"
            if not f.exists():
                miss.append(f.name)
                continue
            j = json.load(open(f))
            if (j["unit_index"], j["task_id"], j["init_state_id"], j["seed"], j["crashed"]) != (
                    int(r["u_prime"]), int(r["t_task_id"]), int(r["init_index"]), int(r["seed"]), False):
                miss.append(f.name + " (fields differ)")
    log.check(not miss, f"B1 T-oracle and L-oracle episode JSON exist for every u′ of the 216 units, with the same "
                        f"task, init, seed, not crashed (success field not read in S0); problems: {miss[:5]}")
    c = Counter(r["mapping_status"] for r in rows)
    log(f"- mapping_status counts: {dict(sorted(c.items()))}  (khong = g G02, no rollout; 216 units with a valid S(g))")
    log(f"- units per S(g): {dict(sorted(Counter(r['S(g)'] for r in rows).items()))}")
    log(f"- distinct u′ used: {len({r['u_prime'] for r in rows if r['u_prime'] != ''})} "
        f"(many-to-one map: G07,G08→G05 and G06,G09→G03 share the same u′, so 48 u′ serve 2 support units each)")
    log("- Init rule (v3): support unit u (human goal g, init index i) runs in the env of task t = S(g), init state i "
        "of the init file of task t, with the seed of u′ = the B1 unit of goal t and init i. Init i of task t is a "
        "different scene configuration from init i of task g (different .pruned_init file).")
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=OUT_COLS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    p = out / "units_support.csv"
    p.write_text(buf.getvalue())
    log(f"- written `{p.name}`; sha256 `{sha256_file(p)}`")
    return rows


def section36(log: Log, support: dict, rows: list[dict]) -> dict:
    log("\n## 3.6 Support-task selection from frozen OOF predictions (no rollout)")
    log.check(sha256_file(OOF) == SHA["oof"], f"oof_predictions.csv sha256 = {SHA['oof'][:16]}… (frozen, not re-run)")
    S = {g: v[0] for g, v in support.items()}
    preds = {}
    for window in ("p50", "S"):
        p = {}
        for r in csv.DictReader(open(OOF, newline="")):
            if (r["reader"], r["view"], r["split"], r["window"]) == ("cat", "tren", "LOSO", window):
                p[r["clip_id"]] = r["predicted_goal"]
        assert len(p) == N_CLIPS
        preds[window] = p
    valid = [r for r in rows if r["S(g)"] != "ngoai_bo"]
    no01 = [r for r in valid if r["g"] != "G01"]
    log("\n| reader | ĝ=G02 clips /120 | ĝ=G02 units /240 | ĝ=G02 units /216 | goal acc ĝ=g /216 | "
        "support acc S(ĝ)=S(g) /216 | goal acc /192 (no G01) | support acc /192 (no G01) |")
    log("|---|---|---|---|---|---|---|---|")
    for window, name in (("p50", "S-person: cat/tren/p50"), ("S", "S-scene: cat/tren/S")):
        p = preds[window]
        n_clip = sum(v == "G02" for v in p.values())
        n240 = sum(p[r["clip_id"]] == "G02" for r in rows)
        n216 = sum(p[r["clip_id"]] == "G02" for r in valid)

        def acc(rs, key):
            k = sum((p[r["clip_id"]] == r["g"]) if key == "goal" else (S[p[r["clip_id"]]] == r["S(g)"]) for r in rs)
            return f"{k} ({100 * k / len(rs):.1f}%)"
        log(f"| {name} | {n_clip} ({100 * n_clip / 120:.1f}%) | {n240} ({100 * n240 / 240:.1f}%) | "
            f"{n216} ({100 * n216 / 216:.1f}%) | {acc(valid, 'goal')} | {acc(valid, 'support')} | "
            f"{acc(no01, 'goal')} | {acc(no01, 'support')} |")
    log("\n  ĝ=G02 gives S(ĝ)=ngoai_bo: counted as wrong choice and failure, no rollout, kept in the denominator 216.")
    log("\nSource of each support result (v3), per condition, over the 216 units:")
    log("\n| condition | B1_T-oracle (reuse) | B1_L-oracle (reuse) | G02_that_bai | moi (new rollout) |")
    log("|---|---:|---:|---:|---:|")
    log("| L-support | 0 | 216 | 0 | 0 |")
    log("| S-oracle | 216 | 0 | 0 | 0 |")
    keys = {}
    for window, cond in (("p50", "S-person"), ("S", "S-scene")):
        p = preds[window]
        n_reuse = n_g02 = 0
        ks = set()
        for r in valid:
            gh = p[r["clip_id"]]
            if S[gh] == "ngoai_bo":
                n_g02 += 1
            elif S[gh] == r["S(g)"]:
                n_reuse += 1
            else:
                ks.add((int(r["t_task_id"]), int(r["init_index"]), GOAL_TO_TASK[S[gh]]))
        n_new_units = len(valid) - n_reuse - n_g02
        keys[cond] = ks
        log(f"| {cond} | {n_reuse} | 0 | {n_g02} | {n_new_units} units → {len(ks)} unique (t, i, token) |")
    union = keys["S-person"] | keys["S-scene"]
    log(f"\n- Unique new rollouts (t, i, token): S-person {len(keys['S-person'])}, S-scene {len(keys['S-scene'])}, "
        f"shared by both {len(keys['S-person'] & keys['S-scene'])}, **total after de-duplication {len(union)}**. "
        f"(t, i) fixes u′ and therefore the seed, so (t, i, token) fully determines the rollout input.")
    tw = {k for k in union if k[2] == (k[0] + 1) % 10}
    log(f"- Information only (v3 does NOT reuse these): {len(tw)} of the {len(union)} new keys have token = "
        f"w(t) = (t+1) mod 10, i.e. the same input and seed as B1 T-wrong of u′.")
    return {"union": union, "keys": keys}


def section37(log: Log, n_new: int) -> None:
    log("\n## 3.7 GPU-time estimate (no trial episodes; from the B1 episode logs)")
    ep = Path(B1_EPISODES)
    secs = {}
    for cond in ("L-oracle", "T-oracle", "T-wrong"):
        secs[cond] = [json.load(open(f))["seconds"] for f in sorted(ep.glob(f"{cond}_u*.json"))]
    allv = secs["T-oracle"] + secs["T-wrong"]
    for cond, v in secs.items():
        log(f"- B1 {cond}: {len(v)} episodes, mean {np.mean(v):.1f} s/episode (in-episode `seconds`)")
    log(f"- B1 VLIA (T-oracle + T-wrong) mean: {np.mean(allv):.1f} s/episode; B1 all 720: "
        f"{np.mean(allv + secs['L-oracle']):.1f} s/episode. VLIA wall clock in B1 matched the in-episode sum "
        f"(460 new episodes in 82 min, 16:13:35 → 17:35:35, ≈ 10.7 s/episode).")
    m_wrong = float(np.mean(secs["T-wrong"]))
    m_vlia = float(np.mean(allv))
    log(f"- New rollouts: {n_new}, all VLIA with a wrong-task token (closest B1 analogue: T-wrong, which never "
        f"succeeded and ran the full 300 steps).")
    log(f"  - estimate with B1 VLIA mean {m_vlia:.1f} s: {n_new} × {m_vlia:.1f} s = {n_new * m_vlia / 3600:.2f} h")
    log(f"  - estimate with B1 T-wrong mean {m_wrong:.1f} s (upper, more realistic): {n_new} × {m_wrong:.1f} s = "
        f"{n_new * m_wrong / 3600:.2f} h, plus ~2 min model load")
    log("- L-support and S-oracle reuse B1 (0 GPU), so no cut is needed.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/stage21a_goal_recog/support"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = Log()
    log("# Stage 21A Part B supplement — goal-conditioned support-task execution: STOP S0 (v3)")
    log("")
    log("CPU only, no rollout, no env built, no GPU. Generated by `scripts/stage21b_support_s0.py`.\n")
    new = section1_labels(log)
    support = read_support_table(new, log)
    section31(log, support)
    section32(log, support)
    section33(log)
    rows = section345(log, support, out)
    info = section36(log, support, rows)
    section37(log, len(info["union"]))
    log("\n## Check summary")
    log(f"- FAIL count: {len(log.fail)}" + ("" if not log.fail else ": " + "; ".join(log.fail)))
    (out / "stop_s0_checks.md").write_text("\n".join(log.lines) + "\n")
    return 1 if log.fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
