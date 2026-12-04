#!/usr/bin/env python3
"""Unit tests for scripts/stage21b_partb.py (no GPU, no simulator).

  /home/dhqg/anaconda3/envs/lerobot/bin/python -m pytest -q scripts/test_stage21b_partb.py
  (or: python scripts/stage21b_partb.py selftest)
Tests that need the real Participant 1 labels / OOF file / embeddings are skipped when the files are absent.
"""

from __future__ import annotations

import copy
import csv
import io
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage21b_partb as P  # noqa: E402

HAVE_LABELS = Path(P.DEFAULTS["labels"]).exists()
HAVE_OOF = Path(P.DEFAULTS["oof"]).exists()
HAVE_EMB = Path(P.DEFAULTS["embeddings"]).exists()


def synthetic_labels(seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for g in P.GOAL_TO_TASK:
        for s in ("s1", "s2", "s3"):
            for k in range(4):
                o = rng.randint(1, 60) * 10 + k
                rows.append({"clip_id": f"{s}_{o:03d}_{g}", "session": s, "goal": g, "order_idx": str(o), "valid": "1"})
    rows.append({"clip_id": "s1_999_G01", "session": "s1", "goal": "G01", "order_idx": "999", "valid": "0"})
    rng.shuffle(rows)
    return rows


def real_units() -> list[dict]:
    return P.read_units(P.PARTB / "units.csv")


# ---------------------------------------------------------------- mapping / T-wrong

def test_wrong_task_is_derangement_and_matches_prereg():
    w = [P.wrong_task(t) for t in range(10)]
    assert sorted(w) == list(range(10)) and all(a != t for t, a in enumerate(w))
    # PREREG §4.2 table: t -> w
    assert w == [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]
    group = {0: "drawer", 1: "bowl", 2: "bottle", 3: "drawer", 4: "bowl", 5: "plate", 6: "cheese", 7: "stove",
             8: "bowl", 9: "bottle"}
    assert all(group[t] != group[P.wrong_task(t)] for t in range(10))  # 0/10 same-object-group pairs


def test_goal_mapping_matches_prereg_table():
    assert P.GOAL_TO_TASK == {"G01": 0, "G04": 1, "G08": 2, "G02": 3, "G05": 4, "G09": 5, "G06": 6, "G10": 7,
                              "G03": 8, "G07": 9}
    assert sorted(P.GOAL_TO_TASK.values()) == list(range(10))
    assert len(P.CANONICAL) == 10 and len(set(P.CANONICAL)) == 10


def test_canonical_matches_embeddings():
    if not HAVE_EMB:
        return
    emb = np.load(P.DEFAULTS["embeddings"])
    assert [str(x) for x in emb["tasks"]] == P.CANONICAL
    assert emb["emb"].shape == (10, 1152)
    assert P.sha256_file(P.DEFAULTS["embeddings"]) == P.SHA["embeddings"]


# ---------------------------------------------------------------- units

def test_build_units_synthetic_invariants_and_determinism():
    rows = synthetic_labels(0)
    u1 = P.build_units(rows)
    u2 = P.build_units(list(reversed(rows)))
    assert P.units_csv_text(u1) == P.units_csv_text(u2)  # input order does not matter
    assert len(u1) == 240
    for g, t in P.GOAL_TO_TASK.items():
        clips = sorted({(u["session"], u["order_idx"], u["clip_id"]) for u in u1 if u["goal"] == g})
        for r, (_, _, c) in enumerate(clips):  # rank by (session, int(order_idx)) -> init 2r, 2r+1
            assert sorted(u["init_state_id"] for u in u1 if u["clip_id"] == c) == [2 * r, 2 * r + 1]
    assert {u["seed"] for u in u1} == set(range(1000, 1240))


def test_order_idx_sorted_as_int_not_string():
    rows = synthetic_labels(1)
    g01 = [r for r in rows if r["goal"] == "G01" and r["valid"] == "1" and r["session"] == "s1"]
    for i, r in enumerate(g01):
        r["order_idx"] = str([9, 10, 2, 100][i])
    units = P.build_units(rows)
    s1 = sorted({(u["init_state_id"] // 2, u["order_idx"]) for u in units if u["goal"] == "G01" and u["session"] == "s1"})
    assert [o for _, o in s1] == [2, 9, 10, 100]


def test_validate_units_rejects_corruption():
    units = P.build_units(synthetic_labels(2))
    for mutate in (lambda us: us.pop(),
                   lambda us: us[5].__setitem__("seed", 999),
                   lambda us: us[7].__setitem__("wrong_task_id", us[7]["task_id"]),
                   lambda us: us[9].__setitem__("clip_id", us[11]["clip_id"])):
        bad = copy.deepcopy(units)
        mutate(bad)
        try:
            P.validate_units(bad)
        except AssertionError:
            continue
        raise AssertionError("corruption not detected")


def test_real_units_csv_locked():
    p = P.PARTB / "units.csv"
    if not p.exists():
        return
    units = real_units()
    assert (P.PARTB / "units_sha256.txt").read_text().split()[0] == P.sha256_file(p)
    if HAVE_LABELS:
        with open(P.DEFAULTS["labels"], newline="", encoding="utf-8") as f:
            assert P.units_csv_text(P.build_units(list(csv.DictReader(f)))) == p.read_text()
    b0 = P.b0_units(units)
    assert [u["unit_index"] for u in b0] == sorted(t * 24 + e for t in range(10) for e in (0, 1))


# ---------------------------------------------------------------- tokens (leak-proof)

def _oof_text(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def test_tokens_invariant_to_ground_truth_columns(tmp_path=None):
    if not (HAVE_OOF and (P.PARTB / "units.csv").exists()):
        return
    import tempfile
    tmp = Path(tmp_path or tempfile.mkdtemp())
    with open(P.DEFAULTS["oof"], newline="") as f:
        rows = list(csv.DictReader(f))
    rng = random.Random(0)
    garbage = copy.deepcopy(rows)
    for r in garbage:  # corrupt every ground-truth column
        r["goal"] = rng.choice(list(P.GOAL_TO_TASK))
        r["correct"] = str(rng.randint(0, 1))
        r["goal_group"] = "x"
        r["group_correct"] = "9"
    (tmp / "a.csv").write_text(_oof_text(rows))
    (tmp / "b.csv").write_text(_oof_text(garbage))
    units = real_units()
    for w in ("p50", "S"):
        ta = P.tokens_from_predictions(units, P.load_predictions(tmp / "a.csv", w))
        tb = P.tokens_from_predictions(units, P.load_predictions(tmp / "b.csv", w))
        assert json.dumps(ta, sort_keys=True) == json.dumps(tb, sort_keys=True)
    # changing a predicted_goal does change the tokens
    flipped = copy.deepcopy(rows)
    for r in flipped:
        if r["window"] == "p50":
            r["predicted_goal"] = "G01" if r["predicted_goal"] != "G01" else "G02"
            break
    (tmp / "c.csv").write_text(_oof_text(flipped))
    assert P.tokens_from_predictions(units, P.load_predictions(tmp / "c.csv", "p50")) != \
        P.tokens_from_predictions(units, P.load_predictions(tmp / "a.csv", "p50"))


def test_load_predictions_returns_only_predictions():
    if not HAVE_OOF:
        return
    pred = P.load_predictions(P.DEFAULTS["oof"], "p50")
    assert len(pred) == 120 and set(pred.values()) <= set(P.GOAL_TO_TASK)


def test_token_files_match_stage21a_accuracy():
    """E2E tokens reproduce the Stage 21A OOF accuracies: p50 30.0%, S 10.0% (clip level = unit level)."""
    if not (P.PARTB / "e2e_person_tokens.json").exists():
        return
    units = real_units()
    for f, acc in (("e2e_person_tokens.json", 0.30), ("e2e_scene_tokens.json", 0.10)):
        d = json.loads((P.PARTB / f).read_text())
        assert d["units_sha256"] == P.sha256_file(P.PARTB / "units.csv") and d["oof_sha256"] == P.SHA["oof"]
        tok = d["tokens"]
        assert sorted(map(int, tok)) == list(range(240)) and set(tok.values()) <= set(P.CANONICAL)
        got = np.mean([tok[str(u["unit_index"])] == P.CANONICAL[u["task_id"]] for u in units])
        assert abs(got - acc) < 1e-9, (f, got)
        for u in units[::2]:  # both units of a clip carry the same token
            assert tok[str(u["unit_index"])] == tok[str(u["unit_index"] + 1)]


# ---------------------------------------------------------------- conditions

def test_unit_inputs_all_conditions():
    units = P.build_units(synthetic_labels(3))
    u = units[30]  # task 1
    toks = {"E2E-person": {str(u["unit_index"]): P.CANONICAL[7]}, "E2E-scene": {str(u["unit_index"]): P.CANONICAL[3]}}
    assert P.unit_inputs("L-oracle", u, None) == (P.CANONICAL[1], None)
    assert P.unit_inputs("T-oracle", u, None) == ("", P.CANONICAL[1])
    assert P.unit_inputs("T-wrong", u, None) == ("", P.CANONICAL[2])
    assert P.unit_inputs("E2E-person", u, toks) == ("", P.CANONICAL[7])
    assert P.unit_inputs("E2E-scene", u, toks) == ("", P.CANONICAL[3])
    assert P.unit_inputs("No-token", u, None) == ("", None)
    assert set(P.CONDITIONS) == {"L-oracle", "T-oracle", "T-wrong", "E2E-person", "E2E-scene", "No-token"}
    assert "L-empty" not in P.CONDITIONS


def test_no_token_wrapper_omits_key_and_never_injects_zero():
    import torch
    seen = []

    def inner(batch, *a, **kw):
        seen.append(dict(batch))
        return "ok"

    cur = {"z": None}
    sel = P.make_intention_select(inner, cur, "cpu")
    assert sel({"intention": torch.zeros(1, 4), "x": 1}) == "ok"
    assert "intention" not in seen[-1] and seen[-1]["x"] == 1
    cur["z"] = torch.arange(4.0)
    sel({"x": 2})
    assert seen[-1]["intention"].shape == (1, 4) and torch.equal(seen[-1]["intention"][0], torch.arange(4.0))


def test_no_token_prefix_is_stock_smolvla():
    """VLIAFlowMatching.embed_prefix with z_int=None returns the upstream prefix (no extra token)."""
    import inspect
    sys.path.insert(0, str(P.ROOT))
    try:
        from policies.smolvla import modeling_smolvla as m
    except Exception:  # lerobot not importable in this env
        return
    src = "".join(inspect.getsource(m.VLIAFlowMatching.embed_prefix).split())
    assert "ifnotself.use_intention_tokenorz_intisNone:return(prefix_embs,prefix_pad_masks,prefix_att_masks,)" in src
    get = "".join(inspect.getsource(m.VLIASmolVLAPolicy._get_z_int).split())
    assert "returnNone" in get  # batch without "intention" -> z_int None -> token omitted


def test_runner_annotations_are_real_types():
    """lerobot parser.wrap() reads the type of `cfg` at runtime: postponed (string) annotations break it."""
    src = Path(P.__file__).read_text()
    assert "from __future__ import annotations" not in src


def test_record_resets_logs_start_state():
    class Env:
        init_state_id = 0
        def reset(self, seed=None):
            self.init_state_id += 1
            return "obs"
    e, log = Env(), []
    e.init_state_id = 7
    e.reset = P.record_resets(e, log)
    assert e.reset(seed=1) == "obs" and e.reset() == "obs"
    assert log == [7, 8]  # first reset = episode start state; later ones (autoreset) are recorded too


def test_jobs_for_stage():
    units = P.build_units(synthetic_labels(4))
    b0 = P.jobs_for_stage("B0", units, "vlia")
    assert len(b0) == 20 and {c for c, _ in b0} == {"T-oracle"}
    assert P.jobs_for_stage("B0", units, "baseline") == []
    b1v = P.jobs_for_stage("B1", units, "vlia")
    assert len(b1v) == 480 and [c for c, _ in b1v[:2]] == ["T-oracle", "T-wrong"]
    assert len(P.jobs_for_stage("B1", units, "baseline")) == 240
    assert len(P.jobs_for_stage("B2", units, "vlia")) == 720
    assert P.episode_name("T-oracle", units[25]) == "T-oracle_u025_t1_e1.json"


# ---------------------------------------------------------------- B0 timing / reuse

def test_b0_projection_stop_rule():
    p = P.b0_projection([10.0] * 20)
    assert abs(p["projected_hours_1440"] - 4.0) < 1e-9 and not p["S0_stop"]
    assert P.b0_projection([21.0] * 20)["S0_stop"]


def _b0_recs(units, expected):
    return [dict(expected, condition="T-oracle", task_id=u["task_id"], init_state_id=u["init_state_id"],
                 seed=u["seed"], unit_index=u["unit_index"], success=True, crashed=False) for u in P.b0_units(units)]


def test_reuse_check_all_fields():
    units = P.build_units(synthetic_labels(5))
    exp = {"checkpoint_sha256": "a", "embeddings_sha256": "b", "units_sha256": "c", "git_commit": "d",
           "max_steps": 300, "rename_map_sha256": "e", "vlia_recipe": "official", "mujoco_gl": "egl"}
    recs = _b0_recs(units, exp)
    assert P.reuse_check(recs, exp, units) == []
    for f in P.REUSE_FIELDS:
        bad = copy.deepcopy(recs)
        bad[3][f] = "CHANGED"
        msgs = P.reuse_check(bad, exp, units)
        assert msgs and (f == "unit_index" or any(f in m for m in msgs)), f
    assert P.reuse_check(recs[:-1], exp, units)  # missing unit
    changed = dict(exp, git_commit="new")  # a code change after B0 -> discard
    assert len(P.reuse_check(recs, changed, units)) == 20


# ---------------------------------------------------------------- statistics

def test_cluster_index_and_scores():
    units = P.build_units(synthetic_labels(6))
    cidx = P.cluster_index(units)
    assert cidx.shape == (120, 2) and sorted(cidx.ravel().tolist()) == list(range(240))
    clip_of = {u["unit_index"]: u["clip_id"] for u in units}
    assert all(clip_of[a] == clip_of[b] for a, b in cidx)
    y = np.random.default_rng(1).integers(0, 2, 240).astype(float)
    s = P.cluster_scores(y, cidx)
    assert set(np.unique(s)) <= {0.0, 0.5, 1.0} and abs(s.mean() - y.mean()) < 1e-12


def test_boot_idx_matches_prereg():
    idx = P.boot_idx()
    assert idx.shape == (10000, 120) and idx.min() >= 0 and idx.max() <= 119
    assert np.array_equal(idx, np.random.default_rng(0).integers(0, 120, size=(10000, 120)))


def test_cluster_contrast_formula():
    rng = np.random.default_rng(2)
    sa, sb = rng.choice([0, .5, 1], 120), rng.choice([0, .5, 1], 120)
    idx = P.boot_idx()
    c = P.cluster_contrast(sa, sb, idx)
    draws = np.array([np.mean(sa[idx[b]] - sb[idx[b]]) for b in range(10000)])
    assert np.allclose(c["ci975"], np.percentile(draws, [1.25, 98.75]))
    assert np.allclose(c["ci95"], np.percentile(draws, [2.5, 97.5]))
    assert abs(c["point"] - (sa.mean() - sb.mean())) < 1e-12
    g = P.cluster_contrast(sa, sb, idx, wb=0.5)  # Δ_G1a is a difference, not a ratio
    assert abs(g["point"] - (sa.mean() - 0.5 * sb.mean())) < 1e-12


def test_cluster_ci_wider_than_unit_ci_when_clips_correlated():
    units = P.build_units(synthetic_labels(7))
    cidx = P.cluster_index(units)
    rng = np.random.default_rng(3)
    ca, cb = rng.random(120) < 0.6, rng.random(120) < 0.3
    ya, yb = np.zeros(240), np.zeros(240)
    ya[cidx] = ca[:, None]; yb[cidx] = cb[:, None]  # perfectly correlated within clip
    c = P.cluster_contrast(P.cluster_scores(ya, cidx), P.cluster_scores(yb, cidx), P.boot_idx())
    d = ya - yb
    ui = np.random.default_rng(0).integers(0, 240, size=(10000, 240))
    ulo, uhi = np.percentile(d[ui].mean(1), [1.25, 98.75])
    assert (c["ci975"][1] - c["ci975"][0]) > 1.2 * (uhi - ulo)


def test_margin_rule_boundaries():
    assert P.margin_rule({"point": 0.20, "ci975": [0.01, 0.4]}, 0.20)
    assert not P.margin_rule({"point": 0.1999, "ci975": [0.01, 0.4]}, 0.20)
    assert not P.margin_rule({"point": 0.30, "ci975": [0.0, 0.4]}, 0.20)


def test_mcnemar_exact():
    a = np.array([1] * 8 + [0] * 2 + [1] * 5)
    b = np.array([0] * 8 + [1] * 2 + [1] * 5)
    from math import comb
    assert abs(P.mcnemar_exact(a, b) - 2 * sum(comb(10, i) for i in range(3)) / 2 ** 10) < 1e-12
    assert P.mcnemar_exact(a, a) == 1.0


def test_wilson():
    lo, hi = P.wilson(12, 24)
    assert abs(lo - 0.3138) < 1e-3 and abs(hi - 0.6862) < 1e-3


def _synthetic_y(units, rates, seed):
    cidx = P.cluster_index(units)
    rng = np.random.default_rng(seed)
    y = {}
    for c, p in rates.items():
        clip_p = np.clip(p + rng.normal(0, 0.15, 120), 0, 1)
        y[c] = np.zeros(240)
        y[c][cidx] = (rng.random((120, 2)) < clip_p[:, None]).astype(float)
    return y, cidx


def test_gate_g1_scenarios():
    units = P.build_units(synthetic_labels(8))
    idx = P.boot_idx()
    y, cidx = _synthetic_y(units, {"L-oracle": .8, "T-oracle": .7, "T-wrong": .1}, 0)
    g = P.gate_g1(y, cidx, idx)
    assert g["G1a"]["pass"] and g["G1b"]["pass"] and g["G1_pass"]
    y, cidx = _synthetic_y(units, {"L-oracle": .8, "T-oracle": .3, "T-wrong": .1}, 1)
    g = P.gate_g1(y, cidx, idx)
    assert not g["G1a"]["pass"] and not g["G1_pass"]  # 0.3 < 0.5 * 0.8
    y, cidx = _synthetic_y(units, {"L-oracle": .8, "T-oracle": .6, "T-wrong": .5}, 2)
    g = P.gate_g1(y, cidx, idx)
    assert g["G1a"]["pass"] and not g["G1b"]["pass"] and not g["G1_pass"]


def test_gate_r3_scenarios():
    units = P.build_units(synthetic_labels(9))
    idx = P.boot_idx()
    base = {"L-oracle": .8, "T-oracle": .7, "T-wrong": .1, "No-token": .05}
    y, cidx = _synthetic_y(units, dict(base, **{"E2E-person": .5, "E2E-scene": .1}), 0)
    r = P.gate_r3(y, cidx, idx)
    assert r["R3a"]["pass"] and r["R3b"]["pass"] and r["R3_pass"]
    y, cidx = _synthetic_y(units, dict(base, **{"E2E-person": .15, "E2E-scene": .1}), 1)
    assert not P.gate_r3(y, cidx, idx)["R3_pass"]


def test_outcomes_itt_and_crash():
    recs = [{"condition": c, "unit_index": u, "success": u % 2 == 0, "crashed": False}
            for c in P.G1_CONDS for u in range(240)]
    recs[5] = {"condition": recs[5]["condition"], "unit_index": 5, "success": None, "crashed": True}
    y, excl = P.outcomes(recs, P.G1_CONDS, itt=True)
    assert excl == [] and y["L-oracle"][5] == 0.0
    _, excl = P.outcomes(recs, P.G1_CONDS, itt=False)
    assert excl == [5]


def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for n, f in tests:
        f()
        print(f"ok  {n}")
    print(f"{len(tests)} tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def test_write_state_projection(tmp_path):
    (tmp_path / "episodes").mkdir()
    (tmp_path / "episodes" / "E2E-person_u000_t0_e0.json").write_text("{}")
    h = P.write_state(tmp_path, "B2", "vlia", "abc", n_done=20, n_left=700, secs_all=[18.0] * 20)
    assert abs(h - 18.0 * 720 / 3600) < 1e-9 and h < P.PROJ_LIMIT_H
    s = (tmp_path / "STATE.md").read_text()
    assert "stage: B2" in s and "E2E-person 1" in s and "20 done, 700 left" in s
    assert P.write_state(tmp_path, "B2", "vlia", "abc", 20, 700, [41.0] * 20) > P.PROJ_LIMIT_H


def test_no_token_deferred():
    units = P.build_units(synthetic_labels(9))
    jobs = P.jobs_for_stage("B2", units, "vlia", skip=["No-token"])
    assert {c for c, _ in jobs} == {"E2E-person", "E2E-scene"} and len(jobs) == 2 * P.N_UNITS
    assert len(P.jobs_for_stage("B2", units, "vlia")) == 3 * P.N_UNITS
    base = {"L-oracle": .8, "T-oracle": .7, "T-wrong": .1, "No-token": .05, "E2E-person": .5, "E2E-scene": .1}
    y, cidx = _synthetic_y(units, base, 0)
    full = P.gate_r3(y, cidx, P.boot_idx())
    y.pop("No-token")
    r = P.gate_r3(y, cidx, P.boot_idx())
    assert "No-token" not in r["rates"] and all("No-token" not in k for k in r["descriptive"])
    assert r["R3a"] == full["R3a"] and r["R3b"] == full["R3b"]  # R3 never used No-token
