#!/usr/bin/env python3
"""Gate G1 (train_official PREREG): equivalence on one fixed batch, GPU.

(a) Baseline: our training path (VLIA_RECIPE=official: build_base_config + build_preprocessor + SmolVLAPolicy from
    smolvla_base) vs the stock lerobot-train path (official config.json with the R* freeze flags, make_policy +
    make_pre_post_processors with dataset stats and the official rename map). Same weights, same seed:
    max |loss diff| must be < 1e-4.
(b) VLIA: VLIASmolVLAPolicy with the intention adapter zeroed and an empty instruction vs the plain SmolVLA policy with
    an empty instruction (same weights, same seed). Reported both with the intention token on and off.

  cd ~/lerobot && VLIA_RECIPE=official PYTHONPATH=$SITEPKG:/media/dhqg/d3/vlia-official \
     /home/dhqg/lerobot/.venv/bin/python /media/dhqg/d3/vlia-official/tests/test_official_g1.py
"""
import copy
import json
import os
import sys
from pathlib import Path

import torch

os.environ.setdefault("VLIA_RECIPE", "official")
REPO = Path(__file__).resolve().parents[1]
sys.path.append(str(REPO))  # after site-packages, as in training (repo has a datasets/ folder)
sys.path.append(str(REPO / "scripts"))
import train_matched_oracle_LIBERO7D_FIXED as OURS  # noqa: E402
import train_intention_only_LIBERO7D as OURS_V  # noqa: E402
from lerobot.configs import PreTrainedConfig  # noqa: E402
from lerobot.datasets.factory import resolve_delta_timestamps  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata  # noqa: E402
from lerobot.policies.factory import make_policy, make_pre_post_processors  # noqa: E402
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402
from lerobot.utils.collate import lerobot_collate_fn  # noqa: E402
from policies.smolvla.modeling_smolvla import VLIASmolVLAPolicy  # noqa: E402

assert OURS.RECIPE == "official"
DEV = "cuda"
IDX = [0, 50000, 150000, 270000]


def loss_of(policy, batch, seed=0):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    with torch.no_grad():
        loss, _ = policy.forward(batch)
    return float(loss)


def main():
    out = {}
    # ---- ours
    cfg_o = OURS.build_base_config()
    cfg_o.device = DEV
    meta = LeRobotDatasetMetadata("lerobot/libero")
    ds = LeRobotDataset("lerobot/libero", delta_timestamps=resolve_delta_timestamps(cfg_o, meta),
                        video_backend="torchcodec", return_uint8=True)
    raw = lerobot_collate_fn([ds[i] for i in IDX])
    pre_o = OURS.build_preprocessor(cfg_o, ds.meta.stats)
    b_o = pre_o(OURS.prepare_raw_batch(copy.deepcopy(raw), [k for k in raw if k.startswith("observation.images")]))
    pol_o = SmolVLAPolicy.from_pretrained(OURS.PRETRAINED, config=cfg_o, strict=False).to(DEV).train()
    # ---- stock (lerobot-train: official config, R* freeze flags)
    cfg_s = PreTrainedConfig.from_pretrained(str(REPO / "configs"), config_file_name="recipe_R_smolvla_libero_config.json") \
        if False else None
    d = json.loads((REPO / "configs/recipe_R_smolvla_libero_config.json").read_text())
    cfg_s = copy.deepcopy(cfg_o)  # start from a SmolVLAConfig object, then overwrite every field the official file has
    for k, v in d.items():
        if k in ("type", "input_features", "output_features") or not hasattr(cfg_s, k):
            continue
        setattr(cfg_s, k, tuple(v) if isinstance(getattr(cfg_s, k), tuple) and isinstance(v, list) else v)
    cfg_s.freeze_vision_encoder, cfg_s.train_expert_only, cfg_s.train_state_proj = True, True, True  # R*
    cfg_s.pretrained_path = "lerobot/smolvla_base"
    cfg_s.device = DEV
    rename = {"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}
    pol_s = make_policy(cfg=cfg_s, ds_meta=ds.meta, rename_map=rename).to(DEV).train()
    pre_s, _ = make_pre_post_processors(
        policy_cfg=cfg_s, pretrained_path=cfg_s.pretrained_path, dataset_stats=ds.meta.stats,
        preprocessor_overrides={"device_processor": {"device": DEV},
                                "normalizer_processor": {"stats": ds.meta.stats, "features": {**cfg_s.input_features, **cfg_s.output_features},
                                                         "norm_map": cfg_s.normalization_mapping},
                                "rename_observations_processor": {"rename_map": rename}})
    stock_raw = copy.deepcopy(raw)
    for k in stock_raw:
        if k.startswith("observation.images") and stock_raw[k].dtype == torch.uint8:
            stock_raw[k] = stock_raw[k].float() / 255.0  # stock dataset returns float images in [0, 1]
    b_s = pre_s(stock_raw)
    sd_o, sd_s = pol_o.state_dict(), pol_s.state_dict()
    out["weights_max_abs_diff"] = max(float((sd_o[k].float() - sd_s[k].float()).abs().max()) for k in sd_o)
    out["batch_max_abs_diff"] = max(float((b_o[k].float() - b_s[k].float()).abs().max()) for k in b_o
                                    if torch.is_tensor(b_o[k]) and k in b_s and b_o[k].shape == b_s[k].shape)
    out["cfg_fields_differing"] = {k: (str(getattr(cfg_o, k)), str(getattr(cfg_s, k))) for k in d
                                  if hasattr(cfg_o, k) and str(getattr(cfg_o, k)) != str(getattr(cfg_s, k))}
    lo, ls = loss_of(pol_o, b_o), loss_of(pol_s, b_s)
    out.update({"loss_ours": lo, "loss_stock": ls, "loss_abs_diff": abs(lo - ls), "G1a_pass": abs(lo - ls) < 1e-4})
    # ---- (b) VLIA zero adapter + empty instruction vs plain policy + empty instruction
    raw_e = copy.deepcopy(raw)
    raw_e["task"] = [""] * len(IDX)
    b_e = pre_o(OURS.prepare_raw_batch(raw_e, [k for k in raw_e if k.startswith("observation.images")]))
    cfg_v = OURS_V.build_base_config()
    cfg_v = OURS_V.clone_vlia_config(cfg_v) if hasattr(OURS_V, "clone_vlia_config") else cfg_v
    cfg_v.device = DEV
    pol_v = VLIASmolVLAPolicy.from_pretrained(OURS.PRETRAINED, config=cfg_v, strict=False).to(DEV).train()
    for n, p in pol_v.named_parameters():
        if "intention" in n:
            p.data.zero_()
    b_v = dict(b_e)
    b_v["intention"] = torch.randn(len(IDX), 1152, device=DEV)
    l_plain = loss_of(pol_o, b_e)
    l_v_on = loss_of(pol_v, b_v)
    out.update({"loss_plain_empty": l_plain, "loss_vlia_zero_adapter_token_on": l_v_on,
                "G1b_token_on_abs_diff": abs(l_plain - l_v_on)})
    if hasattr(pol_v.config, "use_intention_token"):
        pol_v.config.use_intention_token = False
        l_v_off = loss_of(pol_v, b_v)
        out.update({"loss_vlia_token_off": l_v_off, "G1b_token_off_abs_diff": abs(l_plain - l_v_off)})
    print(json.dumps(out, indent=1))
    (REPO / "results/train_official/G1.json").write_text(json.dumps(out, indent=1))
    return 0 if out["G1a_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
