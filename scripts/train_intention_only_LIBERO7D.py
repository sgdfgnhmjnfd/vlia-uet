from __future__ import annotations

import copy

import argparse

import json

import math

import random

import time

from pathlib import Path

import numpy as np

import torch

from torch.utils.data import DataLoader
from vlia_data.resumable_sampler import ResumableRandomSampler  # 100k: resumable data order

from lerobot.configs import PreTrainedConfig
from lerobot.configs.types import (
    PolicyFeature,
    FeatureType,
)

from lerobot.datasets.dataset_metadata import (

    LeRobotDatasetMetadata,

)

from lerobot.datasets.factory import (

    resolve_delta_timestamps,

)

from lerobot.datasets.lerobot_dataset import (

    LeRobotDataset,

)

from lerobot.policies.factory import (

    make_pre_post_processors,

)

from lerobot.policies.smolvla.configuration_smolvla import (

    SmolVLAConfig,

)

from lerobot.policies.smolvla.modeling_smolvla import (

    SmolVLAPolicy,

)

from lerobot.utils.collate import (

    lerobot_collate_fn,

)

from policies.smolvla.configuration_smolvla import (

    VLIASmolVLAConfig,

)

from policies.smolvla.modeling_smolvla import (

    VLIASmolVLAPolicy,

)

from vlia_data.libero_oracle_dataset import (

    LiberoOracleSubset,

)

PRETRAINED = "lerobot/smolvla_base"

# --- official recipe R* (Trang 28/11): VLIA_RECIPE=official; default "old" keeps the earlier runs unchanged ---
import os as _os  # noqa: E402
RECIPE = _os.environ.get("VLIA_RECIPE", "old")
assert RECIPE in ("old", "official"), RECIPE
OFFICIAL_CONFIG = Path(__file__).resolve().parents[1] / "configs/recipe_R_smolvla_libero_config.json"
OFFICIAL_DECAY_STEPS = 25000  # recipe R scheduler: cosine_decay_with_warmup, num_decay_steps
EXPECT_DATA = {"old": (88302, 335), "official": (273465, 1693)}


class FullDataset(torch.utils.data.Dataset):
    """Recipe R*: the whole lerobot/libero (1,693 episodes, 40 tasks), no oracle subset, no phase padding."""

    def __init__(self, base_dataset, **_):
        self.base_dataset = base_dataset

    @property
    def num_episodes(self):
        return self.base_dataset.num_episodes

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, i):
        return self.base_dataset[i]

    def __getattr__(self, name):
        if name == "base_dataset":
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, "base_dataset"), name)


def lerobot_cosine_lambda(step, warmup, decay, alpha):
    """Exact copy of lerobot CosineDecayWithWarmupSchedulerConfig.lr_lambda (optim/schedulers.py)."""
    if step < warmup:
        if step <= 0:
            return 1 / (warmup + 1)
        frac = 1 - step / warmup
        return (1 / (warmup + 1) - 1) * frac + 1
    s = min(step, decay)
    return (1 - alpha) * 0.5 * (1 + math.cos(math.pi * s / decay)) + alpha

# prereg v3 Stage 4: intention-only condition (empty language, z_int = so400m
# T1 embedding of the task instruction). Copy of
# train_matched_oracle_LIBERO7D_FIXED.py; only the intention_only path differs.
INTENTION_DIM = 1152
TASK_EMBEDDINGS = Path(
    "/media/dhqg/d3/vlia_outputs/libero_intention_only_v1/task_embeddings.npz"
)


class TaskIntentionDataset(torch.utils.data.Dataset):
    """Wraps LiberoOracleSubset: language -> "" and intention -> cached
    so400m T1 embedding of the original task string."""

    def __init__(self, base, emb_path=TASK_EMBEDDINGS):
        self.base = base
        d = np.load(emb_path)
        self.table = {
            str(t): torch.tensor(e, dtype=torch.float32)
            for t, e in zip(d["tasks"], d["emb"])
        }

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        sample = dict(self.base[i])
        sample["intention"] = self.table[sample["task"]].clone()
        sample["task"] = ""
        return sample

    def __getattr__(self, name):
        if name in ("base", "table"):
            raise AttributeError(name)
        return getattr(self.base, name)

LIBERO_SCHEMA_SOURCE = (
    "/media/dhqg/d3/lerobot_outputs/"
    "smolvla_libero/checkpoints/025000/pretrained_model"
)

RENAME_MAP = {

    "observation.images.image":

        "observation.images.camera1",

    "observation.images.image2":

        "observation.images.camera2",

}

DEFAULT_OUTPUT_ROOT = Path(

    "/media/dhqg/d1/vlia_outputs/"

    "oracle_matched"

)

# ============================================================

# Arguments

# ============================================================

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--condition",

        required=True,

        choices=[

            "baseline",

            "oracle",

            "intention_only",

        ],

    )

    parser.add_argument(

        "--output-root",

        type=Path,

        default=DEFAULT_OUTPUT_ROOT,

    )

    parser.add_argument(

        "--steps",

        type=int,

        default=25000,

    )

    parser.add_argument(

        "--batch-size",

        type=int,

        default=32,

    )

    parser.add_argument(

        "--lr",

        type=float,

        default=1e-4,

    )

    parser.add_argument(

        "--min-lr",

        type=float,

        default=2.5e-6,

    )

    parser.add_argument(

        "--warmup-steps",

        type=int,

        default=1000,

    )

    parser.add_argument(

        "--weight-decay",

        type=float,

        default=1e-4,

    )

    parser.add_argument(

        "--save-freq",

        type=int,

        default=1000,

    )

    parser.add_argument(

        "--log-freq",

        type=int,

        default=10,

    )

    parser.add_argument(

        "--num-workers",

        type=int,

        default=4,

    )

    parser.add_argument(

        "--seed",

        type=int,

        default=0,

    )

    parser.add_argument(

        "--resume",

        type=Path,

        default=None,

        help=(

            "Checkpoint directory to resume from. "

            "Example: "

            ".../checkpoint_005000"

        ),

    )

    parser.add_argument(

        "--dry-run",

        action="store_true",

    )

    return parser.parse_args()

# ============================================================

# Reproducibility

# ============================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(

            seed

        )

# ============================================================

# Configuration

# ============================================================

def clone_vlia_config(base_cfg):

    kwargs = {}

    for field in (

        base_cfg

        .__dataclass_fields__

        .values()

    ):

        if field.init:

            kwargs[field.name] = getattr(

                base_cfg,

                field.name,

            )

    return VLIASmolVLAConfig(

        **kwargs,

        use_intention_token=True,

        intention_dim=INTENTION_DIM,

    )

def build_base_config():
    # Start from the original pretrained SmolVLA base so both
    # matched branches have exactly the same initialization.
    cfg = (
        PreTrainedConfig
        .from_pretrained(
            pretrained_name_or_path=(
                PRETRAINED
            ),
        )
    )

    if not isinstance(
        cfg,
        SmolVLAConfig,
    ):
        raise TypeError(
            "Expected SmolVLAConfig, "
            f"got {type(cfg)}"
        )

    # The generic smolvla_base config carries a 6-D action schema.
    # LIBERO uses a 7-D action and the standard LIBERO SmolVLA
    # config also includes one synthetic empty camera. Copy only
    # this dataset-specific schema; weights still come from
    # PRETRAINED when the policy is constructed below.
    #
    # IMPORTANT: the current LeRobot PreTrainedConfig.from_pretrained()
    # path is routed through Hugging Face Hub validation and therefore
    # treats an absolute local path as a repo id. Load the local
    # config.json explicitly instead.
    libero_config_path = (
        (OFFICIAL_CONFIG if RECIPE == "official" else Path(LIBERO_SCHEMA_SOURCE) / "config.json")
    )

    if not libero_config_path.is_file():
        raise FileNotFoundError(
            "LIBERO schema config not found: "
            f"{libero_config_path}"
        )

    with libero_config_path.open(
        "r",
        encoding="utf-8",
    ) as f:
        libero_config_dict = json.load(f)

    # The JSON config stores feature specs as plain dictionaries, but
    # SmolVLAConfig expects PolicyFeature objects. Reconstruct the
    # exact LeRobot feature objects before assigning them.
    def parse_policy_features(feature_dict):
        return {
            name: PolicyFeature(
                type=FeatureType(spec["type"]),
                shape=tuple(spec["shape"]),
            )
            for name, spec in feature_dict.items()
        }

    libero_input_features = parse_policy_features(
        libero_config_dict["input_features"]
    )
    libero_output_features = parse_policy_features(
        libero_config_dict["output_features"]
    )
    libero_empty_cameras = libero_config_dict.get(
        "empty_cameras",
        0,
    )

    # IMPORTANT:
    # Keep the existing cfg.input_features / cfg.output_features
    # dictionaries created by SmolVLAConfig. Updating them in-place
    # preserves the PolicyFeature objects expected by LeRobot.

    cfg.input_features.clear()
    cfg.input_features.update(
        copy.deepcopy(libero_input_features)
    )

    cfg.output_features.clear()
    cfg.output_features.update(
        copy.deepcopy(libero_output_features)
    )

    cfg.empty_cameras = libero_empty_cameras
    cfg.push_to_hub = False

    # Frozen matched experiment protocol.
    cfg.num_vlm_layers = 16
    cfg.resize_imgs_with_padding = (
        512,
        512,
    )
    cfg.chunk_size = 50
    cfg.n_action_steps = 50
    if RECIPE == "official":  # R*: VLM frozen as in the paper (Trang 28/11)
        cfg.freeze_vision_encoder = True
        cfg.train_expert_only = True
        cfg.train_state_proj = True

    action_shape = tuple(
        cfg.output_features[
            "action"
        ].shape
    )
    if action_shape != (7,):
        raise RuntimeError(
            "LIBERO policy action schema must be 7-D, "
            f"got {action_shape}"
        )

    if cfg.empty_cameras != (0 if RECIPE == "official" else 1):
        raise RuntimeError(
            "Expected empty_cameras=1 for standard "
            f"LIBERO SmolVLA schema, got {cfg.empty_cameras}"
        )

    return cfg


# ============================================================
# Preprocessing
# ============================================================


def build_preprocessor(

    cfg,

    stats,

):

    overrides = {

        "device_processor": {

            "device":

                cfg.device,

        },

        "normalizer_processor": {

            "stats":

                stats,

            "features": {

                **cfg.input_features,

                **cfg.output_features,

            },

            "norm_map":

                cfg.normalization_mapping,

        },

        "rename_observations_processor": {

            "rename_map":

                RENAME_MAP,

        },

    }

    preprocessor, _ = (

        make_pre_post_processors(

            policy_cfg=cfg,

            pretrained_path=PRETRAINED,

            dataset_stats=stats,

            preprocessor_overrides=(

                overrides

            ),

        )

    )

    return preprocessor

def prepare_raw_batch(

    batch,

    camera_keys,

):

    for key in camera_keys:

        if (

            key in batch

            and batch[key].dtype

            == torch.uint8

        ):

            batch[key] = (

                batch[key].float()

                / 255.0

            )

    return batch

# ============================================================

# Learning-rate schedule

# ============================================================

def lr_scale(

    step,

    total_steps,

    warmup_steps,

    min_lr_ratio,

):

    """

    Linear warmup followed by cosine decay.

    """

    if (

        warmup_steps > 0

        and step < warmup_steps

    ):

        return max(

            1e-8,

            float(step + 1)

            / float(warmup_steps),

        )

    if total_steps <= warmup_steps:

        return 1.0

    progress = (

        step - warmup_steps

    ) / (

        total_steps - warmup_steps

    )

    progress = min(

        max(

            progress,

            0.0,

        ),

        1.0,

    )

    cosine = (

        0.5

        * (

            1.0

            + math.cos(

                math.pi * progress

            )

        )

    )

    return (

        min_lr_ratio

        + (

            1.0

            - min_lr_ratio

        )

        * cosine

    )

# ============================================================

# Checkpoint utilities

# ============================================================

def save_checkpoint(

    output_dir,

    step,

    policy,

    optimizer,

    scheduler,

    args,

    running_info,

):

    ckpt_dir = (

        output_dir

        / (f"{step:06d}" if _os.environ.get("VLIA_FLAT_CKPT") else f"checkpoint_{step:06d}")  # Kaggle pack layout

    )

    ckpt_dir.mkdir(

        parents=True,

        exist_ok=True,

    )

    policy.save_pretrained(

        ckpt_dir

        / "pretrained_model"

    )

    state = {

        "step":

            step,

        "optimizer":

            optimizer.state_dict(),

        "scheduler":

            scheduler.state_dict(),

        "args":

            vars(args),

        "running_info":

            running_info,

    }

    torch.save(

        state,

        ckpt_dir

        / "training_state.pt",

    )

    print(

        f"[checkpoint] {ckpt_dir}",

        flush=True,

    )

def load_resume_state(

    resume_dir,

):

    if resume_dir is None:

        return None

    resume_dir = Path(

        resume_dir

    )

    if not resume_dir.exists():

        raise FileNotFoundError(

            "Resume checkpoint does not "

            f"exist: {resume_dir}"

        )

    model_dir = (

        resume_dir

        / "pretrained_model"

    )

    state_path = (

        resume_dir

        / "training_state.pt"

    )

    if not model_dir.exists():

        raise FileNotFoundError(

            "Missing pretrained_model "

            f"directory: {model_dir}"

        )

    if not state_path.exists():

        raise FileNotFoundError(

            "Missing training_state.pt: "

            f"{state_path}"

        )

    state = torch.load(

        state_path,

        map_location="cpu",

        weights_only=False,

    )

    if "step" not in state:

        raise KeyError(

            "Resume state missing 'step'."

        )

    if "optimizer" not in state:

        raise KeyError(

            "Resume state missing "

            "'optimizer'."

        )

    if "scheduler" not in state:

        raise KeyError(

            "Resume state missing "

            "'scheduler'."

        )

    return {

        "dir":

            resume_dir,

        "model_dir":

            model_dir,

        "state":

            state,

    }

def validate_resume_protocol(

    args,

    resume_state,

):

    """

    Ensure important training settings have not changed

    between the original run and resumed run.

    """

    if resume_state is None:

        return

    saved_args = (

        resume_state[

            "state"

        ].get(

            "args",

            {},

        )

    )

    keys = [

        "condition",

        "steps",

        "batch_size",

        "lr",

        "min_lr",

        "warmup_steps",

        "weight_decay",

        "seed",

    ]

    for key in keys:

        if key not in saved_args:

            continue

        current_value = getattr(

            args,

            key,

        )

        saved_value = saved_args[

            key

        ]

        if current_value != saved_value:

            raise ValueError(

                "Resume protocol mismatch "

                f"for '{key}': "

                f"checkpoint={saved_value}, "

                f"current={current_value}"

            )

def move_optimizer_state_to_device(

    optimizer,

    device,

):

    """

    torch.load(..., map_location='cpu') loads optimizer

    tensors onto CPU. Move them back to the policy device.

    """

    device = torch.device(

        device

    )

    for state in (

        optimizer.state.values()

    ):

        for key, value in list(

            state.items()

        ):

            if torch.is_tensor(

                value

            ):

                state[key] = value.to(

                    device

                )

def load_existing_history(

    output_dir,

):

    history_path = (

        output_dir

        / "history.json"

    )

    if not history_path.exists():

        return []

    with history_path.open(

        "r",

        encoding="utf-8",

    ) as f:

        history = json.load(

            f

        )

    if not isinstance(

        history,

        list,

    ):

        raise TypeError(

            "history.json must contain "

            "a list."

        )

    return history

# ============================================================

# Main

# ============================================================

def main():

    args = parse_args()
    if args.condition != "intention_only":
        raise SystemExit("this copy only runs --condition intention_only (INTENTION_DIM=1152)")

    if args.dry_run:

        if args.resume is not None:

            raise ValueError(

                "--dry-run cannot be used "

                "with --resume."

            )

        args.steps = 2

        args.batch_size = min(

            args.batch_size,

            2,

        )

        args.num_workers = 0

        args.save_freq = 1

        args.log_freq = 1

    # --------------------------------------------------------

    # Load resume metadata before constructing policy.

    # --------------------------------------------------------

    resume_state = (

        load_resume_state(

            args.resume

        )

    )

    validate_resume_protocol(

        args,

        resume_state,

    )

    set_seed(

        args.seed

    )

    output_dir = (

        args.output_root

        / args.condition

        / f"seed_{args.seed}"

    )
    if _os.environ.get("VLIA_FLAT_CKPT"):  # Kaggle pack: checkpoints directly under --output-root/<step 6 digits>/
        output_dir = args.output_root

    output_dir.mkdir(

        parents=True,

        exist_ok=True,

    )

    print(

        "=" * 72

    )

    print(

        "MATCHED SMOLVLA / "

        "ORACLE VLIA TRAINING"

    )

    print(

        "=" * 72

    )

    print(

        "condition:",

        args.condition,

    )

    print(

        "output:",

        output_dir,

    )

    print(

        "seed:",

        args.seed,

    )

    print(

        "steps:",

        args.steps,

    )

    print(

        "batch_size:",

        args.batch_size,

    )

    print(

        "lr:",

        args.lr,

    )

    print(

        "warmup_steps:",

        args.warmup_steps,

    )

    if resume_state is not None:

        print(

            "resume:",

            resume_state["dir"],

        )

    print()

    # --------------------------------------------------------

    # Config

    # --------------------------------------------------------

    base_cfg = (

        build_base_config()

    )

    if args.condition == "baseline":

        policy_cfg = base_cfg

    else:

        policy_cfg = (

            clone_vlia_config(

                base_cfg

            )

        )

    print(

        "device:",

        policy_cfg.device,

    )

    print(

        "num_vlm_layers:",

        policy_cfg.num_vlm_layers,

    )

    print(

        "resize:",

        policy_cfg

        .resize_imgs_with_padding,

    )

    print(

        "chunk_size:",

        policy_cfg.chunk_size,

    )

    print()

    print("policy state feature:", policy_cfg.input_features.get("observation.state"))
    print("policy action feature:", policy_cfg.output_features.get("action"))
    print("empty_cameras:", policy_cfg.empty_cameras)
    print(
        "policy cameras:",
        [
            key
            for key in policy_cfg.input_features
            if "observation.images" in key
        ],
    )
    print()

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    print(

        "Building matched LIBERO-10 "

        "canonical dataset..."

    )

    meta = (
        LeRobotDatasetMetadata(
            "lerobot/libero"
        )
    )

    dataset_action_shape = tuple(
        meta.features["action"]["shape"]
    )
    policy_action_shape = tuple(
        policy_cfg.output_features["action"].shape
    )

    if dataset_action_shape != (7,):
        raise RuntimeError(
            "lerobot/libero action metadata must be 7-D, "
            f"got {dataset_action_shape}"
        )

    if policy_action_shape != dataset_action_shape:
        raise RuntimeError(
            "Policy/dataset action schema mismatch: "
            f"policy={policy_action_shape}, "
            f"dataset={dataset_action_shape}"
        )

    delta_timestamps = (

        resolve_delta_timestamps(

            base_cfg,

            meta,

        )

    )

    base_dataset = (

        LeRobotDataset(

            "lerobot/libero",

            delta_timestamps=(

                delta_timestamps

            ),

            video_backend=(

                "torchcodec"

            ),

            return_uint8=True,

        )

    )

    dataset = (

        (FullDataset if RECIPE == "official" else LiberoOracleSubset)(

            base_dataset=(

                base_dataset

            ),

            add_intention=(

                args.condition

                == "oracle"

            ),

            semantic_action_padding=True,

        )

    )

    if len(dataset) != EXPECT_DATA[RECIPE][0]:

        raise RuntimeError(

            "Expected 88302 canonical "

            f"frames, got {len(dataset)}"

        )

    if dataset.num_episodes != EXPECT_DATA[RECIPE][1]:

        raise RuntimeError(

            "Expected 335 canonical "

            "episodes, got "

            f"{dataset.num_episodes}"

        )

    if args.condition == "intention_only":
        dataset = TaskIntentionDataset(dataset)
        print("intention_only: language emptied; z_int from", TASK_EMBEDDINGS)

    print(

        "canonical frames:",

        len(dataset),

    )

    print(

        "canonical episodes:",

        dataset.num_episodes,

    )

    collate_fn = (

        lerobot_collate_fn

        if base_dataset.meta

        .has_language_columns

        else None

    )

    loader_generator = (

        torch.Generator()

    )

    loader_generator.manual_seed(

        args.seed

    )

    # 100k: same draws as shuffle=True with this generator; on resume the data order continues (see resumable_sampler.py)
    train_sampler = ResumableRandomSampler(dataset, loader_generator)

    loader = DataLoader(

        dataset,

        batch_size=(

            args.batch_size

        ),

        sampler=train_sampler,

        num_workers=(

            args.num_workers

        ),

        collate_fn=(

            collate_fn

        ),

        drop_last=True,

        pin_memory=True,

        persistent_workers=(

            args.num_workers > 0

        ),

        generator=(

            loader_generator

        ),

    )

    # --------------------------------------------------------

    # Preprocessor

    # --------------------------------------------------------

    preprocessor = (

        build_preprocessor(

            policy_cfg,

            base_dataset.meta.stats,

        )

    )

    # --------------------------------------------------------

    # Policy

    # --------------------------------------------------------

    print()

    print(

        "Loading policy..."

    )

    set_seed(

        args.seed

    )

    if resume_state is None:

        policy_source = (

            PRETRAINED

        )

        print(

            "policy source:",

            PRETRAINED,

        )

    else:

        policy_source = (

            resume_state[

                "model_dir"

            ]

        )

        print(

            "policy source:",

            policy_source,

        )

    if args.condition == "baseline":

        policy = (

            SmolVLAPolicy

            .from_pretrained(

                policy_source,

                config=policy_cfg,

                strict=False,

            )

        )

    else:

        policy = (

            VLIASmolVLAPolicy

            .from_pretrained(

                policy_source,

                config=policy_cfg,

                strict=False,

            )

        )

    policy.train()

    # --------------------------------------------------------

    # Optimizer / scheduler

    # --------------------------------------------------------

    trainable_params = [

        p

        for p in policy.parameters()

        if p.requires_grad

    ]

    optimizer = torch.optim.AdamW(

        trainable_params,

        lr=args.lr,

        weight_decay=(

            args.weight_decay

        ),

        betas=((0.9, 0.95) if RECIPE == "official" else (0.9, 0.999)),  # R*: betas (0.9, 0.95); old = torch default
        eps=1e-8,
    )

    min_lr_ratio = (

        args.min_lr

        / args.lr

    )

    scheduler = (

        torch.optim.lr_scheduler

        .LambdaLR(

            optimizer,

            lr_lambda=lambda s: (

                lr_scale(

                    s,

                    args.steps,

                    args.warmup_steps,

                    min_lr_ratio,

                )

            ),

        )

    )

    if RECIPE == "official":  # R*: LeRobot cosine_decay_with_warmup (warmup 1k, decay 25k, min 2.5e-6)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lambda s: lerobot_cosine_lambda(s, args.warmup_steps, OFFICIAL_DECAY_STEPS, args.min_lr / args.lr))
    n_trainable = sum(

        p.numel()

        for p in trainable_params

    )

    print(

        "trainable parameters:",

        n_trainable,

    )

    if args.condition in ("oracle", "intention_only"):

        adapter_params = sum(

            p.numel()

            for p in (

                policy.model

                .intention_adapter

                .parameters()

            )

        )

        print(

            "intention adapter params:",

            adapter_params,

        )

        if adapter_params != INTENTION_DIM * 960 + 960:

            raise RuntimeError(

                "Unexpected intention "

                "adapter parameter count."

            )

    # --------------------------------------------------------

    # Restore optimizer/scheduler state.

    # --------------------------------------------------------

    if resume_state is not None:

        state = resume_state[

            "state"

        ]

        optimizer.load_state_dict(

            state["optimizer"]

        )

        move_optimizer_state_to_device(

            optimizer,

            policy_cfg.device,

        )

        scheduler.load_state_dict(

            state["scheduler"]

        )

        print(

            "optimizer state: restored"

        )

        print(

            "scheduler state: restored"

        )

    # --------------------------------------------------------

    # Protocol

    # --------------------------------------------------------

    protocol = {

        "condition":

            args.condition,

        "recipe": RECIPE,  # official recipe R* or old

        "dataset":

            "lerobot/libero",

        "canonical_frames":

            88302,

        "canonical_episodes":

            335,

        "semantic_action_padding":

            True,

        "pretrained":

            PRETRAINED,

        "num_vlm_layers":

            16,

        "resize":

            [512, 512],

        "chunk_size":

            50,

        "n_action_steps":

            50,

        "seed":

            args.seed,

        "steps":

            args.steps,

        "batch_size":

            args.batch_size,

        "optimizer":

            "AdamW",

        "lr":

            args.lr,

        "weight_decay":

            args.weight_decay,

        "scheduler":

            (

                "linear_warmup_"

                "cosine_decay"

            ),

        "warmup_steps":

            args.warmup_steps,

        "min_lr":

            args.min_lr,

    }

    protocol_path = (

        output_dir

        / "protocol.json"

    )

    if not protocol_path.exists():

        with protocol_path.open(

            "w",

            encoding="utf-8",

        ) as f:

            json.dump(

                protocol,

                f,

                indent=2,

            )

    # --------------------------------------------------------

    # Initial training state

    # --------------------------------------------------------

    if resume_state is None:

        step = 0

        epoch = 0

        loss_window = []

        log_history = []

        elapsed_offset = 0.0

        loss_value = float(

            "nan"

        )

    else:

        state = resume_state[

            "state"

        ]

        step = int(

            state["step"]

        )

        running_info = (

            state.get(

                "running_info",

                {},

            )

        )

        epoch = int(

            running_info.get(

                "epoch",

                0,

            )

        )

        loss_value = float(

            running_info.get(

                "loss",

                float("nan"),

            )

        )

        log_history = (

            load_existing_history(

                output_dir

            )

        )

        loss_window = [

            float(record["loss"])

            for record in (

                log_history[-100:]

            )

            if "loss" in record

        ]

        if log_history:

            elapsed_offset = float(

                log_history[-1].get(

                    "elapsed_s",

                    0.0,

                )

            )

        else:

            elapsed_offset = float(

                running_info.get(

                    "elapsed_s",

                    0.0,

                )

            )

        print()

        print(

            "=" * 72

        )

        print(

            "RESUME STATE"

        )

        print(

            "=" * 72

        )

        print(

            "resume step:",

            step,

        )

        print(

            "resume epoch:",

            epoch,

        )

        print(

            "previous history records:",

            len(log_history),

        )

        print(

            "current lr:",

            optimizer

            .param_groups[0]["lr"],

        )

        if step >= args.steps:

            print(

                "Checkpoint already reached "

                f"target steps={args.steps}."

            )

    # --------------------------------------------------------

    # Training

    # --------------------------------------------------------

    session_start_time = (

        time.time()

    )

    print()

    print(

        "=" * 72

    )

    print(

        "TRAINING"

    )

    print(

        "=" * 72

    )

    # 100k: continue the data order after a resume (indices only); the epoch counter follows the data
    if step > 0:
        _ep_done, _skip = train_sampler.fast_forward(step, len(loader), args.batch_size)
        epoch = _ep_done
        print(f"data order: resume at step {step}: replay {_ep_done} finished epochs, skip {_skip} batches of the current epoch")

    while step < args.steps:

        epoch += 1

        for raw_batch in loader:

            if step >= args.steps:

                break

            raw_batch = (

                prepare_raw_batch(

                    raw_batch,

                    base_dataset

                    .meta

                    .camera_keys,

                )

            )

            # ------------------------------------------------

            # Preserve Oracle intention.

            # ------------------------------------------------

            oracle_intention = None

            if args.condition in ("oracle", "intention_only"):

                if (

                    "intention"

                    not in raw_batch

                ):

                    raise RuntimeError(

                        "Oracle batch missing "

                        "intention."

                    )

                oracle_intention = (

                    raw_batch[

                        "intention"

                    ]

                )

            batch = (

                preprocessor(

                    raw_batch

                )

            )

            if args.condition in ("oracle", "intention_only"):

                if (

                    "intention"

                    not in batch

                ):

                    batch[

                        "intention"

                    ] = (

                        oracle_intention

                        .to(

                            policy_cfg.device

                        )

                    )

                if (

                    batch[

                        "intention"

                    ].shape[-1]

                    != INTENTION_DIM

                ):

                    raise RuntimeError(

                        "Invalid oracle "

                        "intention shape: "

                        f"{tuple(batch['intention'].shape)}"

                    )

            else:

                if "intention" in batch:

                    raise RuntimeError(

                        "Baseline batch "

                        "unexpectedly contains "

                        "intention."

                    )

            optimizer.zero_grad(

                set_to_none=True

            )

            # ------------------------------------------------

            # Matched per-step stochasticity.

            # ------------------------------------------------

            step_seed = (

                args.seed

                + step

                + 100000

            )

            torch.manual_seed(

                step_seed

            )

            if torch.cuda.is_available():

                torch.cuda.manual_seed_all(

                    step_seed

                )

            # ------------------------------------------------

            # Forward / backward.

            # ------------------------------------------------

            loss, info = (

                policy(

                    batch

                )

            )

            if not torch.isfinite(

                loss

            ):

                raise RuntimeError(

                    "Non-finite loss "

                    f"at step {step}: "

                    f"{loss}"

                )

            loss.backward()

            if RECIPE == "official":  # R*: grad clip norm 10
                torch.nn.utils.clip_grad_norm_(trainable_params, 10.0)
            optimizer.step()

            scheduler.step()

            step += 1

            loss_value = float(

                loss

                .detach()

                .cpu()

            )

            loss_window.append(

                loss_value

            )

            if len(loss_window) > 100:

                loss_window.pop(0)

            # ------------------------------------------------

            # Logging.

            # ------------------------------------------------

            if (

                step == 1

                or step

                % args.log_freq

                == 0

            ):

                elapsed = (

                    elapsed_offset

                    + (

                        time.time()

                        - session_start_time

                    )

                )

                avg_loss = (

                    sum(

                        loss_window

                    )

                    / len(

                        loss_window

                    )

                )

                current_lr = (

                    optimizer

                    .param_groups[0]

                    ["lr"]

                )

                record = {

                    "step":

                        step,

                    "epoch":

                        epoch,

                    "loss":

                        loss_value,

                    "loss_100":

                        avg_loss,

                    "lr":

                        current_lr,

                    "elapsed_s":

                        elapsed,

                }

                if (

                    args.condition

                    in ("oracle", "intention_only")

                ):

                    adapter_grad = 0.0

                    for p in (

                        policy.model

                        .intention_adapter

                        .parameters()

                    ):

                        if p.grad is not None:

                            adapter_grad += (

                                float(

                                    p.grad

                                    .detach()

                                    .norm()

                                    .cpu()

                                )

                            )

                    record[

                        "adapter_grad_sum"

                    ] = (

                        adapter_grad

                    )

                log_history.append(

                    record

                )

                msg = (

                    f"step {step:06d} | "

                    f"epoch {epoch:03d} | "

                    f"loss "

                    f"{loss_value:.6f} | "

                    f"loss100 "

                    f"{avg_loss:.6f} | "

                    f"lr "

                    f"{current_lr:.8f}"

                )

                if (

                    args.condition

                    in ("oracle", "intention_only")

                ):

                    msg += (

                        " | adapter_grad "

                        f"{record['adapter_grad_sum']:.6f}"

                    )

                print(

                    msg,

                    flush=True,

                )

            # ------------------------------------------------

            # Checkpoint.

            # ------------------------------------------------

            if (

                step

                % args.save_freq

                == 0

                or step

                == args.steps

            ):

                elapsed = (

                    elapsed_offset

                    + (

                        time.time()

                        - session_start_time

                    )

                )

                save_checkpoint(

                    output_dir=(

                        output_dir

                    ),

                    step=step,

                    policy=policy,

                    optimizer=optimizer,

                    scheduler=scheduler,

                    args=args,

                    running_info={

                        "epoch":

                            epoch,

                        "loss":

                            loss_value,

                        "elapsed_s":

                            elapsed,

                    },

                )

                history_path = (

                    output_dir

                    / "history.json"

                )

                with history_path.open(

                    "w",

                    encoding="utf-8",

                ) as f:

                    json.dump(

                        log_history,

                        f,

                        indent=2,

                    )

    # --------------------------------------------------------

    # Final summary

    # --------------------------------------------------------

    total_time = (

        elapsed_offset

        + (

            time.time()

            - session_start_time

        )

    )

    summary = {

        "condition":

            args.condition,

        "steps":

            step,

        "epochs_seen":

            epoch,

        "final_loss":

            loss_value,

        "total_time_s":

            total_time,

        "output_dir":

            str(

                output_dir

            ),

        "resumed":

            (

                args.resume

                is not None

            ),

        "resume_source":

            (

                str(args.resume)

                if args.resume

                is not None

                else None

            ),

    }

    summary_path = (

        output_dir

        / "summary.json"

    )

    with summary_path.open(

        "w",

        encoding="utf-8",

    ) as f:

        json.dump(

            summary,

            f,

            indent=2,

        )

    print()

    print(

        "=" * 72

    )

    print(

        "TRAINING COMPLETE"

    )

    print(

        "=" * 72

    )

    print(

        json.dumps(

            summary,

            indent=2,

        )

    )

if __name__ == "__main__":

    main()
