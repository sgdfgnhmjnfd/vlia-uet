"""Stage 21: LIBERO-Goal subset of `lerobot/libero` (task_index 10-19), all 428 demonstrations.

Drop-in for LiberoOracleSubset (same constructor keywords, same sample format) for the two Stage 21 models,
neither of which uses oracle phases (Trang, STOP A 27/11: use all 428 demos, no phase filter). Differences:
- every frame of every LIBERO-Goal episode is used (LIBERO-10 runs: 335/379 episodes after the oracle phase filter);
- no semantic (phase-boundary) action padding: there are no phases, so a chunk is padded only at the episode end
  (native LeRobot `action_is_pad`), which is what semantic padding reduces to with one phase per episode.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

GOAL_TASKS = range(10, 20)
GOAL_FRAMES = 52042
GOAL_EPISODES = 428


class LiberoGoalSubset(Dataset):
    def __init__(self, base_dataset, add_intention=False, semantic_action_padding=True, verify_index=True, **_):
        super().__init__()
        if add_intention:
            raise ValueError("LiberoGoalSubset has no oracle intentions (use the task-embedding wrapper)")
        self.base_dataset = base_dataset
        self.verify_index = bool(verify_index)
        hf = base_dataset.hf_dataset
        task = np.asarray(hf["task_index"]).reshape(-1)
        ep = np.asarray(hf["episode_index"]).reshape(-1)
        keep = np.isin(task, list(GOAL_TASKS))
        self.canonical_indices = torch.as_tensor(np.nonzero(keep)[0], dtype=torch.long)
        self._num_episodes = int(len(np.unique(ep[keep])))
        if len(self.canonical_indices) == 0:
            raise ValueError("no LIBERO-Goal frames (task_index 10-19) found")

    @property
    def num_frames(self):
        return len(self.canonical_indices)

    @property
    def num_episodes(self):
        return self._num_episodes

    def __len__(self):
        return len(self.canonical_indices)

    def get_base_index(self, subset_index):
        return int(self.canonical_indices[subset_index].item())

    def __getitem__(self, subset_index):
        base_index = self.get_base_index(subset_index)
        sample = dict(self.base_dataset[base_index])
        if self.verify_index:
            gi = sample["index"]
            gi = int(gi.item()) if isinstance(gi, torch.Tensor) else int(gi)
            if gi != base_index:
                raise RuntimeError(f"global index differs from row index: base={base_index}, sample={gi}")
        return sample

    def __getattr__(self, name: str) -> Any:
        if name == "base_dataset":
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, "base_dataset"), name)
