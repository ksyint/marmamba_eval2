"""Deterministic seeding.

Evaluation is deterministic given a checkpoint, but LPIPS instantiates a VGG
backbone and cuDNN picks algorithms adaptively, so the seed plus
``deterministic`` still matter if you want bit-identical repeats.
"""

from __future__ import annotations

import os
import random

import numpy as np


def seed_everything(seed: int = 19, deterministic: bool = False) -> int:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:
        return seed

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True
    return seed
