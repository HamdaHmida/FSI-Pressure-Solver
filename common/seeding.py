"""Seeding utilities. Call ``set_seed`` at the start of every experiment entry point."""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int, deterministic_torch: bool = True) -> np.random.Generator:
    """Seed python, numpy and (if installed) torch. Returns a numpy Generator.

    Prefer passing the returned Generator around explicitly over relying on global state.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002  (legacy global state for third-party libs)
    try:
        import torch

        torch.manual_seed(seed)
        if deterministic_torch:
            torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass
    return np.random.default_rng(seed)
