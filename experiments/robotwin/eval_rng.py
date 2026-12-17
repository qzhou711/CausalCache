"""Preserve the environment RNG across instruction recording and replay."""
from __future__ import annotations

import numpy as np


def capture_numpy_rng() -> dict:
    name, keys, position, has_gauss, cached = np.random.get_state()
    return dict(generator=name, keys=keys.tolist(), position=int(position),
                has_gauss=int(has_gauss), cached_gaussian=float(cached))


def restore_instruction_rng(record: dict) -> str:
    state = record.get("post_instruction_numpy_rng")
    if state is not None:
        np.random.set_state((state["generator"], np.asarray(state["keys"], np.uint32),
                             state["position"], state["has_gauss"], state["cached_gaussian"]))
        return "restored"
    count = record.get("legacy_instruction_choice_count")
    if count is not None:
        if not isinstance(count, int) or count < 1:
            raise ValueError("invalid legacy instruction choice count")
        # Legacy generation uses Python random; only its final choice consumes NumPy.
        np.random.choice(count)
        return "legacy_advanced"
    return "legacy_unchanged"
