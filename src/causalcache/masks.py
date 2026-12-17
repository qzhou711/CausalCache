"""Step-layer cache masks.

A mask is a (steps, layers) matrix of states: 1 = reuse the cached block residual,
2 = compute the block. Denoising step 1 (S1) always computes every layer.
"""
import json
from pathlib import Path

import numpy as np

STEPS, LAYERS = 10, 30
CACHE, FULL = 1, 2
# The 270 candidate blocks, as (1-based denoising step, 0-based layer).
BLOCKS = [(s, l) for s in range(2, STEPS + 1) for l in range(LAYERS)]
BLOCK_INDEX = {b: i for i, b in enumerate(BLOCKS)}


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def states_from_blocks(blocks):
    states = np.full((STEPS, LAYERS), FULL, np.int8)
    for s, l in blocks:
        if (s, l) not in BLOCK_INDEX:
            raise ValueError(f"block {(s, l)} cannot be cached")
        states[s - 1, l] = CACHE
    return states


def blocks_from_states(states):
    states = check_states(states)
    return {(int(s) + 1, int(l)) for s, l in np.argwhere(states == CACHE)}


def check_states(states, budget=None):
    states = np.asarray(states)
    if states.shape != (STEPS, LAYERS) or not np.isin(states, (CACHE, FULL)).all():
        raise ValueError("mask must be a 10x30 matrix of 1 (cache) and 2 (full)")
    if not (states[0] == FULL).all():
        raise ValueError("denoising step 1 must compute every layer")
    if budget is not None and int((states == CACHE).sum()) != budget:
        raise ValueError(f"mask does not cache exactly {budget} blocks")
    return states


def save_mask(path, states, tag, **compiler):
    states = check_states(states)
    cached = int((states == CACHE).sum())
    write_json(path, dict(
        format="mddit_static_v1", tag=tag, num_inference_steps=STEPS, num_layers=LAYERS,
        state_counts=dict(skip=0, cache=cached, full=STEPS * LAYERS - cached),
        compiler=compiler, states=states.tolist()))


def load_mask(path):
    return check_states(read_json(path)["states"])
