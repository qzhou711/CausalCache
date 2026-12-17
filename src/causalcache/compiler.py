"""Unary compilation and exact pair refinement on top of calibration costs."""
from itertools import combinations

import numpy as np

from .masks import BLOCKS, blocks_from_states, states_from_blocks
from .solver import cvar, solve_cvar_milp

POSE = slice(0, 2)  # position and orientation components; gripper aperture is recorded but unused


def component_scales(components):
    """Mean singleton energy of position and orientation, shape (2,)."""
    scales = np.asarray(components)[..., POSE].mean(axis=(0, 1))
    if not (scales > 0).all():
        raise ValueError("degenerate calibration components")
    return scales


def ee_pose_cost(components, scales):
    """Equal-weight normalized EE-Pose loss; works on any (..., >=2) component array."""
    return (np.asarray(components)[..., POSE] / scales).mean(axis=-1)


def compile_unary(costs, budget, max_consecutive_cache=None):
    # A single global factor improves conditioning and does not change the optimum.
    scale = float(costs[costs > 0].mean())
    selected, report = solve_cvar_milp(costs / scale, budget,
                                       max_consecutive_cache=max_consecutive_cache)
    return states_from_blocks(selected), report


def propose_moves(costs, states, count=8, boundary=4):
    """Endpoint-disjoint swaps around a compiled mask.

    A move restores one cached block and caches one computed block, so the budget is kept.
    The first `boundary` moves have the lowest surrogate CVaR; the rest also prefer step
    pairs that no earlier move covers.
    """
    flat = np.asarray(states)[1:].ravel()
    chosen, available = np.flatnonzero(flat == 1), np.flatnonzero(flat == 2)
    anchor = costs[:, chosen].sum(axis=1)
    tail = int(round(len(costs) * 0.1))
    if tail < 1 or not np.isclose(tail, len(costs) * 0.1):
        tail = None  # CVaR90 is not a plain average of the k largest episodes
    ranked = []
    for restored in chosen:
        values = anchor[:, None] - costs[:, restored, None] + costs[:, available]
        risk = (np.partition(values, -tail, axis=0)[-tail:].mean(axis=0) if tail
                else np.array([cvar(v) for v in values.T]))
        ranked += [(float(r), float(m), int(restored), int(a))
                   for r, m, a in zip(risk, values.mean(axis=0), available)]
    ranked.sort()
    moves, used, step_pairs = [], set(), set()
    for slot in range(count):
        eligible = [r for r in ranked if r[2] not in used and r[3] not in used]
        if slot >= boundary:
            eligible = [r for r in eligible
                        if (BLOCKS[r[2]][0], BLOCKS[r[3]][0]) not in step_pairs] or eligible
        if not eligible:
            raise RuntimeError("not enough disjoint swaps")
        _, _, restored, cached = eligible[0]
        used.update((restored, cached))
        step_pairs.add((BLOCKS[restored][0], BLOCKS[cached][0]))
        moves.append(dict(restored=list(BLOCKS[restored]), cached=list(BLOCKS[cached])))
    return moves


def apply_moves(states, moves):
    selected = blocks_from_states(states)
    removed = {tuple(m["restored"]) for m in moves}
    added = {tuple(m["cached"]) for m in moves}
    if len(removed) != len(moves) or len(added) != len(moves):
        raise ValueError("moves must have disjoint endpoints")
    if not removed <= selected or added & selected:
        raise ValueError("moves do not match the anchor mask")
    return states_from_blocks(selected - removed | added)


def candidate_masks(states, moves):
    """Anchor, every single move, and every pair of moves: 37 masks for eight moves."""
    return {subset: apply_moves(states, [moves[i] for i in subset])
            for size in range(3) for subset in combinations(range(len(moves)), size)}


def select_candidate(episode_costs, max_moves=2):
    """Pick the measured-best candidate by (CVaR90, mean, fewer moves, move order).

    episode_costs: {move subset: per-episode EE-Pose loss of the complete mask}.
    max_moves=1 gives the Conditional variant, max_moves=2 gives Exact Pair.
    """
    return min((s for s in episode_costs if len(s) <= max_moves),
               key=lambda s: (cvar(episode_costs[s]), float(np.mean(episode_costs[s])), len(s), s))


def profile(states):
    """Number of computed layers per denoising step."""
    return (np.asarray(states) == 2).sum(axis=1).tolist()


