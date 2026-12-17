"""The published masks must follow from the published calibration costs."""
from pathlib import Path

import numpy as np
import pytest

from causalcache.calibrate import load_costs
from causalcache.compiler import candidate_masks, compile_unary, ee_pose_cost, propose_moves, select_candidate
from causalcache.masks import load_mask, read_json, states_from_blocks
from causalcache.solver import cvar, solve_cvar_milp

ROOT = Path(__file__).resolve().parents[1]
ART, MASKS = ROOT / "artifacts/robotwin", ROOT / "masks/robotwin"
COSTS, SCALES = load_costs(ART / "singleton_costs.npz")


@pytest.mark.parametrize("path", sorted((MASKS / "unary").glob("*.json")), ids=lambda p: p.stem)
def test_unary_masks_recompile(path):
    states = load_mask(path)
    compiled, _ = compile_unary(COSTS, int(path.stem.split("_b")[1]))
    np.testing.assert_array_equal(compiled, states)


@pytest.mark.parametrize("variant,max_moves", [("exact_pair", 2), ("conditional", 1)])
@pytest.mark.parametrize("budget", [210, 220, 230, 240, 245])
def test_refined_masks_reselect(budget, variant, max_moves):
    anchor = load_mask(MASKS / f"unary/ee_pose_b{budget}.json")
    masks = candidate_masks(anchor, propose_moves(COSTS, anchor))
    with np.load(ART / f"candidate_costs_b{budget}.npz") as data:
        tags, losses = [str(t) for t in data["tags"]], ee_pose_cost(data["components"], SCALES)
    tag = lambda s: "anchor" if not s else "swap_" + "_".join(f"{i:02d}" for i in s)
    best = select_candidate({s: losses[:, tags.index(tag(s))] for s in masks}, max_moves)
    path = MASKS / f"{variant}/ee_pose_b{budget}.json"
    np.testing.assert_array_equal(masks[best], load_mask(path))
    assert read_json(path)["state_counts"]["cache"] == budget


def test_solver_matches_brute_force():
    from itertools import combinations
    rng = np.random.default_rng(0)
    blocks = [(s, l) for s in range(2, 6) for l in range(2)]
    costs = rng.random((10, 8))
    _, report = solve_cvar_milp(costs, 3, blocks=blocks)
    best = min(cvar(costs[:, list(c)].sum(1)) for c in combinations(range(8), 3))
    assert report["objective_cvar"] == pytest.approx(best)


def test_streak_limit():
    states, _ = compile_unary(COSTS, 180, max_consecutive_cache=4)
    cached = states == 1
    assert cached.sum() == 180 and not any(cached[s:s + 5].all(0).any() for s in range(6))


def test_step_one_is_protected():
    with pytest.raises(ValueError):
        states_from_blocks([(1, 0)])
