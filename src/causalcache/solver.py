"""Exact-budget block selection that minimizes the CVaR of episode costs."""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from .masks import BLOCKS


def cvar(values, alpha=0.9):
    """Rockafellar-Uryasev CVaR of equally weighted episode values."""
    values = np.asarray(values, float)
    eta = np.quantile(values, alpha)
    return float(eta + np.maximum(values - eta, 0).mean() / (1 - alpha))


def solve_cvar_milp(costs, budget, alpha=0.9, max_consecutive_cache=None,
                    blocks=BLOCKS, time_limit=600.0):
    """Choose exactly `budget` blocks minimizing CVaR_alpha of summed singleton costs.

    costs: nonnegative (episodes, blocks). `max_consecutive_cache` optionally limits how many
    denoising steps in a row a layer may reuse; the paper's main masks do not limit it.
    Returns (selected blocks, solver report).
    """
    costs = np.asarray(costs, float)
    n_episodes, n_blocks = costs.shape
    if n_blocks != len(blocks) or not np.isfinite(costs).all() or (costs < 0).any():
        raise ValueError("costs must be finite, nonnegative and aligned with blocks")
    if not 0 < budget <= n_blocks:
        raise ValueError(f"budget must be in [1, {n_blocks}]")

    streaks = []
    if max_consecutive_cache is not None:
        index = {b: i for i, b in enumerate(blocks)}
        steps = sorted({s for s, _ in blocks})
        window = max_consecutive_cache + 1
        for layer in sorted({l for _, l in blocks}):
            for start in range(len(steps) - window + 1):
                streaks.append([index[s, layer] for s in steps[start:start + window]])

    # Variables: x (binary block choices), eta (value at risk), u (episode excesses).
    eta, n_vars = n_blocks, n_blocks + 1 + n_episodes
    n_rows = 1 + len(streaks) + n_episodes
    A = lil_matrix((n_rows, n_vars))
    low, high = np.full(n_rows, -np.inf), np.zeros(n_rows)
    A[0, :n_blocks] = 1
    low[0] = high[0] = budget
    for row, members in enumerate(streaks, start=1):
        for i in members:
            A[row, i] = 1
        high[row] = max_consecutive_cache
    for e in range(n_episodes):  # sum(cost * x) - eta - u_e <= 0
        row = 1 + len(streaks) + e
        A[row, :n_blocks] = costs[e]
        A[row, eta] = -1
        A[row, eta + 1 + e] = -1

    c = np.zeros(n_vars)
    c[eta] = 1
    c[eta + 1:] = 1 / ((1 - alpha) * n_episodes)
    integrality = np.zeros(n_vars, int)
    integrality[:n_blocks] = 1
    lb, ub = np.zeros(n_vars), np.full(n_vars, np.inf)
    ub[:n_blocks] = 1
    lb[eta] = -np.inf
    result = milp(c, integrality=integrality, bounds=Bounds(lb, ub),
                  constraints=LinearConstraint(A.tocsr(), low, high),
                  options=dict(time_limit=time_limit, mip_rel_gap=1e-6))
    if not result.success or result.x is None:
        raise RuntimeError(f"CVaR MILP failed: {result.message}")
    selected = {blocks[i] for i in range(n_blocks) if result.x[i] >= 0.5}
    if len(selected) != budget:
        raise RuntimeError(f"solver returned {len(selected)} blocks, expected {budget}")
    return selected, dict(objective_cvar=float(result.fun), alpha=alpha,
                          message=str(result.message), mip_gap=getattr(result, "mip_gap", None))
