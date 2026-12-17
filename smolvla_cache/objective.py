"""SO-101 task-space scoring and exact-cardinality CVaR compilation."""

import json
from pathlib import Path

import numpy as np
import torch


JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


def action_to_radians(actions, calibration):
    """Match LeRobot RANGE_M100_100 -> motor ticks -> mid-range-zero DEGREES.

    Homing offsets are already programmed into the servo and must NOT be
    applied again. Mirror clamping and integer truncation in MotorsBus.
    This is for the SO101 new-calibration URDF, not the old horizontal zero.
    """
    action = np.asarray(actions, dtype=np.float64)
    if action.shape[-1] != 6 or not np.isfinite(action).all():
        raise ValueError("Expected finite SO101 actions [five joints, gripper]")
    result = []
    for index, name in enumerate(JOINTS):
        joint = calibration[name]
        if joint["drive_mode"] != 0 or joint["range_max"] <= joint["range_min"]:
            raise ValueError("Unsupported motor calibration")
        lo, hi = joint["range_min"], joint["range_max"]
        ticks = np.trunc((np.clip(action[..., index], -100, 100) + 100) / 200 * (hi - lo) + lo)
        result.append((ticks - (lo + hi) / 2) * (2 * np.pi / 4095))
    return np.stack(result, axis=-1)


class SO101Pose:
    def __init__(self, urdf, calibration):
        import pytorch_kinematics as pk

        self.calibration = json.loads(Path(calibration).read_text())
        self.chain = pk.build_serial_chain_from_urdf(
            Path(urdf).read_bytes(), "gripper_frame_link").to(dtype=torch.float64)
        self.joint_names = self.chain.get_joint_parameter_names()
        if set(self.joint_names) != set(JOINTS):
            raise ValueError(f"Unexpected end-effector kinematic chain: {self.joint_names}")
        self.order = [JOINTS.index(name) for name in self.joint_names]

    def transform(self, physical_actions):
        joints = action_to_radians(physical_actions, self.calibration)
        shape = joints.shape[:-1]
        q = torch.from_numpy(joints[..., self.order].reshape(-1, 5))
        with torch.inference_mode():
            transforms = self.chain.forward_kinematics(q).get_matrix().numpy()
        return transforms.reshape(*shape, 4, 4)

    def components(self, physical_actions, reference):
        actual, target = self.transform(physical_actions), self.transform(reference)
        position = np.mean((actual[..., :3, 3] - target[..., :3, 3]) ** 2)
        relative = np.swapaxes(actual[..., :3, :3], -1, -2) @ target[..., :3, :3]
        cosine = np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
        rotation = np.mean(np.arccos(cosine) ** 2)
        return np.array([position, rotation], dtype=np.float64)


def cvar(values, alpha=0.9):
    """Equal-probability empirical upper CVaR, including fractional boundary mass."""
    values = np.asarray(values, dtype=np.float64).ravel()
    if not len(values) or not np.isfinite(values).all() or not 0 <= alpha < 1:
        raise ValueError("Invalid CVaR inputs")
    descending = np.sort(values)[::-1]
    mass = len(values) * (1 - alpha)
    count = int(np.floor(mass + 1e-12))
    tail = descending[:count].sum()
    if count < len(values):
        tail += max(0, mass - count) * descending[count]
    return float(tail / mass)


def compile_mask(costs, budget, steps, layers, alpha=0.9, time_limit=120):
    """Minimize CVaR of the summed singleton surrogate, not sum of block CVaRs.

    No imposed terminal refresh or maximum stale length. Only S1 is protected.
    """
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix

    costs = np.asarray(costs, dtype=np.float64)
    if costs.ndim != 2 or costs.shape[1] != (steps - 1) * layers:
        raise ValueError("Costs must be [episodes, S2..SN x expert layers]")
    if not np.isfinite(costs).all() or (costs < 0).any() or not 0 <= alpha < 1:
        raise ValueError("Invalid risk costs or quantile")
    n, blocks = costs.shape
    if not isinstance(budget, int) or not 0 <= budget <= blocks or not n:
        raise ValueError("Invalid cache budget/sample count")
    # Scaling keeps solver tolerances independent of the chosen action units.
    scale = max(float(costs.mean()), 1e-12)
    scenario = costs / scale
    variables = blocks + 1 + n
    objective = np.zeros(variables)
    objective[blocks] = 1
    objective[blocks + 1:] = 1 / (n * (1 - alpha))
    constraint = lil_matrix((n + 1, variables))
    constraint[0, :blocks] = 1
    constraint[1:, :blocks] = scenario
    constraint[1:, blocks] = -1
    constraint[1:, blocks + 1:] = -np.eye(n)
    low = np.r_[budget, np.full(n, -np.inf)]
    high = np.r_[budget, np.zeros(n)]
    result = milp(
        objective, integrality=np.r_[np.ones(blocks), np.zeros(n + 1)],
        bounds=Bounds(np.zeros(variables), np.r_[np.ones(blocks), np.full(n + 1, np.inf)]),
        constraints=LinearConstraint(constraint.tocsr(), low, high),
        options={"time_limit": time_limit, "mip_rel_gap": 1e-6},
    )
    if result.x is None:
        raise RuntimeError(f"Compiler found no feasible solution: {result.message}")
    selected = result.x[:blocks] > 0.5
    if int(selected.sum()) != budget or np.max(np.abs(result.x[:blocks] - selected)) > 1e-5:
        raise RuntimeError("Compiler returned a non-integral/wrong-budget solution")
    mask = np.zeros((steps, layers), dtype=np.uint8)
    mask[1:] = selected.reshape(steps - 1, layers)
    return mask, {"solver_status": int(result.status), "message": str(result.message),
                  "mip_gap": float(result.mip_gap), "optimal": result.status == 0,
                  "surrogate_cvar": cvar(costs[:, selected].sum(axis=1), alpha)}
