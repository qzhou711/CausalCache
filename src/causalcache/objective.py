"""EE-Pose loss of replayed action deltas over the actions Full really executed."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .masks import read_json

COMPONENTS = ("position_mse_m2", "orientation_geodesic_sq_rad2", "gripper_aperture_mse_m2")
CHUNK, DOF = 32, 14


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def so3_angle_squared(left, right):
    relative = np.einsum("...ji,...jk->...ik", left, right)
    cosine = np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    return np.arccos(cosine) ** 2


def component_errors(delta, command, inverse_scale, full_pose, fk):
    """Mean position, orientation and gripper errors of `command + delta` against `command`.

    delta is cached-minus-Full in normalized model coordinates, clipped to the executed prefix.
    """
    candidate = command + np.asarray(delta, float) * inverse_scale
    position, rotation, gripper = [], [], []
    for cached, full, (p_full, r_full) in zip(candidate, command, full_pose):
        p, r = fk.tcp_poses(cached)
        position.append(np.mean((p - p_full) ** 2))
        rotation.append(np.mean(so3_angle_squared(r, r_full)))
        gripper.append(np.mean((fk.gripper_apertures(cached) - fk.gripper_apertures(full)) ** 2))
    return np.array([np.mean(position), np.mean(rotation), np.mean(gripper)])


class Reference:
    """Full-policy commands of every calibration chunk, joined from bank and telemetry."""

    def __init__(self, run, stats_path, fk):
        import torch
        self.fk, run = fk, Path(run)
        samples = read_json(run / "samples.json")["samples"]
        stats = read_json(stats_path)["action"]["default"]
        std, mean = (np.asarray(stats[k], np.float32) for k in ("global_std", "global_mean"))
        scale = 1 / (std + np.float32(1e-8))
        self.inverse = (1 / scale).astype(float)
        grouped = defaultdict(list)
        for m in samples:
            grouped[m["task"], m["phase"], m["episode"]].append(m)
        # Insertion order follows the index, so episode rows are stable across stages.
        self.episodes = list(grouped)
        self.counts = np.zeros(len(self.episodes), int)
        self.chunks = {}
        for e, key in enumerate(self.episodes):
            task, phase, episode = key
            steps = read_rows(run / "telemetry/full" / phase / task / f"episode{episode:04d}/steps.jsonl")
            middle = steps[len(steps) // 2]["before"]
            observed = np.asarray([middle["left_tcp_pose"][:3], middle["right_tcp_pose"][:3]])
            joints = np.asarray(middle["left_joint_observed"] + middle["right_joint_observed"])
            if np.abs(fk.tcp_poses(joints, world=True)[0] - observed).max() > 1e-4:
                raise ValueError(f"forward kinematics disagrees with the simulator for {key}")
            cursor = 0
            for m in sorted(grouped[key], key=lambda r: r["env_step"]):
                start, h = m["env_step"], m["executed_steps"]
                if start != cursor:
                    raise ValueError(f"missing chunk in {key}")
                command = np.asarray([r["command_action"] for r in steps[start:start + h]])
                saved = torch.load(run / "bank" / m["sample"], map_location="cpu", weights_only=False)
                target = saved["target_action"].float().numpy()[:h]
                if np.abs(target / scale + mean - command).max() > 2e-6:
                    raise ValueError(f"saved action and executed command differ: {m['sample']}")
                self.chunks[m["sample"]] = dict(episode=e, command=command,
                                                pose=[fk.tcp_poses(a) for a in command])
                cursor += h
            if cursor != len(steps):
                raise ValueError(f"incomplete calibration episode {key}")
            self.counts[e] = cursor

    def score(self, deltas, names):
        """Per-episode components (episodes, 3), each executed action weighted equally."""
        if len(names) != len(set(names)) or set(names) != set(self.chunks):
            raise ValueError("replay does not cover every calibration chunk exactly once")
        total = np.zeros((len(self.counts), 3))
        for delta, name in zip(deltas, names):
            ref = self.chunks[name]
            h = len(ref["command"])
            d = np.asarray(delta, float).reshape(CHUNK, DOF)[:h]
            total[ref["episode"]] += h * component_errors(d, ref["command"], self.inverse, ref["pose"], self.fk)
        return total / self.counts[:, None]
