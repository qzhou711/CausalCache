"""Opt-in trajectory v2: read-only state getters and already requested observations."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from experiments.robotwin.criticality_capture import (
    RoboTwinCriticalityCapture, _jsonable, _pose_list,
)


def array_hash(value):
    value = np.ascontiguousarray(value)
    h = hashlib.sha256(str((value.shape, value.dtype.str)).encode())
    h.update(value.tobytes())
    return h.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def value(obj, *names):
    for name in names:
        found = getattr(obj, name, None)
        if found is not None:
            return _jsonable(found() if callable(found) else found)
    return None


def named(obj):
    return str(value(obj, "get_name", "name") or "unnamed")


def physical_state(env):
    """No scene.step/update_render/get_obs; IDs preserve duplicate object names."""
    scene = env.scene
    actors = list(scene.get_all_actors())
    articulations = list(scene.get_all_articulations())
    robot = env.robot
    robot_entities = [getattr(robot, k, None) for k in ("left_entity", "right_entity", "_entity")]
    refs = defaultdict(list)
    # Task Actor/ArticulationActor wrappers provide semantic identities.
    def visit(v, path, depth=0):
        if hasattr(v, "actor"):
            refs[id(v.actor)].append(path)
        elif depth < 2 and isinstance(v, (list, tuple)):
            for i, item in enumerate(v):
                visit(item, f"{path}[{i}]", depth+1)
        elif depth < 2 and isinstance(v, dict):
            for k, item in sorted(v.items(), key=lambda kv: str(kv[0])):
                visit(item, f"{path}.{k}", depth+1)
    for key, obj in sorted(vars(env).items()):
        if not key.startswith("_"):
            visit(obj, key)
    rigid, art, robot_state = {}, {}, {}
    for index, obj in enumerate(actors):
        key = f"rigid:{index}:{named(obj)}"
        components = list(obj.get_components()) if hasattr(obj, "get_components") else []
        dynamic = next((c for c in components if hasattr(c, "linear_velocity")), None)
        rigid[key] = dict(name=named(obj), task_refs=refs[id(obj)], pose=_pose_list(obj),
                          linear_velocity=value(dynamic or obj, "get_velocity", "linear_velocity", "velocity"),
                          angular_velocity=value(dynamic or obj, "get_angular_velocity", "angular_velocity"))
        if rigid[key]["pose"] is None:
            raise ValueError(f"missing rigid pose: {key}")
    for index, obj in enumerate(articulations):
        row = dict(name=named(obj), task_refs=refs[id(obj)],
                   root_pose=value(obj, "get_root_pose", "root_pose"),
                   qpos=value(obj, "get_qpos", "qpos"), qvel=value(obj, "get_qvel", "qvel"))
        # Pose objects are encoded numerically, never by their memory-address repr.
        pose = obj.get_root_pose() if hasattr(obj, "get_root_pose") else obj.root_pose
        row["root_pose"] = [float(x) for x in (*pose.p, *pose.q)]
        if row["qpos"] is None or row["qvel"] is None:
            raise ValueError("missing articulation qpos/qvel")
        is_robot = any(obj is r or obj == r for r in robot_entities if r is not None)
        if is_robot:
            robot_state[f"robot:{index}:{named(obj)}"] = row
            continue
        row["links"] = {
            f"{i}:{named(link)}": dict(pose=_pose_list(link),
                 linear_velocity=value(link, "get_velocity", "linear_velocity", "velocity"),
                 angular_velocity=value(link, "get_angular_velocity", "angular_velocity"))
            for i, link in enumerate(obj.get_links())
        }
        art[f"articulation:{index}:{named(obj)}"] = row
    return dict(rigid_bodies=rigid, articulations=art, robot_articulations=robot_state)


class TrajectoryCapture(RoboTwinCriticalityCapture):
    def __init__(self, config):
        self.mode = os.environ.get("ROBOTWIN_TRAJECTORY_MODE", "full")
        self._chunks = None
        self._context = None
        super().__init__(config)

    def snapshot(self, env):
        if self.mode == "hash_only":
            return dict(eval_success=bool(env.eval_success), plan_success=bool(env.plan_success))
        state = super().snapshot(env)
        state["scene_v2"] = physical_state(env)
        return state

    def record_chunk(self, *, env, observation, action_chunk, episode_idx, chunk_idx, instruction):
        self._start_episode(episode_idx)
        if self._chunks is None:
            self._chunks = (self._episode_dir / "chunks.jsonl.tmp").open("w")
            context = getattr(env, "_trajectory_context", None)
            if context is None or context["episode_idx"] != episode_idx:
                raise ValueError("missing or misaligned executed episode context")
            self._context = context
            (self._episode_dir / "context.json").write_text(json.dumps(context, sort_keys=True))
        arrays = {camera: np.asarray(observation["observation"][camera]["rgb"])
                  for camera in ("head_camera", "left_camera", "right_camera")}
        arrays["proprio"] = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
        arrays["action_chunk"] = np.asarray(action_chunk, dtype=np.float32)
        row = dict(format="robotwin_trajectory_chunk_v2", episode_idx=episode_idx,
                   chunk_idx=chunk_idx, instruction=instruction,
                   hashes={key:array_hash(a) for key,a in arrays.items()},
                   observation_hash=json_hash({key:array_hash(a) for key,a in arrays.items() if key!="action_chunk"}),
                   array_file=None, mode=self.mode)
        if self.mode == "full":
            file = self._episode_dir / f"chunk{chunk_idx:04d}.npz"
            with file.with_suffix(".npz.tmp").open("wb") as handle:
                np.savez_compressed(handle, **arrays)
            file.with_suffix(".npz.tmp").replace(file)
            row["array_file"] = file.name
        self._chunks.write(json.dumps(row, separators=(",", ":"))+"\n")
        self._chunks.flush()

    def finalize_episode(self):
        directory = self._episode_dir
        if self._chunks is not None:
            self._chunks.flush()
            os.fsync(self._chunks.fileno())
            self._chunks.close()
            self._chunks = None
            (directory / "chunks.jsonl.tmp").replace(directory / "chunks.jsonl")
        super().finalize_episode()
        self._context = None
