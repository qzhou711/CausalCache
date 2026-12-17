from __future__ import annotations

import atexit
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.ndarray):
        return value.astype(float).tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    return str(value)


def _safe_call(obj: Any, name: str) -> Any:
    function = getattr(obj, name, None)
    if not callable(function):
        return None
    try:
        return _jsonable(function())
    except Exception:
        return None


def _entity_name(body: Any) -> str:
    entity = getattr(body, "entity", None)
    return str(getattr(entity, "name", "") or "")


def _pose_list(entity: Any) -> list[float] | None:
    try:
        pose = entity.get_pose()
        return [float(value) for value in (*pose.p, *pose.q)]
    except Exception:
        return None


def _is_scene_object(name: str, robot_names: set[str]) -> bool:
    lowered = name.lower()
    if not name or name in robot_names:
        return False
    excluded = (
        "camera",
        "ground",
        "table",
        "wall",
        "link",
        "finger",
        "gripper",
        "left_arm",
        "right_arm",
    )
    return not any(token in lowered for token in excluded)


@dataclass(frozen=True)
class CriticalityCaptureConfig:
    output_dir: Path
    capture_actor_poses: bool = True
    max_actors: int = 64


class RoboTwinCriticalityCapture:
    """Crash-resumable, per-action telemetry for critical-interval analysis."""

    def __init__(self, config: CriticalityCaptureConfig) -> None:
        self.config = config
        self.task_name = os.environ.get("ROBOTWIN_TASK_NAME", "unknown_task")
        self.task_config = os.environ.get("ROBOTWIN_TASK_CONFIG", "unknown_phase")
        self.phase = {
            "demo_clean": "clean",
            "demo_randomized": "randomized",
        }.get(self.task_config, self.task_config)
        self.root = config.output_dir / self.phase / self.task_name
        self.root.mkdir(parents=True, exist_ok=True)
        self._episode_idx: int | None = None
        self._episode_dir: Path | None = None
        self._steps_tmp: Path | None = None
        self._handle = None
        self._num_steps = 0
        self._last_success = False
        self._last_plan_success = True
        atexit.register(self.finalize_episode)

    @classmethod
    def from_environment(cls) -> RoboTwinCriticalityCapture | None:
        output = os.environ.get("ROBOTWIN_CRITICALITY_CAPTURE_DIR", "").strip()
        if not output:
            return None
        capture_actors = os.environ.get(
            "ROBOTWIN_CRITICALITY_CAPTURE_ACTORS", "1"
        ).strip().lower() not in {"0", "false", "no"}
        max_actors = int(os.environ.get("ROBOTWIN_CRITICALITY_MAX_ACTORS", "64"))
        capture_cls = cls
        if os.environ.get("ROBOTWIN_TRAJECTORY_V2", "0") == "1":
            from experiments.robotwin.trajectory_capture import TrajectoryCapture
            capture_cls = TrajectoryCapture
        return capture_cls(
            CriticalityCaptureConfig(
                output_dir=Path(output).expanduser().resolve(),
                capture_actor_poses=capture_actors,
                max_actors=max_actors,
            )
        )

    def _start_episode(self, episode_idx: int) -> None:
        if self._episode_idx == episode_idx and self._handle is not None:
            return
        self.finalize_episode()
        self._episode_idx = int(episode_idx)
        self._episode_dir = self.root / f"episode{episode_idx:04d}"
        self._episode_dir.mkdir(parents=True, exist_ok=True)
        self._steps_tmp = self._episode_dir / "steps.jsonl.tmp"
        self._steps_tmp.unlink(missing_ok=True)
        (self._episode_dir / "steps.jsonl").unlink(missing_ok=True)
        self._handle = self._steps_tmp.open("w", encoding="utf-8")
        self._num_steps = 0
        self._last_success = False
        self._last_plan_success = True

    def snapshot(self, task_env: Any) -> dict[str, Any]:
        robot = getattr(task_env, "robot", None)
        state: dict[str, Any] = {
            "take_action_cnt": int(getattr(task_env, "take_action_cnt", 0)),
            "eval_success": bool(getattr(task_env, "eval_success", False)),
            "plan_success": bool(getattr(task_env, "plan_success", True)),
        }
        if robot is not None:
            state.update(
                {
                    "left_joint_target": _safe_call(robot, "get_left_arm_jointState"),
                    "right_joint_target": _safe_call(robot, "get_right_arm_jointState"),
                    "left_joint_observed": _safe_call(
                        robot, "get_left_arm_real_jointState"
                    ),
                    "right_joint_observed": _safe_call(
                        robot, "get_right_arm_real_jointState"
                    ),
                    "left_tcp_pose": _safe_call(robot, "get_left_tcp_pose"),
                    "right_tcp_pose": _safe_call(robot, "get_right_tcp_pose"),
                    "left_gripper": _safe_call(robot, "get_left_gripper_val"),
                    "right_gripper": _safe_call(robot, "get_right_gripper_val"),
                }
            )

        scene = getattr(task_env, "scene", None)
        contacts: list[list[str]] = []
        if scene is not None:
            try:
                for contact in scene.get_contacts():
                    pair = sorted(
                        [_entity_name(contact.bodies[0]), _entity_name(contact.bodies[1])]
                    )
                    if pair[0] or pair[1]:
                        contacts.append(pair)
            except Exception:
                pass
        state["contact_pairs"] = sorted({tuple(pair) for pair in contacts})

        if scene is not None and self.config.capture_actor_poses:
            robot_names = set(str(name) for name in getattr(robot, "gripper_name", []))
            actor_poses: dict[str, list[float]] = {}
            try:
                actors = sorted(
                    scene.get_all_actors(), key=lambda actor: str(getattr(actor, "name", ""))
                )
                for actor in actors:
                    name = str(getattr(actor, "name", "") or "")
                    if not _is_scene_object(name, robot_names):
                        continue
                    pose = _pose_list(actor)
                    if pose is not None:
                        actor_poses[name] = pose
                    if len(actor_poses) >= self.config.max_actors:
                        break
            except Exception:
                pass
            state["actor_poses"] = actor_poses
        return _jsonable(state)

    def record_action(
        self,
        *,
        task_env: Any,
        action: np.ndarray,
        episode_idx: int,
        env_step: int,
        chunk_idx: int,
        action_idx: int,
        instruction: str,
        before: dict[str, Any],
    ) -> None:
        self._start_episode(episode_idx)
        assert self._handle is not None
        after = self.snapshot(task_env)
        record = {
            "format": "robotwin_criticality_step_v1",
            "task_name": self.task_name,
            "task_config": self.task_config,
            "phase": self.phase,
            "episode_idx": int(episode_idx),
            "env_step": int(env_step),
            "chunk_idx": int(chunk_idx),
            "action_idx": int(action_idx),
            "instruction": str(instruction),
            "command_action": _jsonable(np.asarray(action, dtype=np.float32)),
            "before": before,
            "after": after,
        }
        self._handle.write(json.dumps(record, separators=(",", ":")) + "\n")
        self._handle.flush()
        self._num_steps += 1
        self._last_success = bool(after.get("eval_success", False))
        self._last_plan_success = bool(after.get("plan_success", True))

    def finalize_episode(self) -> None:
        if self._handle is None or self._episode_dir is None or self._steps_tmp is None:
            return
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._handle.close()
        self._handle = None
        final_steps = self._episode_dir / "steps.jsonl"
        self._steps_tmp.replace(final_steps)
        summary = {
            "format": "robotwin_criticality_episode_v1",
            "task_name": self.task_name,
            "task_config": self.task_config,
            "phase": self.phase,
            "episode_idx": self._episode_idx,
            "num_steps": self._num_steps,
            "eval_success": self._last_success,
            "plan_success": self._last_plan_success,
            "steps_path": final_steps.name,
        }
        summary_tmp = self._episode_dir / "summary.json.tmp"
        summary_tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        summary_tmp.replace(self._episode_dir / "summary.json")
        self._episode_idx = None
        self._episode_dir = None
        self._steps_tmp = None
