from __future__ import annotations

import atexit
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


TASK_CONFIG_TO_PHASE = {
    "demo_clean": "clean",
    "demo_randomized": "randomized",
}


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


def _terminal_snapshot(task_env: Any) -> dict[str, Any]:
    robot = getattr(task_env, "robot", None)
    result: dict[str, Any] = {
        "take_action_cnt": int(getattr(task_env, "take_action_cnt", 0)),
        "eval_success": bool(getattr(task_env, "eval_success", False)),
        "plan_success": bool(getattr(task_env, "plan_success", True)),
    }
    if robot is not None:
        result.update(
            {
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

    actor_poses: dict[str, list[float]] = {}
    scene = getattr(task_env, "scene", None)
    if scene is not None:
        try:
            for actor in scene.get_all_actors():
                name = str(getattr(actor, "name", "") or "")
                lowered = name.lower()
                if not name or any(
                    token in lowered
                    for token in (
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
                ):
                    continue
                pose = actor.get_pose()
                actor_poses[name] = [float(value) for value in (*pose.p, *pose.q)]
                if len(actor_poses) >= 64:
                    break
        except Exception:
            pass
    result["actor_poses"] = actor_poses
    return result


@dataclass(frozen=True)
class CausalWindowScenario:
    episode_idx: int
    scenario_id: str
    task_name: str
    task_config: str
    source_episode_idx: int
    source_seed: int
    kind: str
    window_start: int | None
    window_width: int
    delta: np.ndarray
    metadata: dict[str, Any]

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "CausalWindowScenario":
        kind = str(record.get("kind", "intervention"))
        if kind not in {"baseline", "intervention"}:
            raise ValueError(f"unsupported causal-window scenario kind: {kind!r}")
        width = int(record.get("window_width", 0))
        start_raw = record.get("window_start")
        start = None if start_raw is None else int(start_raw)
        delta_raw = record.get("normalized_action_delta", [])
        delta = np.asarray(delta_raw, dtype=np.float32)
        if kind == "baseline":
            if start is not None or width != 0 or delta.size != 0:
                raise ValueError("baseline scenarios cannot contain an intervention")
            delta = np.zeros((0, 14), dtype=np.float32)
        else:
            if start is None or start < 0 or width <= 0:
                raise ValueError("intervention requires a non-negative start and width")
            if delta.shape != (width, 14) or not bool(np.isfinite(delta).all()):
                raise ValueError(
                    "normalized_action_delta must have shape "
                    f"({width}, 14), got {delta.shape}"
                )
        reserved = {
            "episode_idx",
            "scenario_id",
            "task_name",
            "task_config",
            "source_episode_idx",
            "source_seed",
            "kind",
            "window_start",
            "window_width",
            "normalized_action_delta",
        }
        return cls(
            episode_idx=int(record["episode_idx"]),
            scenario_id=str(record["scenario_id"]),
            task_name=str(record["task_name"]),
            task_config=str(record["task_config"]),
            source_episode_idx=int(record["source_episode_idx"]),
            source_seed=int(record["source_seed"]),
            kind=kind,
            window_start=start,
            window_width=width,
            delta=delta,
            metadata={key: value for key, value in record.items() if key not in reserved},
        )


class RoboTwinCausalWindowIntervention:
    """Apply a pre-registered action perturbation to one executed control window."""

    def __init__(
        self,
        *,
        scenarios: list[CausalWindowScenario],
        output_dir: Path,
        task_name: str,
        task_config: str,
    ) -> None:
        expected = list(range(len(scenarios)))
        actual = [scenario.episode_idx for scenario in scenarios]
        if actual != expected:
            raise ValueError(
                "causal-window episode_idx must be contiguous and ordered: "
                f"expected={expected[:5]}... actual={actual[:5]}..."
            )
        if len({scenario.scenario_id for scenario in scenarios}) != len(scenarios):
            raise ValueError("causal-window scenario_id values must be unique")
        self.scenarios = scenarios
        self.task_name = task_name
        self.task_config = task_config
        phase = TASK_CONFIG_TO_PHASE.get(task_config, task_config)
        self.root = output_dir.resolve() / phase / task_name
        self.root.mkdir(parents=True, exist_ok=True)
        self.output_path = self.root / "episodes.jsonl"
        self.tmp_path = self.root / "episodes.jsonl.tmp"
        self.output_path.unlink(missing_ok=True)
        self.tmp_path.unlink(missing_ok=True)
        self._handle = self.tmp_path.open("w", encoding="utf-8")
        self._current: CausalWindowScenario | None = None
        self._applied_offsets: set[int] = set()
        self._executed_offsets: set[int] = set()
        self._actual_delta_sq = 0.0
        self._prefix_check: dict[str, Any] | None = None
        self._delivered_sq: dict[int, float] = {}
        self._finalized = 0
        atexit.register(self.close)

    @classmethod
    def from_environment(cls) -> "RoboTwinCausalWindowIntervention | None":
        manifest_raw = os.environ.get("ROBOTWIN_CAUSAL_WINDOW_MANIFEST", "").strip()
        if not manifest_raw:
            return None
        output_raw = os.environ.get("ROBOTWIN_CAUSAL_WINDOW_OUTPUT_DIR", "").strip()
        if not output_raw:
            raise ValueError(
                "ROBOTWIN_CAUSAL_WINDOW_OUTPUT_DIR is required with the manifest"
            )
        task_name = os.environ.get("ROBOTWIN_TASK_NAME", "").strip()
        task_config = os.environ.get("ROBOTWIN_TASK_CONFIG", "").strip()
        if not task_name or not task_config:
            raise ValueError("causal-window intervention requires task metadata")

        records = []
        with Path(manifest_raw).expanduser().resolve().open(
            "r", encoding="utf-8"
        ) as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                if (
                    str(record.get("task_name")) == task_name
                    and str(record.get("task_config")) == task_config
                ):
                    records.append(record)
        if not records:
            raise ValueError(
                f"manifest has no scenarios for {task_config}/{task_name}"
            )
        scenarios = [CausalWindowScenario.from_record(record) for record in records]
        scenarios.sort(key=lambda scenario: scenario.episode_idx)
        return cls(
            scenarios=scenarios,
            output_dir=Path(output_raw).expanduser(),
            task_name=task_name,
            task_config=task_config,
        )

    def begin_episode(self, episode_idx: int) -> None:
        if self._current is not None:
            raise RuntimeError(
                f"causal-window episode {self._current.episode_idx} was not finalized"
            )
        if episode_idx < 0 or episode_idx >= len(self.scenarios):
            raise IndexError(
                f"causal-window episode index {episode_idx} outside manifest "
                f"size {len(self.scenarios)}"
            )
        self._current = self.scenarios[episode_idx]
        self._applied_offsets = set()
        self._executed_offsets = set()
        self._actual_delta_sq = 0.0
        self._prefix_check = None
        self._delivered_sq = {}

    def validate_prefix(self, infer_kwargs: dict, prediction: dict, env_step: int) -> None:
        """Fail closed before intervention if the saved source cannot be reproduced."""
        bank = os.environ.get("ROBOTWIN_CAUSAL_REFERENCE_BANK", "").strip()
        s = self._current
        if not bank or s is None or s.kind != "intervention" or env_step != s.window_start:
            return
        source = torch.load(Path(bank) / s.metadata["source_sample"],
                            map_location="cpu", weights_only=False)
        differences = {}
        for key in ("input_image", "proprio", "initial_action_noise"):
            a, b = infer_kwargs[key].detach().float().cpu(), source[key].float()
            differences[key] = float((a - b).abs().max())
        differences["target_action"] = float(
            (prediction["action"].detach().float().cpu() - source["target_action"].float()).abs().max())
        context = torch.load(Path(bank) / source["context_path"], map_location="cpu", weights_only=False)
        for key in ("context", "context_mask"):
            differences[key] = float((infer_kwargs[key].detach().float().cpu() - context[key].float()).abs().max())
        self._prefix_check = dict(max_abs=differences, passed=all(v == 0 for v in differences.values()))
        if not self._prefix_check["passed"]:
            raise RuntimeError(f"Causal prefix mismatch: {s.scenario_id}: {differences}")

    def apply_chunk(
        self,
        action: torch.Tensor,
        *,
        episode_idx: int,
        env_step: int,
        chunk_idx: int,
        max_executed_actions: int | None = None,
    ) -> torch.Tensor:
        del chunk_idx
        scenario = self._current
        if scenario is None or scenario.episode_idx != episode_idx:
            raise RuntimeError(
                "causal-window scenario is not initialized for episode "
                f"{episode_idx}"
            )
        if scenario.kind == "baseline":
            return action

        if action.ndim == 2:
            view = action
            batch_index = None
        elif action.ndim == 3 and action.shape[0] == 1:
            view = action[0]
            batch_index = 0
        else:
            raise ValueError(
                "causal-window action must have shape [T,D] or [1,T,D], got "
                f"{tuple(action.shape)}"
            )
        if view.shape[1] != 14:
            raise ValueError(f"expected 14 action dimensions, got {view.shape[1]}")

        start = int(scenario.window_start)
        end = start + scenario.window_width
        overlap_start = max(start, int(env_step))
        executed = int(view.shape[0])
        if max_executed_actions is not None:
            executed = min(executed, int(max_executed_actions))
        overlap_end = min(end, int(env_step) + executed)
        if overlap_end <= overlap_start:
            return action

        # Float32 opt-in prevents tiny probes being rounded away in bf16 addition.
        result = action.float().clone() if os.environ.get("ROBOTWIN_CAUSAL_FLOAT32") == "1" else action.clone()
        result_view = result if batch_index is None else result[batch_index]
        for global_step in range(overlap_start, overlap_end):
            action_offset = global_step - int(env_step)
            delta_offset = global_step - start
            if delta_offset in self._applied_offsets:
                raise RuntimeError(
                    f"causal-window offset {delta_offset} applied more than once"
                )
            delta = torch.as_tensor(
                scenario.delta[delta_offset],
                device=result_view.device,
                dtype=result_view.dtype,
            )
            before = result_view[action_offset].clone()
            result_view[action_offset] = before + delta
            self._delivered_sq[delta_offset] = float((result_view[action_offset].float() - before.float()).square().sum())
            self._actual_delta_sq += float(
                torch.sum(delta.detach().float().square()).item()
            )
            self._applied_offsets.add(delta_offset)
        return result

    def record_executed_step(self, env_step: int) -> None:
        """Distinguish queued perturbations from commands sent before termination."""
        scenario = self._current
        if scenario is None or scenario.kind == "baseline":
            return
        offset = int(env_step) - int(scenario.window_start)
        if offset in self._applied_offsets:
            self._executed_offsets.add(offset)

    def finalize_episode(
        self, *, success: bool, task_env: Any, instruction: str = ""
    ) -> None:
        scenario = self._current
        if scenario is None:
            raise RuntimeError("no causal-window episode is active")
        expected_offsets = set(range(scenario.window_width))
        reached = scenario.kind == "baseline" or self._applied_offsets == expected_offsets
        record = {
            "format": "robotwin_causal_window_outcome_v1",
            "task_name": self.task_name,
            "task_config": self.task_config,
            "episode_idx": scenario.episode_idx,
            "scenario_id": scenario.scenario_id,
            "source_episode_idx": scenario.source_episode_idx,
            "source_seed": scenario.source_seed,
            "kind": scenario.kind,
            "window_start": scenario.window_start,
            "window_width": scenario.window_width,
            "planned_delta_l2": float(np.linalg.norm(scenario.delta)),
            "actual_delta_l2": float(np.sqrt(self._actual_delta_sq)),
            "applied_steps": len(self._applied_offsets),
            "window_reached": bool(reached),
            "executed_steps": len(self._executed_offsets),
            "executed_delta_l2": float(np.linalg.norm(scenario.delta[sorted(self._executed_offsets)])) if self._executed_offsets else 0.0,
            "window_executed": bool(scenario.kind == "baseline" or self._executed_offsets == expected_offsets),
            "delivered_executed_delta_l2": float(np.sqrt(sum(self._delivered_sq.get(i, 0.0) for i in self._executed_offsets))),
            "prefix_check": self._prefix_check,
            "success": bool(success),
            "instruction": str(instruction),
            "terminal": _terminal_snapshot(task_env),
            **scenario.metadata,
        }
        self._handle.write(json.dumps(record, separators=(",", ":")) + "\n")
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._finalized += 1
        self._current = None
        self._applied_offsets = set()
        self._actual_delta_sq = 0.0
        if self._finalized == len(self.scenarios):
            self.close()

    def close(self) -> None:
        if self._handle is None:
            return
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._handle.close()
        self._handle = None
        if self._finalized == len(self.scenarios):
            self.tmp_path.replace(self.output_path)
