from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PHASE_NAMES = ("approach", "contact", "grasp", "transport", "release")
TASK_CONFIG_TO_SUITE = {
    "demo_clean": "robotwin_clean",
    "demo_randomized": "robotwin_randomized",
}


def _cpu_tensor(
    value: torch.Tensor | None, *, dtype: torch.dtype | None = None
) -> torch.Tensor | None:
    if value is None:
        return None
    tensor = value.detach().to(device="cpu")
    if dtype is not None:
        tensor = tensor.to(dtype=dtype)
    return tensor.contiguous()


def _action_hash(action: torch.Tensor) -> str:
    value = action.detach().to(device="cpu", dtype=torch.float32).contiguous()
    return hashlib.sha256(value.numpy().tobytes()).hexdigest()


def _atomic_torch_save(payload: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _task_index(task_name: str) -> int:
    task_file = PROJECT_ROOT / "third_party" / "RoboTwin" / "task_config" / "_eval_step_limit.yml"
    task_map = yaml.safe_load(task_file.read_text(encoding="utf-8"))
    if not isinstance(task_map, dict):
        raise ValueError(f"invalid RoboTwin task map: {task_file}")
    tasks = list(task_map)
    try:
        return tasks.index(task_name)
    except ValueError as exc:
        raise ValueError(f"unknown RoboTwin task: {task_name}") from exc


class RoboTwinMDDiTCalibrationCapture:
    """Collect replayable, temporally balanced Action-DiT inputs.

    Samples are staged during an episode. At the next reset (or process exit), one
    sample from each temporal quintile is committed. Episodes with fewer than five
    action chunks retain every unique chunk and map them to the nearest temporal
    quintiles. No rollout success label is read by this collector.
    """

    def __init__(
        self,
        *,
        bank_dir: Path,
        task_name: str,
        task_config: str,
        run_id: str,
        max_samples: int = 10,
    ) -> None:
        if task_config not in TASK_CONFIG_TO_SUITE:
            raise ValueError(f"unsupported RoboTwin task config: {task_config}")
        if max_samples <= 0 or max_samples % len(PHASE_NAMES) != 0:
            raise ValueError("max_samples must be positive and divisible by five")
        self.bank_dir = bank_dir.resolve()
        self.task_name = str(task_name)
        self.task_config = str(task_config)
        self.task_suite = TASK_CONFIG_TO_SUITE[task_config]
        self.task_id = _task_index(self.task_name)
        self.run_id = str(run_id)
        self.max_samples = int(max_samples)
        self.capture_all_chunks = os.environ.get(
            "ROBOTWIN_MDDIT_CAPTURE_ALL_CHUNKS", "0"
        ).strip().lower() in {"1", "true", "yes"}
        self.contexts_dir = self.bank_dir / "contexts"
        self.samples_dir = self.bank_dir / "samples"
        self.staging_dir = self.bank_dir / "staging"
        for path in (self.contexts_dir, self.samples_dir, self.staging_dir):
            path.mkdir(parents=True, exist_ok=True)
        self._staged: list[Path] = []
        self._window_scenarios: dict[int, dict[str, Any]] | None = None
        window_manifest = os.environ.get("ROBOTWIN_MDDIT_CAPTURE_WINDOW_MANIFEST", "").strip()
        if self.capture_all_chunks and window_manifest:
            raise ValueError("all-chunk and intervention-window capture are mutually exclusive")
        if window_manifest:
            records = [json.loads(line) for line in Path(window_manifest).read_text().splitlines() if line]
            self._window_scenarios = {
                int(row["episode_idx"]): row for row in records
                if row["task_name"] == self.task_name and row["task_config"] == self.task_config
            }

        stale_pattern = f"{self.task_suite}_task{self.task_id:02d}_*_chunk*.pt"
        for stale in self.staging_dir.glob(stale_pattern):
            stale.unlink(missing_ok=True)

    @classmethod
    def from_environment(cls) -> RoboTwinMDDiTCalibrationCapture | None:
        bank = os.environ.get("ROBOTWIN_MDDIT_CALIBRATION_DIR", "").strip()
        if not bank:
            return None
        task_name = os.environ.get("ROBOTWIN_TASK_NAME", "").strip()
        task_config = os.environ.get("ROBOTWIN_TASK_CONFIG", "").strip()
        if not task_name or not task_config:
            raise ValueError(
                "RoboTwin MD-DiT capture requires ROBOTWIN_TASK_NAME and "
                "ROBOTWIN_TASK_CONFIG"
            )
        return cls(
            bank_dir=Path(bank),
            task_name=task_name,
            task_config=task_config,
            run_id=os.environ.get("ROBOTWIN_MDDIT_CALIBRATION_RUN_ID", "0"),
            max_samples=int(
                os.environ.get("ROBOTWIN_MDDIT_CALIBRATION_MAX_SAMPLES", "10")
            ),
        )

    def _existing_samples(self) -> list[Path]:
        return list(
            self.samples_dir.glob(
                f"{self.task_suite}_task{self.task_id:02d}_*_chunk*.pt"
            )
        )

    @property
    def complete(self) -> bool:
        if self.capture_all_chunks or self._window_scenarios is not None:
            return False
        return len(self._existing_samples()) >= self.max_samples

    def stage(
        self,
        *,
        instruction: str,
        infer_kwargs: dict[str, Any],
        prediction: dict[str, Any],
        episode_idx: int,
        env_step: int,
        chunk_idx: int,
    ) -> None:
        if self.complete:
            return
        scenario = None
        if self._window_scenarios is not None:
            # Policy reset increments its counter before evaluator episode zero.
            scenario = self._window_scenarios.get(int(episode_idx) - 1)
            if scenario is None or scenario["kind"] != "intervention":
                return
            start = int(scenario["window_start"])
            end = start + int(scenario["window_width"])
            if env_step not in (start, end, end + 24):
                return
        action = prediction.get("action")
        noise = infer_kwargs.get("initial_action_noise")
        context = infer_kwargs.get("context")
        context_mask = infer_kwargs.get("context_mask")
        if not all(torch.is_tensor(value) for value in (action, noise, context, context_mask)):
            raise ValueError(
                "RoboTwin MD-DiT capture requires action, explicit noise, context, "
                "and context_mask tensors"
            )

        context_key = hashlib.sha256(str(instruction).encode("utf-8")).hexdigest()[:12]
        context_name = (
            f"{self.task_suite}_task{self.task_id:02d}_run{self.run_id}_"
            f"episode{episode_idx:04d}_{context_key}.pt"
        )
        context_path = self.contexts_dir / context_name
        if not context_path.exists():
            _atomic_torch_save(
                {
                    "format": "mddit_calibration_context_v1",
                    "task_suite": self.task_suite,
                    "task_id": self.task_id,
                    "task_name": self.task_name,
                    "task_description": str(instruction),
                    "context": _cpu_tensor(context),
                    "context_mask": _cpu_tensor(context_mask, dtype=torch.bool),
                },
                context_path,
            )

        sample_name = (
            f"{self.task_suite}_task{self.task_id:02d}_run{self.run_id}_"
            f"episode{episode_idx:04d}_chunk{chunk_idx:03d}.pt"
        )
        sample_path = self.staging_dir / sample_name
        target_action = _cpu_tensor(action, dtype=torch.float32)
        assert target_action is not None
        infer_config = {
            "action_horizon": int(infer_kwargs["action_horizon"]),
            "negative_prompt": str(infer_kwargs.get("negative_prompt", "")),
            "text_cfg_scale": float(infer_kwargs.get("text_cfg_scale", 1.0)),
            "num_inference_steps": int(infer_kwargs["num_inference_steps"]),
            "sigma_shift": infer_kwargs.get("sigma_shift"),
            "seed": infer_kwargs.get("seed"),
            "rand_device": str(infer_kwargs.get("rand_device", "cpu")),
            "tiled": bool(infer_kwargs.get("tiled", False)),
            "cross_attn_every_n_layers": int(
                infer_kwargs.get("cross_attn_every_n_layers", 1)
            ),
        }
        if "num_video_frames" in infer_kwargs:
            infer_config["num_video_frames"] = int(infer_kwargs["num_video_frames"])
        payload = {
            "format": "mddit_calibration_sample_v2",
            "capture_mode": "temporal_balanced",
            "task_suite": self.task_suite,
            "task_id": self.task_id,
            "task_name": self.task_name,
            "task_description": str(instruction),
            "episode_idx": int(episode_idx),
            "capture_run_id": self.run_id,
            "env_step": int(env_step),
            "chunk_idx": int(chunk_idx),
            "context_path": str(context_path.relative_to(self.bank_dir)),
            "input_image": _cpu_tensor(infer_kwargs["input_image"]),
            "proprio": _cpu_tensor(infer_kwargs.get("proprio")),
            "initial_action_noise": _cpu_tensor(noise, dtype=torch.float32),
            "target_action": target_action,
            "target_action_sha256": _action_hash(target_action),
            "infer_config": infer_config,
        }
        if scenario is not None:
            payload["manifold_intervention"] = {
                key: value for key, value in scenario.items()
                if key != "normalized_action_delta"
            }
            payload["manifold_query_role"] = (
                "pre_intervention" if env_step == scenario["window_start"] else "feasible_post_intervention"
            )
        _atomic_torch_save(payload, sample_path)
        self._staged.append(sample_path)

    def finalize_episode(self) -> int:
        staged = sorted(path for path in self._staged if path.exists())
        self._staged = []
        if not staged:
            return 0
        if self.capture_all_chunks:
            # Tail-risk estimation requires the entire trajectory, not five quintile samples.
            for index, source in enumerate(staged):
                payload = torch.load(source, map_location="cpu", weights_only=False)
                payload.update(
                    capture_mode="full_trajectory", phase="unlabeled", phase_idx=-1,
                    phase_slot=-1, episode_num_chunks=len(staged),
                    normalized_progress=index / max(len(staged) - 1, 1),
                )
                _atomic_torch_save(payload, self.samples_dir / source.name)
                source.unlink()
            return len(staged)
        if self._window_scenarios is not None:
            for source in staged:
                payload = torch.load(source, map_location="cpu", weights_only=False)
                payload.update(capture_mode="manifold_intervention", phase="unlabeled", phase_idx=-1, phase_slot=-1)
                _atomic_torch_save(payload, self.samples_dir / source.name)
                source.unlink()
            return len(staged)

        def cleanup() -> None:
            for path in staged:
                path.unlink(missing_ok=True)

        existing = self._existing_samples()
        if len(existing) >= self.max_samples:
            cleanup()
            return 0

        phase_counts: Counter[str] = Counter()
        for path in existing:
            payload = torch.load(path, map_location="cpu", weights_only=False)
            phase = payload.get("phase")
            if phase in PHASE_NAMES:
                phase_counts[str(phase)] += 1

        per_phase = self.max_samples // len(PHASE_NAMES)
        selected: list[tuple[int, int, Path]] = []
        count = len(staged)
        if count < len(PHASE_NAMES):
            if count == 1:
                phase_indices = [len(PHASE_NAMES) // 2]
            else:
                phase_indices = [
                    round(index * (len(PHASE_NAMES) - 1) / (count - 1))
                    for index in range(count)
                ]
            for source, phase_idx in zip(staged, phase_indices, strict=True):
                phase = PHASE_NAMES[phase_idx]
                slot = int(phase_counts[phase])
                if slot < per_phase:
                    selected.append((phase_idx, slot, source))
                    phase_counts[phase] += 1
        else:
            for phase_idx, phase in enumerate(PHASE_NAMES):
                slot = int(phase_counts[phase])
                if slot >= per_phase:
                    continue
                start = (phase_idx * count) // len(PHASE_NAMES)
                end = ((phase_idx + 1) * count) // len(PHASE_NAMES)
                selected.append((phase_idx, slot, staged[(start + end - 1) // 2]))

        selected = selected[: max(0, self.max_samples - len(existing))]

        for phase_idx, slot, source in selected:
            payload = torch.load(source, map_location="cpu", weights_only=False)
            payload["phase"] = PHASE_NAMES[phase_idx]
            payload["phase_idx"] = phase_idx
            payload["phase_slot"] = slot
            payload["episode_num_chunks"] = count
            payload["normalized_progress"] = float(payload["chunk_idx"]) / float(
                max(count - 1, 1)
            )
            destination = self.samples_dir / source.name
            _atomic_torch_save(payload, destination)
        cleanup()
        return len(selected)
