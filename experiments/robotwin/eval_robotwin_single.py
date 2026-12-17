"""
RobotWin single-task evaluation entrypoint (Hydra).

Features:
- Read `configs/sim_robotwin.yaml`.
- Check or create the symlink:
  `RoboTwin/policy/fastwam -> experiments/robotwin/fastwam`.
- Forward config overrides to the official RoboTwin entrypoint
  `script/eval_policy.py` and save logs.

Common arguments:
- `ckpt`: path to the FastWAM checkpoint (required).
- `EVALUATION.task_name`: task name to evaluate (required).
- `gpu_id`: sets `CUDA_VISIBLE_DEVICES`.

Examples:
1) Minimal run
   python experiments/robotwin/eval_robotwin_single.py \
     ckpt=/path/to/ckpt.pt \
     EVALUATION.task_name=click_alarmclock

2) Run with more evaluation overrides
   python experiments/robotwin/eval_robotwin_single.py \
     ckpt=/path/to/ckpt.pt \
     EVALUATION.task_name=click_alarmclock \
     EVALUATION.task_config=demo_randomized \
     EVALUATION.replan_steps=4 \
     EVALUATION.num_inference_steps=4 \
     gpu_id=0
"""

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
POLICY_NAME = "fastwam_policy"


def _worker_cuda_visible_devices(requested_gpu_id: int) -> str:
    parent_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not parent_visible:
        return str(requested_gpu_id)

    devices = [device.strip() for device in parent_visible.split(",") if device.strip()]
    if requested_gpu_id < 0 or requested_gpu_id >= len(devices):
        raise ValueError(
            f"gpu_id={requested_gpu_id} is outside parent CUDA_VISIBLE_DEVICES="
            f"{parent_visible!r}"
        )
    return devices[requested_gpu_id]


def _resolve_path(path_str: str, *, base: Path) -> Path:
    path = Path(os.path.expanduser(os.path.expandvars(str(path_str))))
    if not path.is_absolute():
        path = (base / path).resolve()
    return path.resolve()


def _resolve_optional_path(path_value: Any, *, base: Path) -> Path | None:
    if path_value is None:
        return None
    text = str(path_value).strip()
    if text == "" or text.lower() in {"none", "null"}:
        return None
    return _resolve_path(text, base=base)


def _resolve_dataset_stats_path(cfg: DictConfig, ckpt_path: Path) -> Path:
    explicit = _resolve_optional_path(cfg.EVALUATION.dataset_stats_path, base=PROJECT_ROOT)
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)

    for parent in list(ckpt_path.parents)[:4]:
        candidates.append((parent / "dataset_stats.json").resolve())

    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.exists():
            return resolved

    raise FileNotFoundError(
        "Failed to locate dataset_stats.json. Tried explicit "
        "EVALUATION.dataset_stats_path and checkpoint parent directories. "
        "Please pass EVALUATION.dataset_stats_path=/path/to/dataset_stats.json."
    )


def _resolve_ckpt_tag(ckpt_path: Path) -> str:
    parts = ckpt_path.resolve().parts
    if "runs" in parts:
        runs_idx = parts.index("runs")
        if runs_idx + 2 >= len(parts):
            raise ValueError(
                f"`ckpt` under runs must follow .../runs/<task>/<date_dir>/..., got: {ckpt_path}"
            )
        task_name = parts[runs_idx + 1]
        date_dir = parts[runs_idx + 2]
        if task_name == "" or date_dir == "":
            raise ValueError(
                f"`ckpt` under runs must follow .../runs/<task>/<date_dir>/..., got: {ckpt_path}"
            )
        return f"{task_name}_{date_dir}"
    return ckpt_path.stem


def _ensure_policy_symlink(robotwin_root: Path, policy_source_dir: Path) -> Path:
    policy_root = robotwin_root / "policy"
    if not policy_root.is_dir():
        raise FileNotFoundError(f"RoboTwin policy directory not found: {policy_root}")

    policy_target = policy_root / POLICY_NAME
    source_resolved = policy_source_dir.resolve()

    if not policy_target.exists() and not policy_target.is_symlink():
        policy_target.symlink_to(source_resolved, target_is_directory=True)
        return policy_target

    if policy_target.is_symlink():
        target_resolved = policy_target.resolve()
        if target_resolved != source_resolved:
            raise RuntimeError(
                f"Policy symlink conflict: {policy_target} -> {target_resolved}, "
                f"expected -> {source_resolved}"
            )
        return policy_target

    raise RuntimeError(
        f"Path already exists and is not a symlink: {policy_target}. "
        "Please handle it manually to avoid overriding existing policy files."
    )


def _format_override_value(value: Any) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    if value is None:
        return "None"
    if isinstance(value, (int, float)):
        return str(value)
    return repr(str(value))


def _append_override(overrides: list[str], key: str, value: Any, *, skip_none: bool = True) -> None:
    if skip_none and value is None:
        return
    overrides.extend([f"--{key}", _format_override_value(value)])


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_robotwin.yaml")
def main(cfg: DictConfig):
    if cfg.ckpt is None:
        raise ValueError("`ckpt` must not be None.")
    if cfg.EVALUATION.task_name is None:
        raise ValueError("`EVALUATION.task_name` must not be None.")

    ckpt_path = _resolve_path(str(cfg.ckpt), base=PROJECT_ROOT)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt_tag = _resolve_ckpt_tag(ckpt_path)

    robotwin_root = _resolve_path(str(cfg.EVALUATION.robotwin_root), base=PROJECT_ROOT)
    if not robotwin_root.exists():
        raise FileNotFoundError(f"RoboTwin root not found: {robotwin_root}")

    policy_source_dir = (PROJECT_ROOT / "experiments" / "robotwin" / POLICY_NAME).resolve()
    if not policy_source_dir.is_dir():
        raise FileNotFoundError(f"Policy source directory not found: {policy_source_dir}")

    _ensure_policy_symlink(robotwin_root=robotwin_root, policy_source_dir=policy_source_dir)

    output_dir = _resolve_path(str(cfg.EVALUATION.output_dir), base=PROJECT_ROOT)
    run_ts = output_dir.name
    if run_ts == "":
        raise ValueError(f"Invalid EVALUATION.output_dir (missing run_ts): {output_dir}")
    run_output_dir = (
        PROJECT_ROOT
        / "evaluate_results"
        / "robotwin"
        / ckpt_tag
        / run_ts
    )
    run_output_dir.mkdir(parents=True, exist_ok=True)
    log_file = run_output_dir / (
        f"eval_{str(cfg.EVALUATION.task_name)}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    )
    robotwin_eval_base = (
        PROJECT_ROOT
        / "evaluate_results"
        / "robotwin"
        / ckpt_tag
        / run_ts
        / str(cfg.EVALUATION.task_name)
    )

    sim_cfg_path = (PROJECT_ROOT / "configs" / "sim_robotwin.yaml").resolve()
    sim_task = HydraConfig.get().runtime.choices.get("task")

    dataset_stats_path = _resolve_dataset_stats_path(cfg, ckpt_path)

    seed_bank_mode = str(cfg.EVALUATION.get("eval_seed_bank_mode", "none") or "none").lower()
    if seed_bank_mode not in {"none", "record", "replay"}:
        raise ValueError(
            "EVALUATION.eval_seed_bank_mode must be one of: none, record, replay; "
            f"got {seed_bank_mode!r}"
        )
    seed_bank_root = _resolve_optional_path(
        cfg.EVALUATION.get("eval_seed_bank_root", None),
        base=PROJECT_ROOT,
    )
    derived_seed_file = None
    derived_episode_info_file = None
    derived_seed_output_dir = None
    if seed_bank_mode in {"record", "replay"}:
        if seed_bank_root is None:
            raise ValueError(
                "EVALUATION.eval_seed_bank_root is required when "
                "eval_seed_bank_mode is record or replay."
            )
        task_seed_dir = (
            seed_bank_root
            / str(cfg.EVALUATION.task_config)
            / str(cfg.EVALUATION.task_name)
        ).resolve()
        if seed_bank_mode == "record":
            derived_seed_output_dir = task_seed_dir
        elif seed_bank_mode == "replay":
            derived_seed_file = task_seed_dir / "seed.txt"
            derived_episode_info_file = task_seed_dir / "episodes.jsonl"

    explicit_seed_file = _resolve_optional_path(
        cfg.EVALUATION.get("eval_seed_file", None),
        base=PROJECT_ROOT,
    )
    explicit_episode_info_file = _resolve_optional_path(
        cfg.EVALUATION.get("eval_episode_info_file", None),
        base=PROJECT_ROOT,
    )
    explicit_seed_output_dir = _resolve_optional_path(
        cfg.EVALUATION.get("eval_seed_output_dir", None),
        base=PROJECT_ROOT,
    )

    overrides: list[str] = []
    _append_override(overrides, "task_name", cfg.EVALUATION.task_name)
    _append_override(overrides, "task_config", cfg.EVALUATION.task_config)
    _append_override(overrides, "ckpt_setting", str(ckpt_path))
    _append_override(overrides, "seed", cfg.seed)
    _append_override(overrides, "policy_name", cfg.EVALUATION.policy_name)
    _append_override(overrides, "instruction_type", cfg.EVALUATION.instruction_type)
    _append_override(overrides, "eval_num_episodes", cfg.EVALUATION.eval_num_episodes)

    _append_override(overrides, "sim_cfg_path", str(sim_cfg_path))
    _append_override(overrides, "sim_task", sim_task)
    _append_override(overrides, "eval_output_dir", str(robotwin_eval_base))
    _append_override(overrides, "mixed_precision", cfg.mixed_precision)
    _append_override(overrides, "device", cfg.EVALUATION.device)
    _append_override(overrides, "dataset_stats_path", str(dataset_stats_path))
    _append_override(overrides, "action_horizon", cfg.EVALUATION.action_horizon)
    _append_override(overrides, "replan_steps", cfg.EVALUATION.replan_steps)
    _append_override(overrides, "num_inference_steps", cfg.EVALUATION.num_inference_steps)
    _append_override(overrides, "sigma_shift", cfg.EVALUATION.sigma_shift)
    _append_override(overrides, "text_cfg_scale", cfg.EVALUATION.text_cfg_scale)
    _append_override(overrides, "negative_prompt", cfg.EVALUATION.negative_prompt)
    _append_override(overrides, "rand_device", cfg.EVALUATION.rand_device)
    _append_override(overrides, "tiled", cfg.EVALUATION.tiled)
    _append_override(overrides, "timing_enabled", cfg.EVALUATION.timing_enabled)
    _append_override(overrides, "velocity_cache_enabled", cfg.EVALUATION.get("velocity_cache_enabled", False))
    _append_override(overrides, "velocity_cache_cos_threshold", cfg.EVALUATION.get("velocity_cache_cos_threshold", 0.995))
    _append_override(overrides, "velocity_cache_reuse_criterion", cfg.EVALUATION.get("velocity_cache_reuse_criterion", "cosine"))
    _append_override(overrides, "velocity_cache_proj_delta_threshold", cfg.EVALUATION.get("velocity_cache_proj_delta_threshold", 0.05))
    _append_override(overrides, "velocity_cache_min_real_steps", cfg.EVALUATION.get("velocity_cache_min_real_steps", 3))
    _append_override(overrides, "velocity_cache_max_consecutive_reuse", cfg.EVALUATION.get("velocity_cache_max_consecutive_reuse", 1))
    muninn_calibration_path = cfg.EVALUATION.get("velocity_cache_muninn_calibration_path", None)
    if muninn_calibration_path is not None:
        muninn_calibration_path = _resolve_optional_path(
            str(muninn_calibration_path), base=PROJECT_ROOT
        )
    _append_override(
        overrides,
        "velocity_cache_muninn_calibration_path",
        None if muninn_calibration_path is None else str(muninn_calibration_path),
    )
    _append_override(overrides, "velocity_cache_muninn_risk_tolerance", cfg.EVALUATION.get("velocity_cache_muninn_risk_tolerance", 0.0))
    _append_override(overrides, "velocity_cache_log_enabled", cfg.EVALUATION.get("velocity_cache_log_enabled", False))
    _append_override(overrides, "muninn_step_probe_enabled", cfg.EVALUATION.get("muninn_step_probe_enabled", False))
    _append_override(overrides, "muninn_step_probe_log_enabled", cfg.EVALUATION.get("muninn_step_probe_log_enabled", False))
    _append_override(overrides, "residual_cache_enabled", cfg.EVALUATION.get("residual_cache_enabled", False))
    _append_override(overrides, "residual_cache_policy", cfg.EVALUATION.get("residual_cache_policy", "none"))
    _append_override(overrides, "residual_cache_max_consecutive", cfg.EVALUATION.get("residual_cache_max_consecutive", 1))
    _append_override(overrides, "residual_cache_threshold", cfg.EVALUATION.get("residual_cache_threshold", 0.04))
    _append_override(overrides, "residual_cache_layers", cfg.EVALUATION.get("residual_cache_layers", "6-23"))
    _append_override(overrides, "residual_cache_steps", cfg.EVALUATION.get("residual_cache_steps", "3-8"))
    _append_override(overrides, "residual_cache_budget_rank_k", cfg.EVALUATION.get("residual_cache_budget_rank_k", 6))
    _append_override(overrides, "residual_cache_budget_rank_step", cfg.EVALUATION.get("residual_cache_budget_rank_step", 7))
    _append_override(overrides, "residual_cache_budget_rank_full_steps", cfg.EVALUATION.get("residual_cache_budget_rank_full_steps", "3-5,8"))
    _append_override(overrides, "residual_cache_counterfactual_probe_enabled", cfg.EVALUATION.get("residual_cache_counterfactual_probe_enabled", False))
    _append_override(overrides, "residual_cache_counterfactual_probe_step", cfg.EVALUATION.get("residual_cache_counterfactual_probe_step", 7))
    _append_override(overrides, "residual_cache_counterfactual_probe_layers", cfg.EVALUATION.get("residual_cache_counterfactual_probe_layers", "6-26"))
    residual_cache_static_policy = cfg.EVALUATION.get("residual_cache_static_policy", None)
    if residual_cache_static_policy is not None:
        policy_text = str(residual_cache_static_policy).strip()
        if policy_text and policy_text[0] not in "[{":
            resolved_policy = _resolve_optional_path(policy_text, base=PROJECT_ROOT)
            residual_cache_static_policy = (
                None if resolved_policy is None else str(resolved_policy)
            )
    _append_override(
        overrides,
        "residual_cache_static_policy",
        residual_cache_static_policy,
    )
    _append_override(overrides, "residual_cache_log_enabled", cfg.EVALUATION.get("residual_cache_log_enabled", False))
    _append_override(
        overrides,
        "skip_get_obs_within_replan",
        cfg.EVALUATION.skip_get_obs_within_replan,
    )
    _append_override(
        overrides,
        "eval_video_log",
        cfg.EVALUATION.get("eval_video_log", None),
    )
    seed_file_override = explicit_seed_file or derived_seed_file
    episode_info_file_override = explicit_episode_info_file or derived_episode_info_file
    seed_output_dir_override = explicit_seed_output_dir or derived_seed_output_dir
    if seed_file_override is not None:
        _append_override(overrides, "eval_seed_file", str(seed_file_override))
    if episode_info_file_override is not None:
        _append_override(overrides, "eval_episode_info_file", str(episode_info_file_override))
    if seed_output_dir_override is not None:
        _append_override(overrides, "eval_seed_output_dir", str(seed_output_dir_override))
    _append_override(overrides, "load_text_encoder", cfg.EVALUATION.load_text_encoder)
    _append_override(overrides, "text_encoder_device", cfg.EVALUATION.text_encoder_device)

    cmd = [
        sys.executable,
        "-u",
        "script/eval_policy.py",
        "--config",
        f"policy/{POLICY_NAME}/deploy_policy.yml",
        "--overrides",
        *overrides,
    ]

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = _worker_cuda_visible_devices(int(cfg.gpu_id))
    env["PYTHONUNBUFFERED"] = "1"
    env["ROBOTWIN_TASK_NAME"] = str(cfg.EVALUATION.task_name)
    env["ROBOTWIN_TASK_CONFIG"] = str(cfg.EVALUATION.task_config)
    if bool(cfg.EVALUATION.get("mddit_calibration_capture_enabled", False)):
        calibration_dir = _resolve_optional_path(
            cfg.EVALUATION.get("mddit_calibration_dir", None),
            base=PROJECT_ROOT,
        )
        if calibration_dir is None:
            raise ValueError(
                "EVALUATION.mddit_calibration_dir is required when calibration "
                "capture is enabled"
            )
        env["ROBOTWIN_MDDIT_CALIBRATION_DIR"] = str(calibration_dir)
        env["ROBOTWIN_MDDIT_CALIBRATION_RUN_ID"] = str(
            cfg.EVALUATION.get("mddit_calibration_capture_run_id", 0)
        )
        env["ROBOTWIN_MDDIT_CALIBRATION_MAX_SAMPLES"] = str(
            int(
                cfg.EVALUATION.get(
                    "mddit_calibration_max_samples_per_task_phase", 10
                )
            )
        )
    if bool(cfg.EVALUATION.get("action_delta_probe_enabled", False)):
        env["ROBOTWIN_ACTION_DELTA_PROBE_DIR"] = str(robotwin_eval_base / "action_delta_probe")
    if bool(cfg.EVALUATION.get("projected_action_probe_enabled", False)):
        env["ROBOTWIN_PROJECTED_ACTION_PROBE_DIR"] = str(robotwin_eval_base / "projected_action_probe")
    prefix_projection_exit_step = cfg.EVALUATION.get("prefix_projection_exit_step", None)
    if prefix_projection_exit_step is not None:
        env["ROBOTWIN_PREFIX_PROJECTION_EXIT_STEP"] = str(int(prefix_projection_exit_step))
        env["ROBOTWIN_PREFIX_PROJECTION_DIR"] = str(robotwin_eval_base / "prefix_projection_probe")
        if bool(cfg.EVALUATION.get("prefix_projection_save_velocity", False)):
            env["ROBOTWIN_PREFIX_PROJECTION_SAVE_VELOCITY"] = "1"
        if bool(cfg.EVALUATION.get("prefix_projection_save_velocity_tensor", False)):
            env["ROBOTWIN_PREFIX_PROJECTION_SAVE_VELOCITY_TENSOR"] = "1"

    wall_t0 = time.perf_counter()
    with open(log_file, "w", encoding="utf-8") as log_f:
        process = subprocess.Popen(
            cmd,
            cwd=str(robotwin_root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_f.write(line)
            log_f.flush()
        return_code = process.wait()
    wall_elapsed = time.perf_counter() - wall_t0

    timing_path = robotwin_eval_base / f"timing_{str(cfg.EVALUATION.task_config)}.json"
    timing_path.parent.mkdir(parents=True, exist_ok=True)
    timing_path.write_text(json.dumps({
        "task_name": str(cfg.EVALUATION.task_name),
        "task_config": str(cfg.EVALUATION.task_config),
        "eval_num_episodes": int(cfg.EVALUATION.eval_num_episodes),
        "wall_time_s": float(wall_elapsed),
        "return_code": int(return_code),
        "velocity_cache_enabled": bool(cfg.EVALUATION.get("velocity_cache_enabled", False)),
    }, indent=2), encoding="utf-8")

    if return_code != 0:
        raise RuntimeError(f"RoboTwin evaluation failed with return code {return_code}. Log: {log_file}")

    print(f"Evaluation finished successfully. Log saved to: {log_file}")
    OmegaConf.save(
        config=cfg,
        f=str(run_output_dir / f"eval_config_{str(cfg.EVALUATION.task_name)}.yaml"),
    )


if __name__ == "__main__":
    main()
