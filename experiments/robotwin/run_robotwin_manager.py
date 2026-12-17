import csv
import json
import os
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, NamedTuple

import hydra
import yaml
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SINGLE_ENTRY = PROJECT_ROOT / "experiments" / "robotwin" / "eval_robotwin_single.py"
EVAL_STEP_LIMIT_FILE = PROJECT_ROOT / "third_party" / "RoboTwin" / "task_config" / "_eval_step_limit.yml"
TERMINATE_TIMEOUT_SEC = 10
POLL_INTERVAL_SEC = 2


def _resolve_path(path_str: str, *, base: Path) -> Path:
    path = Path(os.path.expanduser(os.path.expandvars(str(path_str))))
    if not path.is_absolute():
        path = (base / path).resolve()
    return path.resolve()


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


def _is_blocked_override(raw_override: str) -> bool:
    key = raw_override.split("=", 1)[0].lstrip("+~")
    if key in {
        "ckpt",
        "gpu_id",
        "EVALUATION.task_name",
        "EVALUATION.task_config",
        "EVALUATION.output_dir",
    }:
        return True
    return key.startswith("MULTIRUN.") or key.startswith("hydra.")


def _collect_worker_overrides() -> list[str]:
    return [ov for ov in HydraConfig.get().overrides.task if not _is_blocked_override(ov)]


def _load_all_tasks() -> list[str]:
    if not EVAL_STEP_LIMIT_FILE.exists():
        raise FileNotFoundError(f"Task list file not found: {EVAL_STEP_LIMIT_FILE}")
    with EVAL_STEP_LIMIT_FILE.open("r", encoding="utf-8") as f:
        task_map = yaml.safe_load(f)
    if not isinstance(task_map, dict) or len(task_map) == 0:
        raise ValueError(f"Invalid task map in: {EVAL_STEP_LIMIT_FILE}")
    tasks = list(task_map.keys())
    # Keep original order and remove duplicates.
    seen = set()
    dedup_tasks: list[str] = []
    for task in tasks:
        if task in seen:
            continue
        seen.add(task)
        dedup_tasks.append(task)
    return dedup_tasks


def _load_task_list(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Task list file not found: {path}")
    tasks = []
    seen = set()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        task = raw_line.split("#", 1)[0].strip()
        if not task or task in seen:
            continue
        seen.add(task)
        tasks.append(task)
    if not tasks:
        raise ValueError(f"Task list is empty: {path}")
    unknown = sorted(set(tasks) - set(_load_all_tasks()))
    if unknown:
        raise ValueError(f"Unknown RoboTwin tasks in {path}: {unknown}")
    return tasks


def _parse_success_rate(result_file: Path) -> float:
    if not result_file.exists():
        raise FileNotFoundError(f"Result file not found: {result_file}")
    text = result_file.read_text(encoding="utf-8")
    last_value: float | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped == "":
            continue
        try:
            last_value = float(stripped)
        except ValueError:
            continue
    if last_value is None:
        raise ValueError(f"Failed to parse success rate from: {result_file}")
    return last_value


def _phase_result_filename(phase: str) -> str:
    if phase == "clean":
        return "_result_clean.txt"
    if phase == "random":
        return "_result_random.txt"
    raise ValueError(f"Unsupported phase: {phase}")


def _mean_or_none(values: list[float | None]) -> float | None:
    valid = [v for v in values if v is not None]
    if len(valid) == 0:
        return None
    return float(sum(valid) / len(valid))


def _to_jsonable(value: float | None) -> float | None:
    if value is None:
        return None
    return float(value)


@dataclass
class RunningState:
    task_name: str
    gpu_id: int
    phase: str  # "clean" | "random"
    process: subprocess.Popen[str]


class WorkUnit(NamedTuple):
    task_name: str
    phase: str
    attempt: int


@hydra.main(version_base="1.3", config_path="../../configs", config_name="sim_robotwin.yaml")
def main(cfg: DictConfig):
    if cfg.ckpt is None:
        raise ValueError("`ckpt` must not be None.")
    if not SINGLE_ENTRY.exists():
        raise FileNotFoundError(f"Single evaluation entry not found: {SINGLE_ENTRY}")

    ckpt_path = _resolve_path(str(cfg.ckpt), base=PROJECT_ROOT)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt_tag = _resolve_ckpt_tag(ckpt_path)

    robotwin_root = _resolve_path(str(cfg.EVALUATION.robotwin_root), base=PROJECT_ROOT)
    if not robotwin_root.exists():
        raise FileNotFoundError(f"RoboTwin root not found: {robotwin_root}")

    num_gpus = int(cfg.MULTIRUN.num_gpus)
    if num_gpus <= 0:
        raise ValueError("`MULTIRUN.num_gpus` must be > 0.")
    max_tasks_per_gpu = int(cfg.MULTIRUN.max_tasks_per_gpu)
    if max_tasks_per_gpu <= 0:
        raise ValueError("`MULTIRUN.max_tasks_per_gpu` must be > 0.")
    launch_stagger_sec = float(cfg.MULTIRUN.get("launch_stagger_sec", 0.0))
    if launch_stagger_sec < 0:
        raise ValueError("`MULTIRUN.launch_stagger_sec` must be >= 0.")
    continue_on_failure = bool(cfg.MULTIRUN.get("continue_on_failure", False))
    retry_missing = int(cfg.MULTIRUN.get("retry_missing", 0))
    if retry_missing < 0:
        raise ValueError("`MULTIRUN.retry_missing` must be >= 0.")
    skip_completed = bool(cfg.MULTIRUN.get("skip_completed", True))
    gpu_ids = list(range(num_gpus))

    output_dir = _resolve_path(str(cfg.EVALUATION.output_dir), base=PROJECT_ROOT)
    run_ts = output_dir.name
    if run_ts == "":
        raise ValueError(f"Invalid EVALUATION.output_dir (missing run_ts): {output_dir}")
    run_output_dir = PROJECT_ROOT / "evaluate_results" / "robotwin" / ckpt_tag / run_ts
    run_output_dir.mkdir(parents=True, exist_ok=True)

    manager_log = run_output_dir / "manager.log"
    failed_tasks_file = run_output_dir / "failed_tasks.txt"
    summary_csv = run_output_dir / "summary.csv"
    summary_json = run_output_dir / "summary.json"

    task_name_cfg = cfg.EVALUATION.task_name
    task_list_cfg = cfg.EVALUATION.get("task_list_file", None)
    if task_name_cfg is not None and str(task_name_cfg).strip() != "":
        tasks = [str(task_name_cfg)]
    elif task_list_cfg is not None and str(task_list_cfg).strip() != "":
        task_list_path = _resolve_path(str(task_list_cfg), base=PROJECT_ROOT)
        tasks = _load_task_list(task_list_path)
    else:
        tasks = _load_all_tasks()

    extra_overrides = _collect_worker_overrides()

    task_rates: dict[str, dict[str, float | None]] = {
        task: {"clean": None, "random": None} for task in tasks
    }
    failed_records: list[dict[str, Any]] = []
    pending_units: deque[WorkUnit] = deque()
    running_states: list[RunningState] = []

    phase_to_task_config = {
        "clean": "demo_clean",
        "random": "demo_randomized",
    }
    phases = [str(phase) for phase in cfg.MULTIRUN.get("phases", ["clean", "random"])]
    if len(phases) == 0:
        raise ValueError("`MULTIRUN.phases` must contain at least one phase.")
    for phase in phases:
        if phase not in phase_to_task_config:
            raise ValueError(f"Unsupported MULTIRUN phase: {phase}. Expected one of {list(phase_to_task_config)}")

    def log(msg: str) -> None:
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with manager_log.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()

    def build_cmd(*, task_name: str, gpu_id: int, phase: str) -> list[str]:
        task_config = phase_to_task_config[phase]
        cmd = [
            sys.executable,
            str(SINGLE_ENTRY),
            f"ckpt={str(ckpt_path)}",
            f"gpu_id={gpu_id}",
            f"EVALUATION.task_name={task_name}",
            f"EVALUATION.task_config={task_config}",
            f"EVALUATION.output_dir={str(output_dir)}",
        ]
        cmd.extend(extra_overrides)
        return cmd

    def launch_phase(task_name: str, gpu_id: int, phase: str) -> RunningState:
        cmd = build_cmd(task_name=task_name, gpu_id=gpu_id, phase=phase)
        log(
            f"launch task={task_name} phase={phase} gpu={gpu_id} "
            f"cmd={' '.join(cmd)}"
        )
        process = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            text=True,
        )
        return RunningState(
            task_name=task_name,
            gpu_id=gpu_id,
            phase=phase,
            process=process,
        )

    def terminate_all_running() -> None:
        for state in list(running_states):
            if state.process.poll() is not None:
                continue
            log(f"terminating task={state.task_name} phase={state.phase} gpu={state.gpu_id}")
            state.process.terminate()
        deadline = time.time() + TERMINATE_TIMEOUT_SEC
        for state in list(running_states):
            if state.process.poll() is not None:
                continue
            remaining = max(0.0, deadline - time.time())
            try:
                state.process.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                log(f"killing task={state.task_name} phase={state.phase} gpu={state.gpu_id}")
                state.process.kill()
                state.process.wait()

    def gpu_running_count(gpu_id: int) -> int:
        count = 0
        for state in running_states:
            if state.gpu_id != gpu_id:
                continue
            if state.process.poll() is None:
                count += 1
        return count

    def result_file_for(task_name: str, phase: str) -> Path:
        return run_output_dir / task_name / _phase_result_filename(phase)

    def maybe_load_existing_result(task_name: str, phase: str) -> bool:
        result_file = result_file_for(task_name, phase)
        if not result_file.exists():
            return False
        try:
            task_rates[task_name][phase] = _parse_success_rate(result_file)
        except Exception:
            return False
        return True

    def missing_units(attempt: int) -> list[WorkUnit]:
        units: list[WorkUnit] = []
        for task_name in tasks:
            # Preserve phase order: do not schedule a later phase until all
            # earlier phases for the same task have a parsed result.
            for phase in phases:
                if task_rates[task_name][phase] is None:
                    units.append(WorkUnit(task_name=task_name, phase=phase, attempt=attempt))
                    break
        return units

    def enqueue_missing(attempt: int) -> int:
        units = missing_units(attempt)
        pending_units.extend(units)
        return len(units)

    def try_launch_pending(gpu_id: int) -> None:
        while len(pending_units) > 0 and gpu_running_count(gpu_id) < max_tasks_per_gpu:
            unit = pending_units.popleft()
            running_states.append(launch_phase(task_name=unit.task_name, gpu_id=gpu_id, phase=unit.phase))

    if skip_completed:
        loaded_existing = 0
        for task_name in tasks:
            for phase in phases:
                if maybe_load_existing_result(task_name, phase):
                    loaded_existing += 1
    else:
        loaded_existing = 0

    enqueue_missing(attempt=0)

    def write_outputs() -> None:
        clean_mean = _mean_or_none([task_rates[t]["clean"] for t in tasks])
        random_mean = _mean_or_none([task_rates[t]["random"] for t in tasks])

        with summary_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["task_name", "clean_success_rate", "random_success_rate"])
            for task in tasks:
                writer.writerow(
                    [
                        task,
                        task_rates[task]["clean"],
                        task_rates[task]["random"],
                    ]
                )
            writer.writerow(["__overall__", clean_mean, random_mean])

        payload = {
            "per_task": [
                {
                    "task_name": task,
                    "clean_success_rate": _to_jsonable(task_rates[task]["clean"]),
                    "random_success_rate": _to_jsonable(task_rates[task]["random"]),
                }
                for task in tasks
            ],
            "overall": {
                "clean_mean_success_rate": _to_jsonable(clean_mean),
                "random_mean_success_rate": _to_jsonable(random_mean),
            },
        }
        summary_json.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        with failed_tasks_file.open("w", encoding="utf-8") as f:
            for rec in failed_records:
                f.write(
                    f"{rec['task_name']},{rec['phase']},gpu={rec['gpu_id']},"
                    f"return_code={rec['return_code']},reason={rec['reason']}\n"
                )

    log(
        f"manager start tasks={len(tasks)} gpu_ids={gpu_ids} "
        f"max_tasks_per_gpu={max_tasks_per_gpu} phases={phases} "
        f"launch_stagger_sec={launch_stagger_sec} "
        f"continue_on_failure={continue_on_failure} retry_missing={retry_missing} "
        f"skip_completed={skip_completed} output_dir={run_output_dir}"
    )
    if loaded_existing > 0:
        log(f"loaded existing results: {loaded_existing} task-phase entries")

    # Launch initial tasks for each GPU up to capacity.
    for idx, gpu_id in enumerate(gpu_ids):
        running_before = len(running_states)
        try_launch_pending(gpu_id)
        launched = len(running_states) > running_before
        if launched and launch_stagger_sec > 0 and idx < len(gpu_ids) - 1 and len(pending_units) > 0:
            time.sleep(launch_stagger_sec)

    has_failure = False
    failure_message = ""
    completed_attempt = 0

    while len(running_states) > 0:
        progressed = False
        for state in list(running_states):
            gpu_id = state.gpu_id
            return_code = state.process.poll()
            if return_code is None:
                continue
            progressed = True
            running_states.remove(state)

            if return_code != 0:
                has_failure = True
                failure_message = (
                    f"worker failed: task={state.task_name}, phase={state.phase}, "
                    f"gpu={gpu_id}, return_code={return_code}"
                )
                failed_records.append(
                    {
                        "task_name": state.task_name,
                        "phase": state.phase,
                        "gpu_id": gpu_id,
                        "return_code": return_code,
                        "reason": "process_failed",
                    }
                )
                log(failure_message)
                if continue_on_failure:
                    try_launch_pending(gpu_id)
                    continue
                terminate_all_running()
                running_states.clear()
                break

            result_file = result_file_for(state.task_name, state.phase)
            try:
                success_rate = _parse_success_rate(result_file)
            except Exception as exc:
                has_failure = True
                failure_message = (
                    f"result parse failed: task={state.task_name}, phase={state.phase}, "
                    f"gpu={gpu_id}, error={repr(exc)}"
                )
                failed_records.append(
                    {
                        "task_name": state.task_name,
                        "phase": state.phase,
                        "gpu_id": gpu_id,
                        "return_code": return_code,
                        "reason": "result_parse_failed",
                    }
                )
                log(failure_message)
                if continue_on_failure:
                    try_launch_pending(gpu_id)
                    continue
                terminate_all_running()
                running_states.clear()
                break

            task_rates[state.task_name][state.phase] = success_rate
            log(
                f"done task={state.task_name} phase={state.phase} gpu={gpu_id} "
                f"success_rate={success_rate:.4f}"
            )

            phase_idx = phases.index(state.phase)
            if phase_idx + 1 < len(phases):
                next_phase = phases[phase_idx + 1]
                if task_rates[state.task_name][next_phase] is None:
                    running_states.append(launch_phase(
                        task_name=state.task_name,
                        gpu_id=gpu_id,
                        phase=next_phase,
                    ))
                    continue

            try_launch_pending(gpu_id)

        if not progressed:
            time.sleep(POLL_INTERVAL_SEC)
            continue

        if len(running_states) == 0 and len(pending_units) == 0:
            missing_count = len(missing_units(attempt=completed_attempt + 1))
            if missing_count > 0 and completed_attempt < retry_missing:
                completed_attempt += 1
                requeued = enqueue_missing(attempt=completed_attempt)
                log(
                    f"retrying missing results: attempt={completed_attempt}/{retry_missing} "
                    f"units={requeued}"
                )
                for gpu_id in gpu_ids:
                    try_launch_pending(gpu_id)

    # Mark unresolved task-phases after all retry attempts.
    for unit in missing_units(attempt=completed_attempt):
        failed_records.append(
            {
                "task_name": unit.task_name,
                "phase": unit.phase,
                "gpu_id": -1,
                "return_code": -1,
                "reason": "missing_after_retries",
            }
        )

    write_outputs()
    log(f"summary saved: {summary_csv} and {summary_json}")

    if has_failure and not continue_on_failure:
        raise RuntimeError(failure_message)
    if has_failure and continue_on_failure:
        log("completed with recorded worker failures; continue_on_failure=true")

    log("manager finished successfully")


if __name__ == "__main__":
    main()
