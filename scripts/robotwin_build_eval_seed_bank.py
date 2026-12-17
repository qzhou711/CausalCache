#!/usr/bin/env python
"""Build a RoboTwin eval seed bank with expert-only checks.

The output is intentionally separate from RoboTwin data collection. It stores
expert-feasible seeds plus the episode info needed by eval instruction generation.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROBOTWIN_ROOT = PROJECT_ROOT / "third_party" / "RoboTwin"
if str(ROBOTWIN_ROOT) not in sys.path:
    sys.path.insert(0, str(ROBOTWIN_ROOT))


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.load(f.read(), Loader=yaml.FullLoader)


def load_task(task_name: str):
    module = importlib.import_module(f"envs.{task_name}")
    return getattr(module, task_name)()


def build_args(task_name: str, task_config: str) -> dict:
    from envs import CONFIGS_PATH

    args = load_yaml(ROBOTWIN_ROOT / "task_config" / f"{task_config}.yml")
    args["task_name"] = task_name
    args["task_config"] = task_config
    args["need_plan"] = True
    args["save_data"] = False
    args["eval_mode"] = True
    args["render_freq"] = 0
    args["eval_video_log"] = False

    embodiment_types = load_yaml(Path(CONFIGS_PATH) / "_embodiment_config.yml")
    embodiment_type = args.get("embodiment")

    def embodiment_file(name: str) -> str:
        robot_file = embodiment_types[name]["file_path"]
        if robot_file is None:
            raise RuntimeError(f"Missing embodiment file for {name}")
        return robot_file

    if len(embodiment_type) == 1:
        args["left_robot_file"] = embodiment_file(embodiment_type[0])
        args["right_robot_file"] = embodiment_file(embodiment_type[0])
        args["dual_arm_embodied"] = True
        args["embodiment_name"] = str(embodiment_type[0])
    elif len(embodiment_type) == 3:
        args["left_robot_file"] = embodiment_file(embodiment_type[0])
        args["right_robot_file"] = embodiment_file(embodiment_type[1])
        args["embodiment_dis"] = embodiment_type[2]
        args["dual_arm_embodied"] = False
        args["embodiment_name"] = f"{embodiment_type[0]}+{embodiment_type[1]}"
    else:
        raise RuntimeError("embodiment must contain 1 or 3 entries")

    args["left_embodiment_config"] = load_yaml(Path(args["left_robot_file"]) / "config.yml")
    args["right_embodiment_config"] = load_yaml(Path(args["right_robot_file"]) / "config.yml")
    return args


def read_seed_file(path: Path) -> list[int]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8").strip()
    return [int(x) for x in text.split()] if text else []


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_seed_file(path: Path, seeds: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(" ".join(str(seed) for seed in seeds) + ("\n" if seeds else ""), encoding="utf-8")


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def check_seed(task_name: str, args: dict, seed: int, now_ep_num: int) -> tuple[bool, dict]:
    env = load_task(task_name)
    record = {"seed": seed, "ok": False}
    try:
        env.setup_demo(now_ep_num=now_ep_num, seed=seed, is_test=True, **args)
        episode_info = env.play_once()
        ok = bool(env.plan_success and env.check_success())
        record.update(
            {
                "ok": ok,
                "plan_success": bool(env.plan_success),
                "check_success": bool(env.check_success()),
                "info": episode_info.get("info", {}) if isinstance(episode_info, dict) else {},
            }
        )
        return ok, record
    except Exception as exc:
        record.update(
            {
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback_tail": traceback.format_exc().splitlines()[-8:],
            }
        )
        return False, record
    finally:
        try:
            env.close_env()
        except Exception:
            pass


def build_for_task(task_name: str, ns: argparse.Namespace) -> None:
    args = build_args(task_name, ns.task_config)
    out_dir = Path(ns.output_root) / f"seed{ns.seed_arg}_start{ns.start_seed}" / ns.task_config / task_name
    seed_path = out_dir / "seed.txt"
    episode_path = out_dir / "episodes.jsonl"
    stats_path = out_dir / "stats.json"
    attempt_path = out_dir / "attempts.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = read_seed_file(seed_path)
    episode_records = read_jsonl(episode_path)
    if len(episode_records) < len(seeds):
        raise RuntimeError(f"{episode_path} has fewer records than {seed_path}")
    next_seed = max(seeds) + 1 if seeds else ns.start_seed
    attempts = 0
    failures = 0
    t0 = time.time()

    print(f"[{task_name}] target={ns.target} existing={len(seeds)} start_next={next_seed} output={seed_path}", flush=True)
    while len(seeds) < ns.target:
        if ns.max_attempts > 0 and attempts >= ns.max_attempts:
            break
        attempts += 1
        ok, record = check_seed(task_name, args, next_seed, len(seeds))
        record["attempt_index"] = attempts
        append_jsonl(attempt_path, record)
        if ok:
            seeds.append(next_seed)
            write_seed_file(seed_path, seeds)
            append_jsonl(episode_path, {"seed": next_seed, "info": record.get("info", {})})
            print(f"[{task_name}] ok {len(seeds)}/{ns.target} seed={next_seed} attempts={attempts}", flush=True)
        else:
            failures += 1
            reason = record.get("error_type") or f"plan={record.get('plan_success')} check={record.get('check_success')}"
            print(f"[{task_name}] skip seed={next_seed} reason={reason} attempts={attempts}", flush=True)
        next_seed += 1

    elapsed = time.time() - t0
    stats = {
        "task_name": task_name,
        "task_config": ns.task_config,
        "seed_arg": ns.seed_arg,
        "start_seed": ns.start_seed,
        "target": ns.target,
        "found": len(seeds),
        "attempts_this_run": attempts,
        "failures_this_run": failures,
        "next_seed": next_seed,
        "elapsed_sec": elapsed,
        "seed_file": str(seed_path),
        "episode_file": str(episode_path),
        "attempt_log": str(attempt_path),
    }
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{task_name}] done found={len(seeds)} attempts={attempts} elapsed_sec={elapsed:.1f}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--seed-arg", type=int, default=42)
    parser.add_argument("--start-seed", type=int, default=None)
    parser.add_argument("--target", type=int, default=3)
    parser.add_argument("--max-attempts", type=int, default=0)
    parser.add_argument("--output-root", default="evaluate_results/robotwin_seed_bank")
    ns = parser.parse_args()
    if ns.start_seed is None:
        ns.start_seed = 100000 * (1 + ns.seed_arg)

    output_root = Path(ns.output_root)
    if not output_root.is_absolute():
        ns.output_root = str((PROJECT_ROOT / output_root).resolve())

    os.chdir(ROBOTWIN_ROOT)
    for task_name in ns.tasks:
        build_for_task(task_name, ns)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
