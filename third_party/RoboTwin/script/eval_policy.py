import sys
import os
import subprocess
import json

sys.path.append("./")
sys.path.append(f"./policy")
sys.path.append("./description/utils")
from envs import CONFIGS_PATH
from envs.utils.create_actor import UnStableError

import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.robotwin.eval_rng import capture_numpy_rng, restore_instruction_rng
from collections import deque
import traceback

import yaml
from datetime import datetime
import importlib
import argparse
import pdb

from generate_episode_instructions import *

current_file_path = os.path.abspath(__file__)
parent_directory = os.path.dirname(current_file_path)


def class_decorator(task_name):
    envs_module = importlib.import_module(f"envs.{task_name}")
    try:
        env_class = getattr(envs_module, task_name)
        env_instance = env_class()
    except:
        raise SystemExit("No Task")
    return env_instance


def eval_function_decorator(policy_name, model_name):
    try:
        policy_model = importlib.import_module(policy_name)
        return getattr(policy_model, model_name)
    except ImportError as e:
        raise e

def get_camera_config(camera_type):
    camera_config_path = os.path.join(parent_directory, "../task_config/_camera_config.yml")

    assert os.path.isfile(camera_config_path), "task config file is missing"

    with open(camera_config_path, "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)

    assert camera_type in args, f"camera {camera_type} is not defined"
    return args[camera_type]


def get_embodiment_config(robot_file):
    robot_config_file = os.path.join(robot_file, "config.yml")
    with open(robot_config_file, "r", encoding="utf-8") as f:
        embodiment_args = yaml.load(f.read(), Loader=yaml.FullLoader)
    return embodiment_args


def get_eval_video_size(args):
    head_camera_cfg = get_camera_config(args["camera"]["head_camera_type"])
    video_w = int(head_camera_cfg["w"])
    video_h = int(head_camera_cfg["h"])

    if args["camera"].get("collect_wrist_camera", False):
        wrist_camera_cfg = get_camera_config(args["camera"]["wrist_camera_type"])
        wrist_w = int(wrist_camera_cfg["w"])
        wrist_h = int(wrist_camera_cfg["h"])
        video_w = max(video_w, wrist_w * 2)
        video_h = video_h + wrist_h

    return f"{video_w}x{video_h}"


def parse_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y"}:
            return True
        if lowered in {"0", "false", "no", "n"}:
            return False
    return bool(value)


def _result_suffix_from_task_config(task_config):
    if task_config == "demo_clean":
        return "clean"
    if task_config == "demo_randomized":
        return "random"
    raise ValueError(
        f"Unsupported `task_config` for fixed result naming: {task_config}. "
        "Expected one of: ['demo_clean', 'demo_randomized']."
    )


def _read_seed_bank(seed_file, episode_info_file, test_num):
    with open(str(seed_file), "r", encoding="utf-8") as f:
        seed_list = [int(x) for x in f.read().split()]

    episode_records = []
    with open(str(episode_info_file), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                record = json.loads(line)
                if "info" not in record:
                    raise ValueError(
                        f"eval episode record is missing `info`: {episode_info_file}"
                    )
                episode_records.append(record)

    if len(seed_list) < test_num or len(episode_records) < test_num:
        raise ValueError(
            f"eval seed bank is too small: seeds={len(seed_list)}, "
            f"episode_infos={len(episode_records)}, eval_num_episodes={test_num}"
        )
    return seed_list, episode_records


def _append_eval_seed_record(
    output_dir,
    *,
    task_name,
    task_config,
    seed,
    episode_info,
    episode_idx,
    instruction,
):
    output_dir = Path(str(output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_file = output_dir / "seed.txt"
    episode_file = output_dir / "episodes.jsonl"
    stats_file = output_dir / "stats.json"

    existing_seeds = []
    if seed_file.exists():
        text = seed_file.read_text(encoding="utf-8").strip()
        if text:
            existing_seeds = [int(x) for x in text.split()]
    if int(seed) in set(existing_seeds):
        return

    existing_seeds.append(int(seed))
    seed_file.write_text(
        " ".join(str(item) for item in existing_seeds) + "\n",
        encoding="utf-8",
    )
    with episode_file.open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "seed": int(seed),
                    "episode_idx": int(episode_idx),
                    "info": episode_info,
                    "instruction": str(instruction),
                    "post_instruction_numpy_rng": capture_numpy_rng(),
                },
                ensure_ascii=False,
            )
            + "\n"
        )

    stats = {
        "task_name": str(task_name),
        "task_config": str(task_config),
        "num_seeds": len(existing_seeds),
        "last_seed": int(seed),
        "seed_file": str(seed_file),
        "episode_info_file": str(episode_file),
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    if stats_file.exists():
        try:
            prev = json.loads(stats_file.read_text(encoding="utf-8"))
            prev.update(stats)
            stats = prev
        except Exception:
            pass
    stats_file.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Recorded eval seed: {seed} -> {seed_file}")


def main(usr_args):
    eval_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    task_name = usr_args["task_name"]
    task_config = usr_args["task_config"]
    ckpt_setting = usr_args["ckpt_setting"]
    # checkpoint_num = usr_args['checkpoint_num']
    policy_name = usr_args["policy_name"]
    instruction_type = usr_args["instruction_type"]
    skip_get_obs_within_replan = parse_bool(usr_args.get("skip_get_obs_within_replan", False))
    eval_num_episodes = int(usr_args.get("eval_num_episodes", 100))
    if eval_num_episodes <= 0:
        raise ValueError(f"`eval_num_episodes` must be > 0, got: {eval_num_episodes}")
    max_expert_check_attempts = int(usr_args.get("max_expert_check_attempts", 0) or 0)
    if max_expert_check_attempts < 0:
        raise ValueError(
            f"`max_expert_check_attempts` must be >= 0, got: {max_expert_check_attempts}"
        )
    replay_setup_retries = int(usr_args.get("eval_replay_setup_retries", 2) or 0)
    if replay_setup_retries < 0:
        raise ValueError(
            f"`eval_replay_setup_retries` must be >= 0, got: {replay_setup_retries}"
        )
    eval_output_dir = usr_args.get("eval_output_dir")
    save_dir = None
    video_save_dir = None
    video_size = None

    get_model = eval_function_decorator(policy_name, "get_model")

    with open(f"./task_config/{task_config}.yml", "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)

    eval_video_log = usr_args.get("eval_video_log")
    if eval_video_log is not None and str(eval_video_log).strip().lower() not in {
        "",
        "none",
        "null",
    }:
        args["eval_video_log"] = parse_bool(eval_video_log)

    args['task_name'] = task_name
    args["task_config"] = task_config
    args["ckpt_setting"] = ckpt_setting
    args["max_expert_check_attempts"] = max_expert_check_attempts
    args["eval_replay_setup_retries"] = replay_setup_retries

    embodiment_type = args.get("embodiment")
    embodiment_config_path = os.path.join(CONFIGS_PATH, "_embodiment_config.yml")

    with open(embodiment_config_path, "r", encoding="utf-8") as f:
        _embodiment_types = yaml.load(f.read(), Loader=yaml.FullLoader)

    def get_embodiment_file(embodiment_type):
        robot_file = _embodiment_types[embodiment_type]["file_path"]
        if robot_file is None:
            raise "No embodiment files"
        return robot_file

    with open(CONFIGS_PATH + "_camera_config.yml", "r", encoding="utf-8") as f:
        _camera_config = yaml.load(f.read(), Loader=yaml.FullLoader)

    head_camera_type = args["camera"]["head_camera_type"]
    args["head_camera_h"] = _camera_config[head_camera_type]["h"]
    args["head_camera_w"] = _camera_config[head_camera_type]["w"]

    if len(embodiment_type) == 1:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["dual_arm_embodied"] = True
    elif len(embodiment_type) == 3:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[1])
        args["embodiment_dis"] = embodiment_type[2]
        args["dual_arm_embodied"] = False
    else:
        raise "embodiment items should be 1 or 3"

    args["left_embodiment_config"] = get_embodiment_config(args["left_robot_file"])
    args["right_embodiment_config"] = get_embodiment_config(args["right_robot_file"])

    if len(embodiment_type) == 1:
        embodiment_name = str(embodiment_type[0])
    else:
        embodiment_name = str(embodiment_type[0]) + "+" + str(embodiment_type[1])

    if eval_output_dir is not None and str(eval_output_dir).strip() != "":
        save_dir = Path(str(eval_output_dir))
    else:
        save_dir = Path(f"eval_result/{task_name}/{policy_name}/{task_config}/{ckpt_setting}/{eval_ts}")
    save_dir.mkdir(parents=True, exist_ok=True)

    if args["eval_video_log"]:
        video_save_dir = save_dir
        video_size = get_eval_video_size(args)
        video_save_dir.mkdir(parents=True, exist_ok=True)
        args["eval_video_save_dir"] = video_save_dir

    # output camera config
    print("============= Config =============\n")
    print("\033[95mMessy Table:\033[0m " + str(args["domain_randomization"]["cluttered_table"]))
    print("\033[95mRandom Background:\033[0m " + str(args["domain_randomization"]["random_background"]))
    if args["domain_randomization"]["random_background"]:
        print(" - Clean Background Rate: " + str(args["domain_randomization"]["clean_background_rate"]))
    print("\033[95mRandom Light:\033[0m " + str(args["domain_randomization"]["random_light"]))
    if args["domain_randomization"]["random_light"]:
        print(" - Crazy Random Light Rate: " + str(args["domain_randomization"]["crazy_random_light_rate"]))
    print("\033[95mRandom Table Height:\033[0m " + str(args["domain_randomization"]["random_table_height"]))
    print("\033[95mRandom Head Camera Distance:\033[0m " + str(args["domain_randomization"]["random_head_camera_dis"]))

    print("\033[94mHead Camera Config:\033[0m " + str(args["camera"]["head_camera_type"]) + f", " +
          str(args["camera"]["collect_head_camera"]))
    print("\033[94mWrist Camera Config:\033[0m " + str(args["camera"]["wrist_camera_type"]) + f", " +
          str(args["camera"]["collect_wrist_camera"]))
    print("\033[94mEmbodiment Config:\033[0m " + embodiment_name)
    print("\n==================================")

    TASK_ENV = class_decorator(args["task_name"])
    args["policy_name"] = policy_name
    usr_args["left_arm_dim"] = len(args["left_embodiment_config"]["arm_joints_name"][0])
    usr_args["right_arm_dim"] = len(args["right_embodiment_config"]["arm_joints_name"][1])

    seed = usr_args["seed"]

    st_seed = 100000 * (1 + seed)
    if os.environ.get("ROBOTWIN_EVAL_SEED_START"):
        st_seed = int(os.environ["ROBOTWIN_EVAL_SEED_START"])
        if not 0 <= st_seed < 2**32:
            raise ValueError("ROBOTWIN_EVAL_SEED_START is outside NumPy seed range")
    suc_nums = []
    test_num = eval_num_episodes
    topk = 1
    eval_seed_file = usr_args.get("eval_seed_file")
    eval_seed_list = None
    eval_episode_info_list = None
    if eval_seed_file is not None and str(eval_seed_file).strip() != "":
        eval_seed_file = str(eval_seed_file)
        episode_info_file = usr_args.get("eval_episode_info_file")
        if episode_info_file is None or str(episode_info_file).strip() == "":
            episode_info_file = str(Path(eval_seed_file).with_name("episodes.jsonl"))
        eval_seed_list, eval_episode_info_list = _read_seed_bank(
            eval_seed_file,
            episode_info_file,
            test_num,
        )
        print(f"Using eval seed bank: {eval_seed_file} ({len(eval_seed_list)} seeds)")
    eval_seed_output_dir = usr_args.get("eval_seed_output_dir")
    if eval_seed_output_dir is not None and str(eval_seed_output_dir).strip() == "":
        eval_seed_output_dir = None
    if eval_seed_output_dir is not None and eval_seed_list is not None:
        raise ValueError("Use either eval_seed_file replay or eval_seed_output_dir record, not both.")
    if eval_seed_output_dir is not None:
        print(f"Recording accepted eval seeds to: {eval_seed_output_dir}")

    model = get_model(usr_args)
    st_seed, suc_num = eval_policy(task_name,
                                   TASK_ENV,
                                   args,
                                   model,
                                   st_seed,
                                   test_num=test_num,
                                   video_size=video_size,
                                   instruction_type=instruction_type,
                                   skip_get_obs_within_replan=skip_get_obs_within_replan,
                                   eval_seed_list=eval_seed_list,
                                   eval_episode_info_list=eval_episode_info_list,
                                   eval_seed_output_dir=eval_seed_output_dir)
    suc_nums.append(suc_num)

    topk_success_rate = sorted(suc_nums, reverse=True)[:topk]

    result_suffix = _result_suffix_from_task_config(task_config)
    file_path = os.path.join(save_dir, f"_result_{result_suffix}.txt")
    with open(file_path, "w") as file:
        file.write(f"Timestamp: {eval_ts}\n\n")
        file.write(f"Instruction Type: {instruction_type}\n\n")
        # file.write(str(task_reward) + '\n')
        file.write("\n".join(map(str, np.array(suc_nums) / test_num)))

    print(f"Data has been saved to {file_path}")
    # return task_reward


def eval_policy(task_name,
                TASK_ENV,
                args,
                model,
                st_seed,
                test_num=100,
                video_size=None,
                instruction_type=None,
                skip_get_obs_within_replan=False,
                eval_seed_list=None,
                eval_episode_info_list=None,
                eval_seed_output_dir=None):
    print(f"\033[34mTask Name: {args['task_name']}\033[0m")
    print(f"\033[34mPolicy Name: {args['policy_name']}\033[0m")

    expert_check = True
    TASK_ENV.suc = 0
    TASK_ENV.test_num = 0

    now_id = 0
    succ_seed = 0
    suc_test_seed_list = []

    policy_name = args["policy_name"]
    eval_func = eval_function_decorator(policy_name, "eval")
    reset_func = eval_function_decorator(policy_name, "reset_model")

    now_seed = st_seed
    task_total_reward = 0
    clear_cache_freq = args["clear_cache_freq"]

    args["eval_mode"] = True

    expert_check_attempts = 0
    while succ_seed < test_num:
        replay_instruction = None
        if eval_seed_list is not None:
            if succ_seed >= len(eval_seed_list):
                break
            now_seed = int(eval_seed_list[succ_seed])
            expert_check = False
            episode_record = eval_episode_info_list[succ_seed]
            episode_info = {"info": episode_record["info"]}
            replay_instruction = episode_record.get("instruction")
        render_freq = args["render_freq"]
        args["render_freq"] = 0

        def record_expert_check_failure(reason):
            nonlocal now_id, now_seed, succ_seed, expert_check_attempts
            print(
                f"\033[91mFail! expert_check failed after "
                f"{expert_check_attempts} attempts: {reason}\033[0m"
            )
            succ_seed += 1
            now_id += 1
            TASK_ENV.test_num += 1
            now_seed += 1
            expert_check_attempts = 0
            args["render_freq"] = render_freq
            print(
                f"\033[93m{task_name}\033[0m | \033[94m{args['policy_name']}\033[0m | "
                f"\033[92m{args['task_config']}\033[0m | \033[91m{args['ckpt_setting']}\033[0m\n"
                f"Success rate: \033[96m{TASK_ENV.suc}/{TASK_ENV.test_num}\033[0m => "
                f"\033[95m{round(TASK_ENV.suc/TASK_ENV.test_num*100, 1)}%\033[0m, "
                f"current seed: \033[90m{now_seed}\033[0m\n"
            )

        if expert_check:
            try:
                TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
                episode_info = TASK_ENV.play_once()
                TASK_ENV.close_env()
            except UnStableError as e:
                TASK_ENV.close_env()
                now_seed += 1
                expert_check_attempts += 1
                args["render_freq"] = render_freq
                if (
                    args.get("max_expert_check_attempts", 0) > 0
                    and expert_check_attempts >= args["max_expert_check_attempts"]
                ):
                    record_expert_check_failure(repr(e))
                continue
            except Exception as e:
                print(" -------------")
                print("Error: ", e)
                print("Stack Trace: ", traceback.format_exc())
                print(" -------------")
                TASK_ENV.close_env()
                now_seed += 1
                expert_check_attempts += 1
                args["render_freq"] = render_freq
                print("error occurs !")
                if (
                    args.get("max_expert_check_attempts", 0) > 0
                    and expert_check_attempts >= args["max_expert_check_attempts"]
                ):
                    record_expert_check_failure(repr(e))
                continue

        if (not expert_check) or (TASK_ENV.plan_success and TASK_ENV.check_success()):
            succ_seed += 1
            suc_test_seed_list.append(now_seed)
            expert_check_attempts = 0
        else:
            now_seed += 1
            args["render_freq"] = render_freq
            continue

        args["render_freq"] = render_freq

        replay_setup_attempt = 0
        try:
            while True:
                try:
                    TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
                    break
                except UnStableError:
                    if (
                        eval_seed_list is None
                        or replay_setup_attempt >= args["eval_replay_setup_retries"]
                    ):
                        raise
                    replay_setup_attempt += 1
                    TASK_ENV.close_env()
                    print(
                        "Replay environment was unstable; rebuilding the same paired "
                        f"seed {now_seed} (attempt {replay_setup_attempt}/"
                        f"{args['eval_replay_setup_retries']})."
                    )
        except UnStableError as e:
            if eval_seed_list is not None:
                TASK_ENV.close_env()
                raise
            # This seed passed expert_check but failed during rollout env init.
            # Roll back the accepted-seed counter and skip to next seed.
            succ_seed -= 1
            if len(suc_test_seed_list) > 0 and suc_test_seed_list[-1] == now_seed:
                suc_test_seed_list.pop()
            TASK_ENV.close_env()
            now_seed += 1
            continue
        except Exception as e:
            if eval_seed_list is not None:
                TASK_ENV.close_env()
                raise
            succ_seed -= 1
            if len(suc_test_seed_list) > 0 and suc_test_seed_list[-1] == now_seed:
                suc_test_seed_list.pop()
            print(" -------------")
            print("Error: ", e)
            print("Stack Trace: ", traceback.format_exc())
            print(" -------------")
            TASK_ENV.close_env()
            now_seed += 1
            print("error occurs !")
            continue
        episode_info_list = [episode_info["info"]]
        if replay_instruction is not None and str(replay_instruction).strip():
            instruction = str(replay_instruction)
            restore_instruction_rng(episode_record)
        else:
            results = generate_episode_descriptions(
                args["task_name"], episode_info_list, test_num
            )
            instruction = np.random.choice(results[0][instruction_type])
        if eval_seed_output_dir is not None and eval_seed_list is None:
            _append_eval_seed_record(
                eval_seed_output_dir,
                task_name=task_name,
                task_config=args["task_config"],
                seed=now_seed,
                episode_info=episode_info["info"],
                episode_idx=now_id,
                instruction=instruction,
            )
        TASK_ENV.set_instruction(instruction=instruction)  # set language instruction
        if os.environ.get("ROBOTWIN_TRAJECTORY_V2", "0") == "1":
            TASK_ENV._trajectory_context = {
                "episode_idx": int(TASK_ENV.test_num), "seed": int(now_seed),
                "task": task_name, "task_config": args["task_config"],
                "info": episode_info["info"], "instruction": str(instruction),
                "post_instruction_numpy_rng": capture_numpy_rng(),
                "provenance_sha256": os.environ.get("ROBOTWIN_TRAJECTORY_PROVENANCE_SHA256"),
            }

        current_video_path = None
        if TASK_ENV.eval_video_path is not None:
            episode_idx = TASK_ENV.test_num
            current_video_path = Path(TASK_ENV.eval_video_path) / f"episode{episode_idx}.mp4"
            ffmpeg = subprocess.Popen(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "rgb24",
                    "-video_size",
                    video_size,
                    "-framerate",
                    "10",
                    "-i",
                    "-",
                    "-pix_fmt",
                    "yuv420p",
                    "-vcodec",
                    "libx264",
                    "-crf",
                    "23",
                    str(current_video_path),
                ],
                stdin=subprocess.PIPE,
            )
            TASK_ENV._set_eval_video_ffmpeg(ffmpeg)

        succ = False
        reset_func(model)
        while TASK_ENV.take_action_cnt < TASK_ENV.step_lim:
            need_obs = True
            if skip_get_obs_within_replan and hasattr(model, "should_request_observation"):
                need_obs = bool(model.should_request_observation())

            observation = None
            if need_obs:
                observation = TASK_ENV.get_obs()
            eval_func(TASK_ENV, model, observation)
            if TASK_ENV.eval_success:
                succ = True
                break
        finalize_episode_result = getattr(model, "finalize_episode_result", None)
        if callable(finalize_episode_result):
            finalize_episode_result(TASK_ENV, succ)
        # task_total_reward += TASK_ENV.episode_score
        if TASK_ENV.eval_video_path is not None:
            TASK_ENV._del_eval_video_ffmpeg()
            if current_video_path is None or not current_video_path.exists():
                raise FileNotFoundError(f"Expected eval video file not found: {current_video_path}")
            is_randomized = "randomized" in str(args["task_config"]).lower()
            renamed_video_path = (
                Path(TASK_ENV.eval_video_path)
                / f"episode{episode_idx}_randomized-{str(is_randomized).lower()}_success-{str(succ).lower()}.mp4"
            )
            current_video_path.rename(renamed_video_path)

        if succ:
            TASK_ENV.suc += 1
            print("\033[92mSuccess!\033[0m")
        else:
            print("\033[91mFail!\033[0m")

        now_id += 1
        TASK_ENV.close_env(clear_cache=((succ_seed + 1) % clear_cache_freq == 0))

        if TASK_ENV.render_freq:
            TASK_ENV.viewer.close()

        TASK_ENV.test_num += 1

        print(
            f"\033[93m{task_name}\033[0m | \033[94m{args['policy_name']}\033[0m | \033[92m{args['task_config']}\033[0m | \033[91m{args['ckpt_setting']}\033[0m\n"
            f"Success rate: \033[96m{TASK_ENV.suc}/{TASK_ENV.test_num}\033[0m => \033[95m{round(TASK_ENV.suc/TASK_ENV.test_num*100, 1)}%\033[0m, current seed: \033[90m{now_seed}\033[0m\n"
        )
        # TASK_ENV._take_picture()
        now_seed += 1

    return now_seed, TASK_ENV.suc


def parse_args_and_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--overrides", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Parse overrides
    def parse_override_pairs(pairs):
        override_dict = {}
        for i in range(0, len(pairs), 2):
            key = pairs[i].lstrip("--")
            value = pairs[i + 1]
            try:
                value = eval(value)
            except:
                pass
            override_dict[key] = value
        return override_dict

    if args.overrides:
        overrides = parse_override_pairs(args.overrides)
        config.update(overrides)

    return config


if __name__ == "__main__":
    from test_render import Sapien_TEST
    Sapien_TEST()

    usr_args = parse_args_and_config()

    main(usr_args)
