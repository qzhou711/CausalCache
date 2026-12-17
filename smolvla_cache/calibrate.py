"""Outcome-blind demo-state calibration and offline held-out validation.

This entry point never imports a robot driver or opens a serial/camera device.
Artifacts are checkpoint/source/input bound, resumable, and atomically written.
"""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from .objective import JOINTS, SO101Pose, compile_mask, cvar
from .runtime import AUDITED_SOURCES, SCHEMA, checkpoint_fingerprint, install, sha256


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_npz(path, **data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **data)
    temporary.replace(path)


def log(**data):
    print(json.dumps(data, allow_nan=False), flush=True)


def select_queries(metadata, episodes, count, horizon):
    queries = []
    for episode in episodes:
        info = metadata.episodes[int(episode)]
        start, stop = int(info["dataset_from_index"]), int(info["dataset_to_index"])
        offsets = np.unique(np.linspace(0, max(0, stop - start - horizon), count).astype(int))
        for offset in offsets:
            queries.append({"episode": int(episode), "index": start + int(offset),
                            "horizon": min(horizon, stop - start - int(offset))})
    return queries


def prepare_prefix(policy, batch):
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    images, image_masks = policy.prepare_images(batch)
    state = policy.prepare_state(batch)
    embedding, padding, attention = policy.model.embed_prefix(
        images, image_masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK], state=state)
    _, kv = policy.model.vlm_with_expert.forward(
        attention_mask=make_att_2d_masks(padding, attention),
        position_ids=torch.cumsum(padding, dim=1) - 1, past_key_values=None,
        inputs_embeds=[embedding, None], use_cache=True, fill_kv_cache=True)
    return padding, kv


def denoise(policy, controller, prefix, noise, mask=None):
    if mask is not None:
        controller.set_mask(mask)
    padding, kv = prefix
    with controller.chunk() if mask is not None else nullcontext():
        action = noise.clone()
        dt = -1.0 / policy.config.num_steps
        for step in range(policy.config.num_steps):
            timestamp = torch.tensor(1.0 + step * dt, dtype=torch.float32,
                                     device=action.device).expand(action.shape[0])
            velocity = policy.model.denoise_step(
                prefix_pad_masks=padding, past_key_values=kv, x_t=action, timestep=timestamp)
            action = action + dt * velocity
    if not torch.isfinite(action).all():
        raise RuntimeError("Nonfinite action output")
    return action[..., :policy.config.output_features["action"].shape[0]]


def load_sample(dataset, preprocessor, index, seed, policy):
    item = dataset[int(index)]
    batch = preprocessor({key: value for key, value in item.items()
                          if key.startswith("observation.") or key == "task"})
    generator = torch.Generator(device=policy.config.device).manual_seed(seed + int(index))
    noise = torch.randn((1, policy.config.chunk_size, policy.config.max_action_dim),
                        generator=generator, device=policy.config.device, dtype=torch.float32)
    return batch, noise, str(item["task"])


def measure(call, repeats):
    samples = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        call()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000)
    return samples


def smoke(policy, controller, batch, noise, post, pose, output):
    controller.enabled = False
    policy.reset()
    original = policy.predict_action_chunk(batch, noise=noise.clone())
    prefix = prepare_prefix(policy, batch)
    replay = denoise(policy, controller, prefix, noise)
    zero = np.zeros((controller.steps, controller.layers), dtype=np.uint8)
    adapted = denoise(policy, controller, prefix, noise, zero)
    torch.testing.assert_close(original, replay, rtol=0, atol=0)
    torch.testing.assert_close(original, adapted, rtol=0, atol=0)
    # Count actual MLP executions independently of the controller counters.
    calls = []
    handles = [layer.mlp.register_forward_hook(lambda *args: calls.append(1))
               for layer in controller.expert.lm_expert.layers]
    extreme = np.ones_like(zero)
    extreme[0] = 0
    try:
        cached = denoise(policy, controller, prefix, noise, extreme)
        assert len(calls) == controller.layers
    finally:
        for handle in handles:
            handle.remove()
    extreme_stats = dict(controller.last_stats)
    repeated = denoise(policy, controller, prefix, noise, extreme)
    torch.testing.assert_close(cached, repeated, rtol=0, atol=0)
    # A fresh zero mask must reproduce Full after a previously cached chunk.
    recovered = denoise(policy, controller, prefix, noise, zero)
    torch.testing.assert_close(original, recovered, rtol=0, atol=0)
    physical = post(original).numpy()
    identity_error = pose.components(physical, physical)
    if not np.all(identity_error < 1e-12):
        raise AssertionError(f"FK identity error {identity_error}")
    result = {"passed": True, "grid": [controller.steps, controller.layers],
              "original_vs_zero_mask_max_abs": float((original - adapted).abs().max()),
              "original_vs_prefix_replay_max_abs": float((original - replay).abs().max()),
              "independent_mlp_calls_at_max_cache": len(calls),
              "max_cache_stats": extreme_stats, "chunk_reset_bitwise_equal": True,
              "physical_fk_identity_error": identity_error.tolist()}
    write_json(output / "smoke.json", result)
    log(stage="smoke", **result)
    return prefix


def validate(policy, controller, dataset, pre, post, pose, queries, manifests, scales, args):
    results = {name: [] for name in manifests}
    start = time.monotonic()
    for query in queries:
        batch, noise, _ = load_sample(dataset, pre, query["index"], args.seed, policy)
        prefix = prepare_prefix(policy, batch)
        target = denoise(policy, controller, prefix, noise)
        h = query["horizon"]
        target_physical = post(target).numpy()[:, :h]
        for name, manifest in manifests.items():
            prediction = denoise(policy, controller, prefix, noise, manifest["cache_mask"])
            physical = post(prediction).numpy()[:, :h]
            components = pose.components(physical, target_physical)
            row = {**query, "position_mse_m2": float(components[0]),
                   "rotation_mse_rad2": float(components[1]),
                   "ee_pose": float(np.mean(components / scales)),
                   "normalized_action_mse": float((prediction[:, :h] - target[:, :h]).square().mean()),
                   "gripper_mae_native": float(np.abs(physical[..., 5] - target_physical[..., 5]).mean()),
                   **controller.last_stats}
            results[name].append(row)
    summary = {}
    for name, rows in results.items():
        episode_risks = [np.mean([r["ee_pose"] for r in rows if r["episode"] == episode])
                         for episode in sorted({r["episode"] for r in rows})]
        summary[name] = {"mean_ee_pose": float(np.mean(episode_risks)),
                         "cvar90_ee_pose": cvar(episode_risks),
                         "mean_tcp_rmse_mm": float(np.sqrt(np.mean([r["position_mse_m2"] for r in rows])) * 1000),
                         "mean_rotation_rmse_deg": float(np.rad2deg(np.sqrt(np.mean([r["rotation_mse_rad2"] for r in rows])))),
                         "mean_gripper_mae_native": float(np.mean([r["gripper_mae_native"] for r in rows])),
                         "cached_blocks": manifests[name]["cached_blocks"]}
    write_json(Path(args.output) / "heldout.json", {
        "selection_uses_heldout": False, "closed_loop_success_measured": False,
        "queries": queries, "rows": results, "summary": summary,
        "elapsed_seconds": time.monotonic() - start})
    log(stage="heldout_complete", summary=summary)


def benchmark(policy, controller, batch, noise, manifests, output, repeats):
    prefix = prepare_prefix(policy, batch)
    timings = {name: {"expert_denoising_ms": [], "policy_predict_chunk_ms": []}
               for name in ["full", *manifests]}
    # Interleaving prevents a fixed Full-first order from biasing GPU timing.
    for round_index in range(repeats + 2):
        names = list(timings)
        if round_index % 2:
            names.reverse()
        for name in names:
            mask = None if name == "full" else manifests[name]["cache_mask"]
            controller.enabled = mask is not None
            if mask is not None:
                controller.set_mask(mask)
            dit = measure(lambda: denoise(policy, controller, prefix, noise, mask), 1)[0]
            policy.reset()
            controller.enabled = mask is not None
            total = measure(lambda: policy.predict_action_chunk(batch, noise=noise.clone()), 1)[0]
            if round_index >= 2:
                timings[name]["expert_denoising_ms"].append(dit)
                timings[name]["policy_predict_chunk_ms"].append(total)
    means = {name: {metric: float(np.mean(values)) for metric, values in rows.items()}
             for name, rows in timings.items()}
    for name, row in means.items():
        row["expert_speedup"] = means["full"]["expert_denoising_ms"] / row["expert_denoising_ms"]
        row["policy_speedup"] = means["full"]["policy_predict_chunk_ms"] / row["policy_predict_chunk_ms"]
    write_json(output / "timing.json", {
        "gpu": torch.cuda.get_device_name(), "batch_size": 1, "repeats": repeats,
        "pre_postprocessing_camera_io_and_motor_io_included": False,
        "policy_includes_visual_language_state_prefix": True,
        "summary": means, "raw": timings})
    log(stage="timing_complete", summary=means)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--urdf", required=True)
    parser.add_argument("--motor-calibration", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--calibration-episodes", type=int, default=8)
    parser.add_argument("--heldout-episodes", type=int, default=4)
    parser.add_argument("--queries-per-episode", type=int, default=3)
    parser.add_argument("--budgets", type=int, nargs="+", default=[40, 80, 112])
    parser.add_argument("--seed", type=int, default=20260925)
    parser.add_argument("--timing-repeats", type=int, default=10)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    if min(args.calibration_episodes, args.heldout_episodes, args.queries_per_episode, args.timing_repeats) < 1:
        parser.error("Sample counts and timing repeats must be positive")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    policy = SmolVLAPolicy.from_pretrained(args.checkpoint, local_files_only=True).to("cuda").eval()
    pre, post = make_pre_post_processors(policy.config, args.checkpoint)
    dataset = LeRobotDataset("ICLR/" + Path(args.dataset).name, root=args.dataset, video_backend="pyav")
    expected_names = [name + ".pos" for name in JOINTS] + ["gripper.pos"]
    if dataset.meta.features["action"]["names"] != expected_names:
        raise ValueError("Dataset action order does not match SO101 FK mapping")
    pose = SO101Pose(args.urdf, args.motor_calibration)
    controller = install(policy)
    fingerprint = checkpoint_fingerprint(args.checkpoint)
    if any(not 0 <= budget <= (controller.steps - 1) * controller.layers for budget in args.budgets):
        raise ValueError("Budget exceeds S1-protected candidate pool")
    ordering = np.random.default_rng(args.seed).permutation(dataset.meta.total_episodes)
    if args.calibration_episodes + args.heldout_episodes > len(ordering):
        raise ValueError("Not enough disjoint calibration and held-out episodes")
    calibration = sorted(map(int, ordering[:args.calibration_episodes]))
    heldout = sorted(map(int, ordering[args.calibration_episodes:args.calibration_episodes + args.heldout_episodes]))
    queries = select_queries(dataset.meta, calibration, args.queries_per_episode, policy.config.n_action_steps)
    test_queries = select_queries(dataset.meta, heldout, args.queries_per_episode, policy.config.n_action_steps)
    run = {"checkpoint_fingerprint": fingerprint, "source_sha256": AUDITED_SOURCES,
           "dataset_info_sha256": sha256(Path(args.dataset) / "meta/info.json"),
           "urdf_sha256": sha256(args.urdf), "motor_calibration_sha256": sha256(args.motor_calibration),
           "code_sha256": {p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")},
           "checkpoint": str(Path(args.checkpoint).resolve()), "dataset": str(Path(args.dataset).resolve()),
           "calibration_episodes": calibration, "heldout_episodes": heldout,
           "queries": queries, "heldout_queries": test_queries, "seed": args.seed,
           "grid": [controller.steps, controller.layers], "budgets": args.budgets,
           "calibration_domain": "demonstration observations (not Full-policy rollouts)",
           "horizon_contract": "configured execution horizon, capped at demonstration episode end",
           "success_labels_used": False, "protected_steps": [1], "max_stale_constraint": None,
           "risk": "CVaR90 of episode-average summed singleton costs",
           "normalization": "fixed calibration-only mean energy per position/rotation component"}
    previous = output / "run.json"
    if previous.exists() and json.loads(previous.read_text()) != run:
        raise RuntimeError("Resume contract changed; use a new output directory")
    write_json(previous, run)
    with torch.inference_mode():
        batch, noise, task = load_sample(dataset, pre, queries[0]["index"], args.seed, policy)
        log(stage="loaded", task=task, grid=run["grid"], calibration=calibration, heldout=heldout)
        smoke(policy, controller, batch, noise, post, pose, output)
        if args.smoke_only:
            return
        blocks = [(s, l) for s in range(1, controller.steps) for l in range(controller.layers)]
        records = []
        start = time.monotonic()
        for query_index, query in enumerate(queries):
            target_path = output / "queries" / f"{query['index']:08d}.npz"
            if target_path.exists():
                with np.load(target_path, allow_pickle=False) as saved:
                    components = saved["pose_components"]
                    action_costs = saved["action_mse"]
                    if (components.shape != (len(blocks), 2) or not np.isfinite(components).all()
                            or action_costs.shape != (len(blocks),) or not np.isfinite(action_costs).all()):
                        raise RuntimeError(f"Corrupt completed artifact: {target_path}")
                records.append((query["episode"], components, action_costs))
                continue
            batch, noise, _ = load_sample(dataset, pre, query["index"], args.seed, policy)
            prefix = prepare_prefix(policy, batch)
            reference = denoise(policy, controller, prefix, noise)
            h = query["horizon"]
            physical_reference = post(reference).numpy()[:, :h]
            components, action_costs, deltas = [], [], []
            for s, l in blocks:
                mask = np.zeros((controller.steps, controller.layers), dtype=np.uint8)
                mask[s, l] = 1
                prediction = denoise(policy, controller, prefix, noise, mask)
                physical = post(prediction).numpy()[:, :h]
                components.append(pose.components(physical, physical_reference))
                delta = (prediction[:, :h] - reference[:, :h]).cpu().numpy()
                deltas.append(delta[0])
                action_costs.append(float(np.mean(delta ** 2)))
            components, action_costs = np.array(components), np.array(action_costs)
            if not np.isfinite(components).all():
                raise RuntimeError("Nonfinite singleton cost")
            save_npz(target_path, pose_components=components, action_mse=action_costs,
                     signed_delta=np.array(deltas), reference_normalized=reference.cpu().numpy(),
                     noise=noise.cpu().numpy(), episode=np.array(query["episode"]),
                     observation_state=batch["observation.state"].cpu().numpy())
            records.append((query["episode"], components, action_costs))
            elapsed = time.monotonic() - start
            log(stage="singleton", completed=query_index + 1, total=len(queries), elapsed_s=round(elapsed, 1))
        episode_components = np.stack([np.mean([r[1] for r in records if r[0] == ep], axis=0)
                                       for ep in calibration])
        scales = episode_components.mean(axis=(0, 1))
        if np.any(scales <= 1e-15):
            raise RuntimeError("Degenerate position/rotation normalization; inspect before compiling")
        pose_costs = (episode_components / scales).mean(axis=-1)
        mse_costs = np.stack([np.mean([r[2] for r in records if r[0] == ep], axis=0) for ep in calibration])
        save_npz(output / "calibration.npz", pose_costs=pose_costs, action_mse=mse_costs,
                 component_scales=scales, episode_components=episode_components,
                 blocks=np.array(blocks), episodes=np.array(calibration))
        manifests = {}
        for objective, costs in [("ee_pose", pose_costs), ("action_mse", mse_costs)]:
            for budget in args.budgets:
                mask, solver = compile_mask(costs, budget, controller.steps, controller.layers)
                name = f"{objective}_b{budget}"
                manifest = {"schema": SCHEMA, "checkpoint_fingerprint": fingerprint,
                            "num_steps": controller.steps, "num_layers": controller.layers,
                            "cached_blocks": budget, "cache_mask": mask.tolist(),
                            "mask_convention": "zero-based [step,layer]; 1=reuse, 0=compute",
                            "objective": objective, "risk": "CVaR90", "component_scales": scales.tolist(),
                            "calibration_episodes": calibration, "heldout_episodes": heldout,
                            "source_sha256": AUDITED_SOURCES, "solver": solver,
                            "robot_execution_validated": False, "pair_correction": False}
                write_json(output / "masks" / f"{name}.json", manifest)
                manifests[name] = manifest
                log(stage="compiled", name=name, **solver)
        validate(policy, controller, dataset, pre, post, pose, test_queries, manifests, scales, args)
        batch, noise, _ = load_sample(dataset, pre, test_queries[0]["index"], args.seed, policy)
        benchmark(policy, controller, batch, noise, manifests, output, args.timing_repeats)
    write_json(output / "complete.json", {"completed": True, "mask_names": list(manifests),
                                           "physical_rollout_started": False})
    log(stage="complete", output=str(output))


if __name__ == "__main__":
    main()
