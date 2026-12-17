"""Compile extra budgets from a frozen bank, validate offline, then publish masks.

Run one task per process. No robot drivers, cameras, or serial ports are opened.
The original calibration contract and existing masks are never overwritten.
"""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from . import calibrate as calibration
from .objective import JOINTS, SO101Pose, compile_mask
from .runtime import AUDITED_SOURCES, checkpoint_fingerprint, install, sha256, validate_mask


def read_json(path):
    return json.loads(Path(path).read_text())


def audit_bank(source, run):
    steps, layers = run["grid"]
    episodes = run["calibration_episodes"]
    heldout = run["heldout_episodes"]
    if (not episodes or len(set(episodes)) != len(episodes) or not heldout
            or set(episodes) & set(heldout)):
        raise ValueError("Calibration and held-out episodes must be nonempty and disjoint")
    for key, allowed in [("queries", episodes), ("heldout_queries", heldout)]:
        queries = run[key]
        if (set(q["episode"] for q in queries) != set(allowed)
                or len({q["index"] for q in queries}) != len(queries)
                or any(q["horizon"] <= 0 for q in queries)):
            raise ValueError(f"Invalid {key}")
    if {q["index"] for q in run["queries"]} & {q["index"] for q in run["heldout_queries"]}:
        raise ValueError("Calibration/held-out query overlap")
    with np.load(source / "calibration.npz", allow_pickle=False) as saved:
        bank = {name: saved[name] for name in saved.files}
    blocks = np.array([(s, l) for s in range(1, steps) for l in range(layers)])
    np.testing.assert_array_equal(bank["blocks"], blocks)
    np.testing.assert_array_equal(bank["episodes"], episodes)
    records, hashes = [], {}
    for query in run["queries"]:
        path = source / "queries" / f"{query['index']:08d}.npz"
        hashes[path.name] = sha256(path)
        with np.load(path, allow_pickle=False) as saved:
            pose, mse = saved["pose_components"], saved["action_mse"]
            if (int(saved["episode"]) != query["episode"]
                    or pose.shape != (len(blocks), 2) or mse.shape != (len(blocks),)
                    or not np.isfinite(pose).all() or not np.isfinite(mse).all()
                    or (pose < 0).any() or (mse < 0).any()):
                raise ValueError(f"Invalid singleton query: {path}")
            records.append((query["episode"], pose, mse))
    components = np.stack([np.mean([r[1] for r in records if r[0] == ep], axis=0)
                           for ep in episodes])
    scales = components.mean(axis=(0, 1))
    if np.any(scales <= 1e-15):
        raise ValueError("Degenerate FK normalization")
    rebuilt = {
        "episode_components": components, "component_scales": scales,
        "pose_costs": (components / scales).mean(axis=-1),
        "action_mse": np.stack([np.mean([r[2] for r in records if r[0] == ep], axis=0)
                                for ep in episodes]),
    }
    for name, expected in rebuilt.items():
        if not np.isfinite(bank[name]).all():
            raise ValueError(f"Nonfinite saved {name}")
        np.testing.assert_allclose(bank[name], expected, rtol=1e-12, atol=1e-15)
    return bank, hashes


def publish_once(path, manifest):
    if path.exists():
        if read_json(path) != manifest:
            raise RuntimeError(f"Refusing to overwrite existing mask: {path}")
    else:
        calibration.write_json(path, manifest)


def run_extension(args):
    source, output = Path(args.source).resolve(), Path(args.output).resolve()
    if source == output:
        raise ValueError("Use an independent extension output directory")
    run = read_json(source / "run.json")
    if not read_json(source / "complete.json").get("completed"):
        raise RuntimeError("Original calibration has not completed")
    if (run["protected_steps"] != [1] or run["max_stale_constraint"] is not None
            or run["success_labels_used"] or run["source_sha256"] != AUDITED_SOURCES):
        raise RuntimeError("Unsupported calibration contract")
    if (len(set(args.budgets)) != len(args.budgets)
            or set(args.budgets) & set(run["budgets"])):
        raise ValueError("Specify distinct, new budgets only")
    fingerprint = checkpoint_fingerprint(run["checkpoint"])
    if fingerprint != run["checkpoint_fingerprint"]:
        raise RuntimeError("Checkpoint/processor fingerprint changed")
    for key, path in [("dataset_info_sha256", Path(run["dataset"]) / "meta/info.json"),
                      ("urdf_sha256", args.urdf), ("motor_calibration_sha256", args.motor_calibration)]:
        if sha256(path) != run[key]:
            raise RuntimeError(f"Frozen provenance changed: {key}")
    package = Path(calibration.__file__).parent
    if {p.name: sha256(p) for p in package.glob("*.py")} != run["code_sha256"]:
        raise RuntimeError("Calibration/runtime implementation changed")
    bank, query_hashes = audit_bank(source, run)
    contract = {"source": str(source), "run_sha256": sha256(source / "run.json"),
                "bank_sha256": sha256(source / "calibration.npz"),
                "query_sha256": query_hashes, "budgets": args.budgets,
                "script_sha256": sha256(__file__), "timing_repeats": args.timing_repeats,
                "selection_uses_heldout": False, "new_calibration_collected": False}
    output.mkdir(parents=True, exist_ok=True)
    publish_once(output / "extension.json", contract)
    protected = {p: sha256(p) for p in source.glob("*.json")}
    protected.update({p: sha256(p) for p in (source / "masks").glob("*.json")})
    protected[source / "calibration.npz"] = contract["bank_sha256"]
    manifests = {}
    steps, layers = run["grid"]
    for objective, costs in [("ee_pose", bank["pose_costs"]), ("action_mse", bank["action_mse"])]:
        template = read_json(source / "masks" / f"{objective}_b{run['budgets'][0]}.json")
        if (template["checkpoint_fingerprint"] != fingerprint
                or template["calibration_episodes"] != run["calibration_episodes"]
                or template["risk"] != "CVaR90" or template["pair_correction"]):
            raise RuntimeError("Original manifest does not match the bank")
        for budget in args.budgets:
            name = f"{objective}_b{budget}"
            path = output / "masks" / f"{name}.json"
            if path.exists():
                manifest = read_json(path)
            else:
                mask, solver = compile_mask(costs, budget, steps, layers)
                manifest = {**template, "cached_blocks": budget, "cache_mask": mask.tolist(),
                            "solver": solver, "robot_execution_validated": False}
                publish_once(path, manifest)
            mask = validate_mask(manifest["cache_mask"], steps, layers)
            if int(mask.sum()) != budget or manifest["cached_blocks"] != budget:
                raise RuntimeError("Wrong budget in extended mask")
            if not manifest["solver"]["optimal"]:
                raise RuntimeError("MILP did not converge; do not publish an unaudited solution")
            manifests[name] = manifest
            calibration.log(stage="compiled", name=name, solver=manifest["solver"])

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    torch.set_num_threads(4)
    torch.manual_seed(run["seed"])
    np.random.seed(run["seed"])
    policy = SmolVLAPolicy.from_pretrained(run["checkpoint"], local_files_only=True).to("cuda").eval()
    pre, post = make_pre_post_processors(policy.config, run["checkpoint"])
    dataset = LeRobotDataset("ICLR/" + Path(run["dataset"]).name,
                            root=run["dataset"], video_backend="pyav")
    if dataset.meta.features["action"]["names"] != [name + ".pos" for name in JOINTS] + ["gripper.pos"]:
        raise RuntimeError("Action ordering changed")
    pose = SO101Pose(args.urdf, args.motor_calibration)
    controller = install(policy)
    if [controller.steps, controller.layers] != run["grid"]:
        raise RuntimeError("Model grid changed")
    with torch.inference_mode():
        batch, noise, _ = calibration.load_sample(dataset, pre, run["heldout_queries"][0]["index"],
                                                   run["seed"], policy)
        calibration.smoke(policy, controller, batch, noise, post, pose, output)
        calibration.validate(policy, controller, dataset, pre, post, pose, run["heldout_queries"],
                             manifests, bank["component_scales"],
                             SimpleNamespace(seed=run["seed"], output=output))
        calibration.benchmark(policy, controller, batch, noise, manifests, output, args.timing_repeats)
    heldout = read_json(output / "heldout.json")
    for name, manifest in manifests.items():
        rows = heldout["rows"][name]
        if len(rows) != len(run["heldout_queries"]):
            raise RuntimeError("Incomplete held-out validation")
        for row in rows:
            if (row["cached_blocks"] != manifest["cached_blocks"]
                    or row["computed_blocks"] != steps * layers - manifest["cached_blocks"]
                    or row["steps"] != steps):
                raise RuntimeError("Runtime budget accounting failed")
    for path, original_hash in protected.items():
        if sha256(path) != original_hash:
            raise RuntimeError(f"Original artifact changed: {path}")
    for name, manifest in manifests.items():
        publish_once(source / "masks" / f"{name}.json", manifest)
    calibration.write_json(output / "complete.json", {
        "completed": True, "mask_names": list(manifests), "physical_rollout_started": False,
        "published_to": str(source / "masks"), "original_artifacts_unchanged": True,
        "mask_sha256": {name: sha256(source / "masks" / f"{name}.json") for name in manifests},
    })
    calibration.log(stage="extension_complete", output=str(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--urdf", required=True)
    parser.add_argument("--motor-calibration", required=True)
    parser.add_argument("--budgets", nargs="+", type=int, default=[90, 100])
    parser.add_argument("--timing-repeats", type=int, default=10)
    args = parser.parse_args()
    if args.timing_repeats < 1:
        parser.error("timing-repeats must be positive")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    run_extension(args)


if __name__ == "__main__":
    main()
