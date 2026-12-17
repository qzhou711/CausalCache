"""Calibration stages for RoboTwin; see docs/CALIBRATION.md for the complete pipeline.

    index       join saved chunks with executed commands        -> RUN/samples.json
    singletons  write Full and the 270 one-block masks           -> RUN/singletons/
    score       EE-Pose components of a replay                   -> *.npz
    compile     exact-budget CVaR90 compilation (CPU, < 1 s)     -> mask.json
    propose     37 candidate masks around a compiled mask        -> DIR/*.json
    select      best measured candidate                          -> mask.json
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .compiler import (candidate_masks, compile_unary, component_scales, ee_pose_cost, profile,
                       propose_moves, select_candidate)
from .masks import BLOCKS, load_mask, read_json, save_mask, states_from_blocks, write_json
from .solver import cvar

SUITES = dict(clean="robotwin_clean", randomized="robotwin_randomized")


def singleton_tag(block):
    return f"single_s{block[0]:02d}_l{block[1]:02d}"


def index(args):
    import torch
    from .objective import read_rows
    chunks = {}
    for path in sorted((args.run / "bank/samples").glob("*.pt")):
        s = torch.load(path, map_location="cpu", weights_only=False)
        if s["capture_mode"] != "full_trajectory":
            raise ValueError("collect with ROBOTWIN_MDDIT_CAPTURE_ALL_CHUNKS=1")
        # The policy counts episodes from 1; telemetry counts from 0.
        chunks[s["task_suite"], s["task_name"], s["episode_idx"] - 1, s["chunk_idx"]] = (path, s["env_step"])
    samples = []
    for phase, suite in SUITES.items():
        for steps in sorted((args.run / "telemetry/full" / phase).glob("*/episode*/steps.jsonl")):
            task, episode = steps.parent.parent.name, int(steps.parent.name[len("episode"):])
            executed = defaultdict(list)
            for row in read_rows(steps):
                executed[row["chunk_idx"]].append(row["env_step"])
            for chunk, env_steps in sorted(executed.items()):
                path, start = chunks.pop((suite, task, episode, chunk))
                if start != env_steps[0]:
                    raise ValueError(f"bank and telemetry disagree for {path.name}")
                samples.append(dict(sample=str(path.relative_to(args.run / "bank")), task=task, phase=phase,
                                    episode=episode, env_step=start, executed_steps=len(env_steps)))
    if not samples or chunks:
        raise ValueError(f"{len(chunks)} saved chunks have no telemetry" if chunks else "no calibration data")
    write_json(args.run / "samples.json", dict(samples=samples))
    print(f"{len(samples)} chunks from {len({(s['task'], s['phase'], s['episode']) for s in samples})} episodes")


def singletons(args):
    save_mask(args.out / "full.json", states_from_blocks([]), "full")
    for block in BLOCKS:
        tag = singleton_tag(block)
        save_mask(args.out / f"{tag}.json", states_from_blocks([block]), tag)
    print(f"{len(BLOCKS)} singleton masks + Full in {args.out}")


def score(args):
    from .kinematics import Kinematics
    from .objective import Reference
    reference = Reference(args.run, args.stats, Kinematics())
    names = read_json(args.replay / "samples.json")
    tags = ([singleton_tag(b) for b in BLOCKS] if args.singletons
            else sorted(p.stem for p in args.masks.glob("*.json")))
    values = []
    for i, tag in enumerate(tags, 1):
        values.append(reference.score(np.load(args.replay / f"{tag}.npy"), names))
        print(f"[{i}/{len(tags)}] {tag}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, components=np.stack(values, axis=1), tags=np.array(tags),
                        episodes=np.array(["/".join(map(str, e)) for e in reference.episodes]))


def load_costs(path):
    with np.load(path) as data:
        components = data["components"]
    scales = component_scales(components)
    return ee_pose_cost(components, scales), scales


def compile_mask(args):
    costs, _ = load_costs(args.costs)
    states, report = compile_unary(costs, args.budget, args.max_consecutive_cache)
    save_mask(args.out, states, args.out.stem, method="unary", objective="EE-Pose, episode CVaR90",
              max_consecutive_cache=args.max_consecutive_cache, solver=report)
    print(f"B{args.budget}: computed layers per step {profile(states)}")


def propose(args):
    costs, _ = load_costs(args.costs)
    anchor = load_mask(args.mask)
    moves = propose_moves(costs, anchor)
    for subset, states in candidate_masks(anchor, moves).items():
        tag = "anchor" if not subset else "swap_" + "_".join(f"{i:02d}" for i in subset)
        save_mask(args.out / f"{tag}.json", states, tag, moves=[moves[i] for i in subset],
                  move_indices=list(subset))


def select(args):
    _, scales = load_costs(args.costs)
    with np.load(args.candidate_costs) as data:
        losses = ee_pose_cost(data["components"], scales)
        tags = [str(t) for t in data["tags"]]
    masks = {t: read_json(args.candidates / f"{t}.json") for t in tags}
    subsets = {tuple(masks[t]["compiler"]["move_indices"]): t for t in tags}
    costs = {s: losses[:, tags.index(t)] for s, t in subsets.items()}
    best = select_candidate(costs, args.max_moves)
    states = load_mask(args.candidates / f"{subsets[best]}.json")
    save_mask(args.out, states, args.out.stem, method="exact_pair" if args.max_moves == 2 else "conditional",
              objective="measured EE-Pose, episode CVaR90", moves=masks[subsets[best]]["compiler"]["moves"],
              cvar90=cvar(costs[best]), anchor_cvar90=cvar(costs[()]))
    print(f"{subsets[best]}: CVaR90 {cvar(costs[()]):.3f} -> {cvar(costs[best]):.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)

    def add(name, function, **paths):
        p = sub.add_parser(name)
        p.set_defaults(function=function)
        for key, text in paths.items():
            p.add_argument("--" + key.replace("_", "-"), type=Path, required=True, help=text)
        return p

    add("index", index, run="calibration run directory")
    add("singletons", singletons, out="output mask directory")
    p = add("score", score, run="calibration run directory", replay="replay output", out="output .npz",
            stats="dataset_stats.json of the checkpoint")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--singletons", action="store_true")
    group.add_argument("--masks", type=Path, help="directory of the replayed masks")
    p = add("compile", compile_mask, costs="singleton components .npz", out="output mask")
    p.add_argument("--budget", type=int, required=True, help="cached blocks out of 300")
    p.add_argument("--max-consecutive-cache", type=int, help="optional streak limit (paper: none)")
    add("propose", propose, costs="singleton components .npz", mask="compiled mask", out="candidate directory")
    p = add("select", select, costs="singleton components .npz", candidate_costs="scored candidates .npz",
            candidates="candidate directory", out="output mask")
    p.add_argument("--max-moves", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
