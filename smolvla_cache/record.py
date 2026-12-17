"""Opt-in wrapper for lerobot-record; default is a non-actuating preflight.

Pass --execute only at the physical workstation with the operator present.
All remaining arguments are forwarded to the original lerobot-record command.
"""

import argparse
import json
from pathlib import Path
import sys

from .runtime import apply_manifest, checkpoint_fingerprint, SCHEMA


def cli_value(arguments, name):
    prefix = name + "="
    for i, argument in enumerate(arguments):
        if argument.startswith(prefix):
            return argument[len(prefix):]
        if argument == name and i + 1 < len(arguments):
            return arguments[i + 1]
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-mask", required=True)
    parser.add_argument("--execute", action="store_true")
    args, remaining = parser.parse_known_args()
    if remaining[:1] == ["--"]:
        remaining = remaining[1:]
    checkpoint = cli_value(remaining, "--policy.path")
    if not checkpoint:
        parser.error("Pass the original --policy.path checkpoint argument")
    manifest = json.loads(Path(args.cache_mask).read_text())
    if (manifest.get("schema") != SCHEMA
            or manifest["checkpoint_fingerprint"] != checkpoint_fingerprint(checkpoint)):
        raise ValueError("Cache mask/checkpoint/processor identity mismatch")
    # Validate the real runtime before importing the entry point that connects hardware.
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    if not args.execute:
        policy = SmolVLAPolicy.from_pretrained(checkpoint, local_files_only=True).eval()
        cache = apply_manifest(policy, checkpoint, args.cache_mask)
        print(json.dumps({"preflight": "PASS", "hardware_connected": False,
                          "grid": [cache.steps, cache.layers],
                          "cached_blocks": int(cache.mask.sum()),
                          "note": "Physical success is not established by this preflight."}))
        return
    if cli_value(remaining, "--robot.type") != "so101_follower":
        raise ValueError("This physical integration was audited only for so101_follower")
    if cli_value(remaining, "--robot.use_degrees") not in (None, "false", "False"):
        raise ValueError("The calibrated checkpoint uses RANGE_M100_100, not degrees")
    # Preserve all native recording, reset, emergency-stop and action processors.
    from lerobot.scripts import lerobot_record

    original_make_policy = lerobot_record.make_policy

    def make_policy(cfg, *positional, **kwargs):
        policy = original_make_policy(cfg, *positional, **kwargs)
        cache = apply_manifest(policy, checkpoint, args.cache_mask)
        print(f"CausalCache: {int(cache.mask.sum())}/{cache.steps * cache.layers} cached blocks/chunk", flush=True)
        return policy

    lerobot_record.make_policy = make_policy
    sys.argv = ["lerobot-record", *remaining]
    lerobot_record.main()


if __name__ == "__main__":
    main()
