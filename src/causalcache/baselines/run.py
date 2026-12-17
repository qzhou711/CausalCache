"""Run a RoboTwin evaluation with a BAC, TeaCache, uniform or low-NFE baseline installed.

    python -m causalcache.baselines.run BASELINE.json experiments/robotwin/eval_robotwin_single.py [overrides]

The evaluation starts the policy in a child process; this wrapper patches the model in that
child only, so the model source stays unchanged.
"""
import json
from pathlib import Path
import runpy
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]


def installer(spec):
    if spec.get("format") == "bac_submodule_v1":
        from causalcache.baselines.bac import install_bac
        return install_bac(spec["refresh"])
    from causalcache.baselines.teacache import install_baseline
    return install_baseline(spec)


def overrides(spec):
    """Enable the cache hooks that the baselines replace; the adapter decides what is computed."""
    steps = int(spec.get("nfe", 10))
    out = ["EVALUATION.residual_cache_enabled=true", f"EVALUATION.num_inference_steps={steps}"]
    if steps == 10:
        return out + ["EVALUATION.residual_cache_policy=mddit_static",
                      f"EVALUATION.residual_cache_static_policy={ROOT / 'masks/robotwin/full.json'}"]
    return out + ["EVALUATION.residual_cache_policy=threshold"]


def run_child(spec_path, script):
    with installer(json.loads(Path(spec_path).read_text())):
        runpy.run_path(script, run_name="__main__")


def run_parent(spec_path, script):
    original, launched = subprocess.Popen, []

    def spawn(command, *args, **kwargs):
        if isinstance(command, list) and command[1:3] == ["-u", "script/eval_policy.py"]:
            command = [*command[:2], str(Path(__file__).resolve()), "--child", spec_path, *command[2:]]
            launched.append(True)
        return original(command, *args, **kwargs)

    subprocess.Popen = spawn
    try:
        runpy.run_path(script, run_name="__main__")
    finally:
        subprocess.Popen = original
    if len(launched) != 1:
        raise RuntimeError("the policy process was not intercepted exactly once")


def main():
    args = sys.argv[1:]
    child = args[:1] == ["--child"]
    spec_path, script, *rest = args[1:] if child else args
    sys.argv = [script, *rest]
    if not child:
        sys.argv += overrides(json.loads(Path(spec_path).read_text()))
    sys.path[:0] = [str(Path(script).resolve().parent), str(ROOT), str(ROOT / "src")]
    (run_child if child else run_parent)(spec_path if child else str(Path(spec_path).resolve()), script)


if __name__ == "__main__":
    main()
