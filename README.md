<div align="center">

# CausalCache: Aligning Computation with Action in Diffusion Policies

**ICLR 2027**

[![Conference](https://img.shields.io/badge/ICLR-2027-4b44ce.svg)](https://iclr.cc/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776ab.svg)](https://www.python.org/)

</div>

<p align="center">
  <img src="assets/overview.png" width="95%" alt="CausalCache overview">
</p>

**TL;DR.** CausalCache decides which transformer blocks of a diffusion policy can reuse their output from the
previous denoising step. It judges each block by what reusing it does to the robot's final end-effector pose,
and compiles the answer into one frozen step-layer mask. No retraining, no success labels, no router at run time.

## Highlights

- **Score by consequence, not by similarity.** Two blocks with the same local residual can move the gripper very
  differently. CausalCache reuses one block, recomputes everything after it, and measures the change in the action.
- **Pose, not joints.** The action change is mapped through forward kinematics to position and orientation error
  (EE-Pose), the quantity that decides whether a grasp lands.
- **Exact budget, tail-safe.** A small MILP picks exactly *B* blocks to reuse while minimizing the mean of the
  worst 10% of episode costs (CVaR90). It solves in under a second on a CPU.
- **Drop-in at deployment.** The result is a static 10 × 30 mask: no extra networks and no decisions at run time.

## How it works

1. **Intervene.** Reuse one block, recompute everything after it, and record the action change (270 blocks).
2. **Score.** Map the change through forward kinematics to position and orientation error.
3. **Compile.** Choose exactly *B* blocks that minimize the CVaR90 of episode costs.
4. **Refine.** Measure 8 swaps around the mask and all 28 pairs of them, and keep the best mask.

<p align="center">
  <img src="assets/allocation.png" width="90%" alt="Attention, sensitivity and compiled allocation">
  <br>
  <em>(a) Action-key attention and (b) adjacent-step residuals, versus (c, d) the measured EE-Pose risk of reusing
  each block. Risk is highest in the last denoising steps, and the compiled B210 mask (e) computes mostly there.</em>
</p>

## Results

<table>
  <tr>
    <td width="44%" align="center"><img src="assets/pareto.png" alt="RoboTwin Pareto frontier"></td>
    <td valign="middle">
      <b>RoboTwin 2.0, 50 tasks.</b> Success rate against Action-DiT speedup for Fast-WAM.
      CausalCache keeps Full-policy success up to B230 (76.7% of blocks reused), where caching
      baselines such as TeaCache, BAC and residual-similarity reuse (LocalCos) have already dropped.
    </td>
  </tr>
</table>

<p align="center">
  <img src="assets/so101_case.png" width="95%" alt="SO-101 stacking comparison">
  <br>
  <em>SmolVLA on a real SO-101 arm. With a mask compiled from action MSE (top), the blue cube ends up beside the
  red cube; with the EE-Pose mask (bottom), it is stacked on top.</em>
</p>

## Contents

| Path | What it is |
|---|---|
| `src/causalcache/` | Solver, EE-Pose objective, pair refinement, replay, calibration CLI, baselines |
| `masks/robotwin/` | Frozen masks for Fast-WAM (10 steps × 30 layers) and baseline settings |
| `artifacts/robotwin/` | Calibration costs that reproduce every mask on CPU |
| `smolvla_cache/` | Adapter for SmolVLA on the SO-101 arm |
| `src/fastwam/`, `experiments/`, `third_party/RoboTwin/` | Fast-WAM model and RoboTwin evaluation |

A mask named `b230` reuses 230 of the 300 blocks (76.7%).

## Recompile the masks on CPU

This needs only Python, NumPy and SciPy.

```bash
export PYTHONPATH=src
python -m causalcache.calibrate compile --costs artifacts/robotwin/singleton_costs.npz --budget 230 --out my_b230.json
```

`pytest tests/test_release_masks.py` checks that all published masks follow from the published costs.

## Setup for evaluation

1. Install the package (Python 3.10, CUDA 12.8):

   ```bash
   pip install -e ".[test]" --extra-index-url https://download.pytorch.org/whl/cu128
   ```

2. Install the [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) simulator by following its
   documentation. Put its assets in `third_party/RoboTwin/assets` and CuRobo in `third_party/RoboTwin/envs/curobo`.

3. Download the released Fast-WAM checkpoint:

   ```bash
   huggingface-cli download yuanty/fastwam robotwin_uncond_3cam_384.pt \
     robotwin_uncond_3cam_384_dataset_stats.json --local-dir checkpoints/fastwam_release
   export DIFFSYNTH_MODEL_BASE_PATH="$PWD/checkpoints"
   ```

## Evaluate

Run one task with the B230 mask (in bash):

```bash
export PYTHONPATH=src:.
export COMMON="ckpt=checkpoints/fastwam_release/robotwin_uncond_3cam_384.pt seed=42 \
  EVALUATION.dataset_stats_path=checkpoints/fastwam_release/robotwin_uncond_3cam_384_dataset_stats.json \
  EVALUATION.eval_num_episodes=10"

python experiments/robotwin/eval_robotwin_single.py $COMMON gpu_id=0 \
  EVALUATION.task_name=click_bell EVALUATION.task_config=demo_clean \
  EVALUATION.residual_cache_enabled=true EVALUATION.residual_cache_policy=mddit_static \
  EVALUATION.residual_cache_static_policy=masks/robotwin/exact_pair/ee_pose_b230.json
```

On a 24 GB GPU, add `EVALUATION.load_text_encoder=false EVALUATION.text_encoder_device=cpu` to keep the
text encoder off the GPU.

For Full, drop the three `residual_cache` options. For all 50 tasks in both conditions, use
`run_robotwin_manager.py` with the same options, without `gpu_id`, the task name and the task
condition, and add `MULTIRUN.num_gpus=4`.

The paper's evaluation states start at simulator seed 202915000. Set `ROBOTWIN_EVAL_SEED_START=202915000` to start there.

Baselines use the same command behind a wrapper:

```bash
python -m causalcache.baselines.run masks/robotwin/baselines/teacache.json \
  experiments/robotwin/eval_robotwin_single.py $COMMON gpu_id=0 \
  EVALUATION.task_name=click_bell EVALUATION.task_config=demo_clean
```

| File | Setting |
|---|---|
| `bac_s4_bua0.json` | BAC, 4 refreshes per submodule, no BUA |
| `bac_s2_bua5.json` | BAC, 2 refreshes per submodule, BUA with 5 blocks |
| `teacache.json` | TeaCache, target of 3 computed steps, no forced last-step refresh |
| `uniform.json` | Refresh every third step |
| `low_nfe6.json` | 6 denoising steps, no reuse |

## Calibrate from scratch

```bash
RUN=runs/calibration BUDGET=230 GPUS="0 1 2 3" bash scripts/calibrate_robotwin.sh
```

This collects 40 Full episodes, replays the 270 interventions, and writes the final mask to
`runs/calibration/b230/exact_pair.json`. [docs/CALIBRATION.md](docs/CALIBRATION.md) explains each stage.

## SmolVLA on SO-101

See [smolvla_cache/README.md](smolvla_cache/README.md).

## License

MIT. This repository builds on Fast-WAM and RoboTwin; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
