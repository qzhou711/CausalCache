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

CausalCache decides which transformer blocks of a diffusion policy can reuse their output from the previous
denoising step. It scores each block by what reusing it does to the robot's end-effector pose, and compiles the
scores into one frozen step-layer mask. No retraining, no success labels, no router at run time.

1. **Intervene.** Reuse one block, recompute every later block, and record the action change.
2. **Score.** Map that change through forward kinematics to position and orientation error (EE-Pose).
3. **Compile.** Pick exactly *B* blocks to reuse, minimizing the mean of the worst 10% of episode costs (CVaR90).
4. **Refine.** Test swaps and pairs of swaps around that mask, and keep the best one.

## Repository

| Path | Contents |
|---|---|
| `src/causalcache/` | Compiler, EE-Pose objective, refinement, calibration CLI, baselines |
| `masks/robotwin/` | Released masks for Fast-WAM (10 steps × 30 layers); `b230` reuses 230 of 300 blocks |
| `artifacts/robotwin/` | Calibration costs that reproduce every mask on CPU |
| `smolvla_cache/` | SmolVLA adapter for the SO-101 arm ([README](smolvla_cache/README.md)) |

## Recompile a mask on CPU

```bash
export PYTHONPATH=src
python -m causalcache.calibrate compile --costs artifacts/robotwin/singleton_costs.npz --budget 230 --out my_b230.json
pytest tests/test_release_masks.py   # all released masks follow from the released costs
```

## Evaluate on RoboTwin

Install the package (Python 3.10, CUDA 12.8), the [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin)
simulator (assets in `third_party/RoboTwin/assets`, CuRobo in `third_party/RoboTwin/envs/curobo`), and the
Fast-WAM checkpoint:

```bash
pip install -e ".[test]" --extra-index-url https://download.pytorch.org/whl/cu128
huggingface-cli download yuanty/fastwam robotwin_uncond_3cam_384.pt \
  robotwin_uncond_3cam_384_dataset_stats.json --local-dir checkpoints/fastwam_release
export DIFFSYNTH_MODEL_BASE_PATH="$PWD/checkpoints"
```

Run one task with the B230 mask:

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

- **Full policy:** drop the three `residual_cache` options.
- **24 GB GPU:** add `EVALUATION.load_text_encoder=false EVALUATION.text_encoder_device=cpu`.
- **All 50 tasks:** use `run_robotwin_manager.py` with the same options (without `gpu_id` and the task) and `MULTIRUN.num_gpus=4`.
- **Paper evaluation states:** set `ROBOTWIN_EVAL_SEED_START=202915000`.
- **Baselines** (BAC, TeaCache, uniform refresh, 6-step sampling; configs in `masks/robotwin/baselines/`):
  replace `python` with `python -m causalcache.baselines.run masks/robotwin/baselines/teacache.json`
  and drop the `residual_cache` options.

## Calibrate from scratch

```bash
RUN=runs/calibration BUDGET=230 GPUS="0 1 2 3" bash scripts/calibrate_robotwin.sh
```

This collects 40 Full episodes, replays the 270 single-block interventions, and writes the mask to
`runs/calibration/b230/exact_pair.json`. See [docs/CALIBRATION.md](docs/CALIBRATION.md).

## License

MIT. Builds on Fast-WAM and RoboTwin; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
