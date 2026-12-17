# CausalCache: Aligning Computation with Action in Diffusion Policies

Official code for the ICLR 2027 paper.

Qiang Zhou¹, Han-Yi Lin¹, Jianing Deng¹, Pan Wang¹, Yunmei Liu², Tianjin Huang³, Qi Zhu⁴, Jingtong Hu¹

¹University of Pittsburgh  ²University of Louisville  ³University of Exeter  ⁴Northwestern University

CausalCache decides which transformer blocks of a diffusion policy to reuse across denoising steps.
It scores each block by what its reuse does to the final end-effector pose, after all later layers and
steps have been recomputed, and compiles the scores into one frozen step-layer mask. It needs no
retraining, no success labels, and no decisions at run time.

1. **Intervene.** Reuse one block, recompute everything after it, and record the action change (270 blocks).
2. **Score.** Map the change through forward kinematics to position and orientation error.
3. **Compile.** Choose exactly *B* blocks that minimize the CVaR90 of episode costs (a small MILP, under a second on CPU).
4. **Refine.** Measure 8 swaps around the mask and all 28 pairs of them, and keep the best mask.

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

## Citation

```bibtex
@inproceedings{zhou2027causalcache,
  title     = {CausalCache: Aligning Computation with Action in Diffusion Policies},
  author    = {Zhou, Qiang and Lin, Han-Yi and Deng, Jianing and Wang, Pan and Liu, Yunmei and Huang, Tianjin and Zhu, Qi and Hu, Jingtong},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

## License

MIT. This repository builds on Fast-WAM and RoboTwin; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
