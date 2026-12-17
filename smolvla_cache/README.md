# CausalCache for SmolVLA on SO-101

An inference adapter for LeRobot 0.4.3. It does not change LeRobot or the policy weights, and it refuses to
run if the LeRobot source differs from the version it was checked against.

SmolVLA has 10 denoising steps and 16 action-expert layers, so a mask has 160 cells. In these files
**1 means reuse and 0 means compute** (the RoboTwin masks use 1 and 2). Step 1 is always computed.

Extra dependencies: `scipy`, `pytorch-kinematics`, and the official SO-101 URDF
([SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100), `Simulation/SO101`, new calibration).

## Calibrate (no robot connected)

```bash
python -m smolvla_cache.calibrate \
  --checkpoint PATH/TO/pretrained_model \
  --dataset PATH/TO/lerobot_dataset \
  --urdf so101_new_calib.urdf \
  --motor-calibration PATH/TO/follower_calibration.json \
  --output results/my_task
```

By default this uses 8 calibration episodes, 4 held-out episodes and 3 observations per episode, and writes
EE-Pose and Action-MSE masks to `results/my_task/masks/`. `python -m smolvla_cache.extend_budgets` compiles
more budgets from the same calibration.

The motor calibration must be the one used when the dataset was recorded; otherwise the pose errors are wrong.
A mask is tied to its checkpoint by hash, so every fine-tuned policy needs its own calibration.

## Run on the robot

`smolvla_cache.record` takes the arguments of `lerobot-record`. Without `--execute` it only checks the
checkpoint and mask and never connects to the arm or cameras.

```bash
python -m smolvla_cache.record \
  --cache-mask results/my_task/masks/ee_pose_b80.json \
  --execute \
  --policy.path=PATH/TO/pretrained_model \
  --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=my_follower \
  --robot.cameras='{...}' \
  --dataset.repo_id=me/eval_my_task --dataset.single_task='Grab the cube'
```

Start with a small budget and one supervised episode, and keep the stop procedure within reach.
