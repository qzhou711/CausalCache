# Calibration

`scripts/calibrate_robotwin.sh` runs these stages. Rerunning it skips rollouts and singleton
costs that already exist, and replay resumes after the last finished mask.

| Stage | Output in `RUN` | Needs |
|---|---|---|
| Full rollouts with capture | `bank/`, `telemetry/` | simulator, GPU |
| `calibrate index` | `samples.json` | CPU |
| `calibrate singletons`, `replay` | `replay_singletons/*.npy` | GPU |
| `calibrate score --singletons` | `singleton_costs.npz` | RoboTwin assets, CPU |
| `calibrate compile` | `b230/unary.json` | CPU |
| `calibrate propose`, `replay`, `score` | `b230/candidate_costs.npz` | GPU |
| `calibrate select` | `b230/exact_pair.json` | CPU |

## Details

- **Data.** Defaults follow the paper: four tasks, clean and randomized, five episodes each, with no
  success filtering. Every action chunk is kept with its observation, noise and Full action.
  The calibration seeds start at 202920000, away from the evaluation seeds.
- **Check.** Replaying the all-Full mask must match the saved actions bitwise, or replay stops. Use the
  same GPU type, checkpoint and precision for rollouts and replay.
- **Loss.** Position MSE over both arms and squared SO(3) geodesic distance are each divided by their mean
  over all singletons and episodes, then averaged. Only actions that Full executed count, equally weighted
  within an episode.
- **Budget.** Exactly *B* of the 270 blocks in steps 2-10 are reused. Step 1 is always computed. The number of
  steps in a row that a layer may reuse is not limited; `--max-consecutive-cache` adds a limit.
- **Refinement.** `select --max-moves 1` gives the Conditional variant and the default of 2 gives Exact Pair.
  Both choose by the measured loss of the complete mask, not by summed singleton costs.

## Published data

`singleton_costs.npz` has `components` of shape (40 episodes, 270 blocks, 3): position (m²), orientation
(rad²) and gripper aperture (m²). The gripper column is not used by the objective.
`candidate_costs_b*.npz` has the first two columns for the 37 refinement candidates.
