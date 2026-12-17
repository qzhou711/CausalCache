#!/usr/bin/env bash
# Full CausalCache calibration on RoboTwin: rollouts -> singletons -> unary mask -> exact pair.
# Usage: RUN=runs/calib BUDGET=230 GPUS="0 1 2 3" bash scripts/calibrate_robotwin.sh
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=$(realpath -m "${RUN:-runs/calibration}")
BUDGET=${BUDGET:-230}
EPISODES=${EPISODES:-5}
TASKS=${TASKS:-"move_stapler_pad open_microwave stack_bowls_three handover_block"}
read -ra GPUS <<< "${GPUS:-0}"
CKPT=${CKPT:-checkpoints/fastwam_release/robotwin_uncond_3cam_384.pt}
STATS=${STATS:-checkpoints/fastwam_release/robotwin_uncond_3cam_384_dataset_stats.json}
export PYTHONPATH=src:. ROBOTWIN_EVAL_SEED_START=${SEED_START:-202920000}
mkdir -p "$RUN/logs"

# Run the commands in the array `jobs`, one at a time per GPU; stop on any failure.
run_jobs() {
  local pids=() w
  for w in "${!GPUS[@]}"; do
    (
      for ((i = w; i < ${#jobs[@]}; i += ${#GPUS[@]})); do
        echo "[gpu ${GPUS[w]}] ${names[i]}"
        CUDA_VISIBLE_DEVICES=${GPUS[w]} bash -c "${jobs[i]}" > "$RUN/logs/${names[i]}.log" 2>&1 \
          || { echo "FAILED: $RUN/logs/${names[i]}.log" >&2; exit 1; }
      done
    ) & pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
}

replay() { # replay MASK_DIR OUT_DIR
  jobs=(); names=()
  for w in "${!GPUS[@]}"; do
    names+=("replay_$(basename "$2")_$w")
    jobs+=("python -m causalcache.replay ckpt='$CKPT' model.load_text_encoder=false +bank='$RUN/bank' \
      +samples='$RUN/samples.json' +masks='$1' +out='$2' +shard=$w +num_shards=${#GPUS[@]}")
  done
  run_jobs
}

if [[ ! -f $RUN/samples.json ]]; then
  jobs=(); names=()
  for task in $TASKS; do for phase in demo_clean demo_randomized; do
    names+=("rollout_${task}_${phase}")
    jobs+=("ROBOTWIN_MDDIT_CAPTURE_ALL_CHUNKS=1 ROBOTWIN_CRITICALITY_CAPTURE_DIR='$RUN/telemetry/full' \
      python experiments/robotwin/eval_robotwin_single.py ckpt='$CKPT' gpu_id=0 seed=42 \
      EVALUATION.task_name=$task EVALUATION.task_config=$phase EVALUATION.eval_num_episodes=$EPISODES \
      EVALUATION.output_dir='$RUN/rollouts' EVALUATION.dataset_stats_path='$STATS' \
      EVALUATION.load_text_encoder=false EVALUATION.text_encoder_device=cpu EVALUATION.eval_video_log=false \
      EVALUATION.mddit_calibration_capture_enabled=true EVALUATION.mddit_calibration_dir='$RUN/bank' \
      EVALUATION.mddit_calibration_max_samples_per_task_phase=100")
  done; done
  run_jobs
  python -m causalcache.calibrate index --run "$RUN"
fi

if [[ ! -f $RUN/singleton_costs.npz ]]; then
  python -m causalcache.calibrate singletons --out "$RUN/singletons"
  replay "$RUN/singletons" "$RUN/replay_singletons"
  python -m causalcache.calibrate score --run "$RUN" --stats "$STATS" --singletons \
    --replay "$RUN/replay_singletons" --out "$RUN/singleton_costs.npz"
fi

B=$RUN/b$BUDGET
python -m causalcache.calibrate compile --costs "$RUN/singleton_costs.npz" --budget "$BUDGET" --out "$B/unary.json"
python -m causalcache.calibrate propose --costs "$RUN/singleton_costs.npz" --mask "$B/unary.json" --out "$B/candidates"
replay "$B/candidates" "$B/replay"
python -m causalcache.calibrate score --run "$RUN" --stats "$STATS" --masks "$B/candidates" \
  --replay "$B/replay" --out "$B/candidate_costs.npz"
python -m causalcache.calibrate select --costs "$RUN/singleton_costs.npz" --candidates "$B/candidates" \
  --candidate-costs "$B/candidate_costs.npz" --out "$B/exact_pair.json"
echo "Frozen mask: $B/exact_pair.json"
