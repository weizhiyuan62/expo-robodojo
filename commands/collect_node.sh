#!/usr/bin/env bash
# One simulator per GPU on a single Hetao node. No scheduler submission.
set -euo pipefail
cd "$(dirname "$0")/.."
count=${GPUS:-2}
episodes=${EPISODES_PER_GPU:-2}
seed=${START_SEED:-11000}
bash commands/prepare_hetao.sh
pids=()
for ((i=0; i<count; i++)); do
    GPU=$i bash commands/collect.sh --seed "$((seed + i * episodes))" --episodes "$episodes" --profile "${PROFILE:-pilot}" &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
exit "$status"
