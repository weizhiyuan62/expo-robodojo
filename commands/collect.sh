#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source commands/runtime.sh
gpu=${GPU:-0}
export CUDA_VISIBLE_DEVICES=$gpu
export ROBODOJO_RUN_ID="collect_$(date -u +%Y%m%d_%H%M%S)_${gpu}_$$"
mkdir -p logs/plug
echo "Run: $ROBODOJO_RUN_ID"
"$ROBODOJO_PYTHON" -u script/collect_plug.py "$@" --kit_args "$kit_args --/renderer/multiGpu/enabled=false --/renderer/activeGpu=$gpu" 2>&1 | tee "logs/plug/$ROBODOJO_RUN_ID.log"
