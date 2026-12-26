#!/usr/bin/env bash
set -euo pipefail
cd /data/250010203/weizhiyuan/research/expo-robodojo
export PROFILE=coverage EPISODES_PER_GPU=25
export GPUS=${GPUS:-2} START_SEED=${START_SEED:-30000}
mkdir -p logs/plug
bash commands/collect_node.sh 2>&1 | tee "logs/plug/coverage_${START_SEED}_$(date -u +%Y%m%d_%H%M%S).log"
