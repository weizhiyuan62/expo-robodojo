#!/usr/bin/env bash
# Run once per new container, before starting any simulators.
set -euo pipefail
cd "$(dirname "$0")/.."
source commands/runtime.sh
if ! command -v vulkaninfo >/dev/null || ! command -v ffprobe >/dev/null || ! dpkg -s libxt6 >/dev/null 2>&1; then
    export DEBIAN_FRONTEND=noninteractive
    apt-get update
    apt-get install -y --no-install-recommends libvulkan1 vulkan-tools libxt6 libgl1 libegl1 libxrender1 libxext6 libsm6 libxi6 libxrandr2 libxkbcommon0 libxinerama1 libxcursor1 libglu1-mesa ffmpeg
fi
vulkaninfo --summary | grep deviceName
"$ROBODOJO_PYTHON" "$base/research/rlgym/storage/assets/robodojo/configure.py"
export UV_NO_CONFIG=1 UV_CACHE_DIR=/tmp/dojo-uv
"$base/tools/uv-runtime/bin/uv" pip install --python "$ROBODOJO_PYTHON" \
    --target /tmp/dojo51-addons --no-deps --default-index https://mirrors.aliyun.com/pypi/simple/ \
    boto3==1.39.11 botocore==1.39.11 contourpy==1.3.1 cuda_bindings==12.9.8 \
    cuda_core==1.3.1 cuda_pathfinder==1.10.2 cycler==0.12.1 flatdict==4.1.0 \
    fonttools==4.69.1 hidapi==0.16.0 jmespath==1.1.0 joblib==1.6.0 \
    kiwisolver==1.5.1 matplotlib==3.10.3 msgpack_numpy==0.4.8 numpy_quaternion==2024.0.13 \
    osqp==0.6.7.post3 prettytable==3.3.0 pyparsing==3.3.4 qdldl==0.1.9.post1 \
    rtree==1.4.1 s3transfer==0.13.0 scikit_learn==1.9.1 shapely==2.2.0 \
    threadpoolctl==3.8.0 transforms3d==0.4.2 trimesh==5.2.6 warp_lang==1.11.0 \
    yourdfpy==0.0.60
