#!/usr/bin/env bash
set -euo pipefail
export HOME=/data/yanchaoyang/weizhiyuan
cd "$HOME/research/rlgym"
dojo="$HOME/research/expo-robodojo"
rt="$PWD/storage/charger-runtime"
lab="$dojo/thirdparty/RoboDojo/third_party/IsaacLab/source"
site="$PWD/external/pi05/envs/model/lib/python3.11/site-packages"
export CUDA_VISIBLE_DEVICES=0 BENCHMARK=RoboDojo OMNI_KIT_ACCEPT_EULA=YES
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$HOME/tools/nvidia-graphics/580.95.05/lib:$rt/libs/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export __EGL_VENDOR_LIBRARY_FILENAMES="$dojo/storage/setup/nvidia-egl.json"
export VK_DRIVER_FILES="$dojo/storage/setup/nvidia-vulkan.json" VK_ICD_FILENAMES="$dojo/storage/setup/nvidia-vulkan.json"
export PYTHONPATH="$dojo/src:$PWD/src:$dojo/script:/tmp/dojo-isaac-wheel-prefetch:$rt/addons:$lab/isaaclab:$lab/isaaclab_assets:$lab/isaaclab_tasks:$dojo/storage/setup/curobo-d17b54ce32cba095c0b000c4c58777075d11de0e:$site"
export ROBODOJO_RUN_ID="handoff_$(TZ=CST-8 date +%H-%M-%S)_$$"
out="$dojo/logs/plug/$(TZ=CST-8 date +%F)/$ROBODOJO_RUN_ID"
export PLUG_OUTPUT="$out/episodes"
mkdir -p "$out"
exec > >(tee "$out/job.log") 2>&1
echo "$out"
cp "$0" "$dojo/script/"{collect_plug,plug_rule}.py "$dojo/src/expo_robodojo/policy/charger.py" "$dojo/src/expo_robodojo/envs/ik_trace.py" "$out/"
"$HOME/miniconda3/bin/python" storage/assets/robodojo/configure.py

isaac=/tmp/dojo-isaac-wheel-prefetch/isaacsim
kit="--ext-folder $isaac/extscache --ext-folder $isaac/exts --ext-folder $isaac/extsDeprecated"
kit+=" --ext-folder $HOME/.local/share/ov/data/exts/v2 --/renderer/multiGpu/enabled=false --/renderer/activeGpu=0"
cd "$dojo"
exec "$HOME/miniconda3/envs/robodojo/bin/python" -u script/collect_plug.py \
    --policy handoff --profile left_xy --pitch 30 \
    --seed 41000 --episodes 3 --kit_args "$kit"
