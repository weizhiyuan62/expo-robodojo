base=/data/yanchaoyang/weizhiyuan
export HOME=$base
export ROBODOJO_PYTHON="$base/miniconda3/envs/robodojo/bin/python"
export LD_LIBRARY_PATH="$base/tools/nvidia-graphics/580.95.05/lib:${LD_LIBRARY_PATH:-}"
export OMNI_KIT_ACCEPT_EULA=YES BENCHMARK=RoboDojo
export __EGL_VENDOR_LIBRARY_FILENAMES="$PWD/storage/setup/nvidia-egl.json"
export VK_DRIVER_FILES="$PWD/storage/setup/nvidia-vulkan.json"
export VK_ICD_FILENAMES="$VK_DRIVER_FILES"
isaac=/tmp/dojo-isaac-wheel-prefetch
lab=$PWD/thirdparty/RoboDojo/third_party/IsaacLab/source
curobo=$PWD/storage/setup/curobo-d17b54ce32cba095c0b000c4c58777075d11de0e
pimodel=$base/research/rlgym/external/pi05/envs/model/lib/python3.11/site-packages
export PYTHONPATH="$isaac:/tmp/dojo51-addons:$lab/isaaclab:$lab/isaaclab_assets:$lab/isaaclab_tasks:$curobo:$pimodel"
kit_args="--ext-folder $isaac/isaacsim/extscache --ext-folder $isaac/isaacsim/exts --ext-folder $isaac/isaacsim/extsDeprecated"
