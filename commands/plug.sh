#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source commands/runtime.sh
export ROBODOJO_RUN_ID="plug_$(date +%Y%m%d_%H%M%S)"
out="$PWD/storage/rollouts/$ROBODOJO_RUN_ID"
mkdir -p "$out"
exit_code=0
"$ROBODOJO_PYTHON" -u script/plug_rule.py --kit_args "$kit_args" "$@" 2>&1 | tee "$out/run.log" || exit_code=$?
video_dir=$(sed -n 's/^Video directory //p' "$out/run.log" | tail -1)
if [[ -n "$video_dir" ]]; then
    cd thirdparty/RoboDojo
    rsync -rt "$video_dir/" "$out/"
fi
exit "$exit_code"
