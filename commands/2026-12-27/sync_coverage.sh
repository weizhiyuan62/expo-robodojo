#!/usr/bin/env bash
# Run on Mac with the rlgym-mac interpreter. Copies only published episodes.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=storage/datasets/plug
mkdir -p "$root"
runs=()
for name in collect_20261226_210644_0_6683 collect_20261226_210644_1_6684; do
    runs+=("$root/$name")
    rsync -rt --exclude='*.partial' "hetaogpu-hku:/data/250010203/weizhiyuan/research/expo-robodojo/$root/$name/" "$root/$name/"
done
python script/index_plug.py "${runs[@]}" --out "$root/coverage_30000"
rsync -rt "${runs[@]}" "$root/coverage_30000" pudong-login:research/expo-robodojo/storage/datasets/plug/
