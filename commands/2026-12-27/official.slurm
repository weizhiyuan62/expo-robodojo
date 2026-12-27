#!/bin/bash -l
#SBATCH -J dojo-charger
#SBATCH -A yangyc
#SBATCH -q user_weizhiyuan
#SBATCH -p cpu
#SBATCH -c 4
#SBATCH --mem=4G
#SBATCH -t 04:00:00
#SBATCH -o storage/logs/charger-%j.log
set -euo pipefail
umask 077
cd ~/research/expo-robodojo
python3 -u commands/2026-12-27/fetch_official.py
