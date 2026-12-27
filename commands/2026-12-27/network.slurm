#!/bin/bash -l
#SBATCH -J dojo-net
#SBATCH -A yangyc
#SBATCH -q user_weizhiyuan
#SBATCH -p cpu
#SBATCH -c 1
#SBATCH --mem=1G
#SBATCH -t 00:03:00
#SBATCH -o storage/logs/network-%j.log
set -euo pipefail
umask 077
~/.local/bin/with-clash curl --max-time 30 -fsSL -o /dev/null -w 'Hugging Face HTTP %{http_code}\n' https://huggingface.co/api/datasets/RoboDojo-Benchmark/RoboDojo/tree/main/data
