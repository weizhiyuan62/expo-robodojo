# RoboDojo Plug in Charger · ARX X5

The 100 HDF5 files use the official [RoboDojo dataset](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/main/data/RoboDojo/plug_in_charger/arx_x5/data).
Each download is checked against the LFS SHA-256 manifest before publishing.
The source order is ModelScope, then the Hugging Face mirror. Use Python 3.11+.
Run only one downloader per destination. Reruns check and reuse verified files.

From the Mac project root with rlgym-mac activated, get three debugging examples.

```bash
python commands/2026-12-27/fetch_official.py 0 1 89
```

From a Pudong login shell, submit the full task to the CPU partition.

```bash
cd ~/research/expo-robodojo
mkdir -p storage/logs
sbatch commands/2026-12-27/official.slurm
```

Outputs are under `storage/datasets/official/plug_in_charger/arx_x5/data`.
Keep these separate from `storage/datasets/plug` (our single-arm expert).
Use both arms and grippers when reading the official actions.

The optional Pudong proxy is per-command and requires a Slurm allocation.
Run `sbatch commands/2026-12-27/network.slurm` to check it. To enable it for
one process in a job, prefix that process with `~/.local/bin/with-clash`.
The wrapper reads a private local node snapshot. No subscription URL or
credentials are required in jobs. Do not log the proxy environment.
