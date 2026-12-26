# expo-robodojo

EXPO-FT experiments on RoboDojo with π0.5. The initial tasks are `plug_in_charger` and `fasten_screws`.

## Layout

- `configs/` — Hydra experiment settings
- `commands/` — reproducible launch commands
- `script/` — training and evaluation entry points
- `src/expo_robodojo/` — environment adapters, data processing and algorithms
- `thirdparty/` — independent upstream checkouts
- `storage/` and `logs/` — local datasets, checkpoints and run outputs

## Development

Use Python 3.11 and install the local package with `uv sync`. Keep the Isaac Sim environment separate from the JAX learner. The first integration target is a single Plug in Charger rollout with the official scoring criteria.

## Plug in Charger pilot (Hetao, 2026-12-27)

Run from the repository root in the Hetao GPU container. These commands reuse
the personal shared installation, including the 580.95.05 graphics libraries,
Isaac Sim 5.1 wheel cache, Isaac Lab, cuRobo and the pi05 Python package tree.
They require the populated RoboDojo checkout at d419d61 with XPolicyLab and
assets. A source-only clone does not include these. Preparation may install
system libraries in a new container. Run it once before launching workers.

```bash
bash commands/prepare_hetao.sh
bash commands/plug.sh
GPU=1 bash commands/collect.sh --seed 10000 --episodes 2
```

For a separate single-node pool job the launcher runs preparation and starts
one simulator per GPU, with disjoint seed ranges. Use 1–25 episodes per GPU.
Change START_SEED between jobs. Each launch uses a new output directory.

```bash
cd /data/250010203/weizhiyuan/research/expo-robodojo
GPUS=8 START_SEED=20000 EPISODES_PER_GPU=25 bash commands/collect_node.sh
```

The privileged expert reads object poses and insertion frames. Each training
seed changes charger and socket XY and yaw independently around layout 0.
This is a narrow training distribution. Keep other layouts for evaluation.
The evaluator scores insertion after release. Retain failed attempts separately
when filtering successful demonstrations for imitation learning.

- Logs live in `logs/plug` and official videos and scores under RoboDojo's
  `eval_result`. The smoke command copies results to `storage/rollouts`.
- Each `storage/datasets/plug/<run>/episodes.jsonl` indexes finalized seed
  directories. Ignore incomplete `.partial` folders. Each seed has the input
  layout, annotation, three RGB MP4s and a numeric trajectory with phase names.
- Frame i and measured joints, gripper joints, object and link6 poses precede
  action i. Use `target_eef` (absolute world XYZ in metres, quaternion WXYZ)
  and `grip_command` (0 closed, 1 open) as actions. Read arm and camera order
  from annotation. `eef` is measured. `reward` is a sparse terminal success flag.
  The final post-action observation is excluded. This supports BC, while a
  transition learner may need to collect an additional terminal observation.
- On Mac with NumPy and OpenCV, check a run with
  `python script/check_plug.py storage/datasets/plug/<run>/seed_???????`.

## Coverage collection (2026-12-27)

The default profile still reproduces the original pilot. The coverage profile
keeps the left arm, room, robot, cameras and object assets fixed. Each episode
samples independent charger and socket poses in world metres, and dome
intensity from 700 to 1300. Yaw is absolute, not an offset from layout 0.

| Tier | Fraction | Charger X / Y | Socket X / Y | Yaw |
|---|---:|---|---|---|
| Easy | 20% | [-.32,-.26] / [-.16,-.13] | [.18,.23] / [-.15,-.115] | ±12° |
| Medium | 60% | [-.37,-.21] / [-.21,-.10] | [.15,.27] / [-.15,-.075] | ±25° |
| Wide | 20% | [-.42,-.14] / [-.25,-.10] | [.15,.34] / [-.15,-.05] | ±30° |

From the project root on Hetao, choose one allocation.

```bash
# Current two-GPU batch, seeds 30000–30049
bash commands/2026-12-27/coverage.sh
# Separate eight-GPU batch, seeds 31000–31199
GPUS=8 START_SEED=31000 bash commands/2026-12-27/coverage.sh
```

On Mac, run `bash commands/2026-12-27/sync_coverage.sh` in rlgym-mac for the
two-GPU batch. It refreshes the local data, indexes complete episodes and
copies the result to Pudong. For other batches, pass the desired run folders
to `python script/index_plug.py RUN1 RUN2 --out storage/datasets/plug/INDEX`.
Paths in each manifest are relative to storage/datasets/plug. The training
and validation manifests contain only successful demonstrations. One seed per
ten is reserved before outcome filtering. Failures go to failed.jsonl.
For left-arm BC, pair RGB frame i with target_eef[i,0] and grip_command[i,0].
Do not substitute the measured EEF or train on privileged scene metadata.
No corrections or intervention labels are provided by the scripted expert.
