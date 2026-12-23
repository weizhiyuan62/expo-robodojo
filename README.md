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
