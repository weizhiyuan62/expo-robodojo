"""Build per-episode SFT splits from finalized coverage runs only."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def episode(folder):
    meta = json.loads((folder / "annotation.json").read_text())
    if meta.get("profile") != "coverage":
        raise ValueError(f"Expected a coverage run: {folder}")
    split = meta["split"]
    if (split in ("train", "val")) != meta["success"]:
        raise ValueError(f"Incorrect split in {folder}")
    row = dict(path=f"{folder.parent.name}/{folder.name}", **meta)
    layout = json.loads((folder / "layout.json").read_text())
    row["intensity"] = layout["Background"]["intensity"]
    with np.load(folder / "trajectory.npz", allow_pickle=False) as data:
        n = meta["steps"]
        if data["target_eef"].shape != (n, 2, 7) or data["grip_command"].shape != (n, 2):
            raise ValueError(f"Incorrect action shape in {folder}")
        np.testing.assert_allclose(np.diff(data["timestamp"]), 1 / meta["fps"], atol=1e-6)
        for label in ("charger", "socket"):
            pose = data[label][0]
            yaw = Rotation.from_quat(pose[3:], scalar_first=True).as_euler("xyz", degrees=True)[2]
            row[label + "_xy_yaw_deg"] = [*pose[:2].tolist(), float(yaw)]
        # Pre-action rows only. Compare each command with the next measurement.
        arm = meta["arm_order"].index(meta["active_arm"])
        error = data["eef"][1:, arm, :3] - data["target_eef"][:-1, arm, :3]
        row["max_tracking_error_mm"] = float(np.linalg.norm(error, axis=1).max() * 1000)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = {}
    for run in args.runs:
        for folder in sorted(run.glob("seed_???????")):
            row = episode(folder)
            if row["seed"] in rows:
                raise ValueError(f"Duplicate seed {row['seed']}")
            rows[row["seed"]] = row
    if not rows:
        parser.error("No complete episodes yet")
    args.out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "failed"):
        selected = [r for r in rows.values() if r["split"] == split]
        path = args.out / f"{split}.jsonl"
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in selected))
        tmp.replace(path)
        print(split, len(selected), "episodes,", sum(r["steps"] for r in selected), "actions,",
              dict(Counter(r["tier"] for r in selected)))


if __name__ == "__main__":
    main()
