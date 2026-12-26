"""Decode pilot RGB streams and check alignment with pre-action observations."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def check(folder):
    meta = json.loads((folder / "annotation.json").read_text())
    n = meta["steps"]
    with np.load(folder / "trajectory.npz", allow_pickle=False) as data:
        for key, values in data.items():
            assert len(values) == n, key
            if key != "phase":
                assert np.isfinite(values).all(), key
        assert data["eef"].shape == data["target_eef"].shape == (n, 2, 7)
        np.testing.assert_array_equal(data["index"], np.arange(n))
        np.testing.assert_allclose(np.diff(data["timestamp"]), 1 / meta["fps"], atol=1e-6)
        assert data["reward"][-1] == meta["success"]
        print(folder.name, n, meta["success"], data["charger"][0, :3], data["socket"][0, :3])
    assert len(meta["cameras"]) == 3
    for camera in meta["cameras"]:
        video = cv2.VideoCapture(str(folder / f"{camera}.mp4"))
        count = 0
        while video.read()[0]:
            count += 1
        video.release()
        assert count == n, (camera, count, n)


if __name__ == "__main__":
    for path in sys.argv[1:]:
        check(Path(path))
