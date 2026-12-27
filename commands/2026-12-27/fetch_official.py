"""Download just Plug in Charger ARX X5. Verify against HF LFS metadata."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import subprocess
import sys

TASK = "data/RoboDojo/plug_in_charger/arx_x5/data"
SOURCES = ["https://www.modelscope.cn/datasets/RoboDojo-Benchmark/RoboDojo/resolve/master",
           "https://hf-mirror.com/datasets/RoboDojo-Benchmark/RoboDojo/resolve/main"]
root = Path("storage/datasets/official/plug_in_charger/arx_x5/data")
root.mkdir(parents=True, exist_ok=True)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(row):
    expected, name = row.split()
    dst = root / name
    if dst.exists():
        if digest(dst) != expected:
            raise ValueError(f"Existing file corrupt: {name}")
        return True
    for host in SOURCES:
        tmp = dst.with_suffix(".part")
        rc = subprocess.call(["curl", "-fsSL", "--connect-timeout", "12", "--max-time", "300",
                              "--speed-limit", "10240", "--speed-time", "30",
                              "--retry", "1", "-o", str(tmp), f"{host}/{TASK}/{name}"])
        if rc == 0 and digest(tmp) == expected:
            tmp.replace(dst)
            print("OK", name, flush=True)
            return True
        print("Retry", name, host.split("/")[2], rc, flush=True)
    return False


if __name__ == "__main__":
    rows = Path(__file__).with_name("official.sha256").read_text().splitlines()
    if sys.argv[1:]:
        rows = [rows[int(i)] for i in sys.argv[1:]]
    with ThreadPoolExecutor(max_workers=4) as pool:
        done = sum(pool.map(fetch, rows))
    print("Verified", done, "of", len(rows))
    sys.exit(done != len(rows))
