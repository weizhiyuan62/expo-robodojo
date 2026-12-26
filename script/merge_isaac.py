"""Rebuild the merged Isaac Sim tree on a fresh Hetao worker."""
from pathlib import Path

root = Path("/tmp/dojo-isaac-wheel-prefetch")


def merge(src, dest):
    if dest.is_symlink():
        return
    if dest == root or dest.name in {"isaacsim", "exts", "extsDeprecated", "extsPhysics", "extscache"}:
        dest.mkdir(exist_ok=True)
        for child in src.iterdir():
            if child.name != "__pycache__":
                merge(child, dest / child.name)
    elif not dest.exists():
        dest.symlink_to(src)


for info in (Path.home() / ".cache/uv/archive-v0").glob("*/isaacsim*-5.1.0.0.dist-info"):
    merge(info.parent, root)

# Isaac resolves __file__ to locate its siblings. Keep this entry point local.
entry = root / "isaacsim/__init__.py"
if entry.is_symlink():
    copy = entry.with_suffix(".local")
    copy.write_bytes(entry.read_bytes())
    copy.replace(entry)
if not entry.is_file() or not (root / "isaacsim/extscache").is_dir():
    raise RuntimeError("Incomplete Hetao Isaac Sim 5.1 wheel cache")
