"""Assemble the exact static directory tested and published by Actions."""
import shutil
import sys
from pathlib import Path

from parts import DIST, package

STATIC = (
    "index.html", "style.css", "README.md", "LICENSE", "LICENSE-opencv.txt",
    "LICENSE-onnxruntime.txt", "ort-wasm-simd-threaded.mjs",
    "india.jpg", "india.json", "india-report.json",
    "stanford.jpg", "stanford.json", "stanford-report.json",
)


def stage(target):
    # Refuse to merge a new release with stale build outputs or unrelated files.
    target.mkdir()
    package(target)
    for name in STATIC:
        shutil.copyfile(DIST / name, target / name)
    print(f"Staged {len(list(target.iterdir()))} files for the Space.")


if __name__ == "__main__":
    stage(Path(sys.argv[1]))
