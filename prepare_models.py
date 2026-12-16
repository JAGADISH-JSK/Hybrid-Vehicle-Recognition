"""Fetch missing MotorScope release assets and verify them before packaging."""
import hashlib
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
REPO = "JAGADISH-JSK/Hybrid-Vehicle-Recognition"
ASSETS = {
    "stanford-model-v1.0.0.zip": "ffe7548b7331c1202d7323f9d2eac63708de7075a40fcdd197ca6bd22af98eae",
    "india-ev-model-v1.0.0.zip": "5bffc4a2656dcc034f688953e49395dbcfe427e75e6fc0af37ba73d39d9cbeb2",
    "yolov8n.onnx": "162ec5e9d2886fc411e4b81811c731e81a72c8f85571de1e0ab040833d92d4f2",
}


def prepare(download=True):
    for name, expected in ASSETS.items():
        path = ROOT / name
        if download and not path.exists():
            subprocess.run(["gh", "release", "download", "v1.0.0", "--repo", REPO,
                            "--pattern", name, "--dir", str(ROOT)], check=True)
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise SystemExit(f"Checksum mismatch for {name}. Check the file against release v1.0.0.")
        print("Verified", name)


if __name__ == "__main__":
    if sys.argv[1:] == ["--package"]:
        prepare(download=False)
        target = ROOT / "models"
        target.mkdir()
        for name in ASSETS:
            if name.endswith(".zip"):
                with ZipFile(ROOT / name) as archive:
                    archive.extractall(target)
            else:
                (target / name).write_bytes((ROOT / name).read_bytes())
    elif len(sys.argv) == 1:
        prepare()
    else:
        raise SystemExit("Usage: python prepare_models.py [--package]")
