"""Prepare an incremental Space update using small, verifiable text assets."""
import base64
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
UPLOAD = ROOT / "upload-fix"
FILES = ("worker.js", "ort-wasm-simd-threaded.wasm", "yolov8n.onnx",
         "india.onnx", "stanford.onnx")
MARKER = "const packedAssets = {};"


def package(upload=UPLOAD):
    upload.mkdir(exist_ok=True)
    assets = {}
    for name in FILES:
        raw = (DIST / name).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        parts = []
        # Compress before base64 encoding. Even an incompressible part fits in 8.5 MB.
        size = 6 * 1024 * 1024
        for i in range(0, len(raw), size):
            data = gzip.compress(raw[i:i+size], compresslevel=3, mtime=0)
            filename = f"ms-{digest[:12]}-{i//size:02}.txt"
            (upload / filename).write_bytes(base64.b64encode(data))
            parts.append(filename)
        assets[name] = dict(parts=parts, sha256=digest, size=len(raw))
    source = (ROOT / "dashboard.js").read_text(encoding="utf-8")
    if source.count(MARKER) != 1:
        raise ValueError("Missing dashboard asset marker")
    source = source.replace(MARKER, "const packedAssets = " + json.dumps(assets) + ";")
    (upload / "dashboard.js").write_text(source, encoding="utf-8")
    expected = {p for item in assets.values() for p in item["parts"]} | {"dashboard.js"}
    extras = {p.name for p in upload.iterdir()} - expected
    if extras:
        raise ValueError(f"Move unrelated or old files out of {upload}: {extras}")
    print(f"{len(expected)} files ready in {upload}")


if __name__ == "__main__":
    package()
