"""Local MotorScope inference service and web dashboard."""
import base64
import json
import os
import sys
import webbrowser
from functools import lru_cache
from io import BytesIO
from threading import Lock, Timer
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from starlette.concurrency import run_in_threadpool

from vision import ROOT, LABELS, classifier, classical, detect, detector, recognize

app = FastAPI(title="MotorScope")
app.mount("/assets", StaticFiles(directory=ROOT / "web"), name="assets")
folders = {"india": ROOT / "trained_india", "stanford": ROOT / "trained"}
samples = {
    "india": ROOT / "web/india-sample.jpg",
    "stanford": ROOT / "sample.jpg",
}
inference_lock = Lock()


def weights(folder):
    return [folder / name for name in ("resnet18.pt", "heads.npz")]


def available(key):
    if key == "stanford":
        return True
    folder = folders[key]
    return all(p.is_file() for p in [*weights(folder), folder / "labels.json"])


@app.get("/")
def home():
    return FileResponse(ROOT / "web/index.html", headers={"Cache-Control": "no-store"})


SOURCE_FILES = (
    "app.py", "vision.py", "prepare_models.py", "train.py", "train_india.py",
    "config.json", "requirements.txt", "Dockerfile", ".dockerignore", "LICENSE",
    "README.md", "MotorScope.ipynb", "India_EV.ipynb", "ev_manifest.json",
    "ev_sources.json", "web/index.html", "web/dashboard.js", "web/style.css",
)


@lru_cache(maxsize=1)
def source_archive():
    buffer = BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        for name in SOURCE_FILES:
            archive.write(ROOT / name, name)
    return buffer.getvalue()


@app.get("/source")
def source():
    if os.getenv("MOTORSCOPE_SHARE_SOURCE") != "1":
        return RedirectResponse("https://github.com/JAGADISH-JSK/Hybrid-Vehicle-Recognition")
    return Response(source_archive(), media_type="application/zip", headers={
        "Content-Disposition": 'attachment; filename="MotorScope-source.zip"',
    })


@app.get("/healthz")
def health():
    required = [ROOT / "yolov8n.onnx", folders["india"] / "labels.json"]
    for folder in folders.values():
        required.extend([*weights(folder), folder / "report.json"])
    if not all(path.is_file() and path.stat().st_size for path in required):
        raise HTTPException(503, "Missing or empty model files.")
    return {"status": "ok"}


@app.get("/api/models")
def options():
    return {key: ["Hybrid", "CNN", "Classical"] if all(p.is_file() for p in weights(folder))
            else ["ResNet-50"] for key, folder in folders.items() if available(key)}


@app.get("/api/report/{key}")
def report(key: str):
    if key not in folders or not (folders[key] / "report.json").is_file():
        raise HTTPException(404, "No evaluation report available.")
    return FileResponse(folders[key] / "report.json")


@app.get("/api/sample/{key}")
def sample(key: str):
    if key not in samples or not samples[key].is_file():
        raise HTTPException(404, "Sample unavailable. Upload a photo to begin.")
    return FileResponse(samples[key])


@lru_cache(maxsize=1)
def yolo():
    return detector()


@lru_cache(maxsize=2)
def load(key, version):
    folder = folders[key]
    labels = json.loads((folder / "labels.json").read_text()) if key == "india" else LABELS
    params = None
    if version:
        with np.load(folder / "heads.npz") as archive:
            params = dict(archive)
    return labels, classifier(bool(version), folder, len(labels)), params


def encode(image):
    buffer = BytesIO()
    image.save(buffer, "JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def analyze(key, content):
    with inference_lock:
        try:
            with Image.open(BytesIO(content), formats=["PNG", "JPEG", "WEBP"]) as original:
                if original.width * original.height > 32_000_000:
                    raise HTTPException(413, "Choose a photo under 32 megapixels.")
                image = ImageOps.exif_transpose(original).convert("RGB")
                image.thumbnail((1800, 1800))
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise HTTPException(400, "Choose a valid JPG, PNG or WebP image.") from exc
        paths = weights(folders[key])
        if key == "india":
            paths.append(folders[key] / "labels.json")
        version = tuple(p.stat().st_mtime_ns for p in paths) if all(p.exists() for p in paths) else ()
        labels, network, params = load(key, version)
        session = yolo()
        rgb = np.asarray(image)
        start = perf_counter()
        cars = []
        for (x, y, right, bottom), score in detect(session, rgb):
            if min(right-x, bottom-y) < 32:
                continue
            crop = rgb[y:bottom, x:right]
            predictions = recognize(network, crop, params)
            matches = {method: [[labels[i], float(values[i])] for i in values.argsort()[:-6:-1]]
                       for method, values in predictions.items()}
            features, views = classical(crop)
            previews = {}
            for name, view in views.items():
                if name == "HOG cells":
                    view = (np.clip(view, 0, 1)*255).astype("uint8")
                    preview = Image.fromarray(view).resize((288, 144), Image.Resampling.NEAREST)
                else:
                    preview = Image.fromarray(view)
                previews[name] = encode(preview)
            cars.append(dict(box=[x/image.width, y/image.height, (right-x)/image.width,
                                  (bottom-y)/image.height], score=score, matches=matches,
                             views=previews, features=len(features)))
        return dict(cars=cars, seconds=perf_counter()-start, classes=len(labels), image=encode(image))


@app.post("/api/analyze/{key}")
async def predict(key: str, request: Request):
    if key not in folders or not available(key):
        raise HTTPException(404, "Dataset unavailable.")
    content = bytearray()
    async for chunk in request.stream():
        if len(content) + len(chunk) > 20*1024*1024:
            raise HTTPException(413, "Choose a photo up to 20 MB.")
        content.extend(chunk)
    return await run_in_threadpool(analyze, key, content)


if __name__ == "__main__":
    if "--open" in sys.argv:
        Timer(1, webbrowser.open, args=["http://127.0.0.1:8000"]).start()
    uvicorn.run(app, host="127.0.0.1", port=8000)
