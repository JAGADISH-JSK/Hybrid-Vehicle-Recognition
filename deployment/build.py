"""Build the self-contained static site from the local trained models."""
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / ".export-tools")]
import numpy as np
import torch
import vision
import onnxruntime as ort

OUT = HERE / "dist"
LIB = HERE / "node_modules"
if not LIB.exists():
    LIB = ROOT / ".export-tools/node_modules"


class Recognition(torch.nn.Module):
    def __init__(self, folder, count):
        super().__init__()
        self.encoder, self.cnn = vision.classifier(True, folder, count)
        with np.load(folder / "heads.npz") as params:
            for key, value in params.items():
                self.register_buffer(key, torch.tensor(value, dtype=torch.float32))

    def forward(self, image, features):
        deep = self.encoder(image)
        combined = torch.cat((features, deep), dim=1)
        return (torch.softmax(self.cnn(deep) / self.CNNT, 1),
                torch.softmax((features @ self.ClassicalW.T + self.ClassicalB) / self.ClassicalT, 1),
                torch.softmax((combined @ self.HybridW.T + self.HybridB) / self.HybridT, 1))


def export(key, folder, labels):
    net = Recognition(folder, len(labels)).eval()
    inputs = torch.randn(1, 3, 224, 224), torch.rand(1, 884)
    path = OUT / (key + ".onnx")
    torch.onnx.export(net, inputs, str(path), input_names=["image", "features"],
                      output_names=["CNN", "Classical", "Hybrid"], opset_version=17, dynamo=False)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actual = session.run(None, dict(image=inputs[0].numpy(), features=inputs[1].numpy()))
    with torch.no_grad():
        for a, b in zip(actual, net(*inputs)):
            np.testing.assert_allclose(a, b.numpy(), atol=1e-5, rtol=1e-4)
    (OUT / (key + ".json")).write_text(json.dumps(labels), encoding="utf-8")
    shutil.copy(folder / "report.json", OUT / (key + "-report.json"))
    print(key, len(labels), "labels, ONNX parity check passed", flush=True)


def models():
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    export("stanford", ROOT / "trained", vision.LABELS)
    india = ROOT / "trained_india"
    export("india", india, json.loads((india / "labels.json").read_text()))
    shutil.copy(ROOT / "yolov8n.onnx", OUT)


def site():
    web = ROOT / "web"
    page = (web / "index.html").read_text(encoding="utf-8").replace("/assets/", "./")
    page = page.replace("<head>", '<head>\n<link rel="icon" href="data:,">')
    page = page.replace('href="/source"', 'href="https://github.com/JAGADISH-JSK/Hybrid-Vehicle-Recognition"')
    (OUT / "index.html").write_text(page, encoding="utf-8")
    shutil.copy(web / "style.css", OUT)
    shutil.copy(web / "india-sample.jpg", OUT / "india.jpg")
    shutil.copy(ROOT / "sample.jpg", OUT / "stanford.jpg")
    shutil.copy(ROOT / "LICENSE", OUT)
    shutil.copy(HERE / "dashboard.js", OUT)
    # A classic worker can load even when secondary script requests are blocked.
    scripts = [LIB / "onnxruntime-web/dist/ort.wasm.min.js",
               LIB / "@techstark/opencv-js/dist/opencv.js", HERE / "worker.js"]
    (OUT / "worker.js").write_bytes(b"\n;\n".join(p.read_bytes() for p in scripts))
    shutil.copy(HERE / "space.md", OUT / "README.md")
    for name in ("ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"):
        shutil.copy(LIB / "onnxruntime-web/dist" / name, OUT)
    shutil.copy(LIB / "@techstark/opencv-js/LICENSE", OUT / "LICENSE-opencv.txt")
    shutil.copy(HERE / "LICENSE-onnxruntime.txt", OUT)


if __name__ == "__main__":
    if "--site-only" not in sys.argv:
        models()
    site()
