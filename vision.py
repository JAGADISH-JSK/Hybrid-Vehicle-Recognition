import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
if sys.prefix == sys.base_prefix and (ROOT / ".deps").is_dir():
    sys.path.insert(0, str(ROOT / ".deps"))
from torchvision import models, transforms

mapping = json.loads((ROOT / "config.json").read_text())["label_names"]
LABELS = sorted(mapping, key=mapping.get)
normalize = transforms.Compose([
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
])


def details(label):
    body, year = label.rsplit(" ", 1)
    make = next((brand for brand in ("AM General", "Aston Martin", "Land Rover",
                 "Rolls-Royce", "Alfa Romeo") if body.startswith(brand + " ")), body.split()[0])
    return make, body[len(make)+1:], year


def detector():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(str(ROOT / "yolov8n.onnx"), options,
                                providers=["CPUExecutionProvider"])


def detect(session, rgb, threshold=.3):
    height, width = rgb.shape[:2]
    scale = 640 / max(height, width)
    w, h = max(1, round(width*scale)), max(1, round(height*scale))
    left, top = (640-w)//2, (640-h)//2
    canvas = np.full((640, 640, 3), 114, np.uint8)
    canvas[top:top+h, left:left+w] = cv2.resize(rgb, (w, h))
    tensor = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255
    rows = session.run(None, {session.get_inputs()[0].name: tensor})[0][0].T
    # COCO car and truck include pickups in Stanford Cars.
    scores = rows[:, [6, 11]].max(axis=1)
    candidates = []
    for i in scores.argsort()[::-1]:
        if scores[i] < threshold:
            break
        x, y, bw, bh = rows[i, :4]
        x1, x2 = np.clip(np.rint((np.array([x-bw/2, x+bw/2])-left)/scale), 0, width).astype(int)
        y1, y2 = np.clip(np.rint((np.array([y-bh/2, y+bh/2])-top)/scale), 0, height).astype(int)
        box = tuple(map(int, (x1, y1, x2, y2)))
        if x2 > x1 and y2 > y1 and all(iou(box, b) < .45 for b, _ in candidates):
            candidates.append((box, float(scores[i])))
    return candidates


def iou(a, b):
    x, y, r, s = a
    u, v, t, z = b
    intersection = max(0, min(r,t)-max(x,u)) * max(0, min(s,z)-max(y,v))
    return intersection / max(1, (r-x)*(s-y)+(t-u)*(z-v)-intersection)


def classical(rgb):
    image = cv2.resize(rgb, (128, 96))
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 140)
    contours = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    outlines = cv2.drawContours(image.copy(), contours, -1, (0, 255, 180), 1)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    color = np.histogramdd(hsv.reshape(-1,3), bins=(12,4,4),
                           range=((0,180),(0,256),(0,256)))[0].flatten()/gray.size
    center = gray[1:-1,1:-1]
    lbp = np.zeros_like(center)
    for bit, (dy, dx) in enumerate([(0,0),(0,1),(0,2),(1,2),(2,2),(2,1),(2,0),(1,0)]):
        neighbor = gray[dy:dy+center.shape[0], dx:dx+center.shape[1]]
        lbp |= (neighbor >= center).astype(np.uint8) << bit
    texture = np.bincount(lbp.ravel(), minlength=256)/lbp.size
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    cells = []
    for y in range(0,96,16):
        for x in range(0,128,16):
            region = np.s_[y:y+16, x:x+16]
            hist = np.histogram(angle[region]%180, 9, (0,180), weights=magnitude[region])[0]
            cells.extend(hist / (np.linalg.norm(hist)+1e-6))
    geometry = [rgb.shape[1]/rgb.shape[0], len(contours), edges.mean()/255,
                max(map(cv2.contourArea, contours), default=0)/gray.size]
    features = np.concatenate([color, texture, cells, geometry]).astype('float32')
    return features, {"Grayscale":gray, "Gaussian blur":blur, "Edges":edges,
                      "Contours":outlines, "Local texture":lbp,
                      "HOG cells":np.array(cells).reshape(6,72)}


def classifier(custom=False, folder=ROOT / "trained", classes=len(LABELS)):
    network = models.resnet18 if custom else models.resnet50
    model = network(num_classes=classes)
    path = folder / "resnet18.pt" if custom else ROOT / "pytorch_model.bin"
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    head = model.fc
    model.fc = torch.nn.Identity()
    return model.eval(), head.eval()


def predict_heads(features, embeddings, logits, params):
    outputs = {"CNN": logits}
    for name, values in [("Classical", features), ("Hybrid", np.hstack([features, embeddings]))]:
        outputs[name] = (values @ params[name+"W"].T + params[name+"B"])
    return outputs


def probabilities(logits, temperature=1):
    shifted = (logits-logits.max(axis=1, keepdims=True))/temperature
    weights = np.exp(shifted)
    return weights/weights.sum(axis=1, keepdims=True)


@torch.inference_mode()
def recognize(network, rgb, params=None):
    model, head = network
    embedding = model(normalize(Image.fromarray(rgb)).unsqueeze(0))
    logits = head(embedding).numpy()
    if params is None:
        return {"ResNet-50": probabilities(logits)[0]}
    scores = predict_heads(classical(rgb)[0][None], embedding.numpy(), logits, params)
    return {key: probabilities(value, params[key+"T"])[0] for key,value in scores.items()}
