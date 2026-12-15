"""Train and benchmark the three classifiers on Stanford Cars in Colab."""
import argparse
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from scipy.io import loadmat
from torch.utils.data import Dataset, DataLoader

from vision import (LABELS, ROOT, classical, detect, detector, iou, models, normalize,
                    predict_heads, probabilities, transforms)
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

OUT = ROOT / "trained"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def records(root, split):
    file = "cars_train_annos.mat" if split == "train" else "cars_test_annos_withlabels.mat"
    annotations = loadmat(ROOT / file, simplify_cells=True)["annotations"]
    folder = next(p.parent for p in root.rglob("00001.jpg") if "cars_"+split in p.parts)
    rows = []
    for row in annotations:
        box = (row["bbox_x1"]-1, row["bbox_y1"]-1, row["bbox_x2"], row["bbox_y2"])
        rows.append((folder / row["fname"], box, row["class"]-1))
    if len(rows) != {"train":8144, "test":8041}[split] or not all(p.exists() for p,_,_ in rows):
        raise ValueError(f"Incomplete {split} split in {folder}")
    return rows


augment = transforms.Compose([transforms.RandomHorizontalFlip(),
                              transforms.RandomRotation(8), transforms.ColorJitter(.3,.2,.15),
                              normalize, transforms.RandomErasing(p=.15)])


class Cars(Dataset):
    def __init__(self, rows, mode="Clean"):
        self.rows, self.mode = rows, mode

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, box, label = self.rows[index]
        with Image.open(path) as source:
            image = source.convert("RGB").crop(box)
        if self.mode == "Train":
            return augment(image), label
        if self.mode == "Dim":
            image = image.point(lambda x: x*.4)
        if self.mode == "Small":
            image = image.resize((64,48))
        if self.mode == "Occluded":
            w,h = image.size
            image.paste((100,100,100), (w//3, h//3, 2*w//3, 2*h//3))
        return normalize(image), label, classical(np.asarray(image))[0]


def batches(rows, mode):
    return DataLoader(Cars(rows, mode), batch_size=32, shuffle=mode=="Train", num_workers=2)


def train(rows, epochs, classes=len(LABELS), output=OUT):
    print("Loading pretrained ResNet-18 weights...", flush=True)
    model = models.resnet18(weights="DEFAULT")
    model.fc = torch.nn.Linear(512, classes)
    model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0002)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE=="cuda")
    loader = batches(rows, "Train")
    for epoch in range(epochs):
        print(f"Epoch {epoch+1}/{epochs} starting · {len(loader)} batches", flush=True)
        model.train()
        for step, (images, targets) in enumerate(loader, 1):
            optimizer.zero_grad()
            with torch.autocast(DEVICE, enabled=DEVICE=="cuda"):
                loss = torch.nn.functional.cross_entropy(model(images.to(DEVICE)), targets.to(DEVICE))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if step == 1 or step % 20 == 0 or step == len(loader):
                print(f"Epoch {epoch+1}/{epochs} | Batch {step}/{len(loader)} | Loss {loss.item():.4f}", flush=True)
        torch.save(model.state_dict(), output / "resnet18.pt")
    model.eval()
    head = model.fc
    model.fc = torch.nn.Identity()
    return model, head


@torch.inference_mode()
def extract(network, rows, mode="Clean"):
    model, head = network
    values = []
    for images, labels, features in batches(rows, mode):
        embedding = model(images.to(DEVICE))
        values.append((features.numpy(), embedding.cpu().numpy(), head(embedding).cpu().numpy(), labels.numpy()))
    return tuple(np.concatenate(column) for column in zip(*values))


def fit_heads(training, validation, output=OUT):
    features, deep, _, labels = training
    params = {}
    for key, x in [("Classical", features), ("Hybrid", np.hstack([features, deep]))]:
        mean = x.mean(0)
        std = x.std(0).clip(.00001)
        svm = LinearSVC(C=.001, dual="auto").fit((x-mean)/std, labels)
        weights = svm.coef_/std
        params[key+"W"] = weights.astype("float32")
        params[key+"B"] = (svm.intercept_-weights@mean).astype("float32")
    truth = validation[-1]
    for key, logits in predict_heads(*validation[:3], params).items():
        def nll(temp):
            scores = probabilities(logits, temp)
            return -np.log(scores[np.arange(len(truth)),truth].clip(1e-12)).mean()
        params[key+"T"] = float(min(np.geomspace(.03,5,60), key=nll))
    np.savez_compressed(output / "heads.npz", **params)
    return params


def metrics(name, mode, scores, truth):
    ranked = scores.argsort(axis=1)[:,-5:]
    correct = ranked[:,-1] == truth
    accepted = scores.max(1) >= .5
    return {"Method":name, "Condition":mode, "N":len(truth),
            "Top 1 (%)":round(float(correct.mean()*100),2),
            "Top 5 (%)":round(float((ranked==truth[:,None]).any(1).mean()*100),2),
            "Coverage at 50% (%)":round(float(accepted.mean()*100),2),
            "Accepted accuracy (%)":round(float(correct[accepted].mean()*100),2) if accepted.any() else None}


def average_precision(detections, total, threshold):
    matched = set()
    hits = []
    for _, index, overlap in sorted(detections, reverse=True):
        hit = overlap >= threshold and index not in matched
        hits.append(hit)
        if hit:
            matched.add(index)
    if not hits:
        return 0.
    count = np.cumsum(hits)
    precision = count/np.arange(1,len(hits)+1)
    return float(np.mean([precision[count/total >= recall].max(initial=0) for recall in np.linspace(0,1,101)]))


@torch.inference_mode()
def pipeline(network, rows, params):
    session = detector()
    model, head = network
    detections, overlaps, failures = [], [], []
    successes = 0
    start = perf_counter()
    for index, (path, truth, label) in enumerate(rows):
        with Image.open(path) as original:
            image = original.convert("RGB")
        boxes = detect(session, np.asarray(image), .05)
        predictions = []
        best = 0.
        for box, confidence in boxes:
            overlap = iou(box, truth)
            detections.append((confidence,index,overlap))
            if confidence < .5 or min(box[2]-box[0],box[3]-box[1]) < 32:
                continue
            best = max(best, overlap)
            crop = image.crop(box)
            deep = model(normalize(crop)[None].to(DEVICE))
            scores = predict_heads(classical(np.asarray(crop))[0][None], deep.cpu().numpy(),
                                   head(deep).cpu().numpy(), params)
            predictions.append((overlap,int(scores["Hybrid"].argmax())))
        overlaps.append(best)
        _, predicted = max(predictions, default=(0,None))
        if best >= .5 and predicted == label:
            successes += 1
        elif len(failures) < 3:
            if not predictions:
                cause = "No detection passed the score and minimum size filters."
            elif best < .5:
                cause = "The crop overlaps too little of the annotated car."
            else:
                cause = f"The classifier preferred {LABELS[predicted]} despite sufficient overlap."
            failures.append(f"{path.name} · {LABELS[label]} · IoU {best:.2f} · {cause}")
    elapsed = perf_counter()-start
    ap = [average_precision(detections,len(rows),t/100) for t in range(50,100,5)]
    return {"Images":len(rows),"Mean IoU":float(np.mean(overlaps)), "AP50":ap[0],
            "Single-class mAP50-95":float(np.mean(ap)), "Hybrid localized top-1":successes/len(rows),
            "Mean ms per image including decoding":1000*elapsed/len(rows),
            "Model MB including YOLO":sum(p.stat().st_size for p in
            [OUT/"resnet18.pt",OUT/"heads.npz",ROOT/"yolov8n.onnx"])/1e6}, failures


@torch.inference_mode()
def benchmark(network, rows):
    images, targets, _ = next(iter(batches(rows, "Clean")))
    images = images.to(DEVICE)
    model, head = network
    result = {}
    for precision in (["FP32","FP16"] if DEVICE == "cuda" else ["FP32"]):
        with torch.autocast(DEVICE, enabled=precision=="FP16"):
            head(model(images))
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            start = perf_counter()
            for _ in range(10):
                logits = head(model(images))
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            result[precision] = {"CNN ms per crop":1000*(perf_counter()-start)/(10*len(images)),
                                 "Correct in first batch":int((logits.argmax(1).cpu()==targets).sum()),
                                 "Batch size":len(images)}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    OUT.mkdir(exist_ok=True)
    device_name = torch.cuda.get_device_name() if DEVICE == "cuda" else "CPU"
    print(f"Device: {device_name} | Checking dataset files...", flush=True)
    rows = records(args.data, "train")
    test = records(args.data, "test")
    train_rows, validation = train_test_split(rows, test_size=.15, random_state=42,
                                              stratify=[r[2] for r in rows])
    network = train(train_rows, args.epochs)
    print("Extracting features and fitting SVM classifiers...", flush=True)
    params = fit_heads(extract(network, train_rows), extract(network, validation))
    results = []
    for mode in ["Clean","Dim","Small","Occluded"]:
        print("Evaluating", mode, flush=True)
        subset = test if mode=="Clean" else test[::10]
        features, deep, logits, labels = extract(network, subset, mode)
        for name, values in predict_heads(features, deep, logits, params).items():
            results.append(metrics(name, mode, probabilities(values,params[name+"T"]), labels))
        if mode=="Clean":
            for key, region in [("color",slice(0,192)),("texture",slice(192,448)),
                                ("HOG",slice(448,880)),("geometry",slice(880,884))]:
                masked = features.copy()
                masked[:,region] = 0
                values = predict_heads(masked,deep,logits,params)["Hybrid"]
                results.append(metrics("Hybrid without "+key, mode, probabilities(values,params["HybridT"]), labels))
    print("Evaluating detection and hybrid classification...", flush=True)
    summary, failures = pipeline(network, test, params)
    summary["Precision benchmark"] = benchmark(network, test)
    report = {"models":results, "pipeline":summary, "failures":failures}
    (OUT/"report.json").write_text(json.dumps(report,indent=2))
    print(summary)


if __name__ == "__main__":
    main()
