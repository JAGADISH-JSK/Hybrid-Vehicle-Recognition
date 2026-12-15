"""Separate Colab training run for Indian-market models and EVs."""
import hashlib
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

from train import extract, fit_heads, metrics, train
from vision import ROOT, Image, cv2, detect, detector, np, predict_heads, probabilities, torch

OUTPUT = ROOT / "trained_india"
EV = ROOT / "data" / "ev"


def prepare(folders):
    session = detector()
    groups = defaultdict(list)
    seen = set()
    images = [p for folder in folders for p in sorted(folder.glob("*/*")) if p.is_file()]
    for index, path in enumerate(images):
        if index % 200 == 0:
            print(f"Checking vehicle crops {index}/{len(images)}", flush=True)
        try:
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB"))
        except (OSError, ValueError, Image.DecompressionBombError):
            continue
        digest = hashlib.sha256(rgb).digest()
        if digest in seen:
            continue
        seen.add(digest)
        boxes = detect(session, rgb, .2)
        if not boxes:
            continue
        def area(item):
            (x,y,r,b), confidence = item
            return (r-x)*(b-y)*confidence
        (x,y,r,b), _ = max(boxes, key=area)
        if min(r-x,b-y) < 40:
            continue
        gray = cv2.cvtColor(rgb[y:b,x:r], cv2.COLOR_RGB2GRAY)
        tiny = cv2.resize(gray,(9,8),interpolation=cv2.INTER_AREA)
        fingerprint = int.from_bytes(np.packbits(tiny[:,1:] > tiny[:,:-1]).tobytes(), "big")
        group = groups[path.parent.name]
        if any((fingerprint ^ previous).bit_count() <= 4 for _,_,previous in group):
            continue
        group.append((path,(x,y,r,b),fingerprint))
    return groups


def split_data(groups):
    labels = sorted(name for name, rows in groups.items() if len(rows) >= 5)
    rng = random.Random(42)
    training, validation, testing = [], [], []
    for label, name in enumerate(labels):
        rows = [(path, box, label) for path, box, _ in groups[name]]
        rng.shuffle(rows)
        n = max(1, round(len(rows)*.15))
        testing.extend(rows[:n])
        validation.extend(rows[n:2*n])
        training.extend(rows[2*n:])
    return labels, training, validation, testing


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    india = ROOT / "india_market" / "dataset"
    if not india.is_dir() or not EV.is_dir():
        raise FileNotFoundError("Run the India dataset and EV bundle cells first.")
    groups = prepare([EV, india])
    labels, training, validation, testing = split_data(groups)
    missing = sorted(p.name for p in EV.iterdir() if p.is_dir() and p.name not in labels)
    if missing or len(labels) < 100:
        raise ValueError(f"Insufficient coverage. Classes: {len(labels)}, missing EVs: {missing}")
    coverage = {"classes":len(labels), "train":len(training), "validation":len(validation),
                "test":len(testing), "EV crops":{p.name:len(groups[p.name]) for p in EV.iterdir() if p.is_dir()},
                "excluded":[p.name for p in india.iterdir() if p.is_dir() and p.name not in labels]}
    print(coverage, flush=True)
    OUTPUT.mkdir(exist_ok=True)
    network = train(training, 15, len(labels), OUTPUT)
    print("Fitting classical and hybrid heads...", flush=True)
    params = fit_heads(extract(network, training), extract(network, validation), OUTPUT)
    features, embeddings, logits, truth = extract(network, testing)
    results = []
    ev_mask = np.array([(EV / labels[i]).is_dir() for i in truth])
    for name, values in predict_heads(features, embeddings, logits, params).items():
        scores = probabilities(values, params[name+"T"])
        results.append(metrics(name,"All", scores, truth))
        results.append(metrics(name,"EV additions", scores[ev_mask], truth[ev_mask]))
    report = {"coverage":coverage, "models":results}
    (OUTPUT/"labels.json").write_text(json.dumps(labels, indent=2))
    (OUTPUT/"report.json").write_text(json.dumps(report, indent=2))
    shutil.make_archive(str(ROOT/"india_results"), "zip", ROOT, OUTPUT.name)
    print(results, flush=True)


if __name__ == "__main__":
    main()
