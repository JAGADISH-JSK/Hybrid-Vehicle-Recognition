# MotorScope | Hybrid Vehicle Recognition

**[Open the live MotorScope app](https://jagadishsuresh-motorscope.static.hf.space/)** · [Hugging Face Space](https://huggingface.co/spaces/JagadishSuresh/MotorScope) · [Browser deployment guide](deployment/README.md)

[![License: AGPL-3.0-only](https://img.shields.io/badge/license-AGPL--3.0--only-blue)](LICENSE)
![Backend: FastAPI](https://img.shields.io/badge/backend-FastAPI-00796B)
![Training: PyTorch](https://img.shields.io/badge/training-PyTorch-C34422)
![Detection: YOLOv8n](https://img.shields.io/badge/detection-YOLOv8n-5245A6)

MotorScope finds vehicles in a photo and identifies each one using **YOLOv8**, **ResNet-18** and **OpenCV**. Select a bounding box to inspect the crop, compare three classifiers and review the five highest-scoring matches.

Try the sample or upload a car photo. The live app runs predictions in your browser and keeps your photo on your device. No sign-in is required. The first prediction may take a minute while the models download.

[Architecture](#system-architecture) · [Evaluation](#evaluation-results) · [Run locally](#run-locally) · [Training](#training-on-colab) · [Supported cars](#supported-cars)

## Dashboard preview

**[Download the MotorScope demo (MP4)](https://github.com/JAGADISH-JSK/Hybrid-Vehicle-Recognition/raw/refs/heads/main/MotorScope-Demo.mp4)** · 1 min 50 sec · 4.8 MB · Captioned, no audio

Follow a photo upload through vehicle detection, classifier selection, image processing and evaluation on both datasets.

![MotorScope detects a Jaguar and displays the top five matches across India + EV and Stanford Cars.](docs/recognition.png)

The hybrid classifier ranked **Jaguar XJ** first at **47.1%**. The dashboard flagged the prediction as low confidence because it fell below the 50% threshold. See [evaluation results](#evaluation-results) for accuracy across the test sets.

<details>
<summary><strong>Image processing · inspect the vehicle crop and extracted features</strong></summary>

![Vehicle crop with grayscale, Gaussian blur, edges, contours, local texture and HOG previews.](docs/processing.png)

</details>

<details>
<summary><strong>Model comparison · review India + EV and Stanford Cars test results</strong></summary>

![Full comparison of both datasets, including classification metrics, Stanford detection performance, precision benchmarks and failure cases.](docs/comparison.png)

</details>

## System architecture

Choose **Stanford Cars**, **India + EV** or **Both datasets**. The dashboard sends one request per selected dataset. Each request follows the same workflow with its own trained weights.

```mermaid
flowchart TD
    upload(["Upload a vehicle photo"]) --> dashboard["MotorScope dashboard<br/>Choose dataset and classifier"]
    dashboard --> route{"Dataset selection"}
    route -->|Stanford| stanford["Stanford Cars<br/>196 classes · Includes model year"]
    route -->|India| india["India + EV<br/>246 classes · Make and model"]
    route -->|Both| dual["Run both pipelines"]
    dual --> stanford
    dual --> india

    stanford --> api["FastAPI · Validate and resize image"]
    india --> api
    api --> detect["YOLOv8n · Locate vehicles"]
    detect --> boxes["Filter overlapping boxes<br/>Crop each detected vehicle"]

    boxes --> cv["OpenCV · 128 × 96<br/>Color, texture, gradients and geometry"]
    boxes --> cnn["ResNet-18 · 224 × 224<br/>Learned visual patterns"]
    cv --> handcrafted["884 classical features"]
    cnn --> deep["512 deep features"]

    handcrafted --> svm["Classical SVM"]
    handcrafted --> fusion["Feature fusion<br/>1,396 features"]
    deep --> fusion
    deep --> head["CNN classifier"]
    fusion --> hybrid["Hybrid SVM"]

    svm --> scores["Calibrate scores for each classifier"]
    hybrid --> scores
    head --> scores
    scores --> select["Dashboard · Apply detection threshold<br/>Use the selected classifier"]
    select --> mode{"Both datasets selected?"}
    mode -->|Yes| pair["Match identical vehicle boxes<br/>Rank candidates from both models"]
    mode -->|No| single["Rank candidates from one model"]
    pair --> check{"Top score meets the<br/>confidence threshold?"}
    single --> check
    check -->|Yes| label["Show suggested match"]
    check -->|No| warning["Flag low confidence"]
    label --> results(["Vehicle results<br/>Bounding boxes · Top 5 matches<br/>Processing previews · Model scores"])
    warning --> results

    classDef main fill:#17365d,stroke:#3266a1,color:#fff
    classDef branch fill:#e0f2fe,stroke:#0284c7,color:#0c3552
    classDef combined fill:#ede9fe,stroke:#7c3aed,color:#422078
    classDef decision fill:#fff4ce,stroke:#ca8a04,color:#603900
    classDef output fill:#086352,stroke:#059669,color:#fff
    class upload,dashboard,api,detect,boxes,scores,select main
    class stanford,india,cv,cnn,handcrafted,deep,svm,head,single branch
    class dual,fusion,hybrid,pair combined
    class route,mode,check,warning decision
    class label,results output
```

**Hybrid** combines features from two branches within one model. **Both datasets** compares predictions from two independently calibrated models. The higher score can favor the wrong dataset. Combined accuracy has yet to be measured.

## Evaluation results

The hybrid classifier improved top-1 accuracy over ResNet-18 by **3.34 percentage points on Stanford Cars** and **0.66 points on India + EV**. ResNet-18 had slightly higher top-5 accuracy on both full test sets.

| Dataset | Classes | Training | Validation | Test | Prediction |
|---|---:|---:|---:|---:|---|
| Stanford Cars | 196 | 6,922 | 1,222 | 8,041 | Make, model, body style where available and model year |
| India + EV | 246 | 4,324 | 905 | 905 | Make and model |

**Top-1** measures correct first choices. **Top-5** counts a match anywhere in the first five. **Coverage** is the share of test crops scoring at least 50%. The last column measures top-1 accuracy among those accepted crops.

![Top-1 and top-5 accuracy for all three classifiers on Stanford Cars and India + EV. The tables below give the exact scores.](docs/accuracy.png)

### Stanford Cars

The classifiers used **8,041 ground-truth vehicle crops** from the official test split. The training script reserved 15% of the original 8,144 training images for validation and temperature scaling.

| Classifier | Top-1 | Top-5 | Coverage at 50% | Accuracy on accepted crops |
|---|---:|---:|---:|---:|
| Classical SVM | 16.86% | 37.46% | 8.37% | 39.08% |
| ResNet-18 | 85.26% | 97.50% | 89.59% | 90.35% |
| **Hybrid SVM** | 88.60% | 97.43% | 89.91% | 93.25% |

### India + EV

The classifiers used **905 held-out YOLO crops** after detection and duplicate filtering. This evaluation covers vehicles that passed the crop filters. The India + EV report contains classification metrics only.

| Classifier | Top-1 | Top-5 | Coverage at 50% | Accuracy on accepted crops |
|---|---:|---:|---:|---:|
| Classical SVM | 18.23% | 35.25% | 9.28% | 55.95% |
| ResNet-18 | 73.04% | 91.49% | 73.81% | 85.63% |
| **Hybrid SVM** | 73.70% | 90.17% | 73.48% | 86.32% |

<details>
<summary><strong>EV subset · 36 test crops across 12 added categories</strong></summary>

| Classifier | Top-1 | Top-5 | Coverage at 50% | Accuracy on accepted crops |
|---|---:|---:|---:|---:|
| Classical SVM | 50.00% | 75.00% | 30.56% | 100.00% |
| ResNet-18 | 97.22% | 100.00% | 94.44% | 97.06% |
| **Hybrid SVM** | 97.22% | 100.00% | 91.67% | 100.00% |

The hybrid classifier identified **35 of 36** correctly. These crops are part of the 905 test crops above. The small sample and similar gallery backgrounds limit how well this result predicts performance on new road photos.

</details>

### Stanford detection and end-to-end performance

| Metric | Result |
|---|---:|
| Mean intersection over union (IoU) | 88.04% |
| Average precision at IoU 0.50 | 81.62% |
| Single-class mAP at IoU 0.50–0.95 | 73.55% |
| **End-to-end hybrid top-1** | **83.30%** |
| Mean processing time including decoding | 338.43 ms per image |
| Model size including YOLO | 59.68 MB |

On 8,041 full images, a successful prediction required a detection score of at least 50%, a minimum crop side of 32 pixels, IoU of at least 0.50 and the correct class on the highest-overlap retained box. AP used a 5% detection floor. Stanford annotates one target per photo, so other visible vehicles can count as false positives.

<details>
<summary><strong>Robustness, feature ablation, FP16 speed and failure cases</strong></summary>

#### Robustness

Each test applied a synthetic change to the same 805 Stanford crops, sampled every tenth image. Values are top-1 accuracy.

| Condition | Classical SVM | ResNet-18 | Hybrid SVM |
|---|---:|---:|---:|
| Dim lighting | 12.17% | 84.10% | 88.07% |
| Reduced resolution (64 × 48) | 10.68% | 46.71% | 52.80% |
| Partial occlusion | 11.55% | 80.00% | 83.85% |

#### Feature ablation

The evaluation zeroed one feature group at a time during inference on all 8,041 annotated crops. Masking gradient features caused the largest drop.

| Hybrid input | Top-1 | Change in percentage points |
|---|---:|---:|
| All features | 88.60% | — |
| Color masked | 88.68% | +0.08 |
| Texture masked | 88.22% | −0.38 |
| HOG masked | 87.28% | −1.32 |
| Geometry masked | 88.22% | −0.38 |

#### Precision benchmark

On the first batch of 32 crops, CNN inference averaged **1.084 ms per crop at FP32** and **0.448 ms at FP16** across ten repetitions. Both runs classified all 32 correctly. The **2.42×** speedup applies to this GPU batch.

#### Failure cases

| Test image | Target | Observed failure |
|---|---|---|
| `00001.jpg` | Suzuki Aerio Sedan 2007 | No detection passed the confidence and size filters. |
| `00013.jpg` | Ford E-Series Wagon Van 2012 | The best retained box had only 0.03 IoU with the target. |
| `00024.jpg` | Ford Mustang Convertible 2007 | No detection passed the confidence and size filters. |

</details>

The tables summarize the local `trained/report.json` and `trained_india/report.json` files. Open **Model comparison** in the dashboard to inspect the installed reports.

## Run locally

### Download trained models

Sign in to GitHub with an account that has access to this private repository. Download the files below from [Release v1.0.0](https://github.com/JAGADISH-JSK/Hybrid-Vehicle-Recognition/releases/tag/v1.0.0).

| Download | Where to place it |
|---|---|
| [YOLOv8n detector](https://github.com/JAGADISH-JSK/Hybrid-Vehicle-Recognition/releases/download/v1.0.0/yolov8n.onnx) | Save `yolov8n.onnx` beside `app.py` for every mode. |
| [Stanford Cars model](https://github.com/JAGADISH-JSK/Hybrid-Vehicle-Recognition/releases/download/v1.0.0/stanford-model-v1.0.0.zip) | Extract into the project root to create `trained/`. |
| [India + EV model](https://github.com/JAGADISH-JSK/Hybrid-Vehicle-Recognition/releases/download/v1.0.0/india-ev-model-v1.0.0.zip) | Extract into the project root to create `trained_india/`. |

For **Both datasets**, install all three files. Each ZIP already contains its model folder. Check that `trained/resnet18.pt` and `trained_india/resnet18.pt` are directly under their respective folders.

### Start the dashboard

The local dashboard uses Python 3.14 on Windows. [requirements.txt](requirements.txt) pins the direct dependencies. From the project root in PowerShell, create a virtual environment and install the packages once.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Double-click **Run MotorScope.bat** or start the dashboard from PowerShell.

```powershell
.\.venv\Scripts\python.exe app.py --open
```

The browser opens [MotorScope](http://127.0.0.1:8000). Select a dataset and classifier, then upload a JPG, PNG or WebP photo. Click a vehicle box to inspect its results. Press **Ctrl+C** in the server terminal to stop.

### Required files

Git excludes weights, training archives, local data and generated reports. A fresh clone needs the detector and the model files for the selected dataset.

| Location | Files |
|---|---|
| Project root | `yolov8n.onnx` |
| `trained/` | Stanford `resnet18.pt`, `heads.npz` and `report.json` |
| `trained_india/` | India + EV `resnet18.pt`, `heads.npz`, `labels.json` and `report.json` |

The optional Stanford fallback uses `pytorch_model.bin` from the ResNet-50 source below. Both sample photos are included in the repository. Select **Use sample** to load the MG Windsor EV in India + EV or Both datasets mode, or the Audi TTS in Stanford Cars mode.

## Package for deployment

Build on a machine with Python 3.11+, Docker running Linux containers and access to the private release. If any release files are missing, sign in with GitHub CLI using `gh auth login` first. Run these commands from the repository root.

```powershell
python prepare_models.py
docker build -t motorscope:1.0.0 .
docker run --rm -p 127.0.0.1:8000:8000 motorscope:1.0.0
```

The preparation script downloads only missing release files and checks all three SHA-256 hashes. The Docker build verifies them again and extracts the models in a separate build stage. It leaves your local training folders untouched. A fresh Git checkout needs the preparation step before the build.

Open [the dashboard](http://127.0.0.1:8000) and try both sample photos. [The health check](http://127.0.0.1:8000/healthz) returns HTTP 503 if a required model or report file is missing or empty. It checks file availability only.

The container runs one CPU worker and reads `PORT` (default 8000). Keep the image private while reviewing [deployment permissions](#license-and-deployment). It includes both classifiers, the detector and sample photos. GitHub credentials stay outside the image.

### Dashboard source access

By default, **Source code** opens the private GitHub repository. Only authorized GitHub users can read it. For a local preview of the downloadable source, run the container with:

```powershell
docker run --rm -p 127.0.0.1:8000:8000 -e MOTORSCOPE_SHARE_SOURCE=1 motorscope:1.0.0
```

This setting lets **everyone who can reach the app** download a ZIP at `/source`. Review `SOURCE_FILES` in `app.py` before enabling it. The ZIP includes the dashboard, backend, training scripts, notebooks, manifests, license and build files. It excludes Git history, credentials stored outside those files, weights and photos. To rebuild, supply the release assets described above and the sample photos at `sample.jpg` and `web/india-sample.jpg`. The private release still requires authorization.

## Training on Colab

Choose a GPU runtime in [Google Colab](https://colab.research.google.com/), upload the appropriate notebook and run its cells in order. Extract the resulting ZIP into the project root.

| Notebook | Upload when prompted | Output archive | Destination |
|---|---|---|---|
| [MotorScope.ipynb](MotorScope.ipynb) | `colab_bundle.zip` | `motorscope_results.zip` | `trained/` |
| [India_EV.ipynb](India_EV.ipynb) | `india_colab.zip` | `india_results.zip` | `trained_india/` |

<details>
<summary><strong>Build the training bundles in PowerShell</strong></summary>

Both archives require the detector. For Stanford, place the three MAT annotation files listed under [Sources](#sources) in the project root. For India, prepare the exterior photos under `data/ev/<model name>/` using the paths in [ev_manifest.json](ev_manifest.json). The notebook fetches the other 234 model folders from GitHub.

```powershell
Compress-Archive -Path train.py,vision.py,config.json,yolov8n.onnx,*.mat -DestinationPath colab_bundle.zip -Force
python -m zipfile -c india_colab.zip train_india.py train.py vision.py config.json yolov8n.onnx ev_manifest.json data
```

</details>

## Project structure

| Component | Responsibility |
|---|---|
| [app.py](app.py) | FastAPI routes, upload validation and model loading |
| [vision.py](vision.py) | Detection, feature extraction and classification |
| [web/](web/) | Dashboard, vehicle selection and combined ranking |
| [train.py](train.py) | Stanford training, shared classifiers and evaluation |
| [train_india.py](train_india.py) | Indian vehicle preparation, training and testing |

## Supported cars

Use a clear exterior photo. For Stanford Cars, match the listed model year and body style. These examples are supported labels, and individual results depend on the photo.

| Dataset | Suggested vehicles |
|---|---|
| **India + EV** | MG Windsor EV, Mahindra Thar, Toyota Fortuner, Maruti Suzuki Swift, Tata Nexon, Mahindra BE 6, Hyundai Creta, Lamborghini Urus, Bugatti Chiron |
| **Stanford Cars** | BMW M3 Coupe 2012, Audi TTS Coupe 2012, Ferrari 458 Italia Coupe 2012, Lamborghini Aventador Coupe 2012, Tesla Model S Sedan 2012, Rolls-Royce Ghost Sedan 2012 |

### Electric vehicles

| Dataset | Brand | Models |
|---|---|---|
| India + EV | Tata | Punch EV, Nexon EV, Curvv EV, Harrier EV, Tiago EV, Tigor EV |
| India + EV | Mahindra | BE 6, XEV 9e, XEV 9S, E Verito, E2O Plus |
| India + EV | MG | Windsor EV, Comet EV, ZS EV |
| India + EV | Hyundai | Creta Electric, Kona Electric |
| India + EV | Maruti Suzuki | e Vitara |
| India + EV | Kia | Carens Clavis EV |
| Stanford Cars | Tesla | Model S Sedan 2012 |
| Stanford Cars | Nissan | Leaf Hatchback 2012 |

<details>
<summary><strong>Stanford Cars · complete model list</strong></summary>

All 196 categories from [config.json](config.json), grouped by brand. Each model year or body-style variant has its own label.

| Brand | Classes | Models and variants |
|---|---:|---|
| **Acura** | 6 | RL Sedan 2012, TL Sedan 2012, TL Type-S 2008, TSX Sedan 2012, Integra Type R 2001, ZDX Hatchback 2012 |
| **AM General** | 1 | Hummer SUV 2000 |
| **Aston Martin** | 4 | V8 Vantage Convertible 2012, V8 Vantage Coupe 2012, Virage Convertible 2012, Virage Coupe 2012 |
| **Audi** | 14 | RS 4 Convertible 2008, A5 Coupe 2012, TTS Coupe 2012, R8 Coupe 2012, V8 Sedan 1994, 100 Sedan 1994, 100 Wagon 1994, TT Hatchback 2011, S6 Sedan 2011, S5 Convertible 2012, S5 Coupe 2012, S4 Sedan 2012, S4 Sedan 2007, TT RS Coupe 2012 |
| **Bentley** | 6 | Continental Supersports Conv. Convertible 2012, Arnage Sedan 2009, Mulsanne Sedan 2011, Continental GT Coupe 2012, Continental GT Coupe 2007, Continental Flying Spur Sedan 2007 |
| **BMW** | 13 | ActiveHybrid 5 Sedan 2012, 1 Series Convertible 2012, 1 Series Coupe 2012, 3 Series Sedan 2012, 3 Series Wagon 2012, 6 Series Convertible 2007, X5 SUV 2007, X6 SUV 2012, M3 Coupe 2012, M5 Sedan 2010, M6 Convertible 2010, X3 SUV 2012, Z4 Convertible 2012 |
| **Bugatti** | 2 | Veyron 16.4 Convertible 2009, Veyron 16.4 Coupe 2009 |
| **Buick** | 4 | Regal GS 2012, Rainier SUV 2007, Verano Sedan 2012, Enclave SUV 2012 |
| **Cadillac** | 3 | CTS-V Sedan 2012, SRX SUV 2012, Escalade EXT Crew Cab 2007 |
| **Chevrolet** | 22 | Silverado 1500 Hybrid Crew Cab 2012, Corvette Convertible 2012, Corvette ZR1 2012, Corvette Ron Fellows Edition Z06 2007, Traverse SUV 2012, Camaro Convertible 2012, HHR SS 2010, Impala Sedan 2007, Tahoe Hybrid SUV 2012, Sonic Sedan 2012, Express Cargo Van 2007, Avalanche Crew Cab 2012, Cobalt SS 2010, Malibu Hybrid Sedan 2010, TrailBlazer SS 2009, Silverado 2500HD Regular Cab 2012, Silverado 1500 Classic Extended Cab 2007, Express Van 2007, Monte Carlo Coupe 2007, Malibu Sedan 2007, Silverado 1500 Extended Cab 2012, Silverado 1500 Regular Cab 2012 |
| **Chrysler** | 6 | Aspen SUV 2009, Sebring Convertible 2010, Town and Country Minivan 2012, 300 SRT-8 2010, Crossfire Convertible 2008, PT Cruiser Convertible 2008 |
| **Daewoo** | 1 | Nubira Wagon 2002 |
| **Dodge** | 15 | Caliber Wagon 2012, Caliber Wagon 2007, Caravan Minivan 1997, Ram Pickup 3500 Crew Cab 2010, Ram Pickup 3500 Quad Cab 2009, Sprinter Cargo Van 2009, Journey SUV 2012, Dakota Crew Cab 2010, Dakota Club Cab 2007, Magnum Wagon 2008, Challenger SRT8 2011, Durango SUV 2012, Durango SUV 2007, Charger Sedan 2012, Charger SRT-8 2009 |
| **Eagle** | 1 | Talon Hatchback 1998 |
| **Ferrari** | 4 | FF Coupe 2012, California Convertible 2012, 458 Italia Convertible 2012, 458 Italia Coupe 2012 |
| **FIAT** | 2 | 500 Abarth 2012, 500 Convertible 2012 |
| **Fisker** | 1 | Karma Sedan 2012 |
| **Ford** | 12 | F-450 Super Duty Crew Cab 2012, Mustang Convertible 2007, Freestar Minivan 2007, Expedition EL SUV 2009, Edge SUV 2012, Ranger SuperCab 2011, GT Coupe 2006, F-150 Regular Cab 2012, F-150 Regular Cab 2007, Focus Sedan 2007, E-Series Wagon Van 2012, Fiesta Sedan 2012 |
| **Geo** | 1 | Metro Convertible 1993 |
| **GMC** | 5 | Terrain SUV 2012, Savana Van 2012, Yukon Hybrid SUV 2012, Acadia SUV 2012, Canyon Extended Cab 2012 |
| **Honda** | 4 | Odyssey Minivan 2012, Odyssey Minivan 2007, Accord Coupe 2012, Accord Sedan 2012 |
| **HUMMER** | 2 | H3T Crew Cab 2010, H2 SUT Crew Cab 2009 |
| **Hyundai** | 11 | Veloster Hatchback 2012, Santa Fe SUV 2012, Tucson SUV 2012, Veracruz SUV 2012, Sonata Hybrid Sedan 2012, Elantra Sedan 2007, Accent Sedan 2012, Genesis Sedan 2012, Sonata Sedan 2012, Elantra Touring Hatchback 2012, Azera Sedan 2012 |
| **Infiniti** | 2 | G Coupe IPL 2012, QX56 SUV 2011 |
| **Isuzu** | 1 | Ascender SUV 2008 |
| **Jaguar** | 1 | XK XKR 2012 |
| **Jeep** | 5 | Patriot SUV 2012, Wrangler SUV 2012, Liberty SUV 2012, Grand Cherokee SUV 2012, Compass SUV 2012 |
| **Lamborghini** | 4 | Reventon Coupe 2008, Aventador Coupe 2012, Gallardo LP 570-4 Superleggera 2012, Diablo Coupe 2001 |
| **Land Rover** | 2 | Range Rover SUV 2012, LR2 SUV 2012 |
| **Lincoln** | 1 | Town Car Sedan 2011 |
| **Maybach** | 1 | Landaulet Convertible 2012 |
| **Mazda** | 1 | Tribute SUV 2011 |
| **McLaren** | 1 | MP4-12C Coupe 2012 |
| **Mercedes-Benz** | 6 | 300-Class Convertible 1993, C-Class Sedan 2012, SL-Class Coupe 2009, E-Class Sedan 2012, S-Class Sedan 2012, Sprinter Van 2012 |
| **MINI** | 1 | Cooper Roadster Convertible 2012 |
| **Mitsubishi** | 1 | Lancer Sedan 2012 |
| **Nissan** | 4 | Leaf Hatchback 2012, NV Passenger Van 2012, Juke Hatchback 2012, 240SX Coupe 1998 |
| **Plymouth** | 1 | Neon Coupe 1999 |
| **Porsche** | 1 | Panamera Sedan 2012 |
| **Ram** | 1 | C/V Cargo Van Minivan 2012 |
| **Rolls-Royce** | 3 | Phantom Drophead Coupe Convertible 2012, Ghost Sedan 2012, Phantom Sedan 2012 |
| **Scion** | 1 | xD Hatchback 2012 |
| **smart** | 1 | fortwo Convertible 2012 |
| **Spyker** | 2 | C8 Convertible 2009, C8 Coupe 2009 |
| **Suzuki** | 4 | Aerio Sedan 2007, Kizashi Sedan 2012, SX4 Hatchback 2012, SX4 Sedan 2012 |
| **Tesla** | 1 | Model S Sedan 2012 |
| **Toyota** | 4 | Sequoia SUV 2012, Camry Sedan 2012, Corolla Sedan 2012, 4Runner SUV 2012 |
| **Volkswagen** | 3 | Golf Hatchback 2012, Golf Hatchback 1991, Beetle Hatchback 2012 |
| **Volvo** | 3 | C30 Hatchback 2012, 240 Sedan 1993, XC90 SUV 2007 |

</details>

<details>
<summary><strong>India + EV · complete model list</strong></summary>

All 246 categories from `trained_india/labels.json`, grouped by brand. The 234 Indian-market categories and 12 added EV categories use the model names recorded during training. Some labels use unusual word order or capitalization.

| Brand | Classes | Models and variants |
|---|---:|---|
| **Aston Martin** | 3 | Db 11, Rapide, Vantage |
| **Audi** | 15 | A3, A3 Cabriolet, A4, A5, A5 Cabriolet, A6, A8 L, Q3, Q5, Q7, Q8, R8, Rs5, Rs7, S5 |
| **Bajaj** | 1 | Qute (Re60) |
| **Bentley** | 4 | Bentayga, Continental Gt, Flying Spur, Mulsanne |
| **BMW** | 12 | 3-Series, 5-Series, 6-Series, 7-Series, M2 Competition, M4, M5, X1, X3, X4, X5, X7 |
| **Bugatti** | 1 | Chiron |
| **Datsun** | 2 | Go, Redi-Go |
| **DC** | 1 | Avanti |
| **Ferrari** | 6 | 458 Speciale, 458 Spider, 488 Gtb, 812 Superfast, Gtc4 Lusso, Portofino |
| **FIAT** | 8 | Abarth Avventura, Abarth Punto, Avventura, Linea, Linea Classic, Punto Evo, Punto Evo Pure, Urban Cross |
| **Force** | 1 | Gurkha |
| **Ford** | 6 | Aspire, Ecosport, Endeavour, Figo, Freestyle, Mustang |
| **Honda** | 8 | Accord Hybrid, Amaze, Brv, City, Civic, Cr-V, Jazz, Wr-V |
| **Hyundai** | 16 | Aura, Creta, Creta Electric, Elantra, Elite I20, Grand I10, Grand I10 Nios, Grand I10 Prime, I20 Active, Kona Electric, Santro, Tucson, Venue, Verna, Xcent, Xcent Prime |
| **ICML** | 1 | Extreme |
| **Isuzu** | 2 | Dmax V-Cross, Mu-X |
| **Jaguar** | 5 | F-Pace, F-Type, Xe, Xf, Xj |
| **Jeep** | 4 | Compass, Compass Trailhawk, Grand Cherokee, Wrangler |
| **Kia** | 3 | Carens Clavis EV, Carnival, Seltos |
| **Lamborghini** | 3 | Aventador, Huracan, Urus |
| **Land Rover** | 7 | Discovery, Discovery Sport, Rover Range, Rover Range Evoque, Rover Range Evoque Convertible, Rover Range Sport, Rover Range Velar |
| **Lexus** | 7 | Es, Lc 500H, Ls 500H, Lx 450D, Lx 570, Nx 300H, Rx 450H |
| **Mahindra** | 20 | Alturas G4, BE 6, Bolero, Bolero Power Plus, E Verito, E2O Plus, Kuv100 Nxt, Marazzo, Nuvosport, Scorpio, Thar, Tuv300, Tuv300 Plus, Verito, Verito Vibe, XEV 9S, XEV 9e, Xuv300, Xuv500, Xylo |
| **Maruti Suzuki** | 23 | Alto, Alto 800 Tour, Alto K10, Baleno, Baleno Rs, Celerio, Celerio Tour, Celerio X, Ciaz, Dzire, Dzire Tour, Eeco, Ertiga, Gypsy, Ignis, Omni, R Wagon, S-Cross, S-Presso, Swift, Vitara Brezza, Xl6, e Vitara |
| **Maserati** | 5 | Ghibli, Grancabrio, Granturismo, Levante, Quattroporte |
| **MG** | 4 | Comet EV, Windsor EV, Hector, Zs Ev |
| **Mini** | 6 | Clubman, Convertible, Cooper 3 Door, Cooper 5 Door, Countryman, John Cooper Works |
| **Mitsubishi** | 3 | Montero, Outlander, Pajero Sport |
| **Nissan** | 6 | Gtr, Kicks, Micra, Micra Active, Sunny, Terrano |
| **Porsche** | 6 | 718, 911, Cayenne, Cayenne Coupe, Macan, Panamera |
| **Premier** | 1 | Rio |
| **Renault** | 5 | Captur, Duster, Kwid, Lodgy, Triber |
| **Skoda** | 7 | Kodiaq, Kodiaq Scout, Monte Carlo, Octavia, Rapid, Superb, Superb Sportline |
| **Tata** | 18 | Altroz, Bolt, Curvv EV, Harrier, Harrier EV, Hexa, Nano Genx, Nexon, Nexon Ev, Punch EV, Safari Storme, Tiago, Tiago EV, Tiago Nrg, Tigor, Tigor Ev, Winger, Zest |
| **Toyota** | 12 | Camry, Corolla Altis, Etios Cross, Etios Liva, Fortuner, Glanza, Innova Crysta, Land Cruiser, Land Cruiser Prado, Platinum Etios, Prius, Yaris |
| **Volkswagen** | 5 | Ameo, Passat, Polo, Tiguan, Vento |
| **Volvo** | 9 | S60, S60 Cross Country, S90, V40, V40 Cross Country, V90 Cross Country, Xc40, Xc60, Xc90 |

</details>

## Roadmap

- Test **Both** mode on a mixed set of Stanford, Indian and unseen vehicle models to measure how often it picks the right dataset.
- Expand the EV test set with independently sourced street photos, including night scenes and partially blocked vehicles.

## Sources

- [CarWale MG Windsor EV gallery](https://www.carwale.com/mg-cars/windsor-ev/images/) · [India + EV sample](web/india-sample.jpg)
- [YOLOv8n ONNX](https://huggingface.co/salim4n/yolov8n-detect-onnx) · yolov8n-onnx-web/yolov8n.onnx
- [Stanford Cars ResNet-50](https://huggingface.co/anonauthors/stanford_cars-timm-resnet50) · pytorch_model.bin and config.json
- [Stanford Cars mirror](https://huggingface.co/datasets/iharabukhouski/stanford_cars) · sample.jpg is cars_train/00001.jpg. Annotations come from devkit/cars_train_annos.mat, devkit/cars_meta.mat and cars_test_annos_withlabels.mat.
- [India Car Market Images](https://github.com/AtharvaTaras/India-CarMarket-Images) · 234 model folders
- [EV photo manifest](ev_manifest.json) · CarWale gallery sources for 12 additional categories

## License and deployment

MotorScope's original source code is licensed under the [GNU Affero General Public License, version 3 only](LICENSE) (`AGPL-3.0-only`).

Before deploying a public demo with YOLOv8, review [Ultralytics' licensing terms](https://www.ultralytics.com/license). Check that the [source download](#dashboard-source-access) includes the complete corresponding source for the deployed version and verify access while signed out. Resolve any required files that remain private before launch.

Third-party models, datasets and photos retain their own terms. Check permissions for the [assets listed above](#sources) before hosting or redistributing them.
