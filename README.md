# MotorScope

Double-click **Run MotorScope.bat** or run `python app.py` and visit [MotorScope](http://127.0.0.1:8000). The FastAPI dashboard runs on CPU. Select a vehicle box to see matches and processing views. India + EV predicts make and model. Stanford Cars includes the model year. The sliders filter detections and flag uncertain predictions. Use Ctrl+C in the terminal to stop.

## Choosing a dataset

YOLOv8 locates vehicles. The selected classifier predicts a label for each detected crop. Select **Hybrid** to use both visual features and ResNet-18 features.

| Dataset | Class entries | Output | Hybrid top-1 | Hybrid top-5 |
|---|---:|---|---:|---:|
| [Stanford Cars](#stanford-cars) | 196 | Make, model, body style where available and model year | 88.60% | 97.43% |
| [India + EV](#india--ev) | 246 | Make and model | 73.70% | 90.17% |
| **Both datasets** | 442 | Both predictions and a combined top five | Unevaluated | Unevaluated |

The figures cover 8,041 annotated Stanford crops and 905 detected India + EV test crops. The two datasets overlap, so 442 counts class entries across both models. In **Both datasets**, the dashboard ranks scores from independently trained classifiers. The higher score can favor the wrong dataset. Check both suggestions, especially for vehicles outside the lists below.

## Cars to try in a demo

Use a clear exterior photo. For Stanford Cars, match the listed model year and body style. These examples are supported labels, and individual results depend on the photo.

| Dataset | Suggested vehicles |
|---|---|
| **India + EV** | MG Windsor EV, Mahindra Thar, Toyota Fortuner, Maruti Suzuki Swift, Tata Nexon, Mahindra BE 6, Hyundai Creta, Lamborghini Urus, Bugatti Chiron |
| **Stanford Cars** | BMW M3 Coupe 2012, Audi TTS Coupe 2012, Ferrari 458 Italia Coupe 2012, Lamborghini Aventador Coupe 2012, Tesla Model S Sedan 2012, Rolls-Royce Ghost Sedan 2012 |

## Electric vehicles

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

The Hybrid model scored **97.22% top-1** on the 36 test crops from the 12 added EV categories. This small subset includes similar gallery photos. See the [India + EV evaluation report](trained_india/report.json) for the breakdown.

## Stanford Cars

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

## India + EV

All 246 categories from [labels.json](trained_india/labels.json), grouped by brand. The 234 Indian-market categories and 12 added EV categories use the model names recorded during training. Some labels use unusual word order or capitalization.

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

## Train on Colab

1. Open [Colab](https://colab.research.google.com/), upload MotorScope.ipynb and select a GPU runtime.
2. Run the cells in order. Choose colab_bundle.zip when prompted. The notebook fetches the [Stanford Cars images](https://huggingface.co/datasets/iharabukhouski/stanford_cars) and checks both splits. If interrupted, rerun the download cell in the same runtime to reuse completed files.
3. Extract motorscope_results.zip into this project. Check that trained/resnet18.pt, trained/heads.npz and trained/report.json are directly inside trained. Refresh the app. The trained bundle activates all three classifiers.
4. To rebuild the input archive after editing, run `Compress-Archive -Path train.py,vision.py,config.json,yolov8n.onnx,*.mat -DestinationPath colab_bundle.zip -Force`.

## Evaluation

The Stanford Cars classifier comparison uses annotated crops, with 15% of the training split held out for temperature scaling. The 50% confidence cutoff is a starting point. Stanford Cars predictions cover 196 categories and can be wrong for unseen models. The classical SVM uses HSV, LBP, gradient histograms and geometry. The hybrid SVM adds 512 ResNet-18 features. Ablation masks each feature group at inference. Robustness tests use every tenth test crop. FP16 inference measurements require CUDA.

Detector evaluation treats the single annotated target as ground truth. Other visible vehicles can count as false positives. AP uses a 0.05 detection floor. Localized top-1 requires a detection score of at least 0.5, minimum side 32 px, IoU at least 0.5 and correct hybrid prediction on the highest-overlap retained box. The failure report identifies the failing stage. Review the photos before assigning visual causes.

## Sources

- [YOLOv8n ONNX](https://huggingface.co/salim4n/yolov8n-detect-onnx) · yolov8n-onnx-web/yolov8n.onnx
- [Stanford Cars ResNet-50](https://huggingface.co/anonauthors/stanford_cars-timm-resnet50) · pytorch_model.bin and config.json
- [Stanford Cars mirror](https://huggingface.co/datasets/iharabukhouski/stanford_cars) · sample.jpg is cars_train/00001.jpg. Annotations come from devkit/cars_train_annos.mat, devkit/cars_meta.mat and cars_test_annos_withlabels.mat.

For another machine install requirements.txt in a clean Python environment and copy the model files, sample, config and annotations. The .deps directory is specific to the local Python installation.
