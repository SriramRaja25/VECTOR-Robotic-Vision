# VECTOR Build 01 — Computer Vision Pipeline (ENGR 501)

**Status:** Ready-to-run code package. **Obtain Dr. Ling Bai's feasibility approval before starting the assessed experiments.** The camera and package tests can be done as environment preparation.

This package **adds files to your existing VECTOR_Fresh_Start project**. It does not contain or require a replacement virtual environment. It is deliberately scoped to **single-object image classification**. It does **not** detect or locate multiple objects in a frame.

## Install into the existing workspace
1. Keep `VECTOR_Fresh_Start` open in VS Code and keep its existing `.venv` directory.
2. Extract `VECTOR_Build_01.zip` somewhere temporary (Windows Extract All).
3. Copy the **contents** of the extracted `VECTOR_Build_01` folder into your existing `VECTOR_Fresh_Start` folder, merging `vector`, `tools`, and `docs`. **Do not copy the outer folder itself as a nested folder.**
4. From the VS Code terminal, confirm the current directory contains both `vector` and `.venv`. Keep your existing `.gitignore`; merge the suggestions from `gitignore_VECTOR_example.txt` into it rather than overwriting.
5. Run:

```powershell
.\.venv\Scripts\python.exe tools\test_setup.py
```

If that reports missing packages, check you are using the `.venv` you previously verified as CUDA-enabled. Avoid reinstalling PyTorch unless necessary.

## 1. Capture practice images from the laptop webcam (after instructor approval)

The proposal currently uses four classes: `book`, `bottle`, `cup`, and `phone`. Capture **one clearly centered object per picture**. For example:

```powershell
.\.venv\Scripts\python.exe -m vector.capture --label bottle --session bottle_day1_desk
```

- Put a bottle inside the green square.
- Press `S` to save a picture. Change angle, lighting and distance before each picture.
- Press `Q` to quit.
- Repeat for each class and each session.
- Sessions should represent genuinely **different photo situations**, ideally different physical objects, backgrounds or days. Change the session name each time.
- You need **at least five sessions per class** for the session-level splitting tool. A reasonable exploratory target is 5–8 sessions and 15–30 saved photos per session per class. These numbers are *planning estimates*, not academic sufficiency guarantees.
- Never capture other people or private material in the camera frames without permission.

**Research caveat:** Many photos of one physical object are correlated and can make test performance misleading. For the final academic experiment, prefer a suitable public labeled dataset with a documented license and independent test scenes/objects. Camera photos are useful for an additional domain-shift test.

Expected folder layout:

```
data/raw/
  book/<session_name>/*.jpg
  bottle/<session_name>/*.jpg
  cup/<session_name>/*.jpg
  phone/<session_name>/*.jpg
```

## 2. Prepare split (after dataset and methodology are approved)

```powershell
.\.venv\Scripts\python.exe -m vector.split
```

Creates `data/split/train`, `data/split/val` and `data/split/test` organized by class. **Splits by collection session**, not random individual frames, reducing data leakage. Split decisions and counts go to `data/split/session_manifest.csv`.

## 3. Traditional baseline

```powershell
.\.venv\Scripts\python.exe -m vector.baseline
```

Uses HOG image descriptors with a linear SVM; reports **validation** metrics and saves a model in `experiments/hog_svm.joblib`.

## 4. Train a small CNN

```powershell
.\.venv\Scripts\python.exe -m vector.train --epochs 12 --batch-size 16
```

Uses PyTorch/CUDA when available. Selects and saves `experiments/best_cnn.pt` using **validation macro F1**; does not inspect the test set when selecting epochs.

## 5. Final test (do only once when models and evaluation protocol are frozen)

```powershell
.\.venv\Scripts\python.exe -m vector.evaluate --model baseline
.\.venv\Scripts\python.exe -m vector.evaluate --model cnn
```

Writes test metrics JSON and confusion-matrix PNG files under `experiments/`. **Do not tune models against test results**.

## 6. Inference latency (after training and final evaluation)

```powershell
.\.venv\Scripts\python.exe -m vector.latency
```

Writes `experiments/latency.json` with the median and 90th-percentile time for each model. This is a practical end-to-end timing including file reading/preprocessing. Note that the CNN may run on GPU while the baseline runs on CPU; disclose this difference rather than calling it a strictly hardware-controlled comparison.

## 7. Live webcam demo

```powershell
.\.venv\Scripts\python.exe -m vector.live
```

Place *one* object in the green box. Predictions are class scores and can be wrong; a low-score result is marked uncertain, but a high score does not prove correctness. The model only knows its four trained classes, and may wrongly label unknown objects.

## ENG 501 deliverables
- Compare baseline and CNN on the *same independent test set*.
- Save training curves, test confusion matrix, accuracy, macro F1, failure examples, and inference-latency measurement. The included latency measurement script is a **starting point**, not a complete hardware-controlled benchmark.
- 4–6 page double-column technical report, reproducible GitHub repository, and 3-minute video due December 13, 2026.
- Clearly separate prior ASTRA/SENTINEL code from new VECTOR contributions.
- Seek specific approval for the proposed dataset, four labels, webcam demonstration, CNN vs HOG-SVM comparison, and use of any existing code or AI assistance.

## Sources to cite in your report
- Official torchvision ImageFolder documentation: https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.ImageFolder.html
- COCO dataset: https://cocodataset.org (if you use it)
- PyTorch installation/documentation: https://pytorch.org/

No pretrained model weights, training data, or computed accuracy claims are included in this package.
