# VECTOR — Robotic Vision

**Visual Engineering and Computational Technology for Object Recognition**

A computer vision comparison project developed by **Sriram Raja** for **ENGR 501 at the University of British Columbia, Okanagan**. VECTOR compares a traditional **Histogram of Oriented Gradients + linear Support Vector Machine (HOG-SVM)** classifier with a lightweight **Convolutional Neural Network (CNN)** for recognizing books, bottles, cups, and phones.

> **Status:** Both models have been trained and evaluated on held-out object crops. Webcam acquisition was verified separately. Reliable live webcam classification, robustness under changed lighting, and ESP32 rover integration are **not established by the reported experiments**.

## Experimental results

| Metric | HOG-SVM | CNN |
|---|---:|---:|
| Test accuracy (319 crops) | **64.26%** | 62.07% |
| Test macro F1 | **0.5429** | 0.4661 |
| Book F1 | **0.64** | 0.51 |
| Bottle F1 | 0.68 | **0.71** |
| Cup F1 | **0.68** | 0.65 |
| Phone F1 | **0.17** | 0.00 |
| Median end-to-end latency (100 crops) | **2.3883 ms** | 14.8202 ms |
| 90th-percentile latency | **3.0098 ms** | 17.1264 ms |
| Serialized model size | 454,914 bytes | 116,757 bytes |
| Benchmark hardware | CPU | CUDA GPU |

In this experiment HOG-SVM had higher test accuracy and macro F1; the CNN checkpoint was smaller on disk. The CNN correctly classified none of the 18 phone test crops. **Latency includes disk reading, preprocessing, and prediction, and the methods used different inference hardware. It is not a controlled same-device speed comparison.**

## Dataset

Source: [Household Items Computer Vision Dataset, version 2 — Roboflow Universe](https://universe.roboflow.com/xyehtzs-workspace/household-items-gbicf). Check the source's license and attribution before redistributing any dataset content.

The original COCO detection annotations were converted into individual labeled image crops. The converter adds 5% padding around bounding boxes and skips crops with a side shorter than 20 pixels. Original train/valid/test assignments were preserved. Dataset files are excluded from Git.

| Class | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Book | 1,003 | 270 | 72 | 1,345 |
| Bottle | 1,692 | 422 | 116 | 2,230 |
| Cup | 2,162 | 730 | 113 | 3,005 |
| Phone | 388 | 94 | 18 | 500 |
| **Total** | **5,245** | **1,516** | **319** | **7,080** |

Repeated or near-duplicate source images across splits have not been independently audited.

## Implementation

**HOG-SVM:** Grayscale 128 × 128 input; OpenCV HOG descriptor (128 × 128 window, 16 × 16 blocks, 8 × 8 stride, 8 × 8 cells, nine orientation bins, 8,100-dimensional feature vector); `StandardScaler` followed by `LinearSVC(C=1.0, random_state=42, max_iter=10000)`. Training emitted a convergence warning.

**CNN:** 128 × 128 RGB input; three 3 × 3 convolutional layers with 16, 32, and 64 output channels, ReLU activations and max pooling, followed by adaptive average pooling and 64→64→4 dense layers with dropout 0.2. The model has **28,004 trainable parameters**. Training used Adam (learning rate 0.001), unweighted cross-entropy, batch size 32, 10 epochs, and seed 42. Brightness/contrast jitter (0.15) and random rotation (up to 8°) were applied only during training. The checkpoint was selected by validation macro F1 (epoch 8).

## Project structure

```text
vector/                       Model, training, evaluation, latency, webcam modules
tools/                        COCO conversion, inspection, environment checks
experiments/baseline/         HOG-SVM model, metrics and confusion matrix
experiments/cnn/              CNN checkpoint, history, metrics and confusion matrix
experiments/efficiency/       Latency measurements
reports/                      Report materials and figures, where present
docs/                         Project notes and documentation
requirements-base.txt         Core dependencies
requirements-lock.txt         Development environment snapshot
README.md                     This document
```

## Reproducing the experiments (Windows PowerShell)

Use **Python 3.12** from the project root. Install PyTorch and Torchvision with an appropriate CPU or CUDA build following the [official PyTorch instructions](https://pytorch.org/get-started/locally/). The training scripts use CUDA if available, otherwise CPU.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-base.txt
# Install torch and torchvision for your platform using the official PyTorch selector.
.\.venv\Scripts\Activate.ps1
```

**OpenCV:** `cv2.HOGDescriptor` must be available. The project was tested with OpenCV **4.12.0.88**. Verify with `python -c "import cv2; print(cv2.__version__, hasattr(cv2, 'HOGDescriptor'))"`.

1. Download and extract the Roboflow COCO dataset to `data/external/household_items/` with its `train/`, `valid/`, and `test/` subdirectories.
2. Inspect and convert the annotations:

```powershell
python tools/inspect_coco.py
python tools/convert_coco.py
```

3. The converter writes `valid/`, but the current training scripts expect `val/`. Rename only the **processed** validation directory:

```powershell
Rename-Item .\data\processed\classification\valid -NewName val
```

4. Train the baseline and CNN:

```powershell
python -m vector.baseline --data data/processed/classification --out experiments/baseline
python -m vector.train --data data/processed/classification --out experiments/cnn --epochs 10 --batch-size 32 --lr 0.001 --seed 42
```

5. Evaluate both models on the common held-out test split. For `evaluate.py`, **`--out` must point to the folder containing the corresponding trained model**:

```powershell
python -m vector.evaluate --model baseline --data data/processed/classification --out experiments/baseline
python -m vector.evaluate --model cnn --data data/processed/classification --out experiments/cnn
```

6. Benchmark end-to-end latency (different hardware was used in the reported results):

```powershell
python -m vector.latency --data data/processed/classification --out experiments/efficiency --max-images 100
```

The scripts save trained models, test metrics as JSON, confusion matrix PNG files, training history, and latency results. Make model choices using validation data **before** evaluating on the held-out test set.

### Optional webcam interface

A centered-object webcam interface exists, but its real-world classification performance has not been validated. If you choose to test it, supply the actual checkpoint path (the script's default path points elsewhere):

```powershell
python -m vector.live --checkpoint experiments/cnn/best_cnn.pt
```

The program classifies a centered image crop; it does **not** localize multiple objects in an entire scene. Displayed softmax scores are not calibrated probabilities of correctness.

## Limitations and future work

- Strong class imbalance, particularly phones (388 training crops; only 18 test crops); no class-weighted training was used.
- The SVM optimizer emitted a convergence warning.
- Preserved source dataset splits were not independently audited for near-duplicates.
- Cropped-object classification is not full-scene detection, robotic navigation, or object manipulation.
- The latency experiment used CPU for HOG-SVM and CUDA for CNN and included file I/O and preprocessing.
- Systematic real-world lighting, viewing-angle, and background robustness tests remain future work.

Next steps include better class balance, a controlled CPU-only performance comparison, robustness experiments, and possible future ESP32 rover integration.

## References and acknowledgment

- N. Dalal and B. Triggs, *Histograms of Oriented Gradients for Human Detection*, CVPR, 2005.
- C. Cortes and V. Vapnik, *Support-Vector Networks*, Machine Learning, 1995.
- Y. LeCun et al., *Gradient-Based Learning Applied to Document Recognition*, Proceedings of the IEEE, 1998.
- Roboflow Universe, *Household Items Computer Vision Dataset*, version 2 (linked above).

**Author:** Sriram Raja · MEng Mechanical Engineering · University of British Columbia, Okanagan.
