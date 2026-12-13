# VECTOR — Fresh Windows Setup | November 2026

**Read first:** [`docs/windows_clean_install.md`](docs/windows_clean_install.md).

# VECTOR — ENGR 501 Project Starter

**Provisional title:** VECTOR: Deep Learning-Based Visual Object Classification for Robotic Perception

**Status:** Proposal and environment preparation only. Instructor feasibility approval is required before implementation begins.

**Project objective:** Compare a lightweight convolutional neural network (CNN) with a conventional HOG + SVM baseline on a held-out image-classification task, then optionally expose predictions through the existing SENTINEL assistant.

**Initially proposed object classes:** bottle, cup, book, phone (subject to instructor approval and dataset audit).

## Course priorities
1. Real-world application: perception for a low-cost mobile robot.
2. Distinct model development, training and evaluation.
3. Reproducible baselines and comparisons.
4. 4–6-page double-column technical paper, documented GitHub repository, and three-minute presentation video.
5. Submit all deliverables through Canvas by **2026-12-13**.

## Workstation choice
- **HP Omen / Windows:** Preferred training workstation if its storage is healthy.
- **Lenovo microtower / Ubuntu:** Optional CPU inference and later rover connection. It is not needed for the graded baseline.
- **ESP32-CAM rover:** Optional after the core academic model works; no batteries required for initial software development.

## Windows environment check (PowerShell)
Open the folder in VS Code and run:

```powershell
py -0p
python --version
git --version
nvidia-smi
python tools/environment_check.py
```

If Python 3.12 is available, prepare an isolated environment without activating scripts:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe tools/environment_check.py
```

To install non-PyTorch exploration libraries **after verifying the laptop's storage**:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-base.txt
```

Choose PyTorch CPU or NVIDIA CUDA package using the **official selector**: https://pytorch.org/get-started/locally/ . Do not guess a CUDA version.

## Linux environment check (Ubuntu / Lenovo)
```bash
python3 --version
free -h
df -h /
python3 tools/environment_check.py
```

For a Linux virtual environment (when Python's `venv` module is available):
```bash
python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python tools/environment_check.py
```

## Repository organization
- `docs/`: proposal, experimental protocol, and schedule
- `tools/`: no-dependency environment diagnostics
- `data/`: dataset notes; don't commit downloaded data without checking rights
- `vector/`: model and evaluation code added **after approval**
- `sentinel/`: thin interface added **after model evaluation**
- `experiments/`: generated measurements and figures
- `reports/`: academic report and video outline

## First milestone
1. Run environment diagnostics.
2. Read `docs/proposal.md` and `docs/experiment_plan.md`.
3. Book Dr. Bai's approval meeting and review the detailed Canvas rubric.
4. After approval, implement dataset audit and a baseline before training the CNN.

**Academic integrity:** Clearly separate previously developed ASTRA/SENTINEL components from newly developed VECTOR work. Cite datasets, code, pretrained weights, and appropriate AI assistance as required by the course.
