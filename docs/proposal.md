# Project approval discussion — VECTOR

**Course:** ENGR 501 — Deep and Reinforcement Learning for Engineers

**Proposed title:** VECTOR: Deep Learning-Based Visual Object Classification for Robotic Perception

**Student:** Sriram Raja, MEng Mechanical Engineering, UBC Okanagan

**Instructor:** Dr. Ling Bai

**Status:** Approval requested; not yet approved.

## 1. Real-world problem
A low-cost mobile robot needs to identify common objects from camera images. This project will examine whether a lightweight CNN can learn useful visual representations and how it compares with a conventional vision baseline. The course project is **single-object image classification**, not autonomous navigation, detection of multiple objects, or closed-loop motor control.

**Research question:** How does a lightweight CNN compare with a conventional HOG + SVM classifier in classification performance and inference latency on selected household objects?

## 2. Inputs / outputs
- Input: labeled object images (initial proposed classes: bottle, cup, book, phone).
- Output: one predicted class and a model score; optionally shown by existing SENTINEL UI.
- A confidence score is not a guarantee and calibration is not assumed.

## 3. Resources / dataset
Candidate dataset: Roboflow Universe, “Household items” — https://universe.roboflow.com/xyehtzs-workspace/household-items-gbicf

It is **an object detection dataset**, not directly a four-class classification dataset. We would extract object crops from labeled bounding boxes, check class availability and quality, and split at original-image level before cropping to prevent data leakage. If that approach is impractical, select an alternative image-classification dataset with the instructor.

- Workstation: HP Omen 16 (Windows), optionally Lenovo Ubuntu microtower for inference.
- Software: Python, PyTorch, OpenCV/Pillow, scikit-learn, matplotlib, Git.
- Optional physical platform: existing KUONGSHUN ESP32-CAM robot. A working rover is not required for graded results.

## 4. Methods / baselines
- Baseline: Histogram of Oriented Gradients + Support Vector Machine.
- Model A: small custom convolutional neural network trained in PyTorch.
- Optional model B: pretrained lightweight CNN with transfer learning, only if time permits.
- Keep training, validation and test data separate. Record random seeds, hyperparameters and compute environment.

## 5. Evaluation and evidence
- Primary metrics: classification accuracy, macro F1, per-class F1, confusion matrix.
- Efficiency: inference latency measured on identified hardware with batch size 1.
- Include learning curves, baseline comparison table, and examples of model errors.
- No success claim before running controlled experiments.

## 6. Plan
- Oct 29–Nov 4: approval, dataset review, computer environment
- Nov 5–12: split data, HOG+SVM baseline
- Nov 13–22: train CNN and evaluate; protect time for other course deadlines
- Nov 23–29: improve experiment and optionally integrate with SENTINEL
- Nov 30–Dec 6: technical report, reproducible repository, video draft
- Dec 7–13: final verification, video and Canvas submission

## Deliverables
- 4–6-page double-column academic report: Introduction, Related Work, Methods, Results, Conclusion, References.
- Reproducible GitHub repository with source code, trained weights or reproduction instructions, experiment results and README.
- Three-minute technical video.

## Approval questions for Dr. Bai
1. Is the narrow single-object classification problem appropriate for the graduate self-defined project?
2. Is HOG+SVM vs. custom CNN a sufficient baseline comparison, or should we include transfer learning?
3. Is deriving image crops from an annotated detection dataset acceptable for this project?
4. May previously developed SENTINEL/ASTRA code be reused solely as an interface if clearly disclosed and cited?
5. Does the detailed Canvas rubric require any additional experiments or deliverables?

**Do not begin assessed implementation until the instructor approves feasibility.**
