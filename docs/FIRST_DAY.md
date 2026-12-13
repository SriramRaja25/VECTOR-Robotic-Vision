# Start here

## The first 20 minutes
1. Copy code package into the existing VECTOR_Fresh_Start workspace (do not copy .venv).
2. In VS Code open the **inner** VECTOR_Fresh_Start folder.
3. In the terminal run `.\\.venv\\Scripts\\python.exe tools\\test_setup.py`.
4. Read `README_VECTOR_BUILD01.md` and verify the intended four labels match your proposal.
5. Ask Dr. Bai to approve the experiment before training. Capture a webcam-only *hardware check* without storing data if approval is pending.

## Questions to settle with Dr. Bai
- Is four-class **classification** sufficient vs. full object detection?
- May I train on a small *curated* licensed public dataset, supplementing with independent webcam test images?
- Is HOG+SVM a suitable baseline and CNN suitable as the main trained model?
- Is an optional SENTINEL text interface acceptable, clearly separated from assessed work?

## Main danger: data leakage
Do not split consecutive frames randomly into train and test. Keep images from the same capture session together. Better still, reserve *entirely different objects/scenes* for test data. Keep test labels unseen during model selection.

## If you have not received instructor approval
Environment setup, reading papers, proposal edits, and dataset *research* are appropriate preparation. Hold off on running training and assessed experiments until your instructor approves the final scope.
