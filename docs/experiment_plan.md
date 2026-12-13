# Draft experimental protocol — subject to instructor approval

## Hypothesis
A CNN may achieve better macro F1 than HOG+SVM on the selected classification task, although this is **not assumed**. Results determine conclusions.

## Dataset audit
- Inspect source licensing, attribution obligations, labels, image quality and class counts.
- Current candidate is a *detection* dataset. If used, extract per-object crops from bounding boxes and maintain original-image IDs.
- **Split original images first**, then crop objects, so multiple crops from one source cannot leak across training and test splits.
- Check for duplicate or near-duplicate images, especially if the dataset contains video frames.
- Ensure the final test set remains untouched until models are selected.
- Provisional split target: 70% train / 15% validation / 15% test, stratified when possible and grouped by original image/source. Adjust if classes are too small.
- Check class imbalance and record counts by split; optionally cap class counts for practical training.

## Fair comparisons
- Match the same images and labels across HOG+SVM and CNN.
- HOG+SVM tuning: use training/validation data only.
- CNN: record architecture, optimizer, learning rate, batch size, epochs, image resolution, augmentation and seed.
- Optional pretrained CNN: disclose model and pretrained weights, with citation.

## Metrics and reproducibility
- Test accuracy, macro F1, per-class precision/recall/F1, confusion matrix.
- Batch-1 inference time (state hardware and repetitions), not just training speed.
- Training/validation learning curves, errors and failure examples.
- Explicit limitations: domain shift from public dataset images to ESP32 camera, single-object assumptions, likely poor performance on unseen classes.

## Integration constraints
- SENTINEL simply formats predictions; it is not the trained model.
- No autonomous movement in core evaluation.
- Optional camera demonstration must be labeled as such; reported model performance must come from a held-out dataset.
