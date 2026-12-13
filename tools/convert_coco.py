"""Convert selected COCO detection boxes into single-object classification crops.

Run from the VECTOR project root:
    .\.venv\Scripts\python.exe tools\convert_coco.py

This preserves the source dataset's train/valid/test splits. It does not train a model.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

TARGETS = {"bottle", "cup", "book", "phone"}
ALIASES = {"cell phone": "phone", "cellphone": "phone", "mobile phone": "phone"}
SPLITS = ("train", "valid", "test")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/external/household_items"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/classification"))
    parser.add_argument("--min-side", type=int, default=20, help="Minimum crop width and height in pixels")
    parser.add_argument("--padding", type=float, default=0.05, help="Fraction of box size added on each side")
    args = parser.parse_args()
    if not 0 <= args.padding <= 0.5:
        parser.error("--padding must be between 0 and 0.5")
    args.output.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, str | int]] = []
    print("VECTOR | COCO to classification image crops")
    print("Dataset:", args.source.resolve())
    print("Output: ", args.output.resolve())

    for split in SPLITS:
        split_dir = args.source / split
        annotations_path = split_dir / "_annotations.coco.json"
        if not annotations_path.is_file():
            matches = list(split_dir.glob("*.json"))
            if len(matches) != 1:
                raise FileNotFoundError(f"Expected one COCO JSON file in {split_dir}; found {len(matches)}")
            annotations_path = matches[0]
        data = json.loads(annotations_path.read_text(encoding="utf-8"))
        categories = {}
        for cat in data.get("categories", []):
            name = str(cat["name"]).strip().lower()
            categories[cat["id"]] = ALIASES.get(name, name)
        images = {img["id"]: img for img in data.get("images", [])}
        counts: Counter[str] = Counter()
        failures: Counter[str] = Counter()
        for item_no, ann in enumerate(data.get("annotations", [])):
            label = categories.get(ann.get("category_id"))
            if label not in TARGETS:
                continue
            img_info = images.get(ann.get("image_id"))
            bbox = ann.get("bbox", [])
            if img_info is None or len(bbox) != 4:
                failures["bad_annotation"] += 1
                continue
            image_path = split_dir / img_info["file_name"]
            if not image_path.is_file():
                failures["missing_image"] += 1
                continue
            try:
                with Image.open(image_path) as file_image:
                    img = ImageOps.exif_transpose(file_image).convert("RGB")
                    iw, ih = img.size
                    x, y, w, h = [float(v) for v in bbox]
                    if w <= 0 or h <= 0:
                        failures["invalid_box"] += 1
                        continue
                    left = max(0, int(x - args.padding * w))
                    top = max(0, int(y - args.padding * h))
                    right = min(iw, int(x + w + args.padding * w + 0.9999))
                    bottom = min(ih, int(y + h + args.padding * h + 0.9999))
                    if right - left < args.min_side or bottom - top < args.min_side:
                        failures["too_small"] += 1
                        continue
                    crop = img.crop((left, top, right, bottom))
                    dest_dir = args.output / split / label
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    annotation_id = ann.get("id", item_no)
                    dest_name = f"img{ann['image_id']}_ann{annotation_id}.jpg"
                    dest = dest_dir / dest_name
                    crop.save(dest, "JPEG", quality=92)
                    counts[label] += 1
                    all_rows.append({
                        "split": split,
                        "label": label,
                        "image_id": ann["image_id"],
                        "annotation_id": annotation_id,
                        "source_file": img_info["file_name"],
                        "output_file": str(dest.relative_to(args.output)),
                    })
            except (OSError, ValueError, UnidentifiedImageError) as exc:
                failures["image_error"] += 1
                if failures["image_error"] <= 3:
                    print("  Could not process:", image_path.name[:80], str(exc)[:100])
        print(f"\n{split.upper()}: {sum(counts.values())} crops")
        for name in sorted(TARGETS):
            print(f"  {name:8s} {counts[name]:5d}")
        if failures:
            print("  Skipped:", dict(failures))
    manifest = args.output / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "label", "image_id", "annotation_id", "source_file", "output_file"])
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nFinished. Saved {len(all_rows)} crops. Manifest: {manifest}")
    print("Review a sample of each class before training. Do NOT mix train, valid, and test.")


if __name__ == "__main__":
    main()
