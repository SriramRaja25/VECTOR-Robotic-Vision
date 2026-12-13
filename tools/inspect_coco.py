
import json
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path("data/external/household_items")
TARGETS = {"bottle", "cup", "book", "phone"}

print("=" * 55)
print("VECTOR - COCO DATASET INSPECTION")
print("=" * 55)

for split in ["train", "valid", "test"]:
    folder = ROOT / split
    files = list(folder.glob("*.json"))

    if not files:
        print(f"\n{split.upper()}: JSON file not found!")
        continue

    with open(files[0], "r", encoding="utf-8") as f:
        data = json.load(f)

    categories = {
        c["id"]: c["name"].lower().strip()
        for c in data["categories"]
    }

    images = {
        img["id"]: img["file_name"]
        for img in data["images"]
    }

    counts = Counter()
    selected_images = defaultdict(set)

    for annotation in data["annotations"]:
        name = categories.get(annotation["category_id"])

        if name in TARGETS:
            counts[name] += 1
            selected_images[name].add(annotation["image_id"])

    print(f"\n--- {split.upper()} ---")
    print(f"Total images: {len(images)}")
    print(f"Total annotations: {len(data['annotations'])}")

    missing_files = 0
    selected_ids = set().union(*selected_images.values())

    for image_id in selected_ids:
        filename = images.get(image_id)
        if filename and not (folder / filename).is_file():
            missing_files += 1

    for target in sorted(TARGETS):
        print(
            f"{target:10s}: "
            f"{counts[target]:5d} annotations, "
            f"{len(selected_images[target]):5d} images"
        )

    print(f"Missing selected image files: {missing_files}")
    print("Available categories:",
          ", ".join(sorted(set(categories.values()))))

print("\nInspection complete!")
