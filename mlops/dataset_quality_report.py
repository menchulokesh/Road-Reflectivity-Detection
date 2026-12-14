
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"

SPLITS = ["train", "valid", "test"]
CLASS_NAMES = {
    0: "Non-reflective",
    1: "Reflective"
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

for split in SPLITS:
    image_dir = DATASET_DIR / split / "images"
    label_dir = DATASET_DIR / split / "labels"

    class_counts = Counter()
    image_counts = Counter()
    missing_labels = 0
    empty_labels = 0
    invalid_lines = 0
    total_images = 0

    if not image_dir.exists() or not label_dir.exists():
        print(f"\n{split.upper()}: Folders missing")
        continue

    images = [
        p for p in image_dir.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    total_images = len(images)

    for image in images:
        label_file = label_dir / f"{image.stem}.txt"

        if not label_file.exists():
            missing_labels += 1
            continue

        lines = label_file.read_text(
            encoding="utf-8"
        ).splitlines()

        if not any(line.strip() for line in lines):
            empty_labels += 1
            continue

        classes_in_image = set()

        for line in lines:
            parts = line.split()

            try:
                class_id = int(parts[0])

                if class_id not in CLASS_NAMES:
                    invalid_lines += 1
                    continue

                # YOLO segmentation: class + coordinate pairs
                if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
                    invalid_lines += 1
                    continue

                coords = [float(x) for x in parts[1:]]

                if not all(0 <= x <= 1 for x in coords):
                    invalid_lines += 1
                    continue

                class_counts[class_id] += 1
                classes_in_image.add(class_id)

            except (ValueError, IndexError):
                invalid_lines += 1

        for class_id in classes_in_image:
            image_counts[class_id] += 1

    print("\n" + "=" * 45)
    print(split.upper(), "DATASET REPORT")
    print("=" * 45)

    print("Total images:", total_images)
    print("Images with missing labels:", missing_labels)
    print("Empty label files:", empty_labels)
    print("Invalid annotation lines:", invalid_lines)

    print("\nOBJECT COUNTS")

    for class_id, name in CLASS_NAMES.items():
        print(
            f"{name}: {class_counts[class_id]} objects "
            f"in {image_counts[class_id]} images"
        )

    total_objects = sum(class_counts.values())

    if total_objects:
        print("\nCLASS PERCENTAGES")

        for class_id, name in CLASS_NAMES.items():
            percentage = (
                class_counts[class_id] / total_objects
            ) * 100

            print(f"{name}: {percentage:.2f}%")
