
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"

for split in ["train", "valid", "test"]:
    label_dir = DATASET_DIR / split / "labels"
    image_dir = DATASET_DIR / split / "images"

    print(f"\n{'=' * 40}")
    print(f"{split.upper()} EMPTY LABEL FILES")
    print("=" * 40)

    empty_files = []

    for label_file in sorted(label_dir.glob("*.txt")):
        if not label_file.read_text(encoding="utf-8").strip():
            image_file = next(
                (
                    image_dir / f"{label_file.stem}{ext}"
                    for ext in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
                    if (image_dir / f"{label_file.stem}{ext}").exists()
                ),
                None
            )
            empty_files.append(image_file.name if image_file else label_file.name)

    print("Empty files:", len(empty_files))

    for filename in empty_files:
        print(filename)
