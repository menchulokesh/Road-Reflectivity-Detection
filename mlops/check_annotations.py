

from pathlib import Path
from collections import Counter
import math

LABEL_DIRS = [
    Path("dataset/train/labels"),
    Path("dataset/valid/labels"),
    Path("dataset/test/labels"),
]

for label_dir in LABEL_DIRS:

    counts = Counter()
    issues = []
    polygon_count = 0

    for file in label_dir.glob("*.txt"):

        for line_number, line in enumerate(
            file.read_text().splitlines(), start=1
        ):

            parts = line.split()

            if not parts:
                continue

            try:
                class_id = int(parts[0])
                coords = list(map(float, parts[1:]))
            except ValueError:
                issues.append(
                    f"{file.name}: invalid numeric values, line {line_number}"
                )
                continue

            if class_id not in (0, 1):
                issues.append(
                    f"{file.name}: invalid class ID {class_id}"
                )
                continue

            if len(coords) < 6 or len(coords) % 2 != 0:
                issues.append(
                    f"{file.name}: invalid polygon coordinate count"
                )
                continue

            if not all(math.isfinite(v) for v in coords):
                issues.append(
                    f"{file.name}: non-finite coordinate"
                )
                continue

            if not all(0 <= v <= 1 for v in coords):
                issues.append(
                    f"{file.name}: coordinate outside normalized range"
                )
                continue

            points = list(zip(coords[::2], coords[1::2]))

            if len(set(points)) < 3:
                issues.append(
                    f"{file.name}: fewer than three unique polygon points"
                )
                continue

            counts[class_id] += 1
            polygon_count += 1

    print(f"\n{label_dir.parent.name.upper()}")
    print("Non-reflective polygons:", counts[0])
    print("Reflective polygons:", counts[1])
    print("Total valid polygons:", polygon_count)
    print("Total flagged issues:", len(issues))

    for issue in issues[:15]:
        print("WARNING:", issue)

    if not issues:
        print("All polygon labels passed basic format checks.")
