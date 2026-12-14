

from pathlib import Path
from PIL import Image, ImageDraw
import random
import math

image_dir = Path("dataset/train/images")
label_dir = Path("dataset/train/labels")

samples = []

for label_file in label_dir.glob("*.txt"):
    lines = label_file.read_text().splitlines()

    if any(
        line.split()
        and int(float(line.split()[0])) == 1
        for line in lines
    ):
        for ext in [".jpg", ".jpeg", ".png"]:
            image_file = image_dir / (label_file.stem + ext)

            if image_file.exists():
                samples.append((image_file, label_file))
                break

random.seed(42)
samples = random.sample(samples, min(20, len(samples)))

cell_w, cell_h = 320, 220
cols = 4
rows = math.ceil(len(samples) / cols)

sheet = Image.new(
    "RGB",
    (cols * cell_w, rows * cell_h),
    "white"
)

draw = ImageDraw.Draw(sheet)

for i, (image_path, label_path) in enumerate(samples):

    img = Image.open(image_path).convert("RGB")
    original_w, original_h = img.size

    img.thumbnail((cell_w, cell_h - 25))
    display_w, display_h = img.size

    x = (i % cols) * cell_w
    y = (i // cols) * cell_h

    sheet.paste(img, (x, y))

    scale_x = display_w / original_w
    scale_y = display_h / original_h

    for line in label_path.read_text().splitlines():

        parts = line.split()

        if len(parts) < 7:
            continue

        class_id = int(parts[0])

        if class_id != 1:
            continue

        coords = list(map(float, parts[1:]))

        points = []

        for j in range(0, len(coords), 2):
            px = x + coords[j] * original_w * scale_x
            py = y + coords[j + 1] * original_h * scale_y
            points.append((px, py))

        draw.line(
            points + [points[0]],
            fill="red",
            width=3
        )

    draw.text(
        (x + 5, y + cell_h - 20),
        image_path.name[:40],
        fill="black"
    )

output = Path("artifacts/reflective_polygon_check.jpg")
output.parent.mkdir(parents=True, exist_ok=True)
sheet.save(output)

print("Reflective images sampled:", len(samples))
print("Saved:", output.resolve())
