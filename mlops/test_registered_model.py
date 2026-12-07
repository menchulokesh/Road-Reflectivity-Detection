
import os
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient
from ultralytics import YOLO

# =====================================
# 1. CONNECT TO MLFLOW
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

mlflow.set_tracking_uri(
    f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}"
)

client = MlflowClient()

MODEL_NAME = "Road-Reflectivity-YOLOv8"
ALIAS_NAME = "champion"

print("\nFinding registered model...")

version_info = client.get_model_version_by_alias(
    name=MODEL_NAME,
    alias=ALIAS_NAME
)

print("Model version:", version_info.version)
print("Run ID:", version_info.run_id)

# =====================================
# 2. DOWNLOAD MODEL
# =====================================

print("\nDownloading YOLO model...")

model_path = client.download_artifacts(
    run_id=version_info.run_id,
    path="weights/best.pt"
)

if not os.path.isfile(model_path):
    raise FileNotFoundError("Downloaded best.pt not found")

print("Model downloaded successfully!")

# =====================================
# 3. LOAD YOLO MODEL
# =====================================

print("\nLoading YOLO model...")

model = YOLO(model_path, task="detect")

print("YOLO model loaded successfully!")

# =====================================
# 4. FIND SECOND TEST IMAGE
# =====================================

TEST_IMAGES_DIR = BASE_DIR / "dataset" / "test" / "images"

image_extensions = {".jpg", ".jpeg", ".png"}

test_images = sorted([
    p for p in TEST_IMAGES_DIR.iterdir()
    if p.is_file() and p.suffix.lower() in image_extensions
])

if len(test_images) < 2:
    raise FileNotFoundError("At least two test images are required.")

IMAGE_PATH = str(test_images[1])

print("\nSelected second image:", IMAGE_PATH)

# =====================================
# 5. RUN PREDICTION
# =====================================

print("\nRunning prediction...")

results = model.predict(
    source=IMAGE_PATH,
    conf=0.25,
    save=True,
    project=str(BASE_DIR / "runs" / "detect"),
    name="predict",
    exist_ok=False
)

print("\n====================================")
print("SECOND IMAGE PREDICTION SUCCESSFUL")
print("====================================")

print("Model:", MODEL_NAME)
print("Version:", version_info.version)
print("Alias:", ALIAS_NAME)
print("Image:", IMAGE_PATH)
print("Results saved in:", results[0].save_dir)
