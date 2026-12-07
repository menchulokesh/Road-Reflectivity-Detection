
from ultralytics import YOLO
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "best.pt"
DATA_PATH = BASE_DIR / "dataset" / "data.yaml"

# Verify files
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset YAML not found: {DATA_PATH}")

print("Loading YOLO model...")

model = YOLO(str(MODEL_PATH))

print("Model loaded successfully!")

# Evaluate on test dataset
print("\nStarting model evaluation...")

results = model.val(
    data=str(DATA_PATH),
    split="test",
    imgsz=640,
    batch=8,
    workers=0,
    device="cpu"
)

print("\n========== MODEL EVALUATION ==========")

print(f"Precision: {results.box.mp:.4f}")
print(f"Recall:    {results.box.mr:.4f}")
print(f"mAP50:     {results.box.map50:.4f}")
print(f"mAP50-95:  {results.box.map:.4f}")

print("\nEvaluation completed successfully!")
