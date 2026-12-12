import os
import shutil
from pathlib import Path

from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = Path(os.getenv("PIPELINE_PROJECT_DIR", str(BASE_DIR))).resolve()

MODEL_PATH = PROJECT_DIR / "models" / "best.pt"
DATA_PATH = PROJECT_DIR / "dataset" / "data.yaml"
CANDIDATE_PATH = PROJECT_DIR / "models" / "candidate.pt"
TRAIN_PROJECT = PROJECT_DIR / "artifacts" / "training"


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Base model not found: {MODEL_PATH}")
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {DATA_PATH}")

    print("\nTraining improved YOLO candidate...")
    print("Base model:", MODEL_PATH)
    print("Dataset:", DATA_PATH)

    model = YOLO(str(MODEL_PATH))

    TRAIN_PROJECT.mkdir(parents=True, exist_ok=True)

    model.train(
        data=str(DATA_PATH),
        epochs=20,
        patience=5,
        batch=8,
        imgsz=640,
        device="cpu",
        workers=0,
        project=str(TRAIN_PROJECT),
        name="candidate",
        exist_ok=True,
        seed=42,
        pretrained=True,
        plots=False,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=5.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
    )

    trained_weights = TRAIN_PROJECT / "candidate" / "weights" / "best.pt"
    if not trained_weights.is_file():
        raise FileNotFoundError(
            f"Training did not produce candidate weights: {trained_weights}"
        )

    shutil.copy2(trained_weights, CANDIDATE_PATH)
    print("\nCandidate model saved:", CANDIDATE_PATH)
    return CANDIDATE_PATH


if __name__ == "__main__":
    main()
