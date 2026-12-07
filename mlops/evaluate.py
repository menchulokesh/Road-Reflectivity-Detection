
from pathlib import Path
import mlflow
from ultralytics import YOLO

# ======================================
# PROJECT CONFIGURATION
# ======================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best.pt"
DATA_PATH = BASE_DIR / "dataset" / "data.yaml"

ARTIFACT_PATH = BASE_DIR / "artifacts" / "evaluation"
DATABASE_PATH = BASE_DIR / "mlflow.db"

# ======================================
# CHECK FILES
# ======================================

print("Checking project files...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model missing: {MODEL_PATH}")

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset missing: {DATA_PATH}")

print("Model found:", MODEL_PATH)
print("Dataset found:", DATA_PATH)

# ======================================
# MLFLOW CONFIGURATION
# ======================================

tracking_uri = f"sqlite:///{DATABASE_PATH.as_posix()}"

mlflow.set_tracking_uri(tracking_uri)

mlflow.set_experiment("Road-Reflectivity-Detection")

# ======================================
# LOAD YOLO MODEL
# ======================================

print("\nLoading YOLOv8 Large model...")

model = YOLO(str(MODEL_PATH))

print("Model loaded successfully!")

# ======================================
# MODEL EVALUATION
# ======================================

ARTIFACT_PATH.mkdir(parents=True, exist_ok=True)

print("\nStarting TEST dataset evaluation...")

with mlflow.start_run(
    run_name="YOLOv8-Large-Test"
):

    results = model.val(
        data=str(DATA_PATH),
        split="test",
        imgsz=640,
        batch=8,
        workers=0,
        device="cpu",
        project=str(ARTIFACT_PATH),
        name="yolov8_large_test",
        exist_ok=True,
        plots=True
    )

    # ==================================
    # EXTRACT METRICS
    # ==================================

    precision = float(results.box.mp)
    recall = float(results.box.mr)
    map50 = float(results.box.map50)
    map5095 = float(results.box.map)

    # ==================================
    # LOG PARAMETERS
    # ==================================

    mlflow.log_params({
        "model": "YOLOv8 Large",
        "dataset": "Road Reflectivity",
        "classes": 2,
        "image_size": 640,
        "batch_size": 8,
        "evaluation_split": "test"
    })

    # ==================================
    # LOG METRICS
    # ==================================

    mlflow.log_metrics({
        "precision": precision,
        "recall": recall,
        "mAP50": map50,
        "mAP50_95": map5095
    })

    # ==================================
    # SAVE ARTIFACTS
    # ==================================

    mlflow.log_artifact(
        str(MODEL_PATH),
        artifact_path="model"
    )

    mlflow.log_artifact(
        str(DATA_PATH),
        artifact_path="configuration"
    )

    save_dir = Path(results.save_dir)

    if save_dir.exists():
        mlflow.log_artifacts(
            str(save_dir),
            artifact_path="evaluation_results"
        )

    # ==================================
    # DISPLAY RESULTS
    # ==================================

    print("\n====================================")
    print(" YOLOv8 LARGE TEST RESULTS")
    print("====================================")

    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"mAP50     : {map50:.4f}")
    print(f"mAP50-95  : {map5095:.4f}")

    print("\nMLflow metrics logged successfully!")

print("\nEvaluation completed!")
