
import os
import mlflow
from mlflow.tracking import MlflowClient

# -------------------------------
# CONFIGURATION
# -------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "best.pt")

EXPERIMENT_NAME = "Road Reflectivity"
REGISTERED_MODEL_NAME = "Road-Reflectivity-YOLOv8"

# Use the same tracking database as your MLflow UI
mlflow.set_tracking_uri("sqlite:///mlflow.db")

client = MlflowClient()

# -------------------------------
# CHECK MODEL
# -------------------------------

print("\nChecking model file...")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

print("Model found:", MODEL_PATH)

# -------------------------------
# GET OR CREATE EXPERIMENT
# -------------------------------

experiment = client.get_experiment_by_name(EXPERIMENT_NAME)

if experiment is None:
    experiment_id = client.create_experiment(EXPERIMENT_NAME)
else:
    experiment_id = experiment.experiment_id

# -------------------------------
# LOG YOLO CHECKPOINT
# -------------------------------

print("\nStarting MLflow logging...")

with mlflow.start_run(
    experiment_id=experiment_id,
    run_name="YOLOv8-Large-Model-Registration"
) as run:

    run_id = run.info.run_id

    mlflow.log_param("model", "YOLOv8 Large")
    mlflow.log_param("dataset", "Road Reflectivity")
    mlflow.log_param("classes", 2)
    mlflow.log_param("image_size", 640)
    mlflow.log_param("batch_size", 8)

    # Log the actual best.pt checkpoint
    mlflow.log_artifact(
        MODEL_PATH,
        artifact_path="weights"
    )

    print("Artifact logged successfully.")
    print("Run ID:", run_id)

# -------------------------------
# CREATE REGISTERED MODEL
# -------------------------------

print("\nChecking registered model...")

try:
    client.get_registered_model(REGISTERED_MODEL_NAME)
    print("Registered model already exists.")

except Exception:
    client.create_registered_model(REGISTERED_MODEL_NAME)
    print("Registered model created.")

# -------------------------------
# CREATE MODEL VERSION
# -------------------------------

print("\nCreating model version...")

artifact_uri = f"runs:/{run_id}/weights/best.pt"

model_version = client.create_model_version(
    name=REGISTERED_MODEL_NAME,
    source=artifact_uri,
    run_id=run_id
)

print("\n===================================")
print("MODEL REGISTRATION COMPLETED")
print("===================================")

print("Model Name:", REGISTERED_MODEL_NAME)
print("Model Version:", model_version.version)
print("Run ID:", run_id)
print("Model Path:", MODEL_PATH)
print("Artifact URI:", artifact_uri)

print("\nCheck your MLflow UI:")
print("http://127.0.0.1:5000")

