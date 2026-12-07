
import os
import mlflow
from mlflow.tracking import MlflowClient

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best.pt")

# MLflow settings
mlflow.set_tracking_uri("sqlite:///mlflow.db")
client = MlflowClient()

MODEL_NAME = "Road-Reflectivity-YOLOv8"
ALIAS_NAME = "champion"

# 1. Check local model
print("\nChecking local YOLO model...")

if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

print("Found:", MODEL_PATH)

# 2. Find experiment
experiment_name = "Road Reflectivity"
experiment = client.get_experiment_by_name(experiment_name)

if experiment is None:
    experiment_id = client.create_experiment(experiment_name)
else:
    experiment_id = experiment.experiment_id

# 3. Log the model in a fresh MLflow run
print("\nUploading best.pt to MLflow...")

with mlflow.start_run(
    experiment_id=experiment_id,
    run_name="YOLOv8-Large-Fixed-Artifact"
) as run:

    run_id = run.info.run_id

    mlflow.log_param("model", "YOLOv8 Large")
    mlflow.log_param("task", "detect")
    mlflow.log_param("classes", 2)

    mlflow.log_artifact(
        MODEL_PATH,
        artifact_path="weights"
    )

# 4. Verify artifact exists
print("\nVerifying uploaded artifact...")

artifacts = client.list_artifacts(run_id, "weights")

for artifact in artifacts:
    print("Found artifact:", artifact.path)

if not any(a.path == "weights/best.pt" for a in artifacts):
    raise RuntimeError(
        "best.pt was not found in MLflow after uploading. "
        "Check the MLflow tracking URI and artifact storage."
    )

print("Artifact verification successful!")

# 5. Create a new registered model version
print("\nCreating a new model version...")

model_uri = f"runs:/{run_id}/weights/best.pt"

version = client.create_model_version(
    name=MODEL_NAME,
    source=model_uri,
    run_id=run_id
)

# 6. Move champion alias to the new version
client.set_registered_model_alias(
    name=MODEL_NAME,
    alias=ALIAS_NAME,
    version=version.version
)

print("\n====================================")
print("MODEL REGISTRATION FIXED")
print("====================================")
print("Model:", MODEL_NAME)
print("New version:", version.version)
print("Alias:", ALIAS_NAME)
print("Run ID:", run_id)
print("Source:", model_uri)
