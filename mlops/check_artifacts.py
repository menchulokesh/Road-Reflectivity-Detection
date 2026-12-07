
import mlflow
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri("sqlite:///mlflow.db")

client = MlflowClient()

RUN_ID = "a156bd5d36374949aaad19a86ad838dc"

print("\nChecking MLflow run...")

run = client.get_run(RUN_ID)

print("Run ID:", run.info.run_id)
print("Artifact URI:", run.info.artifact_uri)

print("\nChecking logged artifacts...")

artifacts = client.list_artifacts(RUN_ID)

if not artifacts:
    print("No artifacts found in this run.")

for item in artifacts:
    print("Artifact:", item.path, "Directory:", item.is_dir)

    if item.is_dir:
        for child in client.list_artifacts(RUN_ID, item.path):
            print("  Child:", child.path)

print("\nArtifact check completed.")
