
import mlflow
from mlflow.tracking import MlflowClient

# MLflow configuration
mlflow.set_tracking_uri("sqlite:///mlflow.db")

client = MlflowClient()

# Registered model details
MODEL_NAME = "Road-Reflectivity-YOLOv8"
MODEL_VERSION = "1"
ALIAS_NAME = "champion"

print("\nAssigning MLflow model alias...")

try:
    # Assign alias to Version 1
    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias=ALIAS_NAME,
        version=MODEL_VERSION
    )

    print("\n================================")
    print("ALIAS CREATED SUCCESSFULLY")
    print("================================")
    print("Model Name:", MODEL_NAME)
    print("Version:", MODEL_VERSION)
    print("Alias:", ALIAS_NAME)

    # Verify alias
    alias_info = client.get_model_version_by_alias(
        name=MODEL_NAME,
        alias=ALIAS_NAME
    )

    print("\nAlias verification successful!")
    print("Alias points to version:", alias_info.version)

except Exception as e:
    print("\nAlias creation failed!")
    print("Error:", e)
