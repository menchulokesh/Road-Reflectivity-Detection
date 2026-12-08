
from pathlib import Path
import mlflow

# ======================================
# PROJECT CONFIGURATION
# ======================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATABASE_PATH = BASE_DIR / "mlflow.db"

EXPERIMENT_NAME = "Road-Reflectivity-Detection"

TRACKING_URI = f"sqlite:///{DATABASE_PATH.as_posix()}"


# ======================================
# CONFIGURE MLFLOW
# ======================================

def configure_mlflow():

    mlflow.set_tracking_uri(TRACKING_URI)

    mlflow.set_experiment(EXPERIMENT_NAME)

    print("MLflow tracking configured successfully.")

    print("Tracking URI:", TRACKING_URI)

    print("Experiment:", EXPERIMENT_NAME)


# ======================================
# LOG MODEL EVALUATION
# ======================================

def log_evaluation(
    run_name,
    parameters,
    metrics,
    artifacts=None
):

    configure_mlflow()

    with mlflow.start_run(run_name=run_name) as run:

        # Log model parameters
        mlflow.log_params(parameters)

        # Log evaluation metrics
        mlflow.log_metrics(metrics)

        # Log artifact files
        if artifacts:

            for artifact_path in artifacts:

                artifact = Path(artifact_path)

                if artifact.is_file():

                    mlflow.log_artifact(str(artifact))

                elif artifact.is_dir():

                    mlflow.log_artifacts(str(artifact))

                else:

                    print(
                        "Warning: Artifact not found:",
                        artifact
                    )

        run_id = run.info.run_id

        print("\nMLflow run logged successfully!")

        print("Run ID:", run_id)

        return run_id
