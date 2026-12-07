
import io
import time
import base64
import os
from pathlib import Path

import mlflow
import numpy as np

from PIL import Image
from ultralytics import YOLO
from mlflow.tracking import MlflowClient

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import Response

from prometheus_client import (
    Counter,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST
)


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_NAME = "Road-Reflectivity-YOLOv8"
ALIAS_NAME = "champion"

TRACKING_URI =TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}"
)

MODEL_PATH = os.getenv("MODEL_PATH")



# ==================================================
# 2. PROMETHEUS METRICS
# ==================================================

PREDICTION_REQUESTS = Counter(
    "road_prediction_requests_total",
    "Total number of prediction requests"
)

PREDICTION_ERRORS = Counter(
    "road_prediction_errors_total",
    "Total number of prediction errors"
)

INFERENCE_TIME = Histogram(
    "road_inference_seconds",
    "YOLO model inference duration",
    buckets=(0.1, 0.25, 0.5, 1, 2, 5, 10)
)

DETECTED_OBJECTS = Counter(
    "road_detected_objects_total",
    "Total detected road objects",
    ["class_name"]
)


# ==================================================
# 3. FASTAPI APPLICATION
# ==================================================

app = FastAPI(
    title="Road Reflectivity Detection API",
    description="YOLOv8 Large object detection with MLflow",
    version="1.0.0"
)

model = None
model_version = None


# ==================================================
# 4. LOAD MODEL FROM MLFLOW
# ==================================================

@app.on_event("startup")
def load_yolo_model():

    global model, model_version

    if MODEL_PATH:

        print("Loading YOLO model from Docker path...")

        model_path = Path(MODEL_PATH)

        if not model_path.is_file():
            raise FileNotFoundError(
                f"YOLO model not found: {model_path}"
            )

        model_version = os.getenv(
            "MODEL_VERSION", "3"
        )

    else:

        print("Connecting to MLflow...")

        mlflow.set_tracking_uri(TRACKING_URI)

        client = MlflowClient()

        version_info = client.get_model_version_by_alias(
            name=MODEL_NAME,
            alias=ALIAS_NAME
        )

        model_version = str(version_info.version)

        print("Model version:", model_version)
        print("Downloading best.pt...")

        model_path = client.download_artifacts(
            run_id=version_info.run_id,
            path="weights/best.pt"
        )

        if not Path(model_path).is_file():
            raise FileNotFoundError(
                f"YOLO model not found: {model_path}"
            )

    model = YOLO(
        str(model_path),
        task="detect"
    )

    print("YOLO model loaded successfully!")


# ==================================================
# 5. HOME ENDPOINT
# ==================================================

@app.get("/")
def home():

    return {
        "project": "Road Reflectivity Detection",
        "message": "FastAPI application is running",
        "model": MODEL_NAME,
        "version": model_version
    }


# ==================================================
# 6. HEALTH CHECK
# ==================================================

@app.get("/health")
def health():

    if model is None:

        return {
            "status": "not_ready",
            "message": "YOLO model is not loaded"
        }

    return {
        "status": "healthy",
        "model": MODEL_NAME,
        "version": model_version,
        "alias": ALIAS_NAME
    }


# ==================================================
# 7. IMAGE PREDICTION
# ==================================================

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    confidence: float = Query(
        default=0.25,
        ge=0.0,
        le=1.0
    )
):

    PREDICTION_REQUESTS.inc()

    if model is None:

        PREDICTION_ERRORS.inc()

        raise HTTPException(
            status_code=503,
            detail="YOLO model is not loaded"
        )

    if file.content_type not in (
        "image/jpeg",
        "image/png"
    ):

        PREDICTION_ERRORS.inc()

        raise HTTPException(
            status_code=400,
            detail="Upload JPG or PNG images only"
        )

    try:

        # Read uploaded image
        image_bytes = await file.read()

        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        image_array = np.array(image)

        # Run YOLO prediction
        start_time = time.perf_counter()

        with INFERENCE_TIME.time():

            results = model.predict(
                source=image_array,
                conf=confidence,
                verbose=False
            )

        inference_duration = (
            time.perf_counter() - start_time
        )

        result = results[0]

        # Collect detection details
        detections = []

        if result.boxes is not None:

            for box in result.boxes:

                class_id = int(box.cls[0])

                class_name = result.names[class_id]

                score = float(box.conf[0])

                coordinates = [
                    round(float(value), 2)
                    for value in box.xyxy[0].tolist()
                ]

                detections.append({
                    "class_name": class_name,
                    "confidence": round(score, 4),
                    "bounding_box": coordinates
                })

                DETECTED_OBJECTS.labels(
                    class_name=class_name
                ).inc()

        # Generate annotated image
        annotated_array = (
            result.plot()[:, :, ::-1].copy()
        )

        annotated_image = Image.fromarray(
            annotated_array
        )

        image_buffer = io.BytesIO()

        annotated_image.save(
            image_buffer,
            format="PNG"
        )

        encoded_image = base64.b64encode(
            image_buffer.getvalue()
        ).decode("utf-8")

        return {
            "status": "success",
            "model": MODEL_NAME,
            "model_version": model_version,
            "inference_time_seconds": round(
                inference_duration, 4
            ),
            "total_objects": len(detections),
            "detections": detections,
            "annotated_image_base64": encoded_image
        }

    except HTTPException:
        raise

    except Exception as error:

        PREDICTION_ERRORS.inc()

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

    finally:

        await file.close()


# ==================================================
# 8. PROMETHEUS METRICS ENDPOINT
# ==================================================

@app.get("/metrics")
def metrics():

    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )
