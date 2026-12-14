

from roboflow import Roboflow
import os
from pathlib import Path

# Read API key securely from environment
API_KEY = os.getenv("ROBOFLOW_API_KEY")
if not API_KEY:
    raise ValueError(
        "ROBOFLOW_API_KEY is missing. "
        "Set it in your environment before running this script."
    )

try:
    print("Connecting to Roboflow...")

    rf = Roboflow(api_key=API_KEY)

    project = rf.workspace("lokesh-menchu").project(
        "road-sign-reflectivity-detection-pi66g"
    )

    version = project.version(1)

    print("Starting dataset download...")

    dataset = version.download(
        "yolov8",
        location=os.path.abspath("dataset"),
        overwrite=True
    )

    print("\nDownload completed!")
    print("Location:", dataset.location)

    base = Path(dataset.location)

    folders = [
        "train/images",
        "train/labels",
        "valid/images",
        "valid/labels",
        "test/images",
        "test/labels"
    ]

    print("\nDATASET VERIFICATION")

    all_found = True

    for folder in folders:
        status = (base / folder).is_dir()
        print(f"{folder}: {'FOUND' if status else 'MISSING'}")

        if not status:
            all_found = False

    if all_found:
        print("\nSUCCESS: Dataset is ready for YOLO!")
    else:
        print("\nWARNING: Some dataset folders are missing.")

except Exception as e:
    print("\nDOWNLOAD ERROR:", str(e))
    raise
