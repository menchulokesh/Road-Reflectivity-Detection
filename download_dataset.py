
from roboflow import Roboflow
import os

API_KEY = "mzChgmZrPVxLqaHDXQMD"

try:
    print("Connecting to Roboflow...")

    rf = Roboflow(api_key=API_KEY)

    project = rf.workspace("lokesh-menchu").project(
        "road-sign-reflectivity-detection-pi66g"
    )

    version = project.version(1)

    print("Starting actual dataset download...")

    dataset = version.download(
        "yolov8",
        location=os.path.abspath("dataset"),
        overwrite=True
    )

    print("\nDownload completed!")
    print("Location:", dataset.location)

    # Verify dataset
    base = dataset.location

    folders = [
        "train/images",
        "train/labels",
        "valid/images",
        "valid/labels",
        "test/images",
        "test/labels"
    ]

    print("\nDATASET VERIFICATION")

    for folder in folders:
        path = os.path.join(base, folder)
        status = os.path.isdir(path)
        print(f"{folder}: {'FOUND' if status else 'MISSING'}")

    if all(os.path.isdir(os.path.join(base, f)) for f in folders):
        print("\nSUCCESS: Dataset is ready for YOLO!")
    else:
        print("\nWARNING: Some dataset folders are missing.")

except Exception as e:
    print("\nDOWNLOAD ERROR:", str(e))


