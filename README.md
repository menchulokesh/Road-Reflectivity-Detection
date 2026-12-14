# Road Reflectivity Detection using YOLOv8

## Architecture

```mermaid
flowchart TD
    A["Road Image Dataset<br/>Day and Night Images"] --> B["Dataset Validation<br/>Annotation and Quality Checks"]
    B --> C["YOLOv8 Model Training"]
    C --> D["Model Evaluation<br/>Precision, Recall, mAP50, mAP50-95"]
    D --> E["MLflow Experiment Tracking"]
    E --> F{"Model Quality Gates"}

    F -->|Passed| G["MLflow Model Registry<br/>Champion Model"]
    F -->|Failed| H["Reject Candidate<br/>Keep Existing Champion"]

    G --> I["FastAPI Prediction Service"]
    I --> J["Streamlit Web Application"]

    I --> K["Prometheus Metrics"]
    K --> L["Grafana Monitoring"]

    M["Docker Compose"] --> I
    M --> J
    M --> K
    M --> L

    N["GitHub Actions CI/CD"] --> O["Python Validation"]
    O --> P["Docker Image Build"]
```



## Project Overview



This project uses deep learning and computer vision to detect road reflectivity using YOLOv8.



The model identifies two classes:



- **Reflective:** Road objects or surfaces identified as reflective.

- **Non-reflective:** Road objects or surfaces identified as non-reflective.



The project includes model evaluation, MLflow experiment tracking, model registry integration, a FastAPI prediction service, a Streamlit interface, Docker containerization, and monitoring using Prometheus and Grafana.



## Technologies Used



- Python

- YOLOv8 (Ultralytics)

- Roboflow

- MLflow

- FastAPI

- Streamlit

- Docker and Docker Compose

- Prometheus

- Grafana

- GitHub Actions



## Project Structure



```text

Road-Reflectivity-Detection/
|-- api/
|-- mlops/
|-- monitoring/
|-- models/
|-- dataset/
|-- .github/workflows/
|-- Dockerfile
|-- docker-compose.yml
|-- download_dataset.py
|-- requirements.txt
|-- streamlit_app.py
|-- test_model.py
```



## Requirements



- Python 3.11

- Docker Desktop

- Git

- A Roboflow account for dataset access



## Installation



Clone the repository:



```bash

git clone https://github.com/menchulokesh/Road-Reflectivity-Detection.git

cd Road-Reflectivity-Detection

```



Create and activate a virtual environment:



```bash

python -m venv venv

```



Windows PowerShell:



```powershell

.\venv\Scripts\Activate.ps1

```



Install dependencies:



```bash

pip install -r requirements.txt

```



## Dataset Setup



The dataset is hosted on Roboflow and is not included in this repository.



Set your Roboflow API key in PowerShell:



```powershell

$env:ROBOFLOW_API_KEY = "YOUR_ROBOFLOW_API_KEY"

```



Download the dataset:



```bash

python download_dataset.py

```



Keep your API key private. Never commit it to GitHub.



## Model Setup



The trained model weights are distributed separately from the source repository.



Download `best.pt` from the project's GitHub Releases and place it inside:



```text

models/best.pt

```



The Docker application expects this exact filename.



## Run the Application with Docker



Build and start the services:



```bash

docker compose up --build -d

```



Access the applications:



- **Streamlit interface:** http://localhost:8501

- **FastAPI:** http://localhost:8000

- **API documentation:** http://localhost:8000/docs

- **Health check:** http://localhost:8000/health

- **Prometheus metrics endpoint:** http://localhost:8000/metrics



Stop the containers:



```bash

docker compose down

```



## MLOps Pipeline



The MLOps components support:



- YOLO model training and evaluation.

- MLflow experiment tracking.

- Model registration and version management.

- Candidate model evaluation against configured quality thresholds.

- Protection of the existing champion model when a candidate fails evaluation.



The automated GitHub Actions workflow validates Python syntax and builds the Docker image. It does not automatically train, promote, or deploy a model.



## Monitoring



The project includes Prometheus metrics and Grafana monitoring for API activity, prediction requests, errors, inference duration, and detected objects.



Monitoring services require their respective configurations and setup.



## Model Evaluation



The current champion model is registered in MLflow as version 3.



Its evaluation passed four of the six configured quality gates. The reflective-class recall and reflective-class mAP50 gates remain below their configured thresholds.



These limitations are documented rather than represented as successful results.



## Important Notes



- Dataset files and model weights are not included in the Git repository.

- Roboflow access is required to download the dataset.

- A separate model download is required before starting Docker.

- GitHub Actions performs code validation and Docker image building, not public deployment.

- Running the project locally requires the installation and setup described above.



## Author



Road Reflectivity Detection Project



GitHub: https://github.com/menchulokesh/Road-Reflectivity-Detection
