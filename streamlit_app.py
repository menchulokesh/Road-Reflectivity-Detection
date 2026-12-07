import os
import io
import streamlit as st
import mlflow
import numpy as np
import pandas as pd

from pathlib import Path
from PIL import Image
from mlflow.tracking import MlflowClient
from ultralytics import YOLO


# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_NAME = "Road-Reflectivity-YOLOv8"
ALIAS_NAME = "champion"

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}"
)

MODEL_PATH = os.getenv("MODEL_PATH")
API_URL = os.getenv("API_URL", "http://localhost:8000")


# =========================================================
# 2. STREAMLIT PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Road Reflectivity AI",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 3. CUSTOM CSS
# =========================================================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #071426 0%, #102747 55%, #142f59 100%);
    color: #f1f5f9;
}
.block-container {
    max-width: 1450px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}
[data-testid="stSidebar"] {
    background: #091a32;
    border-right: 1px solid #294b75;
}
[data-testid="stSidebar"] * {
    color: #f1f5f9;
}
h1, h2, h3 {
    color: #f8fafc !important;
}
.hero {
    background: linear-gradient(110deg, #07152c, #123e70, #0879b9);
    padding: 32px;
    border-radius: 18px;
    border: 1px solid #28649b;
    margin-bottom: 24px;
}
.hero h1 {
    font-size: 38px;
    margin: 0 0 8px 0;
}
.hero p {
    color: #d1e5fa;
    font-size: 16px;
    margin-bottom: 4px;
}
.panel {
    background: rgba(12, 30, 55, 0.94);
    border: 1px solid #294b75;
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 14px;
}
.panel p {
    color: #bfd1e7;
}
.status-good {
    color: #4ade80;
    font-weight: 700;
}
.small-muted {
    color: #9fb8d5;
    font-size: 13px;
}
.stButton > button {
    background: linear-gradient(90deg, #0879f9, #05a6e9);
    color: white;
    border: 0;
    border-radius: 10px;
    min-height: 48px;
    font-weight: 700;
}
.stButton > button:hover {
    color: white;
    border: 1px solid #65c7ff;
    background: linear-gradient(90deg, #0564d9, #0789cc);
}
[data-testid="stFileUploader"] {
    background: #102744;
    border: 1px dashed #4b8ac4;
    border-radius: 12px;
    padding: 12px;
}
[data-testid="stMetric"] {
    background: #102744;
    border: 1px solid #294b75;
    padding: 14px;
    border-radius: 12px;
}
[data-testid="stMetricValue"] {
    color: #38bdf8;
}
.footer {
    text-align: center;
    color: #a9bfd9;
    padding: 24px;
    margin-top: 28px;
    border-top: 1px solid #294b75;
}

/* Hide Streamlit top header */
header[data-testid="stHeader"] {
    background: transparent;
    height: 0;
}
/* Hide top toolbar */
[data-testid="stToolbar"] {
    display: none;
}

/* Remove extra top spacing */
.block-container {
    padding-top: 1rem;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. LOAD MODEL FROM DOCKER PATH OR MLFLOW
# =========================================================

@st.cache_resource
def load_model():
    if MODEL_PATH:
        print("Loading YOLO model from Docker path...")
        model_path = Path(MODEL_PATH)

        if not model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        model_version = os.getenv("MODEL_VERSION", "3")

    else:
        print("Connecting to MLflow...")
        mlflow.set_tracking_uri(TRACKING_URI)
        client = MlflowClient()

        version_info = client.get_model_version_by_alias(
            name=MODEL_NAME,
            alias=ALIAS_NAME
        )
        model_version = str(version_info.version)

        model_path = client.download_artifacts(
            run_id=version_info.run_id,
            path="weights/best.pt"
        )

        if not Path(model_path).is_file():
            raise FileNotFoundError(f"Model file not found: {model_path}")

    model = YOLO(str(model_path), task="detect")
    print("YOLO model loaded successfully!")
    return model, model_version


try:
    with st.spinner("Loading AI detection engine..."):
        model, model_version = load_model()
except Exception as error:
    st.error("Failed to load YOLO model.")
    st.exception(error)
    st.stop()


# =========================================================
# 5. SESSION STATE
# =========================================================

if "total_predictions" not in st.session_state:
    st.session_state.total_predictions = 0

if "total_detections" not in st.session_state:
    st.session_state.total_detections = 0

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None

if "prediction_key" not in st.session_state:
    st.session_state.prediction_key = None


# =========================================================
# 6. SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:
    st.markdown(
        """
        <div style="text-align:center;padding:12px 0 18px 0;">
            <div style="font-size:52px;">🚦</div>
            <h2 style="color:#38bdf8 !important;font-size:21px;">
                ROAD REFLECTIVITY
            </h2>
            <h3 style="font-size:18px;">DETECTION AI</h3>
            <p style="color:#9fb8d5;">Intelligent Road Safety</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Home",
            "Dashboard",
            "About",
            "Monitoring",
            "API Documentation"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown(
        f"""
        <div class="panel">
            <p>● System Status</p>
            <h3 class="status-good">HEALTHY</h3>
            <hr>
            <p>🏆 Model Version</p>
            <h3>v{model_version}</h3>
            <p class="small-muted">Alias: {ALIAS_NAME}</p>
        </div>
        <div style="text-align:center;color:#9fb8d5;padding:12px;">
            Powered by<br><br>
            <b style="color:#38bdf8;">YOLOv8</b> &nbsp; | &nbsp;
            <b style="color:#38bdf8;">MLflow</b><br><br>
            🐳 Docker
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# 7. REUSABLE HERO
# =========================================================

def show_hero():
    st.markdown(
        """
        <div class="hero">
            <h1>Road Reflectivity <span style="color:#38bdf8;">Detection</span></h1>
            <p>AI-powered detection of reflective road signs, road reflectors and road surfaces.</p>
            <p style="color:#7dd3fc;font-weight:600;">
                SMART ROADS &nbsp; | &nbsp; COMPUTER VISION &nbsp; | &nbsp; ROAD SAFETY
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# 8. HOME PAGE
# =========================================================

if page == "Home":
    show_hero()

    st.subheader("AI Road Detection System")
    st.write(
        "Upload a road image to identify reflective and non-reflective "
        "objects using your trained YOLOv8 Large model."
    )

    feature_cols = st.columns(3)
    feature_cards = [
        ("🛡️ Accurate Detection", "YOLOv8 Large object detection"),
        ("🌙 Day & Night Analysis", "Analyze road images in different lighting"),
        ("📈 Model Tracking", "MLflow model version management")
    ]

    for column, (heading, description) in zip(feature_cols, feature_cards):
        with column:
            st.markdown(
                f'<div class="panel"><h3>{heading}</h3><p>{description}</p></div>',
                unsafe_allow_html=True
            )

    st.divider()
    st.subheader("📤 Upload Road Image")

    uploaded_file = st.file_uploader(
        "Choose a road image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG and PNG"
    )

    confidence = st.slider(
        "Detection Confidence Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.25,
        step=0.05
    )

    if uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()
        image_key = (uploaded_file.name, hash(image_bytes))
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        image_col, settings_col = st.columns([1.35, 1])

        with image_col:
            st.markdown("### Original Image")
            st.image(image, use_container_width=True)

        with settings_col:
            st.markdown("### Detection Settings")
            st.markdown(
                f"""
                <div class="panel">
                    <h3>YOLOv8 Large</h3>
                    <p>Model version: {model_version}</p>
                    <p>Model alias: {ALIAS_NAME}</p>
                    <p>Detection classes: Reflective / Non-reflective</p>
                    <p>Confidence threshold: {confidence:.0%}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

        if st.button("🚀 RUN PREDICTION", type="primary", use_container_width=True):
            try:
                with st.spinner("AI is analyzing the road image..."):
                    results = model.predict(
                        source=np.array(image),
                        conf=confidence,
                        verbose=False
                    )
                    result = results[0]

                    annotated_array = result.plot()[:, :, ::-1].copy()
                    annotated_image = Image.fromarray(annotated_array)

                    detections = []
                    if result.boxes is not None:
                        for box in result.boxes:
                            class_id = int(box.cls[0])
                            class_name = result.names[class_id]
                            score = float(box.conf[0])

                            detections.append({
                                "Detected Class": class_name,
                                "Confidence": round(score, 4),
                                "Confidence (%)": round(score * 100, 2)
                            })

                st.session_state.total_predictions += 1
                st.session_state.total_detections += len(detections)
                st.session_state.prediction_result = {
                    "image": annotated_image,
                    "detections": detections
                }
                st.session_state.prediction_key = image_key
                st.success("Prediction completed successfully!")

            except Exception as error:
                st.error("Image prediction failed.")
                st.exception(error)

        if (
            st.session_state.prediction_result is not None
            and st.session_state.prediction_key == image_key
        ):
            prediction = st.session_state.prediction_result
            detections = prediction["detections"]

            st.divider()
            st.subheader("📊 Detection Results")

            original_col, output_col = st.columns(2)

            with original_col:
                st.markdown("### Input Image")
                st.image(image, use_container_width=True)

            with output_col:
                st.markdown("### Prediction Output")
                st.image(prediction["image"], use_container_width=True)

            st.divider()
            st.subheader("🔍 Detection Details")

            if detections:
                metric1, metric2 = st.columns(2)

                with metric1:
                    st.metric("Total Objects Detected", len(detections))

                with metric2:
                    average_confidence = np.mean(
                        [item["Confidence"] for item in detections]
                    )
                    st.metric("Average Confidence", f"{average_confidence:.2%}")

                st.dataframe(
                    pd.DataFrame(detections),
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.warning("No objects detected in this image.")

            output_buffer = io.BytesIO()
            prediction["image"].save(output_buffer, format="PNG")

            st.download_button(
                "📥 Download Annotated Image",
                data=output_buffer.getvalue(),
                file_name="road_prediction.png",
                mime="image/png",
                use_container_width=True
            )


# =========================================================
# 9. DASHBOARD PAGE
# =========================================================

elif page == "Dashboard":
    show_hero()
    st.subheader("📊 Project Analytics Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Predictions", st.session_state.total_predictions)
    col2.metric("Total Objects Detected", st.session_state.total_detections)
    col3.metric("Model Version", f"v{model_version}")

    st.divider()
    st.subheader("Model Information")

    model_data = pd.DataFrame({
        "Parameter": [
            "Model Name", "Model Type", "Model Version",
            "Model Alias", "Framework", "Deployment"
        ],
        "Value": [
            MODEL_NAME, "YOLOv8 Large", str(model_version),
            ALIAS_NAME, "Ultralytics", "Docker"
        ]
    })

    st.dataframe(model_data, use_container_width=True, hide_index=True)

    st.info(
        "Prediction statistics are maintained for this Streamlit session. "
        "They are not persistent historical metrics."
    )


# =========================================================
# 10. ABOUT PAGE
# =========================================================

elif page == "About":
    show_hero()
    st.subheader("About This Project")

    st.markdown(
        """
        <div class="panel">
            <h3>🚦 Road Reflectivity Detection Using AI</h3>
            <p>
                This project uses computer vision and deep learning to detect
                reflective and non-reflective road objects. It is designed to
                support road-safety analysis in daytime and nighttime images.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.subheader("Technology Stack")

    technologies = [
        ("YOLOv8 Large", "Object detection"),
        ("Python", "Programming language"),
        ("Streamlit", "Frontend interface"),
        ("FastAPI", "Backend API"),
        ("MLflow", "Model registry"),
        ("Docker", "Containerization"),
        ("Prometheus", "Metrics monitoring"),
        ("Grafana", "Monitoring dashboards")
    ]

    for technology, purpose in technologies:
        st.markdown(
            f'<div class="panel"><b style="color:#38bdf8;">{technology}</b>'
            f'<span style="color:#bfd1e7;"> — {purpose}</span></div>',
            unsafe_allow_html=True
        )


# =========================================================
# 11. MONITORING PAGE
# =========================================================

elif page == "Monitoring":
    show_hero()
    st.subheader("📡 System Monitoring")

    st.markdown(
        """
        <div class="panel">
            <h3>Application Model Status</h3>
            <p class="status-good">● YOLO model loaded</p>
            <p>Model registry: MLflow</p>
            <p>Deployment: Docker</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    prometheus_col, grafana_col = st.columns(2)

    with prometheus_col:
        st.markdown(
            '<div class="panel"><h3>📈 Prometheus</h3>'
            '<p>Metrics collection and monitoring.</p></div>',
            unsafe_allow_html=True
        )
        st.link_button("Open Prometheus", "http://localhost:9090")

    with grafana_col:
        st.markdown(
            '<div class="panel"><h3>📊 Grafana</h3>'
            '<p>Monitoring dashboards and visualization.</p></div>',
            unsafe_allow_html=True
        )
        st.link_button("Open Grafana", "http://localhost:3000")

    st.caption(
        "These links assume Prometheus and Grafana are accessible "
        "from your host computer."
    )


# =========================================================
# 12. API DOCUMENTATION PAGE
# =========================================================

elif page == "API Documentation":
    show_hero()
    st.subheader("FastAPI Backend")

    st.markdown(
        """
        <div class="panel">
            <h3>Backend API</h3>
            <p>FastAPI-powered YOLO object detection service.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("API Base URL:", API_URL)
    st.link_button("📖 Open Swagger Documentation", f"{API_URL}/docs")
    st.link_button("❤️ API Health Check", f"{API_URL}/health")


# =========================================================
# 13. FOOTER
# =========================================================

st.markdown(
    """
    <div class="footer">
        <h3 style="color:#38bdf8 !important;">ROAD REFLECTIVITY DETECTION</h3>
        <p>AI-Powered Road Safety | YOLOv8 | MLflow | Docker</p>
        <p>Safer Roads with Artificial Intelligence</p>
        <b>Drive Safe. Stay Safe. 🚦</b>
    </div>
    """,
    unsafe_allow_html=True
)
