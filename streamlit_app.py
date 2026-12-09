"""Run with: python -m streamlit run streamlit_app.py"""

import asyncio
import base64
import hashlib
import io
import importlib
import threading
from datetime import datetime
from html import escape
from pathlib import Path

import streamlit as st
from fastapi import HTTPException, UploadFile
from PIL import Image, ImageOps
from starlette.datastructures import Headers

import main as api
import model as model_module


st.set_page_config(page_title="PneumoAI", page_icon="🩻", layout="wide")


def expandable_image(image_data, caption):
    """Native HTML disclosure: click the image to expand or anywhere to close."""
    if isinstance(image_data, Image.Image):
        buffer = io.BytesIO()
        image_data.save(buffer, format="PNG")
        image_data = buffer.getvalue()
    source = "data:image/png;base64," + base64.b64encode(image_data).decode("ascii")
    label = escape(caption, quote=True)
    st.markdown(f'''
        <details class="xray-viewer">
            <summary aria-label="{label}. Click to expand or close.">
                <img src="{source}" alt="{label}">
                <span class="xray-viewer-hint">Click anywhere to close · Enter / Space to toggle</span>
            </summary>
        </details>
        ''', unsafe_allow_html=True)
    st.caption(f"{caption} · Click image to enlarge")


@st.cache_resource
def load_engine(source_version):
    # Streamlit reruns this file but keeps imported modules in sys.modules.
    # Reload dependencies when their source changes, before loading weights.
    importlib.reload(model_module)
    importlib.reload(api)
    # Reuse the same checkpoint validation and preprocessing as the API.
    async def initialize():
        async with api.lifespan(api.app):
            pass

    asyncio.run(initialize())
    # Grad-CAM installs temporary hooks, so shared inference must be serialized.
    return threading.Lock()


root = Path(__file__).resolve().parent
engine_version = hashlib.sha256(
    (root / "model.py").read_bytes() + (root / "main.py").read_bytes()
).hexdigest()[:12]
lock = load_engine(engine_version)
if st.session_state.get("engine_version") != engine_version:
    st.session_state.pop("analysis", None)
    st.session_state.engine_version = engine_version
st.markdown("""
<style>
.stApp {background: #0c1823; color: #e3eef4;}
h1, h2, h3 {color: #e3eef4;}
[data-testid="stMetric"] {background: #152938; border: 1px solid #294454;
    border-radius: 14px; padding: 20px;}
.hero {color: #51d6b0; letter-spacing: .16em; font-size: .8rem;}
.xray-viewer {margin: 0; padding: 0; border: 0;}
.xray-viewer summary {list-style: none; cursor: zoom-in; width: fit-content;
    max-width: 100%; border-radius: 8px;}
.xray-viewer summary::-webkit-details-marker {display: none;}
.xray-viewer summary:focus-visible {outline: 3px solid #51d6b0; outline-offset: 4px;}
.xray-viewer summary img {display: block; width: 360px; max-width: 100%;
    height: auto; border-radius: 8px;}
.xray-viewer-hint {display: none;}
.xray-viewer[open] summary {position: fixed; inset: 0; z-index: 999999;
    width: 100vw; height: 100dvh; max-width: none; border-radius: 0;
    background: rgba(0, 0, 0, .95); display: flex; flex-direction: column;
    align-items: center; justify-content: center; gap: 16px; padding: 24px;
    box-sizing: border-box; cursor: zoom-out;}
.xray-viewer[open] summary img {width: 96vw; height: calc(100dvh - 100px); min-height: 0;
    max-width: 96vw; max-height: calc(100dvh - 100px); object-fit: contain;}
.xray-viewer[open] .xray-viewer-hint {display: block; color: #e3eef4;
    font-size: 14px; text-align: center;}
body:has(.xray-viewer[open]) {overflow: hidden;}
</style>
""", unsafe_allow_html=True)
st.markdown('<div class="hero">PNEUMOAI · INTELLIGENT RADIOLOGY RESEARCH</div>', unsafe_allow_html=True)
st.title("Clarity in every scan.")
st.write("Explore chest X-ray classification with DenseNet121, BiLSTM and Grad-CAM.")
st.caption(f"Heatmap engine · {engine_version}")
if api.model is not None:
    st.success(f"Model online · {api.DEVICE}")
else:
    st.error(api.load_error or "Model unavailable")

dashboard, performance, about = st.tabs(["Dashboard", "Performance", "About"])

with dashboard:
    upload_col, result_col = st.columns(2, gap="large")
    image = None
    with upload_col:
        st.subheader("01 / Upload X-ray")
        uploaded = st.file_uploader("Choose a chest X-ray", type=["jpg", "jpeg", "png"])
        raw = uploaded.getvalue() if uploaded is not None else None
        signature = hashlib.sha256(raw).hexdigest() if raw else None
        if st.session_state.get("image_signature") != signature:
            st.session_state.pop("analysis", None)
            st.session_state.image_signature = signature
        if raw:
            if len(raw) > api.MAX_UPLOAD_BYTES:
                st.error("Image must be smaller than 10 MB.")
            else:
                try:
                    image = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
                    image.load()
                    st.image(image, caption=uploaded.name, width=320)
                except (OSError, ValueError, Image.DecompressionBombError):
                    st.error("Invalid or unsupported image.")
        if st.button("Analyze X-ray", type="primary", disabled=image is None or api.model is None):
            with st.spinner("Analyzing X-ray…"):
                try:
                    file = UploadFile(
                        filename=uploaded.name,
                        file=io.BytesIO(raw),
                        headers=Headers({"content-type": uploaded.type}),
                    )
                    with lock:
                        st.session_state.analysis = asyncio.run(api.predict(file))
                except HTTPException as exc:
                    st.error(str(exc.detail))
                except Exception:
                    st.error("Analysis failed. Try another image or restart the app.")
        st.caption("Maximum 10 MB. Images are processed in memory and are not intentionally stored.")

    result = st.session_state.get("analysis")
    with result_col:
        st.subheader("02 / AI analysis")
        if result:
            pneumonia_detected = result["prediction"] == "PNEUMONIA"
            st.metric("Predicted classification", "PNEUMONIA DETECTED" if pneumonia_detected else result["prediction"])
            score_lines = []
            if pneumonia_detected:
                score = result["scores"]["PNEUMONIA"]
                st.metric("Pneumonia model score", f"{score:.2%}")
                st.progress(float(score))
                st.caption("Model confidence in the pneumonia classification; this is not the percentage of lung infected or disease severity.")
                score_lines = [f"PNEUMONIA model score: {score:.2%}", "This score does not measure infection extent or severity."]
            report = "\n".join([
                "PNEUMOAI — RESEARCH ANALYSIS REPORT",
                f"Date: {datetime.now().isoformat(timespec='seconds')}",
                f"Image: {uploaded.name}",
                f"Prediction: {result['prediction']}",
                *score_lines,
                "Experimental research only. Not a medical diagnosis.",
            ])
            st.download_button("Download report", report, "pneumoai-report.txt", "text/plain")
        else:
            st.info("Upload an X-ray and select Analyze X-ray to begin.")

    st.subheader("03 / Explainable AI · Grad-CAM")
    original_col, heatmap_col = st.columns(2)
    with original_col:
        if image is not None:
            expandable_image(image, "Original chest X-ray")
    with heatmap_col:
        if result and result.get("gradcam_image"):
            normal_cam = result["prediction"] == "NORMAL"
            expandable_image(base64.b64decode(result["gradcam_image"].split(",", 1)[1]), f"{result['prediction']} Grad-CAM activation overlay")
            gradient = "#001c64,#003db1,#007bd9,#61c9ff" if normal_cam else "#000080,#0000ff,#00ffff,#00ff80,#ffff00,#ff0000,#800000"
            st.markdown(f'''<div style="max-width:360px">
                <div style="height:12px;border-radius:6px;background:linear-gradient(to right,{gradient})"></div>
                <div style="display:flex;justify-content:space-between;font-size:.8rem;margin-top:4px"><span>Low activation</span><span>High activation</span></div>
                </div>''', unsafe_allow_html=True)
            st.download_button(
                "Download heatmap", base64.b64decode(result["gradcam_image"].split(",", 1)[1]),
                "pneumoai-gradcam.png", "image/png",
            )
        elif result:
            st.error(result.get("gradcam_error") or "Heatmap could not be generated. Restart the app and analyze the image again.")
    st.caption("Grad-CAM shows relative activation for the predicted class. Colours do not measure infected area, severity, or confirmed disease location.")

with performance:
    st.subheader("Model performance")
    with lock:
        report = api.get_metrics()
    if report["available"]:
        st.caption(report["note"])
        for col, (key, label) in zip(st.columns(4), [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1_score", "F1 score")]):
            value = report["metrics"].get(key)
            col.metric(label, f"{value:.2%}" if isinstance(value, (int, float)) else "Unavailable")
        st.caption("Precision, recall and F1 use macro averages across both classes.")
    else:
        st.info(report["note"])

with about:
    st.subheader("Behind the model")
    for col, title, text in zip(st.columns(3), ["DenseNet121", "BiLSTM", "Classification"], [
        "Extracts a 7 × 7 grid of image features from a resized 224 × 224 X-ray.",
        "Processes 49 spatial positions as a sequence and averages their outputs.",
        "Maps the resulting representation to NORMAL and PNEUMONIA scores.",
    ]):
        col.markdown(f"### {title}")
        col.write(text)
    st.write("Trained using the public Chest X-ray Pneumonia dataset. Predictions can be wrong, especially across hospitals, populations and acquisition devices.")

st.warning("Research and educational use only. This experimental prototype is not approved for clinical diagnosis, treatment or medical decision-making. A qualified clinician must interpret medical images.")
