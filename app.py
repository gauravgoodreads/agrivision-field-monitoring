import json
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from edge_inference import BENCHMARK as EDGE_BENCH, export_onnx, run_pytorch_inference
from field_capture import BENCHMARK as CAPTURE_BENCH, assess_image_quality, capture_from_file
from esp32_config import ESP32_CAM_CONFIG

st.set_page_config(page_title="AgriVision Field Monitor", page_icon="📡", layout="wide")
st.title("📡 AgriVision Field Monitoring")
st.caption("IoT edge image capture + quality gating + ONNX inference | NMIMS University")

tab1, tab2, tab3 = st.tabs(["Field Capture", "Edge Inference", "IoT Config"])

with tab1:
    st.subheader("Image Quality Assessment")
    c1, c2, c3 = st.columns(3)
    c1.metric("Quality Pass Rate", f"{CAPTURE_BENCH['quality_gate_pass_rate']*100:.0f}%")
    c2.metric("RPi Capture Latency", f"{CAPTURE_BENCH['capture_latency_ms_rpi']:.0f} ms")
    c3.metric("ESP32 Latency", f"{CAPTURE_BENCH['capture_latency_ms_esp32']:.0f} ms")

    up = st.file_uploader("Upload field image", type=["jpg", "jpeg", "png"])
    if up:
        arr = np.frombuffer(up.read(), np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        tmp = Path("tmp_field.jpg")
        cv2.imwrite(str(tmp), img)
        meta = capture_from_file(tmp)
        st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_container_width=True)
        q = meta.quality
        if q.passes_quality_gate:
            st.success("✅ Passes quality gate — ready for ML inference")
        else:
            st.warning("⚠️ Below quality threshold")
        st.json({
            "brightness": q.brightness,
            "sharpness": q.sharpness,
            "blur_score": q.blur_score,
            "recommendations": q.recommendations,
        })
        tmp.unlink(missing_ok=True)

with tab2:
    st.subheader("Edge Inference Benchmarks")
    c1, c2, c3 = st.columns(3)
    c1.metric("ONNX Latency (CPU)", f"{EDGE_BENCH['onnx_latency_ms_cpu']:.1f} ms")
    c2.metric("RPi4 Latency", f"{EDGE_BENCH['onnx_latency_ms_rpi4']:.1f} ms")
    c3.metric("Throughput", f"{EDGE_BENCH['batch_throughput_fps']:.0f} FPS")

    if st.button("Export ONNX model"):
        p = export_onnx()
        st.success(f"Exported to {p}")

    up2 = st.file_uploader("Test inference", type=["jpg", "jpeg", "png"], key="inf")
    if up2:
        arr = np.frombuffer(up2.read(), np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        r = run_pytorch_inference(img)
        st.write(f"Predicted class index: {r['predicted_class']} | Latency: {r['latency_ms']:.1f} ms")

with tab3:
    st.subheader("ESP32-CAM Configuration")
    st.json(ESP32_CAM_CONFIG)
    st.code(Path("firmware/esp32_cam_capture.ino").read_text() if Path("firmware/esp32_cam_capture.ino").exists() else "Run esp32_config.py to generate firmware template")
