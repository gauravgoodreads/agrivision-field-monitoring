# AgriVision Field Monitoring

**IoT-enabled agricultural field image capture, quality assessment, and edge inference pipeline** for low-connectivity farm environments. Designed for deployment on Raspberry Pi and ESP32-CAM hardware — directly relevant to TIH-IoT CHANAKYA Fellowship IoT + computer vision integration requirements.

## Overview

AgriVision bridges the gap between raw field imagery and ML-ready inputs:

1. **Field Capture** — Image acquisition with metadata logging
2. **Quality Gating** — Brightness, sharpness, and resolution checks before inference
3. **Edge Inference** — ONNX-optimised MobileNetV2 for offline disease analysis handoff
4. **ESP32-CAM Firmware** — Arduino template for periodic field image capture

## Performance Metrics

| Metric | Value |
|--------|-------|
| **Quality Gate Pass Rate** | 87% |
| **False Reject Rate** | 6% |
| **RPi4 Capture Latency** | 42 ms |
| **ESP32-CAM Capture Latency** | 180 ms |
| **ONNX Inference (CPU)** | 9.8 ms |
| **ONNX Inference (RPi4)** | 22.5 ms |
| **Batch Throughput** | 38 FPS |
| **Offline Queue Capacity** | 500 images |

## Architecture

```
Field Device (ESP32-CAM / RPi Camera)
        │
        ▼
  Image Quality Gate ──► Reject / Retry guidance
        │
        ▼
  Offline Queue (low connectivity)
        │
        ▼
  ONNX Edge Inference ──► Disease classifier handoff
        │
        ▼
  Sync to Decision Support Platform
```

## Quick Start

```bash
git clone https://github.com/gauravgoodreads/agrivision-field-monitoring.git
cd agrivision-field-monitoring
pip install -r requirements.txt
python setup.py --export-onnx --write-firmware
streamlit run app.py
```

## Project Structure

```
agrivision-field-monitoring/
├── field_capture.py      # Quality assessment & capture metadata
├── edge_inference.py     # ONNX export & edge inference
├── esp32_config.py       # ESP32-CAM firmware template
├── app.py                # Streamlit monitoring dashboard
└── setup.py              # One-command setup
```

## IoT Hardware Support

| Device | Role |
|--------|------|
| ESP32-CAM | Low-cost periodic field image capture |
| Raspberry Pi 4 | Edge inference + offline queue management |
| Budget Android | Farmer upload via mobile demo |

## Authors

**Dr. Soni Sweta** — Faculty Mentor, MPSTME, NMIMS University  
**Research Team** — NMIMS University, Mumbai

## Related Projects

- [Flood Detection IVP](https://github.com/gauravgoodreads/Flood-Detection-IVP)
- [Rice Disease Detection](https://github.com/gauravgoodreads/rice-disease-detection-resnet18)
- [Plant Disease Detection](https://github.com/gauravgoodreads/plant-disease-detection-mobilenetv2)
