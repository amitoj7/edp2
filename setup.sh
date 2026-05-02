#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_DIR}"

echo "Creating runtime directories..."
mkdir -p weights detections logs data/train/images data/train/labels data/val/images data/val/labels data/test/images data/test/labels

echo "Upgrading packaging tools..."
python3 -m pip install --upgrade pip setuptools wheel

echo "Installing pinned Python packages..."
python3 -m pip install numpy==1.23.5
python3 -m pip install Pillow==9.5.0 scipy==1.9.3 PyYAML==6.0 psutil==5.9.5 pandas==1.5.3 imutils==0.5.4
python3 -m pip install opencv-python==4.5.5.64
python3 -m pip install torch==1.11.0 torchvision==0.12.0
python3 -m pip install easyocr==1.6.2
python3 -m pip install ultralytics==8.0.20

echo "Checking CUDA availability..."
python3 - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("cuda device:", torch.cuda.get_device_name(0))
PY

echo "Checking camera index 0..."
python3 - <<'PY'
import cv2
cap = cv2.VideoCapture(0)
print("camera opened:", cap.isOpened())
if cap.isOpened():
    ok, frame = cap.read()
    print("frame captured:", ok, None if frame is None else frame.shape)
cap.release()
PY

echo "Running smoke test..."
python3 -m py_compile config.py utils.py detector.py ocr_engine.py storage.py visualiser.py benchmark.py preprocess_dataset.py train_yolov5s.py train_yolov8n.py query_db.py main.py

echo "Setup complete. Copy trained weights into weights/ before running live detection."
