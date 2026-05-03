#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ASSET_DIR="${PROJECT_DIR}/demo_assets"
IMAGE_DIR="${ASSET_DIR}/images"
WEIGHTS_DIR="${PROJECT_DIR}/weights"
MODEL_URL="https://huggingface.co/Koushim/yolov8-license-plate-detection/resolve/main/best.pt"

mkdir -p "${IMAGE_DIR}" "${WEIGHTS_DIR}"

echo "Downloading lightweight YOLOv8 plate weights..."
curl -L "${MODEL_URL}" -o "${WEIGHTS_DIR}/yolov8n_best.pt"

echo "Downloading dataset sample images..."
curl -L "https://raw.githubusercontent.com/datacluster-labs/Indian-Licence-Plate-Image-Dataset/main/indian_licence_plate%281%29.jpg" -o "${IMAGE_DIR}/frame_001.jpg"
curl -L "https://raw.githubusercontent.com/datacluster-labs/Indian-Licence-Plate-Image-Dataset/main/indian_licence_plate%282%29.jpg" -o "${IMAGE_DIR}/frame_002.jpg"
curl -L "https://raw.githubusercontent.com/datacluster-labs/Indian-Licence-Plate-Image-Dataset/main/indian_licence_plate%283%29.jpg" -o "${IMAGE_DIR}/frame_003.jpg"
curl -L "https://raw.githubusercontent.com/datacluster-labs/Indian-Licence-Plate-Image-Dataset/main/indian_licence_plate%284%29.jpg" -o "${IMAGE_DIR}/frame_004.jpg"
curl -L "https://raw.githubusercontent.com/datacluster-labs/Indian-Licence-Plate-Image-Dataset/main/indian_licence_plate%285%29.jpg" -o "${IMAGE_DIR}/frame_005.jpg"

echo "Building a short demo video from dataset images..."
python3 "${PROJECT_DIR}/make_demo_video.py"

echo "Demo assets ready."
