# Jetson Nano ANPR + OCR

Production-oriented Automatic Number Plate Recognition (ANPR) pipeline for NVIDIA Jetson Nano 4GB with YOLOv5s/YOLOv8n plate detection, EasyOCR text recognition, SQLite/CSV logging, duplicate suppression, live visualization, benchmarking, and database querying. The repository also includes a lighter laptop-friendly path built around `yolov8n`, video-file input, and optional frame skipping.

## Project Overview

The runtime pipeline is intentionally conservative for Jetson Nano:

1. Capture camera frames at 1280x720 using OpenCV.
2. Resize to 640x640, normalize, and convert BGR to RGB.
3. Run exactly one detector at a time: YOLOv5s or YOLOv8n.
4. Crop each plate with 10 px padding.
5. Preprocess the crop for OCR: grayscale, Otsu threshold, denoise, 2x cubic upscale, sharpen.
6. Run EasyOCR with GPU enabled and CPU fallback.
7. Clean OCR text using uppercase alphanumeric regex filtering.
8. Suppress duplicate plate writes within 5 seconds.
9. Save cropped plate images under `detections/YYYY-MM-DD/`.
10. Dual-write metadata to SQLite and CSV.
11. Draw live annotations, FPS, model name, detection stats, and DB status.

## Hardware Requirements

- NVIDIA Jetson Nano 4GB
- JetPack 4.6
- CUDA 10.2
- 32GB or larger SD card
- USB or CSI camera supported by OpenCV
- Python 3.8

The Nano GPU is Maxwell and should be treated as FP32-only. This code does not use FP16 or TensorRT FP16.

## Installation On Jetson Nano

From the project directory:

```bash
cd anpr_ocr
chmod +x setup.sh
./setup.sh
```

If PyTorch wheels are unavailable from regular `pip` on your Jetson image, install NVIDIA’s JetPack-compatible PyTorch and torchvision wheels first, then rerun:

```bash
python3 -m pip install -r requirements.txt
```

The setup script creates required directories, installs pinned packages, checks CUDA, checks camera index `0`, and runs a Python syntax smoke test.

## Dataset Preparation

Expected input format for each source dataset:

```text
dataset_root/
  images/
    image_001.jpg
  labels/
    image_001.txt
```

Labels must be YOLO format:

```text
class_id x_center y_center width height
```

Run:

```bash
python3 preprocess_dataset.py \
  --ilp /path/to/ilp_dataset \
  --datacluster /path/to/datacluster_dataset \
  --output data
```

The script removes unreadable images, rejects empty or malformed labels, creates 70/15/15 train/val/test splits, and writes `dataset.yaml`.

## Training On Colab

Recommended Colab flow:

1. Upload the prepared `data/` folder and `dataset.yaml`.
2. Install the pinned dependencies, or use the training repo requirements for YOLOv5.
3. Train YOLOv5s:

```bash
python3 train_yolov5s.py --data dataset.yaml --epochs 80 --batch 8 --img 640
```

4. Train YOLOv8n:

```bash
python3 train_yolov8n.py --data dataset.yaml --epochs 80 --batch 8 --img 640
```

5. Download each run’s `best.pt`.

## Deploying Weights To Jetson Nano

Copy the trained files into `weights/`:

```text
weights/yolov5s_best.pt
weights/yolov8n_best.pt
```

The application never loads both at once. Press `M` during live mode to switch models; the old model is released and CUDA cache is cleared before the next model loads.

## Running The System

Start with YOLOv5s:

```bash
python3 main.py --model yolov5s --camera 0
```

Start with YOLOv8n:

```bash
python3 main.py --model yolov8n --camera 0
```

Run the lighter laptop-friendly mode:

```bash
python3 main.py --model yolov8n --light-mode --frame-skip 1
```

Run against a local demo video instead of a camera:

```bash
python3 main.py --model yolov8n --light-mode --source demo_assets/dataset_demo.mp4
```

Run a headless smoke test for the first 10 frames:

```bash
python3 main.py --model yolov8n --light-mode --source demo_assets/dataset_demo.mp4 --no-display --max-frames 10
```

Bootstrap a public weight file and build a short demo video from public dataset samples:

```bash
chmod +x fetch_demo_assets.sh
./fetch_demo_assets.sh
```

Runtime controls:

- Press `q` to exit cleanly.
- Press `M` to switch between YOLOv5s and YOLOv8n.
- Use `Ctrl+C` for graceful terminal shutdown.

On shutdown, the app releases the camera, closes OpenCV windows, closes SQLite, and prints a session summary.

## Benchmarking

Run benchmark mode with the default test split:

```bash
python3 main.py --benchmark
```

Or call the benchmark script directly:

```bash
python3 benchmark.py --images data/test/images --labels data/test/labels --output logs/benchmark.csv
```

Benchmark metrics:

- mAP@0.5
- Inference ms/frame
- Full pipeline ms/frame
- RAM MB via `psutil`
- GPU MB via `torch`
- Model size MB

Results are printed to the terminal and written to CSV.

## Verified Results

The numbers below were verified locally on May 4, 2026 on the current laptop environment using the bundled `demo_assets/` clip and sample images. These are not full dataset benchmark numbers, and they should not be treated as final production accuracy.

### Test Results

- Unit tests: `23/23` passed with `python3 -m unittest discover -s tests -p 'test_*.py'`
- Headless smoke test: `python3 main.py --model yolov8n --light-mode --source demo_assets/dataset_demo.mp4 --no-display --max-frames 10`
- Smoke test result: completed cleanly in `8.89s`
- Smoke test session summary: `10` detections, `0` stored OCR records, `0` unique recognized plates

### Demo Accuracy Snapshot

- Bundled sample image set size: `5` frames
- Frames with at least one plate candidate: `5/5` or `100%`
- Frames with a direct YOLO model hit: `1/5` or `20%`
- Frames served by heuristic fallback detection: `4/5` or `80%`
- Valid OCR plate-text records stored on this bundled sample/demo set: `0`

### Interpretation

The current laptop-friendly build is verified to run end to end, open the bundled demo video, produce plate candidates, and complete clean shutdown correctly. The current light-mode path now includes temporal tracking, OCR result reuse, OCR cooldown across repeated views of the same plate, bounded OCR work per frame, in-memory-only default operation, and overlap suppression for noisy candidate boxes. Detection on the bundled public sample frames is still carried mostly by the heuristic fallback rather than the downloaded public YOLO weight file, and OCR on this small sample set is still too weak to claim useful recognition accuracy.

For real accuracy claims such as `mAP@0.5`, OCR precision, OCR recall, or full ANPR end-to-end recognition rate, run `benchmark.py` on a properly labeled `test/` split prepared with `preprocess_dataset.py`.

## Querying The Database

Print all records:

```bash
python3 query_db.py --all
```

Print today’s detections:

```bash
python3 query_db.py --today
```

Search for a plate:

```bash
python3 query_db.py --plate MH12
```

Export filtered rows:

```bash
python3 query_db.py --today --export logs/today_export.csv
```

Print stats:

```bash
python3 query_db.py --stats
```

## File Structure

```text
anpr_ocr/
  config.py              Configuration objects and paths
  main.py                Live camera entry point and runtime loop
  detector.py            YOLOv5s/YOLOv8n detector wrapper
  ocr_engine.py          EasyOCR wrapper and plate preprocessing
  storage.py             SQLite, CSV, crop saving, duplicate suppression
  visualiser.py          OpenCV annotation drawing
  benchmark.py           Model comparison runner
  preprocess_dataset.py  Dataset merge, validation, and split tool
  train_yolov5s.py       YOLOv5s training launcher
  train_yolov8n.py       YOLOv8n training launcher
  query_db.py            SQLite query CLI
  requirements.txt       Pinned Python 3.8 dependencies
  dataset.yaml           YOLO dataset config
  setup.sh               Jetson first-time setup helper
  weights/               Trained model weights
  detections/            Runtime crop output
  logs/                  SQLite, CSV, and app logs
  tests/                 Unit tests
```

## Known Limitations

- EasyOCR can be slow on Jetson Nano, especially on difficult crops.
- EasyOCR can also dominate CPU time on laptops without a discrete GPU, which is why `--light-mode` raises the OCR gating threshold and supports frame skipping.
- YOLOv8 and current Ultralytics releases may require careful dependency pinning on JetPack 4.6.
- The benchmark mAP implementation is a lightweight single-class AP@0.5 approximation, not a full COCO evaluator.
- Night scenes, reflective plates, motion blur, and extreme viewing angles may need dataset-specific augmentation.
- OpenCV camera backend behavior can differ between USB and CSI cameras.

## Future Improvements

- Add GStreamer camera pipeline presets for CSI cameras.
- Add optional plate tracking to reduce repeated OCR calls.
- Add character-level OCR correction rules for common Indian plate formats.
- Add a web dashboard for live monitoring and database review.
- Add TensorRT FP32 export for supported deployment scenarios.
