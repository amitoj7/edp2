"""Benchmark YOLOv5s and YOLOv8n ANPR pipelines on a YOLO test set."""

import argparse
import csv
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import psutil
import torch

from config import AppConfig, get_config
from detector import Detection, PlateDetector
from ocr_engine import OCREngine
from utils import crop_plate, ensure_dir, preprocess_frame_for_detector, scale_box, timer

def parse_args() -> argparse.Namespace:
    """Parse benchmark command-line arguments.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Benchmark ANPR models on a YOLO-format test set")
    parser.add_argument("--images", type=Path, default=Path("data/test/images"), help="Test images directory")
    parser.add_argument("--labels", type=Path, default=Path("data/test/labels"), help="YOLO labels directory")
    parser.add_argument("--output", type=Path, default=Path("logs/benchmark.csv"), help="CSV output path")
    args, _ = parser.parse_known_args()
    return args


def list_images(images_dir: Path) -> List[Path]:
    """List supported image files in a directory.

    Args:
        images_dir: Directory containing test images.

    Returns:
        List[Path]: Sorted image paths.
    """
    suffixes = {".jpg", ".jpeg", ".png", ".bmp"}
    if not images_dir.exists():
        return []
    return sorted([path for path in images_dir.iterdir() if path.suffix.lower() in suffixes])


def read_yolo_labels(label_path: Path, image_width: int, image_height: int) -> List[Tuple[int, int, int, int]]:
    """Read YOLO label boxes and convert to xyxy pixels.

    Args:
        label_path: Label text file.
        image_width: Image width in pixels.
        image_height: Image height in pixels.

    Returns:
        List[Tuple[int, int, int, int]]: Ground-truth boxes.
    """
    boxes: List[Tuple[int, int, int, int]] = []
    if not label_path.exists():
        return boxes
    try:
        with label_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                _, xc, yc, width, height = parts
                x_center = float(xc) * image_width
                y_center = float(yc) * image_height
                box_w = float(width) * image_width
                box_h = float(height) * image_height
                boxes.append(
                    (
                        int(x_center - box_w / 2.0),
                        int(y_center - box_h / 2.0),
                        int(x_center + box_w / 2.0),
                        int(y_center + box_h / 2.0),
                    )
                )
    except (OSError, ValueError) as exc:
        logging.getLogger(__name__).warning("Could not read label %s: %s", label_path, exc)
    return boxes


def iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    """Compute intersection over union for two boxes.

    Args:
        box_a: First xyxy box.
        box_b: Second xyxy box.

    Returns:
        float: IoU value.
    """
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - intersection
    if union <= 0:
        return 0.0
    return float(intersection) / float(union)


def average_precision_at_50(predictions: List[Tuple[str, float, Tuple[int, int, int, int]]], ground_truth: Dict[str, List[Tuple[int, int, int, int]]]) -> float:
    """Compute an approximate single-class AP@0.5.

    Args:
        predictions: Image id, confidence, and predicted box tuples.
        ground_truth: Image id to ground-truth boxes.

    Returns:
        float: Approximate AP@0.5.
    """
    total_gt = sum(len(boxes) for boxes in ground_truth.values())
    if total_gt == 0:
        return 0.0
    matched: Dict[str, List[bool]] = {key: [False] * len(value) for key, value in ground_truth.items()}
    sorted_predictions = sorted(predictions, key=lambda item: item[1], reverse=True)
    true_positives: List[float] = []
    false_positives: List[float] = []
    for image_id, _, pred_box in sorted_predictions:
        gt_boxes = ground_truth.get(image_id, [])
        best_iou = 0.0
        best_index = -1
        for index, gt_box in enumerate(gt_boxes):
            value = iou(pred_box, gt_box)
            if value > best_iou:
                best_iou = value
                best_index = index
        if best_iou >= 0.5 and best_index >= 0 and not matched[image_id][best_index]:
            matched[image_id][best_index] = True
            true_positives.append(1.0)
            false_positives.append(0.0)
        else:
            true_positives.append(0.0)
            false_positives.append(1.0)
    if not true_positives:
        return 0.0
    tp_cumsum = np.cumsum(np.array(true_positives))
    fp_cumsum = np.cumsum(np.array(false_positives))
    recalls = tp_cumsum / float(total_gt)
    precisions = tp_cumsum / np.maximum(tp_cumsum + fp_cumsum, 1e-9)
    return float(np.trapz(precisions, recalls))


def gpu_memory_mb() -> float:
    """Return current CUDA memory allocation.

    Returns:
        float: CUDA allocated memory in MB, or 0.0 without CUDA.
    """
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.memory_allocated()) / (1024.0 * 1024.0)


def benchmark_model(config: AppConfig, model_name: str, images: List[Path], labels_dir: Path) -> Dict[str, float]:
    """Benchmark one detector and OCR pipeline.

    Args:
        config: Application configuration.
        model_name: Model name to benchmark.
        images: Test image paths.
        labels_dir: YOLO label directory.

    Returns:
        Dict[str, float]: Benchmark metrics.
    """
    detector = PlateDetector(config, model_name)
    ocr = OCREngine(config)
    predictions: List[Tuple[str, float, Tuple[int, int, int, int]]] = []
    ground_truth: Dict[str, List[Tuple[int, int, int, int]]] = {}
    inference_ms: List[float] = []
    pipeline_ms: List[float] = []
    process = psutil.Process()
    for image_path in images:
        frame = cv2.imread(str(image_path))
        if frame is None:
            logging.getLogger(__name__).warning("Skipping unreadable image %s", image_path)
            continue
        height, width = frame.shape[:2]
        label_path = labels_dir / ("%s.txt" % image_path.stem)
        ground_truth[image_path.name] = read_yolo_labels(label_path, width, height)
        with timer() as total_elapsed:
            detector_input = preprocess_frame_for_detector(frame, config.model.input_width, config.model.input_height)
            with timer() as infer_elapsed:
                detections = detector.predict(detector_input)
            inference_ms.append(infer_elapsed[0] * 1000.0)
            for detection in detections:
                scaled_box = scale_box(
                    detection.box,
                    (config.model.input_width, config.model.input_height),
                    (width, height),
                )
                predictions.append((image_path.name, detection.confidence, scaled_box))
                crop = crop_plate(frame, scaled_box, padding=10)
                ocr.recognize(crop)
        pipeline_ms.append(total_elapsed[0] * 1000.0)
    ram_mb = float(process.memory_info().rss) / (1024.0 * 1024.0)
    return {
        "mAP@0.5": average_precision_at_50(predictions, ground_truth),
        "inference_ms_frame": float(np.mean(inference_ms)) if inference_ms else 0.0,
        "pipeline_ms_frame": float(np.mean(pipeline_ms)) if pipeline_ms else 0.0,
        "ram_mb": ram_mb,
        "gpu_mb": gpu_memory_mb(),
        "model_size_mb": detector.model_size_mb(),
    }


def write_results(output_path: Path, rows: List[Dict[str, object]]) -> None:
    """Write benchmark rows to CSV.

    Args:
        output_path: CSV output path.
        rows: Benchmark rows.
    """
    ensure_dir(output_path.parent)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["model", "mAP@0.5", "inference_ms_frame", "pipeline_ms_frame", "ram_mb", "gpu_mb", "model_size_mb"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    """Run the benchmark command."""
    args = parse_args()
    config = get_config()
    images_dir = args.images if args.images.is_absolute() else config.project_root / args.images
    labels_dir = args.labels if args.labels.is_absolute() else config.project_root / args.labels
    output_path = args.output if args.output.is_absolute() else config.project_root / args.output
    images = list_images(images_dir)
    rows: List[Dict[str, object]] = []
    started = time.perf_counter()
    for model_name in config.model.available_models:
        try:
            metrics = benchmark_model(config, model_name, images, labels_dir)
            row: Dict[str, object] = {"model": model_name}
            row.update(metrics)
            rows.append(row)
        except Exception as exc:
            logging.getLogger(__name__).error("Benchmark failed for %s: %s", model_name, exc)
    write_results(output_path, rows)
    frame = pd.DataFrame(rows)
    print(frame.to_string(index=False))
    print("Benchmark runtime seconds: %.2f" % (time.perf_counter() - started))


if __name__ == "__main__":
    main()
