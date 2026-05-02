"""Live ANPR/OCR entry point with camera capture and model switching."""

import argparse
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Set

import cv2
import numpy as np

from benchmark import main as benchmark_main
from config import AppConfig, get_config
from detector import Detection, PlateDetector
from ocr_engine import OCREngine
from storage import DetectionStorage
from utils import FPSCounter, configure_logging, crop_plate, preprocess_frame_for_detector, scale_box
from visualiser import Annotation, Visualiser

@dataclass
class SessionStats:
    """Runtime counters for one live ANPR session."""

    total_detections: int = 0
    unique_plates: Set[str] = field(default_factory=set)
    started_seconds: float = field(default_factory=time.perf_counter)

    def runtime_seconds(self) -> float:
        """Return session runtime in seconds.

        Returns:
            float: Elapsed runtime.
        """
        return time.perf_counter() - self.started_seconds


def parse_args() -> argparse.Namespace:
    """Parse main command-line arguments.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Jetson Nano ANPR + OCR")
    parser.add_argument("--model", choices=["yolov5s", "yolov8n"], default="yolov5s", help="Initial detector model")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark mode instead of live camera")
    return parser.parse_args()


def open_camera(config: AppConfig, camera_index: int) -> cv2.VideoCapture:
    """Open and configure an OpenCV camera.

    Args:
        config: Application configuration.
        camera_index: Camera device index.

    Returns:
        cv2.VideoCapture: Open camera handle.

    Raises:
        RuntimeError: If the camera cannot be opened.
    """
    capture = cv2.VideoCapture(camera_index)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.camera.width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.camera.height)
    capture.set(cv2.CAP_PROP_FPS, config.camera.fps)
    if not capture.isOpened():
        raise RuntimeError("Could not open camera index %d" % camera_index)
    return capture


def process_frame(
    frame: np.ndarray,
    config: AppConfig,
    detector: PlateDetector,
    ocr: OCREngine,
    storage: DetectionStorage,
    stats: SessionStats,
    fps: float,
) -> List[Annotation]:
    """Run detection, OCR, duplicate suppression, and storage for one frame.

    Args:
        frame: Source BGR frame.
        config: Application configuration.
        detector: Active detector.
        ocr: OCR engine.
        storage: Storage layer.
        stats: Session counters.
        fps: Current rolling FPS.

    Returns:
        List[Annotation]: Frame annotations for drawing.
    """
    detector_input = preprocess_frame_for_detector(frame, config.model.input_width, config.model.input_height)
    detections = detector.predict(detector_input)
    annotations: List[Annotation] = []
    frame_height, frame_width = frame.shape[:2]
    now_seconds = time.perf_counter()
    for detection in detections:
        scaled_box = scale_box(
            detection.box,
            (config.model.input_width, config.model.input_height),
            (frame_width, frame_height),
        )
        scaled_detection = Detection(
            box=scaled_box,
            confidence=detection.confidence,
            class_id=detection.class_id,
            label=detection.label,
        )
        crop = crop_plate(frame, scaled_box, padding=10)
        plate_text, ocr_confidence, _ = ocr.recognize(crop)
        stored = False
        duplicate = False
        if plate_text:
            result = storage.save_detection(
                plate_text=plate_text,
                confidence=ocr_confidence,
                crop_bgr=crop,
                model_used=detector.model_name,
                fps=fps,
                now_seconds=now_seconds,
            )
            stored = result.stored
            duplicate = result.duplicate
            if stored:
                stats.total_detections += 1
                stats.unique_plates.add(plate_text)
        annotations.append(
            Annotation(
                detection=scaled_detection,
                plate_text=plate_text,
                ocr_confidence=ocr_confidence,
                stored=stored,
                duplicate=duplicate,
            )
        )
    return annotations


def print_session_summary(stats: SessionStats) -> None:
    """Print a clean shutdown summary.

    Args:
        stats: Session counters.
    """
    runtime = stats.runtime_seconds()
    print("Session summary")
    print("Runtime seconds: %.2f" % runtime)
    print("Stored detections: %d" % stats.total_detections)
    print("Unique plates: %d" % len(stats.unique_plates))
    logging.getLogger(__name__).info(
        "Session summary runtime=%.2f stored=%d unique=%d",
        runtime,
        stats.total_detections,
        len(stats.unique_plates),
    )


def run_live(args: argparse.Namespace) -> None:
    """Run the live camera ANPR loop.

    Args:
        args: Parsed CLI arguments.
    """
    config = get_config()
    configure_logging(config.storage.csv_path.parent)
    config.camera.camera_index = args.camera
    detector = PlateDetector(config, args.model)
    ocr = OCREngine(config)
    storage = DetectionStorage(config)
    visualiser = Visualiser(config)
    fps_counter = FPSCounter(window_size=30)
    stats = SessionStats()
    capture = None
    frame_index = 0
    try:
        capture = open_camera(config, config.camera.camera_index)
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                logging.getLogger(__name__).error("Camera disconnected or returned an empty frame")
                break
            fps = fps_counter.update()
            annotations = process_frame(frame, config, detector, ocr, storage, stats, fps)
            annotated = visualiser.draw(
                frame,
                annotations,
                fps=fps,
                model_name=detector.model_name,
                total_detections=stats.total_detections,
                unique_plates=len(stats.unique_plates),
                storage_ok=storage.last_write_ok,
            )
            cv2.imshow("ANPR OCR", annotated)
            frame_index += 1
            if frame_index % 30 == 0:
                print("FPS: %.1f" % fps)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("m") or key == ord("M"):
                next_model = detector.next_model_name()
                logging.getLogger(__name__).info("Switching model to %s", next_model)
                detector.switch_model(next_model)
    except KeyboardInterrupt:
        logging.getLogger(__name__).info("Interrupted by user")
    finally:
        if capture is not None:
            capture.release()
        cv2.destroyAllWindows()
        storage.close()
        print_session_summary(stats)


def main() -> None:
    """Dispatch benchmark or live camera mode."""
    args = parse_args()
    if args.benchmark:
        benchmark_main()
        return
    run_live(args)


if __name__ == "__main__":
    main()
