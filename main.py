"""Live ANPR/OCR entry point with camera capture and model switching."""

import argparse
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import DefaultDict, Dict, List, Optional, Set, Tuple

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
    stored_records: int = 0
    unique_plates: Set[str] = field(default_factory=set)
    started_seconds: float = field(default_factory=time.perf_counter)

    def runtime_seconds(self) -> float:
        """Return session runtime in seconds.

        Returns:
            float: Elapsed runtime.
        """
        return time.perf_counter() - self.started_seconds


@dataclass
class TrackState:
    """Stores temporal state for one active plate candidate."""

    track_id: int
    box: Tuple[int, int, int, int]
    last_seen_frame: int
    last_ocr_frame: int
    best_confidence: float = 0.0
    stable_text: str = ""
    stable_confidence: float = 0.0
    text_votes: DefaultDict[str, int] = field(default_factory=lambda: defaultdict(int))
    stored_once: bool = False


def box_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    """Compute IoU between two xyxy boxes.

    Args:
        box_a: First box.
        box_b: Second box.

    Returns:
        float: IoU score.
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


def match_track(
    tracks: Dict[int, TrackState],
    box: Tuple[int, int, int, int],
    frame_index: int,
    iou_threshold: float,
) -> Optional[TrackState]:
    """Match a detection box to the best active track by IoU.

    Args:
        tracks: Active track mapping.
        box: Detection box.
        frame_index: Current frame index.
        iou_threshold: Minimum IoU required for a match.

    Returns:
        Optional[TrackState]: Matched track when available.
    """
    best_track = None
    best_iou = 0.0
    for track in tracks.values():
        if frame_index - track.last_seen_frame > 1:
            continue
        score = box_iou(track.box, box)
        if score >= iou_threshold and score > best_iou:
            best_iou = score
            best_track = track
    return best_track


def prune_tracks(tracks: Dict[int, TrackState], frame_index: int, max_missing_frames: int) -> None:
    """Remove stale tracks that have not been seen recently.

    Args:
        tracks: Active track mapping.
        frame_index: Current frame index.
        max_missing_frames: Maximum allowed gap before removal.
    """
    expired = [track_id for track_id, track in tracks.items() if frame_index - track.last_seen_frame > max_missing_frames]
    for track_id in expired:
        tracks.pop(track_id, None)


def parse_args() -> argparse.Namespace:
    """Parse main command-line arguments.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Jetson Nano ANPR + OCR")
    parser.add_argument("--model", choices=["yolov5s", "yolov8n"], default="yolov8n", help="Initial detector model")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument("--source", type=Path, default=None, help="Optional video file path instead of camera")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark mode instead of live camera")
    parser.add_argument("--frame-skip", type=int, default=0, help="Skip N frames between processed frames")
    parser.add_argument("--light-mode", action="store_true", help="Use laptop-friendly runtime settings")
    parser.add_argument("--persist", action="store_true", help="Enable SQLite/CSV/image persistence")
    parser.add_argument("--no-display", action="store_true", help="Run without cv2.imshow for headless smoke tests")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after processing this many frames, 0 means no limit")
    return parser.parse_args()


def apply_runtime_overrides(config: AppConfig, args: argparse.Namespace) -> None:
    """Apply runtime overrides for lighter local execution.

    Args:
        config: Application configuration.
        args: Parsed CLI arguments.
    """
    cv2.setUseOptimized(True)
    config.camera.camera_index = args.camera
    config.camera.frame_skip = max(0, int(args.frame_skip))
    config.storage.enabled = bool(args.persist)
    config.storage.save_images = bool(args.persist)
    if args.light_mode:
        config.model.default_model = "yolov8n"
        config.model.input_width = 416
        config.model.input_height = 416
        config.model.confidence_threshold = 0.45
        config.ocr.min_detection_confidence_for_ocr = 0.60
        config.ocr.max_candidates_per_frame = 1
        config.ocr.enable_multi_pass = False
        config.camera.width = 960
        config.camera.height = 540
        config.camera.fps = 24
        config.tracking.ocr_refresh_frames = 8
        if args.frame_skip == 0:
            config.camera.frame_skip = 1


def resolve_source_path(config: AppConfig, source: Optional[Path]) -> Optional[Path]:
    """Resolve an optional file source against the project root.

    Args:
        config: Application configuration.
        source: Raw source path from CLI.

    Returns:
        Optional[Path]: Absolute source path, or None for camera mode.
    """
    if source is None:
        if config.demo.demo_video_path.exists():
            return config.demo.demo_video_path
        return None
    if source.is_absolute():
        return source
    return config.project_root / source


def open_input(config: AppConfig, source: Optional[Path], camera_index: int) -> cv2.VideoCapture:
    """Open and configure a camera or video file source.

    Args:
        config: Application configuration.
        source: Optional video file path.
        camera_index: Camera device index.

    Returns:
        cv2.VideoCapture: Open video handle.

    Raises:
        RuntimeError: If the source cannot be opened.
    """
    capture = cv2.VideoCapture(str(source) if source is not None else camera_index)
    if source is None:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.camera.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.camera.height)
        capture.set(cv2.CAP_PROP_FPS, config.camera.fps)
    if not capture.isOpened():
        if source is not None:
            raise RuntimeError("Could not open video source %s" % source)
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
    tracks: Dict[int, TrackState],
    next_track_id: List[int],
    frame_index: int,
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
        tracks: Active temporal track state.
        next_track_id: One-item mutable next-track counter.
        frame_index: Current frame index.

    Returns:
        List[Annotation]: Frame annotations for drawing.
    """
    detector_input = preprocess_frame_for_detector(frame, config.model.input_width, config.model.input_height)
    detections = detector.predict(detector_input)
    detections = sorted(detections, key=lambda item: item.confidence, reverse=True)
    annotations: List[Annotation] = []
    frame_height, frame_width = frame.shape[:2]
    now_seconds = time.perf_counter()
    prune_tracks(tracks, frame_index, config.tracking.max_missing_frames)
    for index, detection in enumerate(detections):
        scaled_box = scale_box(
            detection.box,
            (config.model.input_width, config.model.input_height),
            (frame_width, frame_height),
        )
        stats.total_detections += 1
        track = None
        if config.tracking.enable_tracking:
            track = match_track(tracks, scaled_box, frame_index, config.tracking.iou_match_threshold)
            if track is None:
                track = TrackState(
                    track_id=next_track_id[0],
                    box=scaled_box,
                    last_seen_frame=frame_index,
                    last_ocr_frame=-config.tracking.ocr_refresh_frames,
                )
                tracks[track.track_id] = track
                next_track_id[0] += 1
            track.box = scaled_box
            track.last_seen_frame = frame_index

        scaled_detection = Detection(
            box=scaled_box,
            confidence=detection.confidence,
            class_id=detection.class_id,
            label=detection.label,
        )
        if detection.confidence < config.ocr.min_detection_confidence_for_ocr or index >= config.ocr.max_candidates_per_frame:
            annotations.append(
                Annotation(
                    detection=scaled_detection,
                    plate_text=track.stable_text if track is not None else "",
                    ocr_confidence=track.stable_confidence if track is not None else 0.0,
                    stored=False,
                    duplicate=False,
                )
            )
            continue
        if track is not None and (frame_index - track.last_ocr_frame) < config.tracking.ocr_refresh_frames:
            annotations.append(
                Annotation(
                    detection=scaled_detection,
                    plate_text=track.stable_text,
                    ocr_confidence=track.stable_confidence,
                    stored=False,
                    duplicate=False,
                )
            )
            continue
        crop = crop_plate(frame, scaled_box, padding=10)
        plate_text, ocr_confidence, _ = ocr.recognize(crop)
        if track is not None:
            track.last_ocr_frame = frame_index
            if plate_text:
                track.text_votes[plate_text] += 1
                if ocr_confidence > track.best_confidence:
                    track.best_confidence = ocr_confidence
                votes = track.text_votes[plate_text]
                if votes >= config.tracking.min_stable_votes or ocr_confidence >= config.ocr.accept_confidence:
                    track.stable_text = plate_text
                    track.stable_confidence = max(track.stable_confidence, ocr_confidence)
            elif track.stable_text:
                plate_text = track.stable_text
                ocr_confidence = track.stable_confidence
        stored = False
        duplicate = False
        should_store = bool(plate_text)
        if track is not None and track.stable_text:
            plate_text = track.stable_text
            ocr_confidence = max(ocr_confidence, track.stable_confidence)
            should_store = not track.stored_once
        if should_store and plate_text:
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
            if result.accepted:
                stats.unique_plates.add(plate_text)
            if stored:
                stats.stored_records += 1
                if track is not None:
                    track.stored_once = True
            elif result.accepted and track is not None:
                track.stored_once = True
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
    print("Total detections: %d" % stats.total_detections)
    print("Stored records: %d" % stats.stored_records)
    print("Unique plates: %d" % len(stats.unique_plates))
    logging.getLogger(__name__).info(
        "Session summary runtime=%.2f detections=%d stored=%d unique=%d",
        runtime,
        stats.total_detections,
        stats.stored_records,
        len(stats.unique_plates),
    )


def run_live(args: argparse.Namespace) -> None:
    """Run the live camera ANPR loop.

    Args:
        args: Parsed CLI arguments.
    """
    config = get_config()
    configure_logging(config.storage.csv_path.parent)
    apply_runtime_overrides(config, args)
    source_path = resolve_source_path(config, args.source)
    detector = PlateDetector(config, args.model)
    ocr = OCREngine(config)
    storage = DetectionStorage(config)
    visualiser = Visualiser(config)
    fps_counter = FPSCounter(window_size=30)
    stats = SessionStats()
    capture = None
    frame_index = 0
    last_annotations: List[Annotation] = []
    tracks: Dict[int, TrackState] = {}
    next_track_id = [1]
    storage_text = "DB: ON" if config.storage.enabled else "DB: OFF"
    try:
        capture = open_input(config, source_path, config.camera.camera_index)
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                if source_path is not None:
                    logging.getLogger(__name__).info("Video source finished")
                else:
                    logging.getLogger(__name__).error("Camera disconnected or returned an empty frame")
                break
            fps = fps_counter.update()
            should_process = frame_index == 0 or ((config.camera.frame_skip + 1) > 0 and frame_index % (config.camera.frame_skip + 1) == 0)
            if should_process:
                last_annotations = process_frame(frame, config, detector, ocr, storage, stats, fps, tracks, next_track_id, frame_index)
            annotated = visualiser.draw(
                frame,
                last_annotations,
                fps=fps,
                model_name=detector.model_name,
                total_detections=stats.total_detections,
                unique_plates=len(stats.unique_plates),
                storage_ok=storage.last_write_ok,
                storage_text=storage_text,
            )
            frame_index += 1
            if not args.no_display:
                cv2.imshow("ANPR OCR", annotated)
            if frame_index % 30 == 0:
                print("FPS: %.1f" % fps)
            if args.max_frames > 0 and frame_index >= args.max_frames:
                logging.getLogger(__name__).info("Reached max frame limit: %d", args.max_frames)
                break
            if args.no_display:
                continue
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if source_path is None and (key == ord("m") or key == ord("M")):
                next_model = detector.next_model_name()
                logging.getLogger(__name__).info("Switching model to %s", next_model)
                detector.switch_model(next_model)
    except FileNotFoundError as exc:
        logging.getLogger(__name__).error("%s", exc)
        print("Missing weights or source file: %s" % exc)
        print("Tip: run ./fetch_demo_assets.sh after network is available, or put a .pt file in weights/.")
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
