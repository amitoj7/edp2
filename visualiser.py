"""OpenCV drawing utilities for ANPR overlays."""

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

from config import AppConfig
from detector import Detection


@dataclass
class Annotation:
    """Detection annotation state used by the visualiser."""

    detection: Detection
    plate_text: str
    ocr_confidence: float
    stored: bool
    duplicate: bool


class Visualiser:
    """Draw bounding boxes, labels, status, and session metrics."""

    def __init__(self, config: AppConfig) -> None:
        """Initialize the visualiser.

        Args:
            config: Application configuration.
        """
        self.config = config

    def draw(
        self,
        frame: np.ndarray,
        annotations: List[Annotation],
        fps: float,
        model_name: str,
        total_detections: int,
        unique_plates: int,
        storage_ok: bool,
        storage_text: str,
    ) -> np.ndarray:
        """Draw all runtime overlays on a frame.

        Args:
            frame: BGR frame to annotate.
            annotations: Plate annotations for this frame.
            fps: Rolling FPS.
            model_name: Active detector name.
            total_detections: Session detection count.
            unique_plates: Session unique plate count.
            storage_ok: Whether the last storage write succeeded.
            storage_text: Status text for the persistence layer.

        Returns:
            np.ndarray: Annotated frame.
        """
        output = frame.copy()
        for annotation in annotations:
            self._draw_detection(output, annotation)
        self._draw_top_left(output, "FPS: %.1f" % fps)
        self._draw_top_right(output, "Model: %s" % model_name)
        self._draw_bottom_left(output, "Detections: %d | Unique: %d" % (total_detections, unique_plates))
        self._draw_bottom_right(output, storage_text, storage_ok)
        return output

    def _draw_detection(self, frame: np.ndarray, annotation: Annotation) -> None:
        """Draw one detection bounding box and text.

        Args:
            frame: BGR frame to modify in place.
            annotation: Detection annotation.
        """
        detection = annotation.detection
        x1, y1, x2, y2 = detection.box
        color = self._box_color(detection.confidence, bool(annotation.plate_text))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, self.config.visual.box_thickness)
        if annotation.plate_text:
            label = "%s OCR %.2f" % (annotation.plate_text, annotation.ocr_confidence)
        else:
            label = "OCR FAILED"
        score = "Det %.2f" % detection.confidence
        self._draw_label(frame, label, (x1, max(20, y1 - 28)), color)
        self._draw_label(frame, score, (x1, min(frame.shape[0] - 5, y2 + 22)), color)

    def _box_color(self, detection_confidence: float, has_text: bool) -> Tuple[int, int, int]:
        """Choose a color based on confidence and OCR success.

        Args:
            detection_confidence: Detector confidence.
            has_text: Whether OCR succeeded.

        Returns:
            Tuple[int, int, int]: BGR color.
        """
        if not has_text:
            return self.config.visual.red
        if detection_confidence >= 0.70:
            return self.config.visual.green
        return self.config.visual.yellow

    def _draw_label(self, frame: np.ndarray, text: str, origin: Tuple[int, int], color: Tuple[int, int, int]) -> None:
        """Draw text with a filled background for readability.

        Args:
            frame: BGR frame to modify.
            text: Text to render.
            origin: Bottom-left text origin.
            color: Background color.
        """
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = self.config.visual.font_scale
        thickness = self.config.visual.font_thickness
        (width, height), baseline = cv2.getTextSize(text, font, scale, thickness)
        x, y = origin
        top_left = (max(0, x), max(0, y - height - baseline))
        bottom_right = (min(frame.shape[1] - 1, x + width + 6), min(frame.shape[0] - 1, y + baseline + 4))
        cv2.rectangle(frame, top_left, bottom_right, color, -1)
        cv2.putText(frame, text, (x + 3, y), font, scale, self.config.visual.black, thickness, cv2.LINE_AA)

    def _draw_top_left(self, frame: np.ndarray, text: str) -> None:
        """Draw the top-left FPS overlay.

        Args:
            frame: BGR frame to modify.
            text: Overlay text.
        """
        self._draw_label(frame, text, (10, 28), self.config.visual.green)

    def _draw_top_right(self, frame: np.ndarray, text: str) -> None:
        """Draw the top-right model overlay.

        Args:
            frame: BGR frame to modify.
            text: Overlay text.
        """
        font = cv2.FONT_HERSHEY_SIMPLEX
        (width, _), _ = cv2.getTextSize(text, font, self.config.visual.font_scale, self.config.visual.font_thickness)
        self._draw_label(frame, text, (max(10, frame.shape[1] - width - 20), 28), self.config.visual.yellow)

    def _draw_bottom_left(self, frame: np.ndarray, text: str) -> None:
        """Draw session detection statistics at the bottom-left.

        Args:
            frame: BGR frame to modify.
            text: Overlay text.
        """
        self._draw_label(frame, text, (10, frame.shape[0] - 12), self.config.visual.green)

    def _draw_bottom_right(self, frame: np.ndarray, text: str, ok: bool) -> None:
        """Draw storage status at the bottom-right.

        Args:
            frame: BGR frame to modify.
            text: Overlay text.
            ok: Whether storage is healthy.
        """
        color = self.config.visual.green if ok else self.config.visual.red
        font = cv2.FONT_HERSHEY_SIMPLEX
        (width, _), _ = cv2.getTextSize(text, font, self.config.visual.font_scale, self.config.visual.font_thickness)
        self._draw_label(frame, text, (max(10, frame.shape[1] - width - 20), frame.shape[0] - 12), color)
