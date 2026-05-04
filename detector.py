"""YOLOv5s and YOLOv8n detector abstraction for license plates."""

import gc
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np
import torch

from config import AppConfig
from utils import load_model_safe

@dataclass
class Detection:
    """Single detector output in image coordinates."""

    box: Tuple[int, int, int, int]
    confidence: float
    class_id: int
    label: str


class PlateDetector:
    """Memory-conscious detector that loads one YOLO model at a time."""

    def __init__(self, config: AppConfig, model_name: str) -> None:
        """Initialize the detector and load the requested model.

        Args:
            config: Application configuration.
            model_name: Initial model name, either yolov5s or yolov8n.
        """
        self.config = config
        self.model_name = ""
        self.model: Optional[Any] = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.switch_model(model_name)

    def _clear_model(self) -> None:
        """Unload the current model and release CUDA cache where possible."""
        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _load_yolov5(self, device: str) -> Any:
        """Load YOLOv5s custom weights through torch.hub.

        Args:
            device: Device string requested by the safe loader.

        Returns:
            Any: Loaded YOLOv5 model.

        Raises:
            FileNotFoundError: If weights are missing.
        """
        weight_path = self.config.model.yolov5_weights
        if not weight_path.exists():
            raise FileNotFoundError("Missing YOLOv5 weights: %s" % weight_path)
        repo_dir = self.config.model.yolov5_repo_dir
        source = "local" if repo_dir.exists() else "github"
        repo = str(repo_dir) if repo_dir.exists() else "ultralytics/yolov5"
        model = torch.hub.load(repo, "custom", path=str(weight_path), source=source)
        model.to(device)
        model.float()
        model.conf = self.config.model.confidence_threshold
        model.iou = self.config.model.iou_threshold
        model.eval()
        return model

    def _load_yolov8(self, device: str) -> Any:
        """Load YOLOv8n custom weights through ultralytics.

        Args:
            device: Device string requested by the safe loader.

        Returns:
            Any: Loaded YOLOv8 model.

        Raises:
            FileNotFoundError: If weights are missing.
        """
        weight_path = self.config.model.yolov8_weights
        if not weight_path.exists():
            raise FileNotFoundError("Missing YOLOv8 weights: %s" % weight_path)
        from ultralytics import YOLO

        model = YOLO(str(weight_path))
        try:
            model.to(device)
        except AttributeError:
            logging.getLogger(__name__).debug("Ultralytics version does not expose model.to directly")
        return model

    def switch_model(self, model_name: str) -> None:
        """Switch to another detector model without keeping both in memory.

        Args:
            model_name: Target model name.

        Raises:
            ValueError: If the model name is unsupported.
        """
        if model_name not in self.config.model.available_models:
            raise ValueError("Unsupported model: %s" % model_name)
        if model_name == self.model_name and self.model is not None:
            return
        self._clear_model()
        preferred_device = "cuda" if torch.cuda.is_available() else "cpu"
        if model_name == "yolov5s":
            model, actual_device = load_model_safe(self._load_yolov5, preferred_device)
        else:
            model, actual_device = load_model_safe(self._load_yolov8, preferred_device)
        self.model = model
        self.model_name = model_name
        self.device = actual_device
        logging.getLogger(__name__).info("Loaded %s on %s in FP32 mode", model_name, actual_device)

    def next_model_name(self) -> str:
        """Return the alternate supported model name.

        Returns:
            str: The next model in the configured model list.
        """
        models = self.config.model.available_models
        index = models.index(self.model_name)
        return models[(index + 1) % len(models)]

    def predict(self, image_rgb: np.ndarray) -> List[Detection]:
        """Run detection on one preprocessed RGB image.

        Args:
            image_rgb: RGB image sized for the detector, normally 640x640.

        Returns:
            List[Detection]: Filtered detections.
        """
        if self.model is None:
            raise RuntimeError("Detector model is not loaded")
        try:
            if self.model_name == "yolov5s":
                detections = self._predict_yolov5(image_rgb)
            else:
                detections = self._predict_yolov8(image_rgb)
            if detections:
                return self._deduplicate_detections(detections, self.config.model.iou_threshold)
            if self.config.model.enable_heuristic_fallback:
                return self._heuristic_fallback(image_rgb)
            return []
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and self.device != "cpu":
                logging.getLogger(__name__).warning("CUDA OOM during inference; retrying on CPU")
                torch.cuda.empty_cache()
                self.switch_model(self.model_name)
                self.device = "cpu"
                if hasattr(self.model, "to"):
                    self.model.to("cpu")
                return self.predict(image_rgb)
            logging.getLogger(__name__).exception("Detector inference failed")
            return []
        except Exception as exc:
            logging.getLogger(__name__).exception("Detector inference failed: %s", exc)
            return []

    def _predict_yolov5(self, image_rgb: np.ndarray) -> List[Detection]:
        """Parse YOLOv5 model output.

        Args:
            image_rgb: RGB float32 or uint8 image.

        Returns:
            List[Detection]: Parsed detections.
        """
        inference_image = self._to_uint8_rgb(image_rgb)
        with torch.no_grad():
            results = self.model(inference_image, size=self.config.model.input_width)
        rows = results.xyxy[0].detach().cpu().numpy()
        detections: List[Detection] = []
        for row in rows:
            conf = float(row[4])
            if conf < self.config.model.confidence_threshold:
                continue
            class_id = int(row[5]) if len(row) > 5 else 0
            detections.append(
                Detection(
                    box=(int(row[0]), int(row[1]), int(row[2]), int(row[3])),
                    confidence=conf,
                    class_id=class_id,
                    label="license_plate",
                )
            )
        return detections

    def _predict_yolov8(self, image_rgb: np.ndarray) -> List[Detection]:
        """Parse YOLOv8 model output.

        Args:
            image_rgb: RGB float32 or uint8 image.

        Returns:
            List[Detection]: Parsed detections.
        """
        inference_image = self._to_uint8_rgb(image_rgb)
        results = self.model.predict(
            source=inference_image,
            imgsz=self.config.model.input_width,
            conf=self.config.model.confidence_threshold,
            iou=self.config.model.iou_threshold,
            device=self.device,
            verbose=False,
        )
        detections: List[Detection] = []
        for result in results:
            if result.boxes is None:
                continue
            boxes = result.boxes
            xyxy = boxes.xyxy.detach().cpu().numpy()
            confs = boxes.conf.detach().cpu().numpy()
            classes = boxes.cls.detach().cpu().numpy()
            for index, box in enumerate(xyxy):
                conf = float(confs[index])
                if conf < self.config.model.confidence_threshold:
                    continue
                detections.append(
                    Detection(
                        box=(int(box[0]), int(box[1]), int(box[2]), int(box[3])),
                        confidence=conf,
                        class_id=int(classes[index]),
                        label="license_plate",
                    )
                )
        return detections

    @staticmethod
    def _to_uint8_rgb(image_rgb: np.ndarray) -> np.ndarray:
        """Convert normalized RGB image to uint8 RGB if needed.

        Args:
            image_rgb: RGB image in float or uint8 format.

        Returns:
            np.ndarray: RGB uint8 image.
        """
        if image_rgb.dtype == np.uint8:
            return image_rgb
        clipped = np.clip(image_rgb * 255.0, 0, 255)
        return clipped.astype(np.uint8)

    def _heuristic_fallback(self, image_rgb: np.ndarray) -> List[Detection]:
        """Detect plate-like rectangles using classical contour heuristics.

        Args:
            image_rgb: Detector input image in RGB format.

        Returns:
            List[Detection]: One or more heuristic plate candidates.
        """
        image_uint8 = self._to_uint8_rgb(image_rgb)
        image_bgr = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2BGR)
        detections = self._edge_contour_candidates(image_bgr) + self._morphological_candidates(image_bgr)
        if not detections:
            return []
        return self._deduplicate_detections(detections, 0.25)[:2]

    def _edge_contour_candidates(self, image_bgr: np.ndarray) -> List[Detection]:
        """Generate plate candidates from bilateral filtering and edge contours.

        Args:
            image_bgr: Detector input image in BGR format.

        Returns:
            List[Detection]: Candidate heuristic detections.
        """
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        filtered = cv2.bilateralFilter(gray, 11, 17, 17)
        edges = cv2.Canny(filtered, 30, 200)
        contours, _ = cv2.findContours(edges.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        return self._score_contours(contours, image_bgr.shape[:2], "license_plate_heuristic")

    def _morphological_candidates(self, image_bgr: np.ndarray) -> List[Detection]:
        """Generate plate candidates from morphology, Sobel, and thresholding.

        This follows the same family of operations described in the referenced
        Indian-vehicle ANPR project: morphological transformation, Gaussian
        smoothing, thresholding, and Sobel-based edge emphasis.

        Args:
            image_bgr: Detector input image in BGR format.

        Returns:
            List[Detection]: Candidate heuristic detections.
        """
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        smoothed = cv2.GaussianBlur(gray, (5, 5), 0)
        rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
        blackhat = cv2.morphologyEx(smoothed, cv2.MORPH_BLACKHAT, rect_kernel)
        sobel_x = cv2.Sobel(blackhat, cv2.CV_32F, 1, 0, ksize=3)
        sobel_x = np.absolute(sobel_x)
        min_value = float(sobel_x.min())
        max_value = float(sobel_x.max())
        if max_value - min_value > 1e-6:
            sobel_x = (255.0 * (sobel_x - min_value) / (max_value - min_value)).astype(np.uint8)
        else:
            sobel_x = np.zeros_like(gray)
        closed = cv2.morphologyEx(sobel_x, cv2.MORPH_CLOSE, rect_kernel)
        _, thresholded = cv2.threshold(closed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresholded = cv2.morphologyEx(
            thresholded,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3)),
        )
        contours, _ = cv2.findContours(thresholded.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return self._score_contours(contours, image_bgr.shape[:2], "license_plate_morph")

    def _score_contours(
        self,
        contours: List[np.ndarray],
        image_shape: Tuple[int, int],
        label: str,
    ) -> List[Detection]:
        """Score contour candidates using geometric plate heuristics.

        Args:
            contours: Contours to evaluate.
            image_shape: Image height and width.
            label: Label assigned to emitted heuristic detections.

        Returns:
            List[Detection]: Scored candidate detections.
        """
        image_height, image_width = image_shape
        image_area = float(image_height * image_width)
        candidates: List[Tuple[float, Detection]] = []
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:25]:
            perimeter = cv2.arcLength(contour, True)
            approximation = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
            x, y, width, height = cv2.boundingRect(contour)
            if height <= 0 or width <= 0:
                continue
            aspect_ratio = float(width) / float(height)
            area = width * height
            if len(approximation) < 4:
                continue
            if aspect_ratio < 2.0 or aspect_ratio > 6.5:
                continue
            if area < 1200:
                continue
            if y < int(image_height * 0.05) or y > int(image_height * 0.90):
                continue
            fill_ratio = min(1.0, float(cv2.contourArea(contour)) / float(area))
            rectangularity = min(1.0, float(area) / max(cv2.contourArea(contour), 1.0))
            aspect_score = max(0.0, 1.0 - abs(aspect_ratio - 4.0) / 4.0)
            normalized_area = float(area) / image_area
            score = min(
                0.69,
                0.38 + (normalized_area * 4.0) + (aspect_score * 0.16) + (fill_ratio * 0.08) + (rectangularity * 0.07),
            )
            candidates.append(
                (
                    score,
                    Detection(
                        box=(x, y, x + width, y + height),
                        confidence=score,
                        class_id=0,
                        label=label,
                    ),
                )
            )
        candidates.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in candidates]

    def _deduplicate_detections(self, detections: List[Detection], iou_threshold: float) -> List[Detection]:
        """Suppress heavily overlapping detections with greedy NMS.

        Args:
            detections: Candidate detections.
            iou_threshold: IoU threshold for suppression.

        Returns:
            List[Detection]: Deduplicated detections sorted by confidence.
        """
        kept: List[Detection] = []
        for detection in sorted(detections, key=lambda item: item.confidence, reverse=True):
            overlaps = [self._iou(detection.box, existing.box) for existing in kept]
            if overlaps and max(overlaps) >= iou_threshold:
                continue
            kept.append(detection)
        return kept

    @staticmethod
    def _iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
        """Compute IoU for two xyxy boxes.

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

    def model_size_mb(self) -> float:
        """Return the active model weight file size in megabytes.

        Returns:
            float: Weight file size in MB, or 0.0 if missing.
        """
        weight_path = self.config.model_weight_map().get(self.model_name, Path())
        try:
            return float(weight_path.stat().st_size) / (1024.0 * 1024.0)
        except OSError:
            return 0.0
