"""YOLOv5s and YOLOv8n detector abstraction for license plates."""

import gc
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple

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
                return self._predict_yolov5(image_rgb)
            return self._predict_yolov8(image_rgb)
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
