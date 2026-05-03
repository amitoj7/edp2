"""Unit tests for detector model switching without loading real weights."""

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import get_config
from detector import Detection, PlateDetector


class DummyModel:
    """Minimal dummy model used for detector unit tests."""

    def to(self, device: str) -> "DummyModel":
        """Pretend to move model to a device.

        Args:
            device: Target device.

        Returns:
            DummyModel: This instance.
        """
        return self


class DetectorTestCase(unittest.TestCase):
    """Tests for detector model management."""

    def test_switch_model_unloads_previous_model(self) -> None:
        """Verify model switch changes active model name."""
        config = get_config()
        with mock.patch.object(PlateDetector, "_load_yolov5", return_value=DummyModel()):
            with mock.patch.object(PlateDetector, "_load_yolov8", return_value=DummyModel()):
                detector = PlateDetector(config, "yolov5s")
                self.assertEqual(detector.model_name, "yolov5s")
                detector.switch_model("yolov8n")
                self.assertEqual(detector.model_name, "yolov8n")

    def test_next_model_name_returns_alternate(self) -> None:
        """Verify model switcher cycles through configured models."""
        config = get_config()
        with mock.patch.object(PlateDetector, "_load_yolov5", return_value=DummyModel()):
            detector = PlateDetector(config, "yolov5s")
            self.assertEqual(detector.next_model_name(), "yolov8n")

    def test_to_uint8_rgb_converts_normalized_float(self) -> None:
        """Verify normalized float detector input converts to uint8 RGB."""
        image = np.ones((4, 4, 3), dtype=np.float32)
        converted = PlateDetector._to_uint8_rgb(image)
        self.assertEqual(str(converted.dtype), "uint8")
        self.assertEqual(int(converted[0, 0, 0]), 255)

    def test_detection_dataclass_holds_box_and_confidence(self) -> None:
        """Verify Detection stores parsed model output."""
        detection = Detection((1, 2, 3, 4), 0.75, 0, "license_plate")
        self.assertEqual(detection.box, (1, 2, 3, 4))
        self.assertAlmostEqual(detection.confidence, 0.75)

    def test_deduplicate_detections_removes_overlap(self) -> None:
        """Verify NMS keeps the strongest overlapping detection."""
        config = get_config()
        with mock.patch.object(PlateDetector, "_load_yolov8", return_value=DummyModel()):
            detector = PlateDetector(config, "yolov8n")
        detections = [
            Detection((10, 10, 100, 40), 0.9, 0, "license_plate"),
            Detection((12, 12, 98, 38), 0.8, 0, "license_plate"),
            Detection((150, 50, 220, 90), 0.7, 0, "license_plate"),
        ]
        kept = detector._deduplicate_detections(detections, 0.3)
        self.assertEqual(len(kept), 2)
        self.assertAlmostEqual(kept[0].confidence, 0.9)


if __name__ == "__main__":
    unittest.main()
