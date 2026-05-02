"""Unit tests for OCR preprocessing and text cleanup."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import get_config
from ocr_engine import OCREngine


class OCREngineTestCase(unittest.TestCase):
    """Tests for OCR engine helpers without loading EasyOCR models."""

    def setUp(self) -> None:
        """Create an OCR engine instance without calling EasyOCR initialization."""
        self.engine = OCREngine.__new__(OCREngine)
        self.engine.config = get_config()
        self.engine.gpu_enabled = False
        self.engine.reader = None

    def test_clean_text_removes_non_plate_characters(self) -> None:
        """Verify OCR text cleanup keeps only uppercase alphanumeric characters."""
        self.assertEqual(self.engine.clean_text(" mh-12 ab 1234! "), "MH12AB1234")

    def test_is_valid_plate_requires_length_and_confidence(self) -> None:
        """Verify OCR confidence and length filters."""
        self.assertTrue(self.engine.is_valid_plate("MH12AB1234", 0.8))
        self.assertFalse(self.engine.is_valid_plate("ABC", 0.8))
        self.assertFalse(self.engine.is_valid_plate("MH12AB1234", 0.2))

    def test_preprocess_returns_upscaled_single_channel_image(self) -> None:
        """Verify preprocessing returns a denoised and upscaled grayscale image."""
        crop = np.zeros((20, 40, 3), dtype=np.uint8)
        crop[5:15, 10:30] = 255
        processed = self.engine.preprocess(crop)
        self.assertEqual(len(processed.shape), 2)
        self.assertEqual(processed.shape[0], 40)
        self.assertEqual(processed.shape[1], 80)

    def test_best_text_uses_highest_valid_confidence(self) -> None:
        """Verify best OCR result selection ignores invalid low-confidence candidates."""
        results = [
            (None, "bad", 0.9),
            (None, "mh12ab1234", 0.8),
            (None, "dl01zz9999", 0.7),
        ]
        self.assertEqual(self.engine._best_text(results), "MH12AB1234")


if __name__ == "__main__":
    unittest.main()
