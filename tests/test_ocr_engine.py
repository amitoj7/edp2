"""Unit tests for OCR preprocessing and text cleanup."""

from collections import OrderedDict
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
        self.engine.cache = OrderedDict()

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

    def test_normalize_plate_repairs_common_ocr_confusions(self) -> None:
        """Verify OCR confusion pairs are normalized into valid Indian plates."""
        self.assertEqual(self.engine.normalize_plate("MH12A81234"), "MH12AB1234")
        self.assertEqual(self.engine.normalize_plate("2IBH3456A"), "21BH3456A")

    def test_best_candidate_can_join_split_tokens(self) -> None:
        """Verify split OCR tokens can be joined into one valid plate."""
        results = [
            (None, "MH12", 0.82),
            (None, "AB1234", 0.82),
        ]
        self.assertEqual(self.engine._best_text(results), "MH12AB1234")

    def test_should_skip_ocr_rejects_small_crops(self) -> None:
        """Verify OCR is skipped for very small candidate crops."""
        crop = np.zeros((10, 20, 3), dtype=np.uint8)
        self.assertTrue(self.engine.should_skip_ocr(crop))

    def test_recognize_uses_cache_for_repeat_crops(self) -> None:
        """Verify repeated OCR on the same crop reuses the cached result."""
        calls = {"count": 0}

        class DummyReader:
            """Simple OCR reader stub for caching tests."""

            def readtext(self, image, detail=1, allowlist=None, paragraph=False):
                """Return a deterministic OCR result and count invocations.

                Args:
                    image: Preprocessed OCR image.
                    detail: EasyOCR detail flag.
                    allowlist: Allowed characters.
                    paragraph: Paragraph mode flag.

                Returns:
                    list: One OCR tuple.
                """
                calls["count"] += 1
                return [(None, "MH12AB1234", 0.91)]

        self.engine.reader = DummyReader()
        crop = np.zeros((30, 80, 3), dtype=np.uint8)
        first = self.engine.recognize(crop)
        second = self.engine.recognize(crop)
        self.assertEqual(first[0], "MH12AB1234")
        self.assertEqual(second[0], "MH12AB1234")
        self.assertEqual(calls["count"], 1)

    def test_preprocess_variants_returns_multiple_images_when_enabled(self) -> None:
        """Verify OCR can generate multiple preprocessing variants for harder crops."""
        crop = np.zeros((30, 80, 3), dtype=np.uint8)
        variants = self.engine.preprocess_variants(crop)
        self.assertGreaterEqual(len(variants), 2)


if __name__ == "__main__":
    unittest.main()
