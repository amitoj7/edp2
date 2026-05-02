"""EasyOCR wrapper with plate-focused preprocessing and regex cleanup."""

import logging
import re
from typing import List, Optional, Tuple

import cv2
import numpy as np

from config import AppConfig

class OCREngine:
    """License plate OCR engine with GPU-to-CPU fallback."""

    def __init__(self, config: AppConfig) -> None:
        """Initialize EasyOCR reader.

        Args:
            config: Application configuration.
        """
        self.config = config
        self.gpu_enabled = True
        self.reader = self._create_reader(gpu=True)

    def _create_reader(self, gpu: bool) -> object:
        """Create an EasyOCR reader with fallback on initialization failure.

        Args:
            gpu: Whether EasyOCR should attempt GPU execution.

        Returns:
            object: EasyOCR Reader instance.

        Raises:
            RuntimeError: If both GPU and CPU initialization fail.
        """
        import easyocr

        try:
            reader = easyocr.Reader(self.config.ocr.languages, gpu=gpu, verbose=False)
            self.gpu_enabled = gpu
            logging.getLogger(__name__).info("EasyOCR initialized with gpu=%s", gpu)
            return reader
        except Exception as exc:
            if gpu:
                logging.getLogger(__name__).warning("EasyOCR GPU init failed, falling back to CPU: %s", exc)
                return self._create_reader(gpu=False)
            raise RuntimeError("EasyOCR CPU initialization failed: %s" % exc)

    def preprocess(self, crop_bgr: np.ndarray) -> np.ndarray:
        """Prepare a cropped plate image for OCR.

        Pipeline: grayscale, Otsu threshold, denoise, 2x cubic upscale, sharpen.

        Args:
            crop_bgr: Cropped plate image in BGR format.

        Returns:
            np.ndarray: Preprocessed single-channel image.

        Raises:
            ValueError: If the crop is empty.
        """
        if crop_bgr is None or crop_bgr.size == 0:
            raise ValueError("Cannot OCR an empty crop")
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        _, thresholded = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        denoised = cv2.fastNlMeansDenoising(thresholded, None, 30, 7, 21)
        scale = self.config.ocr.upscale_factor
        upscaled = cv2.resize(
            denoised,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC,
        )
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
        return cv2.filter2D(upscaled, -1, kernel)

    def recognize(self, crop_bgr: np.ndarray) -> Tuple[str, float, Optional[np.ndarray]]:
        """Run OCR on a plate crop and return cleaned text.

        Args:
            crop_bgr: Cropped plate image in BGR format.

        Returns:
            Tuple[str, float, Optional[np.ndarray]]: Clean text, confidence, and preprocessed image.
        """
        try:
            processed = self.preprocess(crop_bgr)
            results = self.reader.readtext(
                processed,
                detail=1,
                allowlist=self.config.ocr.allowlist,
                paragraph=False,
            )
            return self._best_text(results), self._best_confidence(results), processed
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and self.gpu_enabled:
                logging.getLogger(__name__).warning("EasyOCR CUDA OOM; rebuilding OCR reader on CPU")
                self.reader = self._create_reader(gpu=False)
                return self.recognize(crop_bgr)
            logging.getLogger(__name__).exception("OCR failed")
            return "", 0.0, None
        except Exception as exc:
            logging.getLogger(__name__).exception("OCR failed: %s", exc)
            return "", 0.0, None

    def _best_text(self, results: List[Tuple[object, str, float]]) -> str:
        """Select and clean the best OCR text from EasyOCR results.

        Args:
            results: EasyOCR output tuples.

        Returns:
            str: Cleaned Indian plate candidate, or empty string.
        """
        best_text = ""
        best_confidence = 0.0
        for result in results:
            if len(result) < 3:
                continue
            text = self.clean_text(str(result[1]))
            confidence = float(result[2])
            if confidence > best_confidence and self.is_valid_plate(text, confidence):
                best_text = text
                best_confidence = confidence
        return best_text

    def _best_confidence(self, results: List[Tuple[object, str, float]]) -> float:
        """Return the confidence associated with the best valid OCR result.

        Args:
            results: EasyOCR output tuples.

        Returns:
            float: Confidence value, or 0.0 if no valid result exists.
        """
        best_confidence = 0.0
        for result in results:
            if len(result) < 3:
                continue
            text = self.clean_text(str(result[1]))
            confidence = float(result[2])
            if confidence > best_confidence and self.is_valid_plate(text, confidence):
                best_confidence = confidence
        return best_confidence

    def clean_text(self, text: str) -> str:
        """Normalize OCR text to uppercase alphanumeric plate characters.

        Args:
            text: Raw OCR text.

        Returns:
            str: Cleaned text containing only A-Z and 0-9.
        """
        normalized = text.upper().replace(" ", "")
        return re.sub(r"[^A-Z0-9]", "", normalized)

    def is_valid_plate(self, text: str, confidence: float) -> bool:
        """Validate plate text length and confidence.

        Args:
            text: Cleaned plate text.
            confidence: OCR confidence.

        Returns:
            bool: True when text should be accepted.
        """
        if confidence < self.config.ocr.min_confidence:
            return False
        if len(text) < self.config.ocr.min_text_length:
            return False
        return re.match(r"^[A-Z0-9]+$", text) is not None
