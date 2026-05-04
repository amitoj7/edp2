"""EasyOCR wrapper with plate-focused preprocessing and regex cleanup."""

from collections import OrderedDict
import hashlib
import logging
import re
from typing import Dict, List, Optional, Tuple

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
        self.gpu_enabled = False
        self.reader = None
        self.cache: "OrderedDict[str, Tuple[str, float]]" = OrderedDict()

    def _ensure_reader(self) -> object:
        """Create the OCR reader on first use.

        Returns:
            object: Ready-to-use EasyOCR reader.
        """
        if self.reader is None:
            self.reader = self._create_reader(gpu=self._prefer_gpu())
        return self.reader

    def _prefer_gpu(self) -> bool:
        """Return whether OCR should try GPU initialization first.

        Returns:
            bool: True when CUDA appears available.
        """
        try:
            import torch

            return bool(torch.cuda.is_available())
        except Exception:
            return False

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

    def preprocess_variants(self, crop_bgr: np.ndarray) -> List[np.ndarray]:
        """Generate one or more OCR preprocessing variants for a crop.

        Args:
            crop_bgr: Cropped plate image in BGR format.

        Returns:
            List[np.ndarray]: Ordered list of candidate preprocessed images.
        """
        primary = self.preprocess(crop_bgr)
        variants = [primary]
        if not self.config.ocr.enable_multi_pass:
            return variants
        inverted = cv2.bitwise_not(primary)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(primary)
        variants.extend([inverted, enhanced])
        return variants

    def recognize(self, crop_bgr: np.ndarray) -> Tuple[str, float, Optional[np.ndarray]]:
        """Run OCR on a plate crop and return cleaned text.

        Args:
            crop_bgr: Cropped plate image in BGR format.

        Returns:
            Tuple[str, float, Optional[np.ndarray]]: Clean text, confidence, and preprocessed image.
        """
        try:
            if self.should_skip_ocr(crop_bgr):
                return "", 0.0, None
            best_text = ""
            best_confidence = 0.0
            best_processed: Optional[np.ndarray] = None
            for processed in self.preprocess_variants(crop_bgr):
                cache_key = self._cache_key(processed)
                cached = self._cache_get(cache_key)
                if cached is not None:
                    text = cached[0]
                    confidence = cached[1]
                else:
                    results = self._ensure_reader().readtext(
                        processed,
                        detail=1,
                        allowlist=self.config.ocr.allowlist,
                        paragraph=False,
                    )
                    text = self._best_text(results)
                    confidence = self._best_confidence(results)
                    self._cache_set(cache_key, (text, confidence))
                if confidence > best_confidence:
                    best_text = text
                    best_confidence = confidence
                    best_processed = processed
                if confidence >= self.config.ocr.accept_confidence:
                    break
            return best_text, best_confidence, best_processed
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

    def should_skip_ocr(self, crop_bgr: np.ndarray) -> bool:
        """Return whether a crop is too small to OCR efficiently.

        Args:
            crop_bgr: Cropped BGR image.

        Returns:
            bool: True when OCR should be skipped.
        """
        if crop_bgr is None or crop_bgr.size == 0:
            return True
        height, width = crop_bgr.shape[:2]
        if width < self.config.ocr.min_crop_width:
            return True
        if height < self.config.ocr.min_crop_height:
            return True
        return False

    def _cache_key(self, processed: np.ndarray) -> str:
        """Build a stable OCR cache key from a processed crop.

        Args:
            processed: Preprocessed OCR image.

        Returns:
            str: Content-derived cache key.
        """
        reduced = cv2.resize(processed, (32, 16), interpolation=cv2.INTER_AREA)
        return hashlib.sha1(reduced.tobytes()).hexdigest()

    def _cache_get(self, cache_key: str) -> Optional[Tuple[str, float]]:
        """Return a cached OCR result and refresh its recency.

        Args:
            cache_key: Key generated from the processed crop.

        Returns:
            Optional[Tuple[str, float]]: Cached text and confidence if present.
        """
        if cache_key not in self.cache:
            return None
        value = self.cache.pop(cache_key)
        self.cache[cache_key] = value
        return value

    def _cache_set(self, cache_key: str, value: Tuple[str, float]) -> None:
        """Store an OCR result in the bounded cache.

        Args:
            cache_key: Key generated from the processed crop.
            value: OCR text and confidence.
        """
        if cache_key in self.cache:
            self.cache.pop(cache_key)
        self.cache[cache_key] = value
        while len(self.cache) > self.config.ocr.cache_size:
            self.cache.popitem(last=False)

    def _best_text(self, results: List[Tuple[object, str, float]]) -> str:
        """Select and clean the best OCR text from EasyOCR results.

        Args:
            results: EasyOCR output tuples.

        Returns:
            str: Cleaned Indian plate candidate, or empty string.
        """
        best_text, _ = self._best_candidate(results)
        return best_text

    def _best_confidence(self, results: List[Tuple[object, str, float]]) -> float:
        """Return the confidence associated with the best valid OCR result.

        Args:
            results: EasyOCR output tuples.

        Returns:
            float: Confidence value, or 0.0 if no valid result exists.
        """
        _, confidence = self._best_candidate(results)
        return confidence

    def _best_candidate(self, results: List[Tuple[object, str, float]]) -> Tuple[str, float]:
        """Select the best valid OCR candidate, including joined-token variants.

        Args:
            results: EasyOCR output tuples.

        Returns:
            Tuple[str, float]: Best normalized text and confidence.
        """
        best_confidence = 0.0
        best_text = ""
        texts: List[str] = []
        confidences: List[float] = []
        for result in results:
            if len(result) < 3:
                continue
            raw_text = str(result[1])
            confidence = float(result[2])
            texts.append(raw_text)
            confidences.append(confidence)
            text = self.normalize_plate(raw_text)
            if confidence > best_confidence and self.is_valid_plate(text, confidence):
                best_text = text
                best_confidence = confidence
        if texts:
            joined = "".join(texts)
            joined_confidence = max(confidences) if confidences else 0.0
            text = self.normalize_plate(joined)
            if joined_confidence > best_confidence and self.is_valid_plate(text, joined_confidence):
                best_text = text
                best_confidence = joined_confidence
        return best_text, best_confidence

    def clean_text(self, text: str) -> str:
        """Normalize OCR text to uppercase alphanumeric plate characters.

        Args:
            text: Raw OCR text.

        Returns:
            str: Cleaned text containing only A-Z and 0-9.
        """
        normalized = text.upper().replace(" ", "")
        return re.sub(r"[^A-Z0-9]", "", normalized)

    def normalize_plate(self, text: str) -> str:
        """Normalize OCR text toward known Indian registration patterns.

        Args:
            text: Raw or partially cleaned OCR text.

        Returns:
            str: Best-effort normalized plate text.
        """
        cleaned = self.clean_text(text)
        if not cleaned:
            return ""
        normalized = self._normalize_standard_plate(cleaned)
        if normalized:
            return normalized
        normalized = self._normalize_bharat_plate(cleaned)
        if normalized:
            return normalized
        return cleaned

    def _normalize_standard_plate(self, text: str) -> str:
        """Normalize a standard Indian registration candidate.

        Args:
            text: Cleaned OCR text.

        Returns:
            str: Normalized standard-format plate or empty string.
        """
        compact = text[:10]
        if len(compact) < 8 or len(compact) > 10:
            return ""
        for series_len in [2, 1]:
            expected_length = 2 + 2 + series_len + 4
            if len(compact) != expected_length:
                continue
            state = self._normalize_chars(compact[0:2], "LL")
            district = self._normalize_chars(compact[2:4], "DD")
            series = self._normalize_chars(compact[4:4 + series_len], "L" * series_len)
            number = self._normalize_chars(compact[4 + series_len:4 + series_len + 4], "DDDD")
            candidate = state + district + series + number
            if self._is_valid_state_code(state) and re.match(r"^[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}$", candidate):
                return candidate
        return ""

    def _normalize_bharat_plate(self, text: str) -> str:
        """Normalize a Bharat-series registration candidate.

        Args:
            text: Cleaned OCR text.

        Returns:
            str: Normalized BH-series plate or empty string.
        """
        compact = text[:10]
        if len(compact) not in [8, 9, 10]:
            return ""
        if len(compact) == 8:
            tail_lengths = [1]
        elif len(compact) == 9:
            tail_lengths = [1, 2]
        else:
            tail_lengths = [2]
        for tail_len in tail_lengths:
            if len(compact) != 2 + 2 + 4 + tail_len:
                continue
            year = self._normalize_chars(compact[0:2], "DD")
            bh = self._normalize_chars(compact[2:4], "LL")
            number = self._normalize_chars(compact[4:8], "DDDD")
            suffix = self._normalize_chars(compact[8:8 + tail_len], "L" * tail_len)
            candidate = year + bh + number + suffix
            if bh == "BH" and re.match(r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$", candidate):
                return candidate
        return ""

    def _normalize_chars(self, text: str, pattern: str) -> str:
        """Normalize characters by expected letter/digit positions.

        Args:
            text: Input text to normalize.
            pattern: Position pattern using `L` for letters and `D` for digits.

        Returns:
            str: Position-normalized string.
        """
        digit_from_letter = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6"}
        letter_from_digit = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "8": "B"}
        output = []
        for index, char in enumerate(text):
            expected = pattern[index]
            if expected == "D":
                output.append(digit_from_letter.get(char, char))
            else:
                output.append(letter_from_digit.get(char, char))
        return "".join(output)

    def _is_valid_state_code(self, code: str) -> bool:
        """Check whether a two-letter code is a known Indian state or UT code.

        Args:
            code: Two-letter state code candidate.

        Returns:
            bool: True when the code is known.
        """
        return code in self.config.ocr.state_codes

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
        if re.match(r"^[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}$", text):
            return self._is_valid_state_code(text[:2])
        if re.match(r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$", text):
            return True
        return False
