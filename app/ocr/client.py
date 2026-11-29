import math
import os
from dataclasses import dataclass
from time import perf_counter_ns

import httpx

from app.preprocessing.image_processor import (
    ImageTransform,
    preprocess_image_with_metadata,
)

OCR_SERVICE_URL_ENV = "NDTIQ_OCR_SERVICE_URL"
DEFAULT_OCR_SERVICE_URL = "http://127.0.0.1:8001"
_REQUEST_TIMEOUT_SECONDS = 30.0


class OCRClientError(RuntimeError):
    """Base class for OCR client failures."""


class OCRServiceConnectionError(OCRClientError):
    """Raised when the OCR service cannot be reached."""


class OCRServiceTimeoutError(OCRClientError):
    """Raised when the OCR service does not respond before the timeout."""


class OCRServiceHTTPError(OCRClientError):
    """Raised when the OCR service returns an unsuccessful HTTP status."""

    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        super().__init__(f"OCR service returned HTTP {status_code}.")


class OCRResponseError(OCRClientError):
    """Raised when the OCR service response is invalid or unexpected."""


@dataclass(frozen=True)
class BoundingBox:
    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class OCRWord:
    text: str
    confidence: float | None
    bounding_box: BoundingBox


@dataclass(frozen=True)
class OCRResult:
    text: str
    words: tuple[OCRWord, ...]
    word_count: int


@dataclass(frozen=True)
class TimedOCRResult:
    result: OCRResult
    preprocessing_duration_ms: int
    ocr_duration_ms: int
    preprocessing_transform: ImageTransform | None = None


def _require_integer(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise OCRResponseError(f"OCR response field '{field_name}' must be an integer.")
    return value


def _parse_ocr_response(payload: object) -> OCRResult:
    if not isinstance(payload, dict):
        raise OCRResponseError("OCR service returned an unexpected response.")

    text = payload.get("text")
    raw_words = payload.get("words")
    word_count = payload.get("word_count")
    if not isinstance(text, str) or not isinstance(raw_words, list):
        raise OCRResponseError("OCR service returned an unexpected response.")
    word_count = _require_integer(word_count, "word_count")
    if word_count != len(raw_words):
        raise OCRResponseError("OCR response word_count does not match its words.")

    words = []
    for index, raw_word in enumerate(raw_words):
        prefix = f"words[{index}]"
        if not isinstance(raw_word, dict) or not isinstance(raw_word.get("text"), str):
            raise OCRResponseError(f"OCR response field '{prefix}.text' is invalid.")

        confidence = raw_word.get("confidence")
        if confidence is not None:
            if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
                raise OCRResponseError(
                    f"OCR response field '{prefix}.confidence' is invalid."
                )
            confidence = float(confidence)
            if not math.isfinite(confidence) or not 0 <= confidence <= 100:
                raise OCRResponseError(
                    f"OCR response field '{prefix}.confidence' is invalid."
                )

        raw_box = raw_word.get("bounding_box")
        if not isinstance(raw_box, dict):
            raise OCRResponseError(
                f"OCR response field '{prefix}.bounding_box' is invalid."
            )
        coordinates = {
            name: _require_integer(raw_box.get(name), f"{prefix}.bounding_box.{name}")
            for name in ("x", "y", "width", "height")
        }
        if (
            coordinates["x"] < 0
            or coordinates["y"] < 0
            or coordinates["width"] <= 0
            or coordinates["height"] <= 0
        ):
            raise OCRResponseError(
                f"OCR response field '{prefix}.bounding_box' is invalid."
            )

        words.append(
            OCRWord(
                text=raw_word["text"],
                confidence=confidence,
                bounding_box=BoundingBox(**coordinates),
            )
        )

    return OCRResult(text=text, words=tuple(words), word_count=word_count)


def _recognize_processed_image(processed_image: bytes) -> OCRResult:
    service_url = os.getenv(OCR_SERVICE_URL_ENV) or DEFAULT_OCR_SERVICE_URL
    endpoint = f"{service_url.rstrip('/')}/ocr"

    try:
        response = httpx.post(
            endpoint,
            files={"file": ("processed.png", processed_image, "image/png")},
            timeout=_REQUEST_TIMEOUT_SECONDS,
            trust_env=False,
        )
    except httpx.TimeoutException as exc:
        raise OCRServiceTimeoutError("OCR service request timed out.") from exc
    except httpx.RequestError as exc:
        raise OCRServiceConnectionError("Could not connect to the OCR service.") from exc

    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise OCRServiceHTTPError(exc.response.status_code) from exc

    try:
        payload = response.json()
    except ValueError as exc:
        raise OCRResponseError("OCR service returned invalid JSON.") from exc

    return _parse_ocr_response(payload)


def recognize_image_with_timings(image_bytes: bytes) -> TimedOCRResult:
    """Preprocess once, call OCR, and report measured phase durations."""
    preprocessing_started = perf_counter_ns()
    preprocessed = preprocess_image_with_metadata(image_bytes)
    preprocessing_duration_ms = max(
        0,
        round((perf_counter_ns() - preprocessing_started) / 1_000_000),
    )

    ocr_started = perf_counter_ns()
    result = _recognize_processed_image(preprocessed.image_bytes)
    ocr_duration_ms = max(
        0,
        round((perf_counter_ns() - ocr_started) / 1_000_000),
    )
    return TimedOCRResult(
        result=_map_result_to_source(result, preprocessed.transform),
        preprocessing_duration_ms=preprocessing_duration_ms,
        ocr_duration_ms=ocr_duration_ms,
        preprocessing_transform=preprocessed.transform,
    )


def recognize_image(image_bytes: bytes) -> OCRResult:
    """Preprocess image bytes and return the OCR service's structured result."""
    return recognize_image_with_timings(image_bytes).result


def _map_result_to_source(
    result: OCRResult,
    transform: ImageTransform,
) -> OCRResult:
    words = []
    for word in result.words:
        x, y, width, height = transform.to_source_box(
            word.bounding_box.x,
            word.bounding_box.y,
            word.bounding_box.width,
            word.bounding_box.height,
        )
        words.append(
            OCRWord(
                text=word.text,
                confidence=word.confidence,
                bounding_box=BoundingBox(x=x, y=y, width=width, height=height),
            )
        )
    return OCRResult(text=result.text, words=tuple(words), word_count=result.word_count)
