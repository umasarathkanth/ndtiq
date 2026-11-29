import os
import unittest
from unittest.mock import patch

import httpx

from app.ocr.client import (
    DEFAULT_OCR_SERVICE_URL,
    OCRResponseError,
    OCRResult,
    OCRServiceConnectionError,
    OCRServiceHTTPError,
    OCRServiceTimeoutError,
    TimedOCRResult,
    OCRWord,
    BoundingBox,
    recognize_image,
    recognize_image_with_timings,
)
from app.preprocessing.image_processor import (
    ImagePreprocessingError,
    ImageTransform,
    PreprocessedImage,
)

OCR_RESPONSE = {
    "text": "NDT REPORT",
    "words": [
        {
            "text": "NDT",
            "confidence": 93.5,
            "bounding_box": {"x": 8, "y": 10, "width": 42, "height": 12},
        },
        {
            "text": "REPORT",
            "confidence": None,
            "bounding_box": {"x": 55, "y": 10, "width": 58, "height": 12},
        },
    ],
    "word_count": 2,
}
SOURCE_IMAGE = b"encoded source image"
PROCESSED_PNG = b"processed PNG"


def identity_preprocessed(image_bytes: bytes = PROCESSED_PNG) -> PreprocessedImage:
    return PreprocessedImage(
        image_bytes=image_bytes,
        transform=ImageTransform(
            source_width_px=200,
            source_height_px=100,
            processed_width_px=200,
            processed_height_px=100,
            exif_orientation=1,
            deskew_correction_degrees=0,
            deskew_status="not_needed",
            source_to_processed=(1, 0, 0, 0, 1, 0),
        ),
    )


class OCRClientTests(unittest.TestCase):
    def test_corrected_orientation_boxes_map_back_to_source_coordinates(self) -> None:
        response = httpx.Response(
            200,
            json={
                "text": "UT",
                "words": [
                    {
                        "text": "UT",
                        "confidence": 90,
                        "bounding_box": {
                            "x": 40,
                            "y": 10,
                            "width": 10,
                            "height": 10,
                        },
                    }
                ],
                "word_count": 1,
            },
            request=httpx.Request("POST", f"{DEFAULT_OCR_SERVICE_URL}/ocr"),
        )
        preprocessed = PreprocessedImage(
            image_bytes=PROCESSED_PNG,
            transform=ImageTransform(
                source_width_px=120,
                source_height_px=60,
                processed_width_px=60,
                processed_height_px=120,
                exif_orientation=6,
                deskew_correction_degrees=0,
                deskew_status="orientation_only",
                source_to_processed=(0, -1, 60, 1, 0, 0),
            ),
        )

        with patch(
            "app.ocr.client.preprocess_image_with_metadata",
            return_value=preprocessed,
        ):
            with patch("app.ocr.client.httpx.post", return_value=response):
                result = recognize_image_with_timings(SOURCE_IMAGE)

        self.assertEqual(
            result.result.words[0].bounding_box,
            BoundingBox(x=10, y=10, width=10, height=10),
        )
        self.assertEqual(result.preprocessing_transform, preprocessed.transform)

    def test_rejects_ocr_boxes_outside_processed_image(self) -> None:
        response_payload = dict(OCR_RESPONSE)
        response_payload["words"] = [
            {
                **OCR_RESPONSE["words"][0],
                "bounding_box": {"x": 195, "y": 10, "width": 10, "height": 12},
            }
        ]
        response_payload["word_count"] = 1
        response = httpx.Response(
            200,
            json=response_payload,
            request=httpx.Request("POST", f"{DEFAULT_OCR_SERVICE_URL}/ocr"),
        )

        with patch(
            "app.ocr.client.preprocess_image_with_metadata",
            return_value=identity_preprocessed(),
        ):
            with patch("app.ocr.client.httpx.post", return_value=response):
                with self.assertRaisesRegex(
                    ImagePreprocessingError,
                    "outside the processed image",
                ):
                    recognize_image(SOURCE_IMAGE)

    def test_preprocesses_before_request_and_returns_structured_response(self) -> None:
        calls = []
        request = httpx.Request("POST", "http://ocr.example.test/api/ocr")
        response = httpx.Response(200, json=OCR_RESPONSE, request=request)

        def fake_preprocess(image_bytes: bytes) -> PreprocessedImage:
            calls.append(("preprocess", image_bytes))
            return identity_preprocessed()

        def fake_post(url: str, **kwargs: object) -> httpx.Response:
            calls.append(("http", url, kwargs))
            return response

        with patch.dict(os.environ, {"NDTIQ_OCR_SERVICE_URL": "http://ocr.example.test/api/"}):
            with patch(
                "app.ocr.client.preprocess_image_with_metadata",
                side_effect=fake_preprocess,
            ):
                with patch("app.ocr.client.httpx.post", side_effect=fake_post) as post:
                    result = recognize_image(SOURCE_IMAGE)

        self.assertEqual([call[0] for call in calls], ["preprocess", "http"])
        self.assertEqual(calls[0], ("preprocess", SOURCE_IMAGE))
        post.assert_called_once_with(
            "http://ocr.example.test/api/ocr",
            files={"file": ("processed.png", PROCESSED_PNG, "image/png")},
            timeout=30.0,
            trust_env=False,
        )
        self.assertEqual(
            result,
            OCRResult(
                text="NDT REPORT",
                words=(
                    OCRWord(
                        text="NDT",
                        confidence=93.5,
                        bounding_box=BoundingBox(x=8, y=10, width=42, height=12),
                    ),
                    OCRWord(
                        text="REPORT",
                        confidence=None,
                        bounding_box=BoundingBox(x=55, y=10, width=58, height=12),
                    ),
                ),
                word_count=2,
            ),
        )

    def test_timed_recognition_measures_preprocessing_and_ocr_separately(self) -> None:
        response = httpx.Response(
            200,
            json=OCR_RESPONSE,
            request=httpx.Request("POST", f"{DEFAULT_OCR_SERVICE_URL}/ocr"),
        )
        times = iter([0, 2_000_000, 3_000_000, 7_000_000])
        with patch("app.ocr.client.perf_counter_ns", side_effect=lambda: next(times)):
            with patch(
                "app.ocr.client.preprocess_image_with_metadata",
                return_value=identity_preprocessed(),
            ) as preprocess:
                with patch("app.ocr.client.httpx.post", return_value=response) as post:
                    result = recognize_image_with_timings(SOURCE_IMAGE)

        preprocess.assert_called_once_with(SOURCE_IMAGE)
        post.assert_called_once()
        self.assertIsInstance(result, TimedOCRResult)
        self.assertEqual(result.preprocessing_duration_ms, 2)
        self.assertEqual(result.ocr_duration_ms, 4)
        self.assertEqual(result.result.text, "NDT REPORT")

    def test_uses_default_service_url_when_environment_value_is_empty(self) -> None:
        response = httpx.Response(
            200,
            json=OCR_RESPONSE,
            request=httpx.Request("POST", f"{DEFAULT_OCR_SERVICE_URL}/ocr"),
        )
        with patch.dict(os.environ, {"NDTIQ_OCR_SERVICE_URL": ""}):
            with patch(
                "app.ocr.client.preprocess_image_with_metadata",
                return_value=identity_preprocessed(),
            ):
                with patch("app.ocr.client.httpx.post", return_value=response) as post:
                    recognize_image(SOURCE_IMAGE)

        self.assertEqual(post.call_args.args[0], f"{DEFAULT_OCR_SERVICE_URL}/ocr")

    def test_raises_connection_error(self) -> None:
        request = httpx.Request("POST", f"{DEFAULT_OCR_SERVICE_URL}/ocr")
        with patch(
            "app.ocr.client.preprocess_image_with_metadata",
            return_value=identity_preprocessed(),
        ):
            with patch(
                "app.ocr.client.httpx.post",
                side_effect=httpx.ConnectError("connection refused", request=request),
            ):
                with self.assertRaises(OCRServiceConnectionError):
                    recognize_image(SOURCE_IMAGE)

    def test_raises_timeout_error(self) -> None:
        with patch(
            "app.ocr.client.preprocess_image_with_metadata",
            return_value=identity_preprocessed(),
        ):
            with patch(
                "app.ocr.client.httpx.post",
                side_effect=httpx.ReadTimeout("request timed out"),
            ):
                with self.assertRaises(OCRServiceTimeoutError):
                    recognize_image(SOURCE_IMAGE)

    def test_raises_http_error_without_exposing_response_body(self) -> None:
        response = httpx.Response(
            503,
            json={"detail": "internal service detail"},
            request=httpx.Request("POST", f"{DEFAULT_OCR_SERVICE_URL}/ocr"),
        )
        with patch(
            "app.ocr.client.preprocess_image_with_metadata",
            return_value=identity_preprocessed(),
        ):
            with patch("app.ocr.client.httpx.post", return_value=response):
                with self.assertRaises(OCRServiceHTTPError) as raised:
                    recognize_image(SOURCE_IMAGE)

        self.assertEqual(raised.exception.status_code, 503)
        self.assertNotIn("internal service detail", str(raised.exception))

    def test_rejects_invalid_json_response(self) -> None:
        response = httpx.Response(
            200,
            content=b"not JSON",
            request=httpx.Request("POST", f"{DEFAULT_OCR_SERVICE_URL}/ocr"),
        )
        with patch(
            "app.ocr.client.preprocess_image_with_metadata",
            return_value=identity_preprocessed(),
        ):
            with patch("app.ocr.client.httpx.post", return_value=response):
                with self.assertRaisesRegex(OCRResponseError, "invalid JSON"):
                    recognize_image(SOURCE_IMAGE)

    def test_rejects_unexpected_response_structure(self) -> None:
        unexpected_response = {
            "text": "NDT",
            "words": [],
            "word_count": 1,
        }
        response = httpx.Response(
            200,
            json=unexpected_response,
            request=httpx.Request("POST", f"{DEFAULT_OCR_SERVICE_URL}/ocr"),
        )
        with patch(
            "app.ocr.client.preprocess_image_with_metadata",
            return_value=identity_preprocessed(),
        ):
            with patch("app.ocr.client.httpx.post", return_value=response):
                with self.assertRaisesRegex(OCRResponseError, "word_count"):
                    recognize_image(SOURCE_IMAGE)


if __name__ == "__main__":
    unittest.main()
