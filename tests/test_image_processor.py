import unittest

import cv2
import numpy as np

from app.preprocessing.image_processor import (
    ImagePreprocessingError,
    preprocess_image,
)


class PreprocessImageTests(unittest.TestCase):
    def setUp(self) -> None:
        image = np.full((160, 480, 3), 255, dtype=np.uint8)
        cv2.putText(
            image,
            "NDT REPORT 12345",
            (12, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
        self.source_image = image
        success, encoded_image = cv2.imencode(".png", image)
        self.assertTrue(success)
        self.image_bytes = encoded_image.tobytes()
        self.image_shape = image.shape[:2]

    def _preprocess_generated_image(self, image: np.ndarray) -> np.ndarray:
        success, encoded_image = cv2.imencode(".png", image)
        self.assertTrue(success)

        processed_bytes = preprocess_image(encoded_image.tobytes())
        processed_image = cv2.imdecode(
            np.frombuffer(processed_bytes, dtype=np.uint8),
            cv2.IMREAD_UNCHANGED,
        )
        if processed_image is None:
            self.fail("Processed output could not be decoded by OpenCV.")
        return processed_image

    def test_preprocesses_image_to_decodable_binary_png_without_changing_input(self) -> None:
        original_bytes = self.image_bytes

        processed_bytes = preprocess_image(self.image_bytes)

        self.assertTrue(processed_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
        processed_image = cv2.imdecode(
            np.frombuffer(processed_bytes, dtype=np.uint8),
            cv2.IMREAD_UNCHANGED,
        )
        self.assertIsNotNone(processed_image)
        self.assertEqual(processed_image.ndim, 2)
        self.assertEqual(processed_image.shape, self.image_shape)
        self.assertLessEqual(set(np.unique(processed_image)), {0, 255})
        self.assertEqual(self.image_bytes, original_bytes)

    def test_preprocesses_jpeg_image(self) -> None:
        success, encoded_image = cv2.imencode(".jpg", self.source_image)
        self.assertTrue(success)

        processed_bytes = preprocess_image(encoded_image.tobytes())

        processed_image = cv2.imdecode(
            np.frombuffer(processed_bytes, dtype=np.uint8),
            cv2.IMREAD_UNCHANGED,
        )
        self.assertIsNotNone(processed_image)
        self.assertEqual(processed_image.shape, self.image_shape)

    def test_preprocesses_grayscale_image(self) -> None:
        grayscale = np.full(self.image_shape, 220, dtype=np.uint8)
        cv2.putText(
            grayscale,
            "UT 678",
            (12, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            20,
            2,
            cv2.LINE_AA,
        )
        success, encoded_image = cv2.imencode(".png", grayscale)
        self.assertTrue(success)

        processed_bytes = preprocess_image(encoded_image.tobytes())

        processed_image = cv2.imdecode(
            np.frombuffer(processed_bytes, dtype=np.uint8),
            cv2.IMREAD_UNCHANGED,
        )
        self.assertIsNotNone(processed_image)
        self.assertEqual(processed_image.shape, self.image_shape)

    def test_preserves_one_pixel_dark_dot(self) -> None:
        image = np.full((100, 100), 255, dtype=np.uint8)
        image[50, 50] = 0

        processed_image = self._preprocess_generated_image(image)

        self.assertTrue(np.any(processed_image[49:52, 49:52] < 128))

    def test_preserves_thin_horizontal_line(self) -> None:
        image = np.full((100, 100), 255, dtype=np.uint8)
        cv2.line(image, (30, 50), (70, 50), 0, 1)

        processed_image = self._preprocess_generated_image(image)

        line_region = processed_image[47:54, 30:71]
        covered_columns = np.count_nonzero(np.any(line_region < 128, axis=0))
        expected_span = 70 - 30 + 1
        self.assertGreaterEqual(covered_columns / expected_span, 0.75)

    def test_preserves_thin_vertical_line(self) -> None:
        image = np.full((100, 100), 255, dtype=np.uint8)
        cv2.line(image, (50, 30), (50, 70), 0, 1)

        processed_image = self._preprocess_generated_image(image)

        line_region = processed_image[30:71, 47:54]
        covered_rows = np.count_nonzero(np.any(line_region < 128, axis=1))
        expected_span = 70 - 30 + 1
        self.assertGreaterEqual(covered_rows / expected_span, 0.75)

    def test_small_image_otsu_fallback_keeps_content(self) -> None:
        image = np.full((2, 32), 255, dtype=np.uint8)
        image[:, 14:18] = 0

        processed_image = self._preprocess_generated_image(image)

        self.assertEqual(processed_image.shape, image.shape)
        self.assertTrue(np.any(processed_image == 0))
        self.assertTrue(np.any(processed_image == 255))

    def test_rejects_empty_image_bytes(self) -> None:
        with self.assertRaisesRegex(ImagePreprocessingError, "empty"):
            preprocess_image(b"")

    def test_rejects_invalid_or_unsupported_image_bytes(self) -> None:
        with self.assertRaisesRegex(
            ImagePreprocessingError,
            "invalid or uses an unsupported format",
        ):
            preprocess_image(b"not an encoded image")


if __name__ == "__main__":
    unittest.main()
