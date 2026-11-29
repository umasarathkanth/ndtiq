import cv2
import numpy as np


class ImagePreprocessingError(ValueError):
    """Raised when image bytes cannot be decoded or processed."""


def _decode_image(image_bytes: bytes) -> np.ndarray:
    if not isinstance(image_bytes, bytes):
        raise TypeError("image_bytes must be bytes.")
    if not image_bytes:
        raise ImagePreprocessingError("Image data is empty.")

    encoded_image = np.frombuffer(image_bytes, dtype=np.uint8)
    try:
        image = cv2.imdecode(encoded_image, cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise ImagePreprocessingError(
            "Image data is invalid or uses an unsupported format."
        ) from exc
    if image is None:
        raise ImagePreprocessingError(
            "Image data is invalid or uses an unsupported format."
        )
    return image


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _enhance_contrast(image: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(image)


def _binarize(image: np.ndarray) -> np.ndarray:
    smallest_dimension = min(image.shape[:2])
    block_size = min(31, smallest_dimension)
    if block_size % 2 == 0:
        block_size -= 1
    if block_size < 3:
        _, binary_image = cv2.threshold(
            image,
            0,
            255,
            cv2.THRESH_BINARY | cv2.THRESH_OTSU,
        )
        return binary_image

    return cv2.adaptiveThreshold(
        image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        10,
    )


def preprocess_image(image_bytes: bytes) -> bytes:
    """Preprocess encoded image bytes and return a binarized PNG image."""
    image = _decode_image(image_bytes)

    try:
        grayscale = _to_grayscale(image)
        enhanced = _enhance_contrast(grayscale)
        binary_image = _binarize(enhanced)
        success, encoded_image = cv2.imencode(".png", binary_image)
    except cv2.error as exc:
        raise ImagePreprocessingError("OpenCV could not preprocess the image.") from exc

    if not success:
        raise ImagePreprocessingError("OpenCV could not encode the processed image.")
    return encoded_image.tobytes()
