import math
from dataclasses import dataclass
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError


class ImagePreprocessingError(ValueError):
    """Raised when image bytes cannot be decoded or processed."""


@dataclass(frozen=True)
class ImageTransform:
    source_width_px: int
    source_height_px: int
    processed_width_px: int
    processed_height_px: int
    exif_orientation: int
    deskew_correction_degrees: float
    deskew_status: str
    source_to_processed: tuple[float, float, float, float, float, float]

    def to_source_box(
        self,
        x: int,
        y: int,
        width: int,
        height: int,
    ) -> tuple[int, int, int, int]:
        if (
            x < 0
            or y < 0
            or width <= 0
            or height <= 0
            or x + width > self.processed_width_px
            or y + height > self.processed_height_px
        ):
            raise ImagePreprocessingError(
                "OCR returned a bounding box outside the processed image."
            )
        matrix = np.array(
            [
                [self.source_to_processed[0], self.source_to_processed[1],
                 self.source_to_processed[2]],
                [self.source_to_processed[3], self.source_to_processed[4],
                 self.source_to_processed[5]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        inverse = np.linalg.inv(matrix)
        corners = np.array(
            [
                [x, y, 1.0],
                [x + width, y, 1.0],
                [x, y + height, 1.0],
                [x + width, y + height, 1.0],
            ],
            dtype=np.float64,
        )
        source_corners = corners @ inverse.T
        left = max(0, math.floor(float(source_corners[:, 0].min())))
        top = max(0, math.floor(float(source_corners[:, 1].min())))
        right = min(
            self.source_width_px,
            math.ceil(float(source_corners[:, 0].max())),
        )
        bottom = min(
            self.source_height_px,
            math.ceil(float(source_corners[:, 1].max())),
        )
        if right <= left or bottom <= top:
            raise ImagePreprocessingError(
                "OCR returned a bounding box that cannot map to the source image."
            )
        return left, top, right - left, bottom - top


@dataclass(frozen=True)
class PreprocessedImage:
    image_bytes: bytes
    transform: ImageTransform


_EXIF_ORIENTATION_MATRICES = {
    1: ((1, 0, 0), (0, 1, 0)),
    2: ((-1, 0, 0), (0, 1, 0)),
    3: ((-1, 0, 0), (0, -1, 0)),
    4: ((1, 0, 0), (0, -1, 0)),
    5: ((0, 1, 0), (1, 0, 0)),
    6: ((0, -1, 0), (1, 0, 0)),
    7: ((0, -1, 0), (-1, 0, 0)),
    8: ((0, 1, 0), (-1, 0, 0)),
}


def _decode_image(image_bytes: bytes) -> tuple[np.ndarray, int]:
    if not isinstance(image_bytes, bytes):
        raise TypeError("image_bytes must be bytes.")
    if not image_bytes:
        raise ImagePreprocessingError("Image data is empty.")

    encoded_image = np.frombuffer(image_bytes, dtype=np.uint8)
    try:
        image = cv2.imdecode(
            encoded_image,
            cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
        )
        with Image.open(BytesIO(image_bytes)) as source_image:
            orientation = int(source_image.getexif().get(274, 1))
    except (cv2.error, OSError, UnidentifiedImageError, ValueError, TypeError) as exc:
        raise ImagePreprocessingError(
            "Image data is invalid or uses an unsupported format."
        ) from exc
    if image is None:
        raise ImagePreprocessingError(
            "Image data is invalid or uses an unsupported format."
        )
    if orientation not in _EXIF_ORIENTATION_MATRICES:
        orientation = 1
    return image, orientation


def _orient_image(image: np.ndarray, orientation: int) -> np.ndarray:
    if orientation == 2:
        return cv2.flip(image, 1)
    if orientation == 3:
        return cv2.rotate(image, cv2.ROTATE_180)
    if orientation == 4:
        return cv2.flip(image, 0)
    if orientation == 5:
        return cv2.transpose(image)
    if orientation == 6:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if orientation == 7:
        return cv2.flip(cv2.transpose(image), -1)
    if orientation == 8:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _enhance_contrast(image: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(image)


def _estimate_small_skew_degrees(image: np.ndarray) -> float | None:
    height, width = image.shape[:2]
    if min(height, width) < 32 or float(np.std(image)) < 2.0:
        return None

    edges = cv2.Canny(image, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=max(20, width // 16),
        minLineLength=max(20, width // 12),
        maxLineGap=max(8, width // 80),
    )
    if lines is None:
        return None

    weighted_angles: list[tuple[float, float]] = []
    for line in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = (int(value) for value in line)
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        angle = math.degrees(math.atan2(dy, dx))
        if length >= max(20, width * 0.08) and abs(angle) <= 15:
            weighted_angles.append((angle, length))
    if len(weighted_angles) < 2:
        return None

    ordered = sorted(weighted_angles)
    half_weight = sum(weight for _, weight in ordered) / 2
    accumulated = 0.0
    for angle, weight in ordered:
        accumulated += weight
        if accumulated >= half_weight:
            return angle
    return None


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

    adaptive = cv2.adaptiveThreshold(
        image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        10,
    )
    _, otsu = cv2.threshold(
        image,
        0,
        255,
        cv2.THRESH_BINARY | cv2.THRESH_OTSU,
    )
    adaptive_ink_ratio = float(np.mean(adaptive == 0))
    if adaptive_ink_ratio > 0.65 or adaptive_ink_ratio < 0.0005:
        return otsu
    return adaptive


def preprocess_image_with_metadata(image_bytes: bytes) -> PreprocessedImage:
    image, orientation = _decode_image(image_bytes)
    source_height, source_width = image.shape[:2]

    try:
        oriented = _orient_image(image, orientation)
        oriented_height, oriented_width = oriented.shape[:2]
        orientation_rows = _EXIF_ORIENTATION_MATRICES[orientation]
        orientation_matrix = np.array(
            [
                [*orientation_rows[0]],
                [*orientation_rows[1]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        if orientation in {2, 3}:
            orientation_matrix[0, 2] = source_width
        if orientation in {3, 4}:
            orientation_matrix[1, 2] = source_height
        if orientation in {6, 7}:
            orientation_matrix[0, 2] = source_height
        if orientation in {7, 8}:
            orientation_matrix[1, 2] = source_width

        grayscale = _to_grayscale(oriented)
        enhanced = _enhance_contrast(grayscale)
        estimated_skew = _estimate_small_skew_degrees(enhanced)
        max_correction_degrees = 12.0
        minimum_correction_degrees = 0.25
        correction = 0.0
        deskew_status = "orientation_only" if orientation != 1 else "not_needed"
        deskew_matrix = np.eye(3, dtype=np.float64)
        if estimated_skew is None:
            deskew_status = (
                "insufficient_line_evidence"
                if orientation == 1
                else "orientation_only_insufficient_line_evidence"
            )
        elif abs(estimated_skew) < minimum_correction_degrees:
            deskew_status = (
                "below_correction_threshold"
                if orientation == 1
                else "orientation_only_below_correction_threshold"
            )
        elif abs(estimated_skew) > max_correction_degrees:
            deskew_status = (
                "skew_exceeds_safe_range"
                if orientation == 1
                else "orientation_only_skew_exceeds_safe_range"
            )
        else:
            correction = estimated_skew
            center = (oriented_width / 2.0, oriented_height / 2.0)
            affine = cv2.getRotationMatrix2D(center, correction, 1.0)
            deskew_matrix = np.vstack([affine, [0.0, 0.0, 1.0]])
            oriented = cv2.warpAffine(
                oriented,
                affine,
                (oriented_width, oriented_height),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
            grayscale = _to_grayscale(oriented)
            enhanced = _enhance_contrast(grayscale)
            deskew_status = "deskewed"

        binary_image = _binarize(enhanced)
        success, encoded_image = cv2.imencode(".png", binary_image)
    except cv2.error as exc:
        raise ImagePreprocessingError("OpenCV could not preprocess the image.") from exc

    if not success:
        raise ImagePreprocessingError("OpenCV could not encode the processed image.")

    combined = deskew_matrix @ orientation_matrix
    transform = ImageTransform(
        source_width_px=source_width,
        source_height_px=source_height,
        processed_width_px=oriented_width,
        processed_height_px=oriented_height,
        exif_orientation=orientation,
        deskew_correction_degrees=round(correction, 3),
        deskew_status=deskew_status,
        source_to_processed=tuple(float(value) for value in combined[:2, :].flatten()),
    )
    return PreprocessedImage(encoded_image.tobytes(), transform)


def preprocess_image(image_bytes: bytes) -> bytes:
    """Preprocess encoded image bytes and return a binarized PNG image."""
    return preprocess_image_with_metadata(image_bytes).image_bytes
