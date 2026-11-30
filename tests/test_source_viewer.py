import base64
from io import BytesIO
import unittest

from PIL import Image

from app.annotation.sources import SourcePage
from app.source_viewer import (
    SOURCE_VIEWER_HEIGHT_PX,
    build_source_viewer_html,
)


def image_bytes(image_format: str, size: tuple[int, int]) -> bytes:
    output = BytesIO()
    Image.new("RGB", size, color="white").save(output, format=image_format)
    return output.getvalue()


class SourceViewerTests(unittest.TestCase):
    def test_portrait_and_landscape_sources_stay_bounded_and_zoomable(self) -> None:
        for size in ((800, 1200), (1600, 900)):
            with self.subTest(size=size):
                content = image_bytes("PNG", size)
                page = SourcePage(
                    page_number=1,
                    width_px=size[0],
                    height_px=size[1],
                    image_bytes=content,
                )

                html = build_source_viewer_html(page, "Original report")

                self.assertIn("width: 100%; height: 100%; overflow: hidden", html)
                self.assertIn("max-width: 100%; max-height: 100%", html)
                self.assertIn("object-fit: contain", html)
                self.assertIn("Math.min(4, value)", html)
                self.assertIn('addEventListener("pointermove"', html)
                self.assertIn('addEventListener("wheel"', html)
                self.assertIn(
                    base64.b64encode(content).decode("ascii"),
                    html,
                )

        self.assertEqual(SOURCE_VIEWER_HEIGHT_PX, 480)

    def test_jpeg_and_pdf_rendered_png_use_their_actual_image_mime_types(self) -> None:
        cases = (
            ("JPEG", (900, 600), "data:image/jpeg;base64,"),
            ("PNG", (600, 900), "data:image/png;base64,"),
        )
        for image_format, size, expected_uri in cases:
            with self.subTest(image_format=image_format):
                page = SourcePage(
                    page_number=1,
                    width_px=size[0],
                    height_px=size[1],
                    image_bytes=image_bytes(image_format, size),
                )

                self.assertIn(
                    expected_uri,
                    build_source_viewer_html(page, "Original report"),
                )

    def test_alt_text_is_escaped_before_embedding(self) -> None:
        page = SourcePage(
            page_number=1,
            width_px=100,
            height_px=100,
            image_bytes=image_bytes("PNG", (100, 100)),
        )

        html = build_source_viewer_html(page, '" onerror="alert(1)')

        self.assertIn('alt="&quot; onerror=&quot;alert(1)"', html)
        self.assertNotIn('alt="" onerror="alert(1)"', html)


if __name__ == "__main__":
    unittest.main()
