import hashlib
import re
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

import pymupdf as fitz
from PIL import Image, UnidentifiedImageError

from app.validation.types import PageDimensions

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".pdf"}
PDF_RENDER_DPI = 150
REPORT_002_SHA256 = (
    "a1f314435f08fee0c147a97bfc7cc7ae56e4ac0377fd8b9a98fcfccdc7e47b19"
)
# Keep the existing contract ID for this exact source-document version.


class SourceDocumentError(ValueError):
    """Raised when a source document cannot be safely loaded for annotation."""


@dataclass(frozen=True)
class SourcePage:
    page_number: int
    width_px: int
    height_px: int
    image_bytes: bytes = field(repr=False)


@dataclass(frozen=True)
class LoadedSource:
    filename: str
    document_id: str
    sha256: str
    pages: tuple[SourcePage, ...]

    @property
    def page_dimensions(self) -> list[PageDimensions]:
        return [
            PageDimensions(
                page_number=page.page_number,
                width_px=page.width_px,
                height_px=page.height_px,
            )
            for page in self.pages
        ]


class RawSourceRepository:
    def __init__(self, raw_directory: Path | None = None) -> None:
        self.raw_directory = (
            raw_directory or PROJECT_ROOT / "data" / "raw"
        ).resolve()

    def list_source_names(self) -> list[str]:
        if not self.raw_directory.is_dir():
            raise SourceDocumentError("The local data/raw directory is unavailable.")
        return sorted(
            path.name
            for path in self.raw_directory.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
        )

    def load(self, filename: str) -> LoadedSource:
        if not filename or Path(filename).name != filename:
            raise SourceDocumentError("Select a report directly from data/raw.")

        path = (self.raw_directory / filename).resolve()
        if path.parent != self.raw_directory or not path.is_file():
            raise SourceDocumentError("The selected source report is unavailable.")
        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            raise SourceDocumentError("Only PDF, JPG, and PNG reports are supported.")

        try:
            content = path.read_bytes()
        except OSError as exc:
            raise SourceDocumentError("The selected source report could not be read.") from exc

        return load_source_bytes(filename, content)

    @staticmethod
    def _load_image_page(content: bytes, suffix: str) -> SourcePage:
        expected_format = "JPEG" if suffix in {".jpg", ".jpeg"} else "PNG"
        signature_valid = (
            content.startswith(b"\xff\xd8\xff")
            if expected_format == "JPEG"
            else content.startswith(b"\x89PNG\r\n\x1a\n")
        )
        if not signature_valid:
            raise SourceDocumentError(
                "The source file extension does not match a supported image format."
            )
        try:
            with Image.open(BytesIO(content)) as image:
                if image.format != expected_format:
                    raise SourceDocumentError(
                        "The source file extension does not match its image format."
                    )
                image.verify()
            with Image.open(BytesIO(content)) as image:
                width, height = image.size
        except SourceDocumentError:
            raise
        except (Image.DecompressionBombError, OSError, UnidentifiedImageError) as exc:
            raise SourceDocumentError(
                "The selected source image is invalid or unreadable."
            ) from exc
        return SourcePage(1, width, height, content)

    @staticmethod
    def _load_pdf_pages(content: bytes) -> tuple[SourcePage, ...]:
        if not content.startswith(b"%PDF-"):
            raise SourceDocumentError(
                "The source file extension does not match a PDF document."
            )
        try:
            with fitz.open(stream=content, filetype="pdf") as document:
                if document.needs_pass:
                    raise SourceDocumentError(
                        "The selected PDF is password-protected."
                    )
                if document.page_count == 0:
                    raise SourceDocumentError("The selected PDF has no pages.")
                pages = []
                for page_index in range(document.page_count):
                    pixmap = document.load_page(page_index).get_pixmap(
                        dpi=PDF_RENDER_DPI,
                        alpha=False,
                    )
                    pages.append(
                        SourcePage(
                            page_number=page_index + 1,
                            width_px=pixmap.width,
                            height_px=pixmap.height,
                            image_bytes=pixmap.tobytes("png"),
                        )
                    )
        except SourceDocumentError:
            raise
        except (fitz.FileDataError, OSError, RuntimeError, ValueError) as exc:
            raise SourceDocumentError("The selected PDF is invalid or unreadable.") from exc
        return tuple(pages)


def load_source_bytes(filename: str, content: bytes) -> LoadedSource:
    if (
        not isinstance(filename, str)
        or not filename
        or Path(filename).name != filename
    ):
        raise SourceDocumentError("Provide a filename without directory components.")
    if not isinstance(content, bytes) or not content:
        raise SourceDocumentError("The source document is empty or invalid.")

    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise SourceDocumentError("Only PDF, JPG, and PNG reports are supported.")

    if content.startswith(b"%PDF-"):
        detected_suffix = ".pdf"
    elif content.startswith(b"\xff\xd8\xff"):
        detected_suffix = ".jpg"
    elif content.startswith(b"\x89PNG\r\n\x1a\n"):
        detected_suffix = ".png"
    else:
        raise SourceDocumentError(
            "File content is not a supported PDF, JPG, or PNG document."
        )

    if not (
        (suffix == ".jpeg" and detected_suffix == ".jpg")
        or suffix == detected_suffix
    ):
        raise SourceDocumentError(
            "The filename extension does not match the document content."
        )

    digest = hashlib.sha256(content).hexdigest()
    document_id = document_id_for_digest(digest)
    if detected_suffix == ".pdf":
        pages = RawSourceRepository._load_pdf_pages(content)
    else:
        pages = (
            RawSourceRepository._load_image_page(
                content,
                ".jpg" if detected_suffix == ".jpg" else ".png",
            ),
        )
    return LoadedSource(
        filename=filename,
        document_id=document_id,
        sha256=digest,
        pages=pages,
    )


def document_id_for_digest(digest: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("digest must be a lowercase SHA-256 hex string")
    if digest == REPORT_002_SHA256:
        return "report_002"
    return f"sha256_{digest}"
