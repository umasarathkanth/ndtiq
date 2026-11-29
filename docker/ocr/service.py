import logging
from io import BytesIO

import pytesseract
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pytesseract import Output

logger = logging.getLogger(__name__)
app = FastAPI(title="NDTiQ OCR Service")

SUPPORTED_IMAGE_FORMATS = {"BMP", "JPEG", "PNG", "TIFF", "WEBP"}


@app.get("/health")
def health() -> dict:
    try:
        tesseract_version = str(pytesseract.get_tesseract_version())
        available_languages = pytesseract.get_languages(config="")
    except (pytesseract.TesseractNotFoundError, pytesseract.TesseractError) as exc:
        logger.exception("Could not query the Tesseract OCR engine")
        raise HTTPException(
            status_code=503,
            detail="Tesseract OCR engine is unavailable.",
        ) from exc

    english_available = "eng" in available_languages
    result = {
        "status": "ok" if english_available else "unhealthy",
        "tesseract_version": tesseract_version,
        "available_languages": available_languages,
        "english_available": english_available,
    }
    if not english_available:
        raise HTTPException(status_code=503, detail=result)
    return result


@app.post("/ocr")
async def recognize_image(file: UploadFile = File(...)) -> dict:
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")

    try:
        with Image.open(BytesIO(contents)) as uploaded_image:
            if uploaded_image.format not in SUPPORTED_IMAGE_FORMATS:
                supported = ", ".join(sorted(SUPPORTED_IMAGE_FORMATS))
                raise HTTPException(
                    status_code=415,
                    detail=f"Unsupported image format. Supported formats: {supported}.",
                )
            uploaded_image.load()
            image = uploaded_image.convert("RGB")
    except HTTPException:
        raise
    except (
        Image.DecompressionBombError,
        OSError,
        UnidentifiedImageError,
        ValueError,
    ) as exc:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid, readable image.",
        ) from exc

    try:
        data = pytesseract.image_to_data(
            image,
            lang="eng",
            output_type=Output.DICT,
        )
    except pytesseract.TesseractNotFoundError as exc:
        logger.exception("Tesseract OCR engine is unavailable")
        raise HTTPException(
            status_code=503,
            detail="Tesseract OCR engine is unavailable.",
        ) from exc
    except pytesseract.TesseractError as exc:
        logger.exception("Tesseract failed to process the uploaded image")
        raise HTTPException(
            status_code=500,
            detail=f"Tesseract OCR failed: {exc}",
        ) from exc

    lines: dict[tuple[int, int, int], list[str]] = {}
    words = []
    for index, value in enumerate(data["text"]):
        text = value.strip()
        if not text:
            continue

        try:
            confidence = float(data["conf"][index])
        except (TypeError, ValueError):
            confidence = None
        if confidence is not None and confidence < 0:
            confidence = None

        line_key = (
            int(data["block_num"][index]),
            int(data["par_num"][index]),
            int(data["line_num"][index]),
        )
        lines.setdefault(line_key, []).append(text)
        words.append(
            {
                "text": text,
                "confidence": confidence,
                "bounding_box": {
                    "x": int(data["left"][index]),
                    "y": int(data["top"][index]),
                    "width": int(data["width"][index]),
                    "height": int(data["height"][index]),
                },
            }
        )

    return {
        "text": "\n".join(" ".join(line) for line in lines.values()),
        "words": words,
        "word_count": len(words),
    }
