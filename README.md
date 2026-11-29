# NDT Inspection Report Extraction System

## Problem statement

Non-destructive testing (NDT) inspection reports may be scanned or arrive in
different document formats. Manually finding and transcribing key report
details is time-consuming. This project will develop a document AI workflow
for extracting structured information from those reports and routing uncertain
values for human review.

## Project objectives

- Accept scanned NDT inspection reports in PDF, PNG, and JPG formats.
- Preprocess document images and extract text using OCR.
- Extract and validate a consistent set of report fields.
- Identify uncertain values and support human review and correction.
- Export corrected records as JSON and CSV.

Most objectives remain planned. A standalone containerized OCR endpoint has
since been implemented, but it is not yet integrated with the main application
or report-processing workflow.

## Fields to extract

1. Inspection ID
2. Inspection Date
3. Component Name
4. Material
5. NDT Method
6. Inspection Result

## Planned technology stack

Python, FastAPI, Streamlit, OpenCV, Tesseract OCR, PyMuPDF, Pydantic, and
Pandas. The main application's dependencies are listed in `requirements.txt`.
The isolated OCR service has its own dependencies in
`docker/ocr/requirements.txt` and runs Tesseract inside Docker.

## Initial architecture

- `app/`: Python application package and feature modules.
  - `preprocessing/`: standalone OpenCV image preprocessing component; not yet
    integrated into the document workflow.
  - `ocr/`: planned integration with the standalone OCR service.
  - `extraction/`: planned structured-field extraction.
  - `validation/`: planned validation and uncertainty handling.
- `docker/ocr/`: containerized FastAPI service that runs Tesseract and exposes
  health and image OCR endpoints.
- `docker-compose.yml`: local configuration for the OCR service on port 8001.
- `data/raw/`: placeholder for source reports.
- `data/processed/`: placeholder for generated intermediate data.
- `data/exports/`: placeholder for exported records.
- `tests/`: unit tests for the standalone preprocessing component.
- `docs/`: placeholder for project documentation.

The preprocessing package contains a standalone image processor, and the tests
include its unit tests. The OCR service is implemented and verified
independently; neither component is integrated into the main document
workflow.

## Development status

**Current status: project scaffold, standalone preprocessing component, and
containerized OCR service.** The OpenCV image processor accepts encoded image
bytes and returns a preprocessed PNG; its unit tests verify decoding,
binarization, and preservation of the input bytes. It is not yet integrated
into the main application or OCR service.

The Docker service provides `GET /health` and `POST /ocr`, uses Tesseract with
English language data, and returns recognized text with word-level bounding
boxes and confidence values. It has been verified using Docker Compose and a
temporary test image.

The main application's document ingestion, preprocessing/OCR integration,
field extraction, validation, review workflows, user interfaces, and exports
remain planned work.
