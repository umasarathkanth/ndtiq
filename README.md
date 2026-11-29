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
Pandas, and HTTPX for the OCR service client. The main application's
dependencies are listed in `requirements.txt`.
The isolated OCR service has its own dependencies in
`docker/ocr/requirements.txt` and runs Tesseract inside Docker.

## Initial architecture

- `app/`: Python application package and feature modules.
  - `preprocessing/`: standalone OpenCV image preprocessing component; not yet
    integrated into the document workflow.
  - `ocr/`: HTTP client adapter that preprocesses image bytes and calls the
    standalone OCR service; not yet wired into an application endpoint.
  - `extraction/`: planned structured-field extraction.
  - `validation/`: Pydantic v2 contracts for extraction, ground truth, review,
    and evaluation records, including validation of the local extraction
    artifact. Review and evaluation workflows remain planned.
- `docker/ocr/`: containerized FastAPI service that runs Tesseract and exposes
  health and image OCR endpoints.
- `docker-compose.yml`: local configuration for the OCR service on port 8001.
- `data/raw/`: placeholder for source reports.
- `data/processed/`: placeholder for generated intermediate data.
- `data/exports/`: placeholder for exported records.
- `tests/`: unit tests for preprocessing, the OCR client, and data contracts.
- `docs/`: placeholder for project documentation.

The preprocessing package contains a standalone image processor, and the OCR
client calls it before sending PNG data to the standalone OCR service. The
client and service are not yet wired into the main document workflow.

## Development status

**Current status: project scaffold, preprocessing component, OCR client,
containerized OCR service, and versioned Pydantic data contracts.** The
`report_002` extraction artifact has been migrated and validates against the
extraction contract. Ground-truth, review, and evaluation models are defined;
their annotation, review, and evaluation workflows are not implemented.

The OCR client accepts image bytes, preprocesses them, sends the resulting PNG
to the Docker service, and returns typed text, word confidence, and
bounding-box data. It is not yet called by a main application endpoint.

The Docker service provides `GET /health` and `POST /ocr`, uses Tesseract with
English language data, and returns recognized text with word-level bounding
boxes and confidence values. It has been verified using Docker Compose and a
temporary test image.

The main application's document ingestion and orchestration, field extraction,
validation, review workflows, user interfaces, and exports remain planned
work.
