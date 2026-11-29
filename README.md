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
  - `annotation/`: local Streamlit workflow for independent ground-truth
    annotation of original reports.
  - `review/`: local Streamlit workflow for human review of extraction
    records, with append-only event persistence.
  - `evaluation/`: field alignment, metric calculation, and immutable local
    evaluation snapshots.
  - `validation/`: Pydantic v2 contracts for extraction, ground truth, review,
    and evaluation records, including validation of the local extraction
    artifact.
- `docker/ocr/`: containerized FastAPI service that runs Tesseract and exposes
  health and image OCR endpoints.
- `docker-compose.yml`: local configuration for the OCR service on port 8001.
- `data/raw/`: placeholder for source reports.
- `data/processed/`: placeholder for generated intermediate data.
- `data/ground_truth/`: local finalized annotation records (Git-ignored).
- `data/evaluations/`: local immutable evaluation snapshots (Git-ignored).
- `data/exports/`: placeholder for exported records.
- `streamlit_app.py`: entry point for the local annotation interface.
- `review_app.py`: entry point for the local human-review interface.
- `evaluation_app.py`: entry point for the evaluation interface.
- `tests/`: unit tests for preprocessing, the OCR client, data contracts, and
  the blinded annotation, human-review, and evaluation workflows.
- `docs/`: placeholder for project documentation.

The preprocessing package contains a standalone image processor, and the OCR
client calls it before sending PNG data to the standalone OCR service. The
client and service are not yet wired into the main document workflow.

## Development status

**Current status: project scaffold, preprocessing component, OCR client,
containerized OCR service, versioned Pydantic data contracts, a local blinded
ground-truth annotation workflow, and a local append-only human-review
workflow, and a local evaluation workflow.** The `report_002` extraction
artifact validates against the extraction contract.

The OCR client accepts image bytes, preprocesses them, sends the resulting PNG
to the Docker service, and returns typed text, word confidence, and
bounding-box data. It is not yet called by a main application endpoint.

The Docker service provides `GET /health` and `POST /ocr`, uses Tesseract with
English language data, and returns recognized text with word-level bounding
boxes and confidence values. It has been verified using Docker Compose and a
temporary test image.

The annotation UI reads source documents from `data/raw/` and reads existing
ground-truth records only to display revision counts and determine the next
revision and its predecessor. JPG/PNG files are displayed directly; PDF pages
are rendered in memory by PyMuPDF. Ground truth is written only after explicit
finalization, under
`data/ground_truth/{document_id}/{ground_truth_record_id}.json`. The existing
ignore rule protects these files. The annotation path does not load OCR
evidence or extraction predictions. Document IDs use the existing `report_002`
ID for that exact source-byte version and content hashes for other source
versions.

The review UI runs separately from the annotation interface. It lists
validated extraction records from `data/extracted/`, loads the corresponding
original source from `data/raw/`, and displays field predictions, OCR
confidence, confidence flags, page/source boxes, and prior review events.
Reviewers explicitly start the active-time timer and submit each action
individually. Events are Pydantic-validated and stored under
`data/reviews/{document_id}/{review_record_id}.json`; writes are locked and
existing event history is preserved through atomic updates. Review and
evaluation data are Git-ignored. A manually transcribed missed field records
its label, page, and optional source location in the event's `reason` because
the current review contract has no dedicated missed-field label/reference
properties. Reviewer identity is self-reported, not authenticated.

The evaluation UI compares an extraction with a selected completed
ground-truth revision and saves only after explicit finalization. It uses exact
normalized labels for automatic alignment (not fuzzy matching), uses
ground-truth occurrence plus source reading order for unambiguous repeated
labels, and requires manual choices when alignment is ambiguous. Only
ground-truth fields marked `present` are value-eligible; other statuses are
excluded from value accuracy. Unmatched predictions and missed eligible
fields remain separate alignments. Component name, material, and NDT method
use only Unicode compatibility normalization, surrounding-whitespace removal,
whitespace collapse, and case folding; other fields use exact identity
comparison. The evaluation record stores the per-field normalization method.
Evaluation records use schema version `1.1.0` to persist normalization
provenance and reasons for null metrics; existing extraction, ground-truth, and
review records remain on schema version `1.0.0`.

Accuracy denominators include every present ground-truth field, including
misses. Wrong-field flag rate uses incorrect predictions (matched-wrong and
unmatched) as its denominator; missed fields have no prediction to flag.
False-positive flag rate uses correctly extracted fields and requires
independent `human_review_required` values for all of them. Null metrics and
unavailable durations carry stored explanatory reasons. Total processing
duration uses the extraction's measured total, or the sum of all four measured
stages when the total is absent; per-page time divides that value by page
count. Human active-review time is calculated separately from review events
and is unavailable if no review record exists or any event duration is missing.
Unreconstructed tables are tracked but excluded from field metrics.

Run the local evaluation interface from the project root with:

```powershell
python -m streamlit run evaluation_app.py
```

Run the local review interface from the project root with:

```powershell
python -m streamlit run review_app.py
```

Run the local annotation interface from the project root with:

```powershell
python -m streamlit run streamlit_app.py
```

Document ingestion/orchestration, field extraction, and exports remain planned
work.
