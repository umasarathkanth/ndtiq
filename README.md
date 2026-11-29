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

The local workflow supports document processing, independent annotation,
human review, evaluation, and JSON/CSV downloads. Extraction remains
conservative and focused on UT inspection reports.

## Fields to extract

1. Inspection ID
2. Inspection Date
3. Component Name
4. Material
5. NDT Method
6. Inspection Result

## Planned technology stack

Python, FastAPI, Streamlit, OpenCV, Tesseract OCR, PyMuPDF, Pydantic, Pandas,
and HTTPX for the OCR service client. The main application's
dependencies are listed in `requirements.txt`.
The isolated OCR service has its own dependencies in
`docker/ocr/requirements.txt` and runs Tesseract inside Docker.

## Initial architecture

- `app/`: Python application package and feature modules.
  - `preprocessing/`: standalone OpenCV image preprocessing component; not yet
    called separately by the pipeline; the OCR client performs preprocessing
    once before each service request.
  - `ocr/`: HTTP client adapter that preprocesses page images and calls only
    the local OCR service from the document-processing workflow.
  - `pipeline/`: content-validated PDF/JPG/PNG processing, page OCR, initial
    UT field candidates, Pydantic record validation, and exclusive extraction
    storage.
  - `uploads.py`: bounded upload validation, content-ID source persistence,
    duplicate detection, and the handoff to the processing service.
  - `processing_ui.py`: source preview, local processing, inline review, and
    final reviewed-result downloads, separated from the processing service.
  - `streamlit_app.py`: unified local workflow navigation and page routing.
  - `extraction/`: reserved for future extraction modules outside the current
    UT candidate extractor.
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
- `data/raw/`: local source reports and uploads (Git-ignored except `.gitkeep`).
- `data/processed/`: placeholder for generated intermediate data.
- `data/ground_truth/`: local finalized annotation records (Git-ignored).
- `data/evaluations/`: local immutable evaluation snapshots (Git-ignored).
- `data/exports/`: placeholder for exported records.
- `streamlit_app.py`: legacy entry point for the local annotation interface.
- `review_app.py`: entry point for the local human-review interface.
- `evaluation_app.py`: entry point for the evaluation interface.
- `tests/`: unit tests for preprocessing, the OCR client, data contracts, and
  the blinded annotation, human-review, evaluation, and document-processing
  workflows.
- `docs/`: placeholder for project documentation.

The preprocessing package contains the OpenCV image processor. The pipeline
renders each PDF page in memory and passes each page image to the OCR client,
which preprocesses it once before sending it to the local OCR service.

## Development status

**Current status: project scaffold, preprocessing component, OCR client,
containerized OCR service, versioned Pydantic data contracts, local blinded
ground-truth annotation and append-only human-review workflows, a local
evaluation workflow, and a core document-processing pipeline.** The
`report_002` extraction artifact validates against the extraction contract.

The OCR client accepts page image bytes, preprocesses them once, sends the
resulting PNG to the Docker service, and returns typed text, word confidence,
and bounding-box data. The processing service loads PDF/JPG/PNG content
without writing intermediate page images, rejects content/extension mismatches,
and sends every page to the existing client. The OCR endpoint is restricted to
local loopback HTTP by the pipeline; HTTP proxy environment settings are not
used for those requests.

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

The review workflow is a separate module, available from the unified shell and
the standalone `review_app.py` entry point. It lists validated extraction
records from `data/extracted/`, loads the corresponding original source from
`data/raw/`, and displays field predictions, OCR
confidence, confidence flags, page/source boxes, and prior review events.
Reviewers explicitly start the active-time timer and submit each action
individually. Events are Pydantic-validated and stored under
`data/reviews/{document_id}/{review_record_id}.json`; writes are locked and
existing event history is preserved through atomic updates. Review and
evaluation data are Git-ignored. A manually transcribed missed field records
its label, page, and optional source location in the event's `reason` because
the current review contract has no dedicated missed-field label/reference
properties. Reviewer identity is self-reported, not authenticated.

The evaluation workflow is available from the unified shell and the standalone
`evaluation_app.py` entry point. It compares an extraction with a selected
completed ground-truth revision and saves only after explicit finalization. It uses exact
normalized labels for automatic alignment (not fuzzy matching), uses
ground-truth occurrence plus source reading order for unambiguous repeated
labels, and requires manual choices when alignment is ambiguous. Only
ground-truth fields marked `present` are value-eligible; other statuses are
excluded from value accuracy. Unmatched predictions and missed eligible
fields remain separate alignments. Component name, material, and NDT method
use only Unicode compatibility normalization, surrounding-whitespace removal,
whitespace collapse, and case folding; other fields use exact identity
comparison. The evaluation record stores the per-field normalization method.
Evaluation records use schema version `1.2.0` to persist normalization
provenance, reasons for null metrics, and missing-field rate. Earlier evaluation
schema versions remain readable; extraction, ground-truth, and review records
remain on schema version `1.0.0`.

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

The processing service creates content-addressed document IDs and unique
extraction record IDs. It preserves page OCR text, word confidence, boxes, and
word order, then proposes UT field candidates only where an OCR label and value
have a plausible same-line or next-line spatial relationship. Candidates
retain their original OCR text, have null extraction confidence, and are not
verified; missing, low-confidence, repeated, or layout-dependent matches are
flagged for human review. Validated records are written exclusively under
`data/extracted/{document_id}/{extraction_record_id}.json`. Automated
preprocessing applies EXIF orientation and conservative small-angle deskew where
supported; its transform metadata allows OCR boxes to be mapped back to source
coordinates. UT field checks are advisory and do not replace human review.
Automated preprocessing duration includes source decoding/rendering and OpenCV
preprocessing, while OCR duration measures the local service request separately.
Total processing time runs through contract validation and excludes the final
storage write. Large same-line gaps are treated as layout uncertainty so text
from an adjacent column is not appended as a field value. No annotation,
review, or evaluation record is created by processing. The pipeline API is
available as `DocumentProcessingService` in `app/pipeline`.

The unified local Streamlit shell is available at `app/streamlit_app.py`.
Document Processing accepts PDF, JPG, and PNG files up to 20 MiB, checks their
content using the existing source loader, and stores them in `data/raw/` under
a safe filename containing the existing content-derived document ID. Repeated
uploads with identical bytes reuse the existing source and, when available, the
latest extraction record. A separate explicit reprocess action creates a new
immutable extraction revision through the existing pipeline. The page shows
processing status, document and extraction IDs, page count, duration, and
candidate sections and fields. Extraction results show
OCR confidence and review recommendations; candidates are not marked as
verified. Reviewers can record append-only approve, correct, reject, flag, and
missed-field transcription actions alongside the original source. Review active
time is measured separately when the reviewer starts the timer. The processing
page downloads a final reviewed JSON or field-level CSV in memory; these are
derived outputs, not new extraction records. Ground Truth Annotation
continues to load only original source documents and does not display
predictions. Human Review and Evaluation route to their existing workflows.
Export provides in-memory downloads of exact stored record revisions.

The Evaluation page also shows the 13 unique user-confirmed UT benchmark
reports, excluding duplicate `report_008.png`, with extraction, finalized
ground-truth, and evaluation readiness. Aggregate metrics use the latest
completed evaluation per document and report sample sizes and field
denominators; no ground-truth or evaluation records are pre-created.

For an actual local Docker OCR smoke test using only a synthetic page, see
[`docs/pipeline-smoke-test.md`](docs/pipeline-smoke-test.md). Automated tests
mock the OCR client; the Docker integration has not been run as part of the
unit test suite.

Run the unified application from the project root with:

```powershell
python -m streamlit run app/streamlit_app.py
```

The existing standalone workflow entry points remain available. Run the local
evaluation interface from the project root with:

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

## Export

From the unified application, choose **Export**, then select a document, record
type, exact record revision, and format. The interface supports JSON downloads
for extraction, ground-truth, human-review, and evaluation records. JSON
preserves the complete validated record, including its IDs, timestamps, schema
version, evidence, and relationships. Downloads are generated in memory and do
not modify stored records.

Extraction records also support a UTF-8-with-BOM CSV download with one row per
extracted field. It includes field labels and values, confidence and review
recommendation data, page and bounding-box coordinates, and source word indices
encoded as a JSON array. Empty CSV cells represent null or unavailable values.
CSV is a field-level view and does not include the full OCR snapshot, tables,
unstructured observations, or all record metadata; JSON is the full-fidelity
format. The CSV's `extracted_value` always comes from the immutable extraction
revision. Human corrections remain in separate review records and are not
substituted into the extraction CSV.

UT field extraction is conservative and requires human verification. Its
advisory checks cover the six target fields and flag issues such as missing or
implausible values; they do not establish correctness.
