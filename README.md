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

These are planned objectives; they are not implemented in the initial scaffold.

## Fields to extract

1. Inspection ID
2. Inspection Date
3. Component Name
4. Material
5. NDT Method
6. Inspection Result

## Planned technology stack

Python, FastAPI, Streamlit, OpenCV, Tesseract OCR, PyMuPDF, Pydantic, and
Pandas. These dependencies are listed in `requirements.txt` but have not been
installed as part of this initialization.

## Initial architecture

- `app/`: Python application package and feature modules.
  - `preprocessing/`: planned document/image preprocessing.
  - `ocr/`: planned OCR integration.
  - `extraction/`: planned structured-field extraction.
  - `validation/`: planned validation and uncertainty handling.
- `data/raw/`: placeholder for source reports.
- `data/processed/`: placeholder for generated intermediate data.
- `data/exports/`: placeholder for exported records.
- `tests/`: placeholder for automated tests.
- `docs/`: placeholder for project documentation.

The directories currently contain only package markers or `.gitkeep`
placeholders. No document processing or application functionality is present.

## Development status

**Current status: project scaffold initialized.** The package structure,
dependency list, and repository documentation are in place. OCR, preprocessing,
field extraction, validation, review workflows, user interfaces, and exports
remain planned work.
