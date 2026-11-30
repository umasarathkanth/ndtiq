# Real-Data Extraction Diagnostics

**Run date:** 2026-11-29  
**Scope:** 13 unique, user-confirmed UT reports: `report_001`–`report_007` and
`report_009`–`report_014`. `report_008.png` was excluded because it duplicates
`report_001.jpg`.

## Test method and interpretation

The updated NDTiQ preprocessing, OCR client, and extraction pipeline were run
locally against each original report. PDFs were rendered in memory and OCR was
served by the local Docker Tesseract service (5.5.0). Extraction records were
written only to a temporary directory, which was removed after the run. The
source files and pre-existing extraction records were not modified.

This is a diagnostic inspection, not a formal evaluation. There is no
independently annotated field-level ground truth, so these results do not
establish accuracy, precision, recall, or benchmark performance. “Fields
found” counts only candidates with a non-empty `extracted_value` after
validation and association checks; it does not mean a human approved them.
“Missing fields” includes labels not detected and values deliberately withheld
because the OCR or layout evidence was insufficient. Duplicate candidates are
extra detected labels for a target field. Ambiguous candidates are those with
an explicit ambiguous recommendation or ambiguous field validation. Other
`needs_human_review` candidates are shown in the field table.

## Per-report summary

| Report | Pages | Fields found | Missing fields | Duplicate candidates | Ambiguous candidates | Processing time (ms) |
|---|---:|---:|---|---:|---:|---:|
| `report_001.jpg` | 1 | 0 | All six | 0 | 0 | 1732.9 |
| `report_002.jpg` | 1 | 3 | Component, Result, Method | 0 | 0 | 1503.4 |
| `report_003.jpg` | 1 | 2 | Component, Date, Material, Result | 0 | 0 | 1021.1 |
| `report_004.pdf` | 1 | 0 | All six | 0 | 0 | 1207.9 |
| `report_005.pdf` | 1 | 0 | All six | 0 | 0 | 1080.3 |
| `report_006.pdf` | 1 | 0 | All six | 0 | 0 | 1645.0 |
| `report_007.png` | 1 | 0 | All six | 0 | 0 | 654.3 |
| `report_009.png` | 1 | 0 | All six | 0 | 0 | 632.7 |
| `report_010.png` | 1 | 2 | Component, Date, Result, Method | 0 | 1 | 1019.5 |
| `report_011.png` | 1 | 0 | All six | 0 | 0 | 541.0 |
| `report_012.png` | 1 | 0 | All six | 0 | 0 | 615.6 |
| `report_013.png` | 1 | 0 | All six | 0 | 0 | 302.2 |
| `report_014.png` | 1 | 0 | All six | 0 | 0 | 316.7 |

Processing time is wall-clock time for the complete `process_bytes` call,
including source loading, preprocessing, local OCR, extraction, validation,
and temporary record writing. Field abbreviations in the table are the six
configured targets: Inspection ID, Inspection Date, Component Name, Material,
NDT Method, and Inspection Result.

## OCR statistics

Mean confidence is the arithmetic mean of available Tesseract word
recognition-confidence scores. Low-confidence words are scores below the
configured threshold of 60. OCR confidence is not field-extraction confidence
or accuracy.

| Report | OCR words | Mean OCR confidence | Words below 60 |
|---|---:|---:|---:|
| `report_001.jpg` | 256 | 27.54 | 233 |
| `report_002.jpg` | 451 | 52.42 | 238 |
| `report_003.jpg` | 307 | 54.77 | 152 |
| `report_004.pdf` | 204 | 84.99 | 17 |
| `report_005.pdf` | 216 | 83.20 | 28 |
| `report_006.pdf` | 208 | 60.00 | 90 |
| `report_007.png` | 221 | 55.46 | 108 |
| `report_009.png` | 169 | 40.02 | 128 |
| `report_010.png` | 320 | 61.45 | 129 |
| `report_011.png` | 118 | 33.81 | 98 |
| `report_012.png` | 176 | 37.68 | 136 |
| `report_013.png` | 29 | 41.24 | 19 |
| `report_014.png` | 34 | 39.21 | 25 |

## Candidate outcomes by report and field

`Selected` means the pipeline retained the OCR value as a provisional extracted
candidate; it is not human-verified. `Withheld` means the original candidate
text and source evidence remain available for review, but `extracted_value` is
empty. An em dash means no target-field label candidate was detected.

| Report | Inspection ID | Inspection Date | Component Name | Material | NDT Method | Inspection Result |
|---|---|---|---|---|---|---|
| `report_001.jpg` | — | — | — | — | — | — |
| `report_002.jpg` | `GITS-MOD-UTW-00L` — selected | `27.07.2025` — selected | — | `CS` — selected | — | — |
| `report_003.jpg` | `VEYUT/2017/017` — selected | — | — | — | `PULSE ECHO CONTACT METHOD` — selected | — |
| `report_004.pdf` | — | — | — | `THICKNESS, WELD SURFACE REF.BLOCKSERIAL REFLECTOR DEPTH` — withheld; does not validate as a material | — | Label detected (`Result:`); no value associated |
| `report_005.pdf` | `NDT-UT-240411-001` — withheld; large label/value gap | `Wed, 09 Apr 2025` — withheld; large label/value gap | `Fuselage Frame Support Weld~ Section B7` — withheld; large label/value gap | Label detected (`Material Type:`); no value associated | — | Label detected (`Test Results`); no value associated |
| `report_006.pdf` | `TE-WF-UT-O105` — withheld; large label/value gap | `31-08-2013` — withheld; large label/value gap | — | — | — | — |
| `report_007.png` | — | — | `Te wade ont of he semsorhale our` — withheld; OCR confidence 40.11 | — | — | — |
| `report_009.png` | — | — | — | `Carbon Stet` — withheld; low OCR confidence and material validation warning | — | — |
| `report_010.png` | `1ES/UT-O1` — selected | `04/09/2024` — withheld; numeric date is ambiguous | — | `ASTM A36 ASTM Qualifiad Maral` — selected | `Pulse cio Method` — withheld; does not validate as a UT method | `Remarks` — withheld; this is a table heading, not a result |
| `report_011.png` | — | — | — | — | — | — |
| `report_012.png` | — | — | — | — | — | — |
| `report_013.png` | — | — | — | — | — | — |
| `report_014.png` | — | — | — | — | — | — |

### Warnings and source-context checks

- **`report_010.png` — method:** The source visibly states “Pulse Echo Method.”
  OCR produced `Pulse cio Method`; the method validator rejected it rather
  than guessing the unreadable word. The duplicate `METHOD`/`Method` candidate
  is no longer generated.
- **`report_010.png` — result:** The source table has a `Result` column with
  `Acceptable` entries and a neighboring `Remarks` heading. The OCR association
  produced `Remarks`, which is now rejected as a heading. The current pipeline
  does not yet map table cells back to the `Result` column, so the result stays
  missing for human review.
- **`report_010.png` — date:** `04/09/2024` can represent more than one
  day/month ordering; it remains ambiguous pending confirmation.
- **`report_003.jpg` — method and ID:** The `Inspection Technique` candidate
  `PULSE ECHO CONTACT METHOD` agrees with the visible source. The OCR ID
  candidate `VEYUT/2017/017` differs from the visually read source
  `VEL/UT/2017/017`; the pipeline does not attempt to repair that ID.
- **`report_007.png` — component:** The visible component description is
  readable in the source, but OCR produced a low-confidence garbled string;
  that string is preserved as raw evidence and not extracted.
- **`report_009.png` — material:** The source shows `Carbon Steel`; OCR
  produced `Carbon Stet`. The strict material check withholds it instead of
  accepting a nearby thickness value as a material grade.
- **`report_004.pdf` — result:** The report contains narrative result text, but
  the detected `Result:` label had no safely associated value. Human review is
  still needed.
- **`report_005.pdf` and `report_006.pdf`:** OCR detected several labels and
  plausible values, but the large horizontal gaps between labels and values
  leave the associations uncertain. The raw OCR candidates are retained, but
  they are not populated as extracted values.
- **`report_001.jpg` and `report_011.png`–`report_014.png`:** No target labels
  were detected. Their OCR confidence/word counts are poor, so absence of
  candidates is not evidence that the source lacks the fields.

## Root causes and changes

1. The single-word `Method` alias could match a word inside a method value.
   Longer UT label phrases are now preferred, and isolated labels require
   plausible line or delimiter context. The same context rule avoids treating
   generic `Date` labels in signature/calibration areas as inspection dates.
2. OCR boxes on one printed row can have slightly different vertical
   positions, while neighboring table rows can be close together. Visual-line
   grouping now tolerates small baseline differences with a capped threshold.
   Value collection follows the matched label's word positions, observes other
   detected labels and explicit layout boundaries, and stops at large
   inter-word gaps.
3. A wide gap before the first value, next-line association, repeated labels,
   low OCR confidence, or a field-validation warning now prevents the value
   from being populated as an extracted value. OCR text, word indices, and
   source bounding boxes remain available for review.
4. Field validation now rejects report/table headings such as `Remarks`,
   `Wedge Detail`, and table-header text; requires recognizable UT evidence
   for NDT methods; and requires a recognizable material description or grade.
   Weekday-prefixed dates are recognized without rewriting their OCR text.

## Viewer changes and smoke test

The processing, review, and annotation workflows now use a shared bounded
source-image viewer. Its preview has a fixed 480 px height, contained
aspect-ratio-preserving image layout, clipped overflow, zoom controls, and
pointer drag panning. A browser smoke test used only synthetic portrait and
landscape images. It verified zoom and pan, fixed preview dimensions after
zoom, clipped overflow, and no overlap with the separate extracted-fields
column at viewport widths of 1280, 900, and 720 px.

## Limitations

These changes favor abstaining over guessing. Several reports still have few
or no extracted fields; poor OCR, unusual labels, ambiguous dates, and
multi-column layouts require human transcription or follow-up work. In
particular, extracting values from table columns such as `Result` requires
table-aware row/column association. Inspection IDs can also contain OCR
character substitutions that generic ID validation cannot reliably detect.
The displayed OCR confidence remains recognition confidence only. No
ground-truth annotations, review records, or evaluation records were created,
and no formal field-level performance claim is made.
