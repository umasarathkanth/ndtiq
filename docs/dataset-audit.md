# NDTiQ Real Dataset Audit — Step 2.7A

**Audit date:** 2026-11-29

**Scope:** The 14 expected reports directly under `data/raw/`
**Classification status:** This report preserves the automated, provisional
OCR screening and separately records the user's manual confirmations below.

## Handling and integrity

All 14 expected source files were present and opened successfully. Their
pre-processing SHA-256 hashes were recorded below and rechecked after OCR; all
hashes matched. The initial Git worktree was clean. Git ignore rules cover
`data/raw/`, `data/extracted/`, `data/ground_truth/`, `data/reviews/`, and
`data/evaluations/`.

The existing extraction `data/extracted/report_002.json` remained unchanged
(SHA-256:
`E4A64D5B075B3EBA99F77FF27F8511C12C575A9D8F9A57CB63AFA820B191A660`).
No extraction, ground-truth, review, or evaluation records were created by this
audit. OCR pipeline output used a temporary extraction store outside the
project, which was removed after processing. No source images or complete OCR
transcripts are included in this report.

## File metadata and hashes

All JPEG and PNG dimensions are in pixels. All PDFs are one page. PDF embedded
image counts refer to image objects reported by PyMuPDF.

| File | Detected format | Size (bytes) | Dimensions / pages | PDF selectable text | PDF embedded images | Opened | SHA-256 |
|---|---:|---:|---|---|---:|---|---|
| `report_001.jpg` | JPEG | 128,319 | 768 × 1024 | N/A | N/A | Yes | `bbbb82c4415fe1e182fa3e638d9ff4b5e5c01f60441ca6ef465786ecfe6b58c9` |
| `report_002.jpg` | JPEG | 164,701 | 768 × 1024 | N/A | N/A | Yes | `a1f314435f08fee0c147a97bfc7cc7ae56e4ac0377fd8b9a98fcfccdc7e47b19` |
| `report_003.jpg` | JPEG | 140,629 | 768 × 1024 | N/A | N/A | Yes | `247ce3ca12108e60baa0fb401b43d6117a38a9e1cb057eb8949fa2664f269923` |
| `report_004.pdf` | PDF | 100,808 | 1 page | Yes | 2 | Yes | `5bb7f90c34814001eb6311ac52c9bcae8a0ddadfd49ca8826fcd22d353720b88` |
| `report_005.pdf` | PDF | 156,663 | 1 page | No | 1 | Yes | `175aae7a7614cada3ab674d03735b9f2752f40fbe0908aaf266e7ed84ec47f36` |
| `report_006.pdf` | PDF | 1,085,392 | 1 page | Yes | 1 | Yes | `080d7a9d16398926b2d9f323c1d336a0678dc9e20bbc7851c9b3cb2bbff82193` |
| `report_007.png` | PNG | 131,271 | 612 × 752 | N/A | N/A | Yes | `efd76770b20b5d7e589a1dd5e6421bb61cbf57e0d95119b5d057d1a26baa1dfb` |
| `report_008.png` | PNG | 190,628 | 626 × 857 | N/A | N/A | Yes | `c95b9485cb8bf9a0697c61425d25dfff6dfe65fe0dd076ebaf11d359c6e3fc46` |
| `report_009.png` | PNG | 143,571 | 637 × 787 | N/A | N/A | Yes | `de4d41a1541826d8c4e4f6bc6e27a8b5702dfc4ef336d57759eac69342b0e936` |
| `report_010.png` | PNG | 235,132 | 1018 × 715 | N/A | N/A | Yes | `c93ea1cd84036fde831651f434d3feae798eb9d8209f838b2d88096a4e0e7200` |
| `report_011.png` | PNG | 131,280 | 531 × 740 | N/A | N/A | Yes | `90f139ef30c7b3b95fa2ba572285a19b4afb8c05700b1e9b4034ebffdecf18a3` |
| `report_012.png` | PNG | 107,758 | 537 × 747 | N/A | N/A | Yes | `a11cb40491d58356221b01cce5b3fb8a353c4cb568f4dc68bbe5c2e11d9d13e7` |
| `report_013.png` | PNG | 193,089 | 771 × 831 | N/A | N/A | Yes | `d50c1bb3745362d637f183014c22d40aebf582b8c22f7b02e8804036668a6bc5` |
| `report_014.png` | PNG | 142,863 | 535 × 660 | N/A | N/A | Yes | `7ce7bb5dc6d90952fafbc6cdb71a4f5b6807529ce764c1c4857b6d9b8a3083ec` |

## Local OCR results

Processing used the existing NDTiQ pipeline, in-memory PDF rendering, the
existing preprocessing/OCR client, and the local Docker Tesseract service
(health check successful; Tesseract 5.5.0). OCR succeeded for all 14 files.
Every document had one page, and there were no processing errors.

Mean confidence is the arithmetic mean of available word confidences. Low
confidence counts are the number of available word confidences below 60, the
pipeline's provisional threshold; words without a confidence score are not
included in either calculation.

Indicator abbreviations: **U** = “ultrasonic” phrase; **UT** = UT abbreviation;
**P** = probe/transducer; **C** = calibration; **D** = DAC/TCG; **Co** =
couplant; **SD** = scan direction; **I** = indication.

| File | OCR words | Mean confidence | Words below 60 | UT indicator categories |
|---|---:|---:|---:|---|
| `report_001.jpg` | 256 | 27.54 | 233 | U, UT |
| `report_002.jpg` | 451 | 52.42 | 238 | U, UT, P, C, D, Co, I |
| `report_003.jpg` | 307 | 54.77 | 152 | U, P, C, Co, I |
| `report_004.pdf` | 204 | 84.99 | 17 | U, P, C, D, Co, I |
| `report_005.pdf` | 216 | 83.20 | 28 | U, UT, C |
| `report_006.pdf` | 251 | 56.43 | 121 | U, UT, P, C, Co, I |
| `report_007.png` | 221 | 55.46 | 108 | U, UT, P |
| `report_008.png` | 53 | 23.38 | 48 | C |
| `report_009.png` | 169 | 40.02 | 128 | U, P, Co |
| `report_010.png` | 320 | 61.45 | 129 | UT, P, C, D, Co, I |
| `report_011.png` | 118 | 33.81 | 98 | U, UT |
| `report_012.png` | 176 | 37.68 | 136 | UT |
| `report_013.png` | 29 | 41.24 | 19 | None detected |
| `report_014.png` | 34 | 39.21 | 25 | None detected |

## Automated provisional suitability assessment

The following are screening results from OCR terminology, not verified
classifications:

- **Likely UT; confirm against the source:** reports 002, 003, 004, 005, 006,
  007, 009, and 010.
- **Possible UT or ambiguous OCR evidence; manual confirmation needed:**
  reports 001, 008, 011, and 012. Report 008 had only a calibration cue and
  particularly low OCR confidence.
- **No recognizable UT indicators in OCR; classify manually:** reports 013
  and 014. Their low word counts and confidence mean that missing OCR cues do
  not establish that they are non-UT.

No phrases from the limited alternate NDT-method detector were found. This
does not rule out other methods or establish that a document is not a UT
report. The indicator search is a conservative keyword screen; OCR errors,
abbreviations, layout, and document quality can cause both missed indicators
and false matches. Human review of the original source is required before
making final suitability decisions.

## User-confirmed classifications and duplicate handling

The user has manually confirmed reports 001 through 007 and reports 009 through
014 as Ultrasonic Testing (UT) reports. These confirmations are human decisions
and supersede the automated provisional assessments above for those files.
Across the 14 source files, this gives **13 unique, user-confirmed UT reports**
and **one duplicate file**.

The user also confirmed that `report_001.jpg` and `report_008.png` are the same
underlying report. `report_001.jpg` is the canonical sample. `report_008.png`
is a duplicate: the original file is preserved, but it is excluded from
independent sample counts and evaluation to avoid counting the same report
twice.

All 13 unique reports are manually confirmed as UT. Report 008 is not an
independent sample; it duplicates canonical report 001. This manual
classification is separate from the automated OCR screening above, which
remains unchanged. All 14 source files and their recorded SHA-256 hashes remain
preserved as listed above.
