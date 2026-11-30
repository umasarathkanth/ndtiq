import re
from dataclasses import dataclass, field
from statistics import mean
from typing import Sequence

from app.ocr.client import OCRResult, OCRWord
from app.validation.extraction import ExtractionField, ReviewFlag
from app.validation.types import (
    BoundingBox,
    ConfidenceFlag,
    InitialReviewRecommendation,
)
from app.validation.ut_fields import validate_ut_value


@dataclass(frozen=True)
class _FieldSpec:
    key: str
    aliases: tuple[tuple[str, ...], ...]


_FIELD_SPECS = (
    _FieldSpec(
        "inspection_id",
        (
            ("inspection", "id"),
            ("inspection", "number"),
            ("inspection", "no"),
            ("report", "number"),
            ("report", "no"),
            ("report", "id"),
            ("ref", "no"),
            ("doc", "no"),
        ),
    ),
    _FieldSpec(
        "inspection_date",
        (
            ("inspection", "date"),
            ("report", "date"),
            ("date", "of", "inspection"),
            ("date", "of", "testing"),
            ("examination", "date"),
            ("date", "of", "examination"),
            ("test", "date"),
        ),
    ),
    _FieldSpec(
        "component_name",
        (
            ("component", "name"),
            ("test", "component"),
            ("component",),
            ("name", "of", "part"),
            ("part", "description"),
            ("part", "name"),
            ("test", "object"),
        ),
    ),
    _FieldSpec(
        "material",
        (
            ("material", "grade"),
            ("material", "type"),
            ("material", "spec"),
            ("materials",),
            ("material",),
        ),
    ),
    _FieldSpec(
        "ndt_method",
        (
            ("ndt", "method"),
            ("method", "of", "testing"),
            ("method", "testing"),
            ("inspection", "technique"),
            ("examination", "technique"),
            ("inspection", "method"),
            ("test", "method"),
            ("testing", "method"),
            ("method",),
        ),
    ),
    _FieldSpec(
        "inspection_result",
        (
            ("inspection", "result"),
            ("examination", "result"),
            ("examination", "results"),
            ("test", "result"),
            ("test", "results"),
            ("result",),
            ("results",),
            ("conclusion",),
        ),
    ),
)

_LAYOUT_BOUNDARY_LABELS = {
    "thickness",
    "range",
    "remarks",
    "remark",
    "class",
    "probe",
    "equipment",
    "type",
    "date",
    "method",
    "material",
    "materials",
    "component",
    "result",
    "report",
}

DEFAULT_OCR_CONFIDENCE_THRESHOLD = 60


@dataclass(frozen=True)
class _EvidenceWord:
    word_index: int
    page_number: int
    word: OCRWord


@dataclass
class _VisualLine:
    page_number: int
    words: list[_EvidenceWord] = field(default_factory=list)

    @property
    def center_y(self) -> float:
        return mean(
            item.word.bounding_box.y + item.word.bounding_box.height / 2
            for item in self.words
        )

    @property
    def height(self) -> int:
        return max(item.word.bounding_box.height for item in self.words)


@dataclass(frozen=True)
class _LabelMatch:
    spec: _FieldSpec
    line_index: int
    word_positions: tuple[int, ...]


@dataclass(frozen=True)
class UTExtraction:
    fields: tuple[ExtractionField, ...]
    review_flags: tuple[ReviewFlag, ...]


def extract_ut_candidates(
    pages: Sequence[tuple[int, OCRResult]],
    extraction_record_id: str,
    confidence_threshold: int = DEFAULT_OCR_CONFIDENCE_THRESHOLD,
) -> UTExtraction:
    if (
        isinstance(confidence_threshold, bool)
        or not isinstance(confidence_threshold, int)
        or not 0 <= confidence_threshold <= 100
    ):
        raise ValueError("confidence_threshold must be an integer from 0 to 100.")

    evidence_words: list[_EvidenceWord] = []
    for page_number, result in pages:
        first_index = len(evidence_words)
        evidence_words.extend(
            _EvidenceWord(first_index + offset, page_number, word)
            for offset, word in enumerate(result.words)
        )

    lines = _group_visual_lines(evidence_words)
    matches = [
        match
        for line_index, line in enumerate(lines)
        for match in _find_label_matches(line, line_index)
    ]
    occurrences_by_key = {
        spec.key: [match for match in matches if match.spec.key == spec.key]
        for spec in _FIELD_SPECS
    }

    candidates: list[ExtractionField] = []
    review_flags: list[ReviewFlag] = []
    for spec in _FIELD_SPECS:
        field_matches = occurrences_by_key[spec.key]
        if not field_matches:
            review_flags.append(
                ReviewFlag(
                    flag=f"Expected UT field label not found: {spec.key}.",
                    severity="high",
                )
            )
            continue

        repeated = len(field_matches) > 1
        if repeated:
            review_flags.append(
                ReviewFlag(
                    flag=f"Multiple OCR label occurrences require review: {spec.key}.",
                    severity="medium",
                )
            )

        for occurrence, match in enumerate(field_matches, start=1):
            candidate, notes = _build_candidate(
                match=match,
                occurrence=occurrence,
                repeated=repeated,
                lines=lines,
                matches=matches,
                extraction_record_id=extraction_record_id,
                field_number=len(candidates) + 1,
                confidence_threshold=confidence_threshold,
            )
            candidates.append(candidate)
            for note, severity in notes:
                review_flags.append(ReviewFlag(flag=note, severity=severity))

        # Collapse identical repeated OCR candidates for the same field.
    unique_candidates = []
    seen_candidates = set()

    for candidate in candidates:
        normalized_value = _normalize_token(candidate.raw_value_ocr or "")
        key = (candidate.normalized_label, normalized_value)

        if normalized_value and key in seen_candidates:
            continue

        if normalized_value:
            seen_candidates.add(key)

        unique_candidates.append(candidate)

    return UTExtraction(
        fields=tuple(unique_candidates),
        review_flags=tuple(review_flags),
    )


def _group_visual_lines(words: Sequence[_EvidenceWord]) -> list[_VisualLine]:
    lines: list[_VisualLine] = []
    ordered_words = sorted(
        words,
        key=lambda item: (
            item.page_number,
            item.word.bounding_box.y + item.word.bounding_box.height / 2,
            item.word.bounding_box.x,
        ),
    )
    for item in ordered_words:
        box = item.word.bounding_box
        center_y = box.y + box.height / 2
        possible_lines = [
            line
            for line in lines
            if line.page_number == item.page_number
            and abs(line.center_y - center_y)
            <= min(11.0, max(3.0, min(line.height, box.height) * 0.9))
        ]
        if possible_lines:
            line = min(
                possible_lines,
                key=lambda candidate: abs(candidate.center_y - center_y),
            )
            line.words.append(item)
            line.words.sort(key=lambda word: (word.word.bounding_box.x, word.word_index))
        else:
            lines.append(_VisualLine(item.page_number, [item]))
    return sorted(lines, key=lambda line: (line.page_number, line.center_y))


def _find_label_matches(line: _VisualLine, line_index: int) -> list[_LabelMatch]:
    normalized_words = [_normalize_token(item.word.text) for item in line.words]
    found: list[_LabelMatch] = []
    for spec in _FIELD_SPECS:
        spec_matches: list[tuple[int, int]] = []
        for alias in spec.aliases:
            alias_size = len(alias)
            for start in range(len(normalized_words) - alias_size + 1):
                if tuple(normalized_words[start : start + alias_size]) == alias:
                    end = start + alias_size
                    if _plausible_label_context(
                        spec,
                        line,
                        normalized_words,
                        start,
                        end,
                    ):
                        spec_matches.append((start, end))

        selected: list[tuple[int, int]] = []
        for start, end in sorted(
            spec_matches,
            key=lambda item: (item[0], -(item[1] - item[0])),
        ):
            if any(start < prior_end and end > prior_start for prior_start, prior_end in selected):
                continue
            selected.append((start, end))
        found.extend(
            _LabelMatch(
                spec=spec,
                line_index=line_index,
                word_positions=tuple(range(start, end)),
            )
            for start, end in selected
        )
    return sorted(
        found,
        key=lambda match: (
            line.words[match.word_positions[0]].word.bounding_box.x,
            match.spec.key,
        ),
    )


def _plausible_label_context(
    spec: _FieldSpec,
    line: _VisualLine,
    normalized_words: Sequence[str],
    start: int,
    end: int,
) -> bool:
    if end - start > 1:
        return True

    raw_token = line.words[start].word.text.strip()
    has_delimiter = raw_token.endswith((":", "=", "|")) or (
        end < len(line.words)
        and any(
            delimiter in line.words[end].word.text
            for delimiter in (":", "=", "|")
        )
    )
    begins_line = start == 0
    if spec.key == "ndt_method":
        preceding = normalized_words[max(0, start - 3) : start]
        if preceding and preceding[-1] in {
            "pulse",
            "echo",
            "contact",
            "angle",
            "straight",
            "longitudinal",
            "shear",
        }:
            return False
        return begins_line or has_delimiter
    if spec.key == "material":
        following = normalized_words[end : end + 4]
        has_material_evidence = any(
            token in {"astm", "asme", "aisi", "steel", "cs", "ss"}
            or re.fullmatch(r"(?:s\d{2,4}[a-z0-9]*|a\d{2,4}[a-z0-9]*|\d{3,4}[a-z]{0,2})", token)
            for token in following
        )
        return begins_line or has_delimiter or has_material_evidence
    if spec.key == "inspection_result":
        return has_delimiter or (begins_line and len(normalized_words) <= 3)
    return begins_line or has_delimiter


def _build_candidate(
    *,
    match: _LabelMatch,
    occurrence: int,
    repeated: bool,
    lines: Sequence[_VisualLine],
    matches: Sequence[_LabelMatch],
    extraction_record_id: str,
    field_number: int,
    confidence_threshold: int,
) -> tuple[ExtractionField, list[tuple[str, str]]]:
    line = lines[match.line_index]
    label_words = [line.words[position] for position in match.word_positions]
    label_ids = {word.word_index for word in label_words}
    label_box = _union_box(label_words)
    last_label_position = match.word_positions[-1]
    same_line_matches = [
        other
        for other in matches
        if other.line_index == match.line_index
        and other is not match
        and other.word_positions[0] > last_label_position
    ]
    next_label_position = min(
        (other.word_positions[0] for other in same_line_matches),
        default=len(line.words),
    )
    for position in range(last_label_position + 1, next_label_position):
        token = _normalize_token(line.words[position].word.text)
        next_token = (
            line.words[position + 1].word.text
            if position + 1 < next_label_position
            else ""
        )
        if token in _LAYOUT_BOUNDARY_LABELS and (
            line.words[position].word.text.rstrip().endswith((":", "="))
            or next_token in {":", "="}
        ):
            next_label_position = position
            break
    next_label_x = min(
        (
            line.words[other.word_positions[0]].word.bounding_box.x
            for other in same_line_matches
        ),
        default=None,
    )

    same_line_value_candidates = [
        line.words[position]
        for position in range(last_label_position + 1, next_label_position)
        if line.words[position].word_index not in label_ids
        and (
            next_label_x is None
            or line.words[position].word.bounding_box.x < next_label_x
        )
        and _normalize_token(line.words[position].word.text)
        not in {"", ":", "=", "-", "#"}
    ]
    value_words: list[_EvidenceWord] = []
    spatial_gap_truncated = False
    previous_right = label_box.x + label_box.width
    maximum_word_gap = max(24, line.height * 3)
    for item in same_line_value_candidates:
        word_box = item.word.bounding_box
        if word_box.x - previous_right > maximum_word_gap:
            if not value_words and _has_delimiter_between(
                line,
                label_box.x + label_box.width,
                word_box.x,
            ):
                maximum_word_gap = max(maximum_word_gap, line.height * 9)
            else:
                if value_words:
                    break
                spatial_gap_truncated = True
        value_words.append(item)
        previous_right = max(previous_right, word_box.x + word_box.width)

    used_next_line = False
    if not value_words and match.line_index + 1 < len(lines):
        next_line = lines[match.line_index + 1]
        vertical_gap = next_line.center_y - line.center_y
        if (
            next_line.page_number == line.page_number
            and vertical_gap <= max(30, line.height * 3)
        ):
            next_line_matches = [
                other for other in matches if other.line_index == match.line_index + 1
            ]
            next_x = min(
                (
                    next_line.words[other.word_positions[0]].word.bounding_box.x
                    for other in next_line_matches
                    if next_line.words[other.word_positions[0]].word.bounding_box.x
                    > label_box.x
                ),
                default=None,
            )
            alignment_tolerance = max(4, label_box.width // 3)
            value_words = [
                item
                for item in next_line.words
                if item.word_index
                not in {
                    next_line.words[position].word_index
                    for other in next_line_matches
                    for position in other.word_positions
                }
                and abs(item.word.bounding_box.x - label_box.x)
                <= alignment_tolerance
                and (next_x is None or item.word.bounding_box.x < next_x)
                and _normalize_token(item.word.text) not in {"", ":", "=", "-", "#"}
            ]
            used_next_line = bool(value_words)

    source_words = label_words + value_words
    raw_label = " ".join(item.word.text for item in label_words)
    raw_value = " ".join(item.word.text for item in value_words) or None
    # A section heading is not an inspection result.

    if (
        match.spec.key == "inspection_result"
        and _normalize_token(raw_value or "")
        in {
            "remarks",
            "remark",
            "result",
            "results",
            "conclusion",
            "observations",
            "observation",
        }
    ):
        raw_value = None
    confidences = [
        item.word.confidence
        for item in source_words
        if item.word.confidence is not None
    ]
    ocr_confidence = round(mean(confidences), 2) if confidences else None
    confidence_flag = (
        ConfidenceFlag.UNAVAILABLE
        if ocr_confidence is None
        else ConfidenceFlag.LOW
        if ocr_confidence < confidence_threshold
        else ConfidenceFlag.NORMAL
    )
    field_validation = validate_ut_value(match.spec.key, raw_value)
    association_uncertain = (
        repeated
        or used_next_line
        or spatial_gap_truncated
        or confidence_flag != ConfidenceFlag.NORMAL
    )

    notes: list[tuple[str, str]] = []
    note_parts = []
    if repeated:
        note_parts.append("Repeated label occurrence; confirm its intended field and value.")
        notes.append(
            (f"Repeated label candidate requires review: {match.spec.key}.", "medium")
        )
    if raw_value is None:
        note_parts.append("No value could be associated with this OCR label.")
        notes.append(
            (f"No value associated with OCR label: {match.spec.key}.", "high")
        )
    if repeated:
        notes.append(
            (f"Repeated {match.spec.key} candidates were withheld as ambiguous.", "medium")
        )
    if used_next_line:
        note_parts.append(
            "Value associated from the next visual line; verify the layout association."
        )
        notes.append(
            (f"Layout-based value association requires review: {match.spec.key}.", "medium")
        )
    if spatial_gap_truncated:
        note_parts.append(
            "A large horizontal gap affects the same-line association; verify the adjacent layout."
        )
        notes.append(
            (f"Large horizontal gap requires review for {match.spec.key}.", "medium")
        )
    if confidence_flag != ConfidenceFlag.NORMAL:
        note_parts.append("OCR confidence is low or unavailable; verify the original document.")
        notes.append(
            (f"OCR confidence requires review: {match.spec.key}.", "medium")
        )
    if field_validation.status in {"warning", "ambiguous"}:
        note_parts.extend(field_validation.messages)
        notes.extend(
            (
                f"UT field validation requires review for {match.spec.key}: {message}",
                "medium",
            )
            for message in field_validation.messages
        )

    if raw_value is None:
        recommendation = InitialReviewRecommendation.MANUAL_TRANSCRIPTION_REQUIRED
    elif repeated:
        recommendation = InitialReviewRecommendation.AMBIGUOUS
    elif (
        used_next_line
        or spatial_gap_truncated
        or confidence_flag != ConfidenceFlag.NORMAL
        or field_validation.status in {"warning", "ambiguous"}
    ):
        recommendation = InitialReviewRecommendation.NEEDS_HUMAN_REVIEW
    else:
        recommendation = InitialReviewRecommendation.PENDING_REVIEW
    note = (
        " ".join(note_parts)
        if note_parts
        else "Candidate copied from OCR evidence; not human-verified."
    )

    bounding_box = _union_box(source_words)
    field = ExtractionField(
        field_id=f"{extraction_record_id}_field_{field_number:03d}",
        label_ocr=raw_label,
        normalized_label=match.spec.key,
        raw_value_ocr=raw_value,
        extracted_value=(
            raw_value
            if field_validation.status == "valid" and not association_uncertain
            else None
        ),
        page_number=line.page_number,
        bounding_box=bounding_box,
        ocr_confidence=ocr_confidence,
        field_validation=field_validation,
        confidence_flag=confidence_flag,
        initial_review_recommendation=recommendation,
        review_note=note,
        source_word_indices=sorted(item.word_index for item in source_words),
    )
    return field, notes


def _union_box(words: Sequence[_EvidenceWord]) -> BoundingBox:
    left = min(item.word.bounding_box.x for item in words)
    top = min(item.word.bounding_box.y for item in words)
    right = max(
        item.word.bounding_box.x + item.word.bounding_box.width for item in words
    )
    bottom = max(
        item.word.bounding_box.y + item.word.bounding_box.height for item in words
    )
    return BoundingBox(x=left, y=top, width=right - left, height=bottom - top)


def _has_delimiter_between(
    line: _VisualLine,
    left: int,
    right: int,
) -> bool:
    return any(
        item.word.bounding_box.x >= left
        and item.word.bounding_box.x < right
        and any(delimiter in item.word.text for delimiter in (":", "=", "|"))
        for item in line.words
    )


def _normalize_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.casefold())
