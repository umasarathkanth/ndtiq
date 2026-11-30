import re
from datetime import date
from typing import Literal

from pydantic import StrictStr

from app.validation.types import ContractModel

ValidationStatus = Literal["valid", "warning", "missing", "ambiguous"]


class FieldValidation(ContractModel):
    status: ValidationStatus
    messages: list[StrictStr]


_DATE_PATTERN = re.compile(
    r"(?<!\d)(\d{1,4})[./-](\d{1,2})[./-](\d{2,4})(?!\d)"
)
_DATE_TEXT_FORMATS = (
    "%d %B %Y",
    "%d %b %Y",
    "%a, %d %b %Y",
    "%B %d, %Y",
    "%b %d, %Y",
)
_RESULT_TERMS = re.compile(
    r"\b(pass(?:ed)?|fail(?:ed)?|accept(?:ed|able)?|reject(?:ed)?|"
    r"satisfactory|unsatisfactory|sound|defect(?:ive)?|"
    r"no relevant indication|no recordable indication|no indication|"
    r"no significant defects?|relevant indication)\b",
    re.IGNORECASE,
)
_UT_TERMS = re.compile(
    r"\bultrasonic(?: testing| examination| inspection)?\b"
    r"|\but\b|\bpaut\b|\btofd\b|\bpulse echo\b|\bangle beam\b"
    r"|\bstraight beam\b|\bshear wave\b|\blongitudinal waves?\b"
    r"|\bcontact method\b|\bphased array\b",
    re.IGNORECASE,
)
_OTHER_NDT_TERMS = re.compile(
    r"\b(radiograph(?:ic)?|rt|magnetic particle|mt|liquid penetrant|pt|"
    r"visual testing|vt|eddy current|et)\b",
    re.IGNORECASE,
)
_PLACEHOLDERS = {"unknown", "n/a", "na", "nil", "none", "not specified", "—", "-"}
_NON_VALUE_HEADINGS = {
    "calibration block",
    "cable length",
    "class",
    "dac reference db",
    "defect length",
    "echo height",
    "indication rating",
    "material",
    "materials",
    "method",
    "remarks",
    "remark",
    "result",
    "results",
    "type",
    "type thickness",
    "wedge detail",
    "wedge details",
}
_MATERIAL_INDICATORS = re.compile(
    r"\b(carbon steel|stainless steel|mild steel|alloy steel|steel|"
    r"alumin(?:ium|um)|copper|brass|titanium|nickel|iron|bronze)\b"
    r"|\b(?:cs|ss|s\d{2,4}[a-z0-9]*|a\d{2,4}[a-z0-9]*|p\d{1,2}|"
    r"[234]\d{2}[a-z]{0,2})\b"
    r"|\b(?:astm|asme|aisi|sa|en|api|is)\s*[-:]?\s*[a-z]?\d[a-z0-9.-]*\b",
    re.IGNORECASE,
)


def validate_ut_value(field_key: str, value: str | None) -> FieldValidation:
    if value is None or not value.strip():
        return FieldValidation(status="missing", messages=["No value was extracted."])

    text = value.strip()
    normalized_key = field_key.casefold().strip()
    normalized_text = re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()
    if normalized_text in _NON_VALUE_HEADINGS:
        return _warning("The associated OCR text looks like a report/table heading, not a value.")
    if normalized_key == "inspection_date":
        return _validate_date(text)
    if normalized_key == "inspection_id":
        if len(text) < 2 or not any(character.isalnum() for character in text):
            return _warning("Inspection ID is too short or contains no letters or digits.")
        return _valid()
    if normalized_key == "component_name":
        if _is_placeholder(text) or not any(character.isalnum() for character in text):
            return _warning("Component name is missing or looks like a placeholder.")
        if len(text) < 2:
            return _warning("Component name is unusually short; verify the source.")
        return _valid()
    if normalized_key == "material":
        if _is_placeholder(text):
            return _warning("Material is missing or looks like a placeholder.")
        if not _MATERIAL_INDICATORS.search(text):
            return _warning(
                "The value does not clearly identify a material or material grade."
            )
        return _valid()
    if normalized_key == "ndt_method":
        has_ut = bool(_UT_TERMS.search(text))
        has_other = bool(_OTHER_NDT_TERMS.search(text))
        if has_ut and has_other:
            return _warning(
                "The value mentions UT and another NDT method; verify the intended method."
            )
        if not has_ut:
            return _warning(
                "The value does not clearly identify an ultrasonic testing method."
            )
        return _valid()
    if normalized_key == "inspection_result":
        if not _RESULT_TERMS.search(text):
            return _warning(
                "The result wording is not a recognized common outcome; verify the source."
            )
        return _valid()
    return FieldValidation(
        status="warning",
        messages=[f"No UT validation rule is configured for field {field_key!r}."],
    )


def _validate_date(value: str) -> FieldValidation:
    numeric = _DATE_PATTERN.search(value)
    if numeric:
        first, second, third = (int(part) for part in numeric.groups())
        if first >= 1000:
            return _date_result(first, second, third)
        year = third + 2000 if third < 100 else third
        dmy_valid = _is_date(year, second, first)
        mdy_valid = _is_date(year, first, second)
        if dmy_valid and mdy_valid and first != second:
            return FieldValidation(
                status="ambiguous",
                messages=[
                    "The numeric date can be read in more than one day/month order; "
                    "confirm it against the report.",
                ],
            )
        if dmy_valid or mdy_valid:
            return _valid()
        return _warning("The value does not form a valid calendar date.")

    from datetime import datetime

    for format_string in _DATE_TEXT_FORMATS:
        try:
            datetime.strptime(value, format_string)
            return _valid()
        except ValueError:
            continue
    return _warning("The value is not in a supported, unambiguous date format.")


def _date_result(year: int, month: int, day: int) -> FieldValidation:
    return _valid() if _is_date(year, month, day) else _warning(
        "The value does not form a valid calendar date."
    )


def _is_date(year: int, month: int, day: int) -> bool:
    try:
        date(year, month, day)
    except ValueError:
        return False
    return True


def _is_placeholder(value: str) -> bool:
    return value.casefold().strip() in _PLACEHOLDERS


def _valid() -> FieldValidation:
    return FieldValidation(status="valid", messages=[])


def _warning(message: str) -> FieldValidation:
    return FieldValidation(status="warning", messages=[message])
