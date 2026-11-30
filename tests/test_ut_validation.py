import unittest

from app.validation.ut_fields import validate_ut_value


class UTFieldValidationTests(unittest.TestCase):
    def test_validates_known_date_formats_without_rewriting_values(self) -> None:
        value = "27.07.2025"

        validation = validate_ut_value("inspection_date", value)

        self.assertEqual(validation.status, "valid")
        self.assertEqual(value, "27.07.2025")
        self.assertEqual(
            validate_ut_value("inspection_date", "Wed, 09 Apr 2025").status,
            "valid",
        )

    def test_flags_invalid_and_ambiguous_dates(self) -> None:
        invalid = validate_ut_value("inspection_date", "31.02.2025")
        ambiguous = validate_ut_value("inspection_date", "01/02/2025")

        self.assertEqual(invalid.status, "warning")
        self.assertEqual(ambiguous.status, "ambiguous")

    def test_ut_method_and_result_checks_are_advisory(self) -> None:
        method = validate_ut_value("ndt_method", "UT / RT")
        result = validate_ut_value("inspection_result", "Accepted")
        unrecognized_result = validate_ut_value("inspection_result", "Record A-19")

        self.assertEqual(method.status, "warning")
        self.assertEqual(result.status, "valid")
        self.assertEqual(unrecognized_result.status, "warning")

    def test_missing_values_and_suspicious_descriptions_are_not_rewritten(self) -> None:
        missing = validate_ut_value("component_name", None)
        material = validate_ut_value("material", "N/A")

        self.assertEqual(missing.status, "missing")
        self.assertEqual(material.status, "warning")
        self.assertEqual(material.messages[0], "Material is missing or looks like a placeholder.")

    def test_rejects_heading_like_values_and_accepts_specific_ut_terms(self) -> None:
        remarks = validate_ut_value("inspection_result", "Remarks")
        cable_length = validate_ut_value("ndt_method", "Cable Length 2 METER")
        wedge_detail = validate_ut_value("material", "[Wedge Detail")
        carbon_ocr_error_and_thickness = validate_ut_value(
            "material",
            "Carbon Stet Thickness: 120 mm",
        )
        pulse_echo = validate_ut_value("ndt_method", "Pulse Echo Contact Method")
        material_grade = validate_ut_value("material", "S355JR / S275JR")

        self.assertEqual(remarks.status, "warning")
        self.assertEqual(cable_length.status, "warning")
        self.assertEqual(wedge_detail.status, "warning")
        self.assertEqual(carbon_ocr_error_and_thickness.status, "warning")
        self.assertEqual(pulse_echo.status, "valid")
        self.assertEqual(material_grade.status, "valid")


if __name__ == "__main__":
    unittest.main()
