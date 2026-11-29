from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from app.validation.extraction import ExtractionRecord

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ExtractionRepositoryError(ValueError):
    """Raised when an extraction artifact cannot be safely loaded."""


@dataclass(frozen=True)
class ExtractionArtifact:
    path: Path
    record: ExtractionRecord

    @property
    def key(self) -> str:
        return f"{self.record.document_id}:{self.record.extraction_record_id}"

    @property
    def display_label(self) -> str:
        return (
            f"{self.record.document_id} · "
            f"{self.record.document_metadata.source_filename} · "
            f"{self.record.extraction_record_id}"
        )


class ExtractionRepository:
    def __init__(self, extraction_directory: Path | None = None) -> None:
        self.extraction_directory = (
            extraction_directory or PROJECT_ROOT / "data" / "extracted"
        ).resolve()

    def list_records(self) -> list[ExtractionArtifact]:
        if not self.extraction_directory.exists():
            return []
        if not self.extraction_directory.is_dir():
            raise ExtractionRepositoryError(
                "The local data/extracted path is not a directory."
            )

        candidates = set(self.extraction_directory.glob("*.json"))
        candidates.update(self.extraction_directory.glob("*/*.json"))
        artifacts = []
        seen_keys: set[str] = set()
        for path in sorted(candidates):
            if not path.is_file():
                continue
            resolved_path = path.resolve()
            try:
                relative_path = resolved_path.relative_to(self.extraction_directory)
            except ValueError as exc:
                raise ExtractionRepositoryError(
                    f"Extraction artifact {path.name} resolves outside data/extracted."
                ) from exc

            try:
                record = ExtractionRecord.model_validate_json(
                    resolved_path.read_text(encoding="utf-8")
                )
            except (OSError, ValidationError, ValueError) as exc:
                raise ExtractionRepositoryError(
                    f"Extraction artifact {path.name} is invalid or unreadable."
                ) from exc

            if len(relative_path.parts) == 1:
                if path.stem not in {
                    record.document_id,
                    record.extraction_record_id,
                }:
                    raise ExtractionRepositoryError(
                        f"Flat extraction artifact {path.name} has an unexpected filename."
                    )
            elif (
                len(relative_path.parts) != 2
                or relative_path.parts[0] != record.document_id
                or path.stem != record.extraction_record_id
            ):
                raise ExtractionRepositoryError(
                    f"Extraction artifact {path.name} does not match its record IDs."
                )

            artifact = ExtractionArtifact(path=resolved_path, record=record)
            if artifact.key in seen_keys:
                raise ExtractionRepositoryError(
                    "Duplicate extraction record IDs exist for the same document."
                )
            seen_keys.add(artifact.key)
            artifacts.append(artifact)
        return artifacts
