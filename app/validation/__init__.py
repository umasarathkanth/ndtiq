from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.validation.evaluation import EvaluationRecord, FieldAlignment
    from app.validation.extraction import ExtractionRecord
    from app.validation.ground_truth import GroundTruthRecord
    from app.validation.review import ReviewEvent, ReviewRecord

__all__ = [
    "EvaluationRecord",
    "ExtractionRecord",
    "FieldAlignment",
    "GroundTruthRecord",
    "ReviewEvent",
    "ReviewRecord",
]

_EXPORT_MODULES = {
    "EvaluationRecord": "app.validation.evaluation",
    "FieldAlignment": "app.validation.evaluation",
    "ExtractionRecord": "app.validation.extraction",
    "GroundTruthRecord": "app.validation.ground_truth",
    "ReviewEvent": "app.validation.review",
    "ReviewRecord": "app.validation.review",
}


def __getattr__(name: str) -> Any:
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module = import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value