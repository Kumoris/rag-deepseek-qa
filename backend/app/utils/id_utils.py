import re

from app.core.exceptions import AppError


DOCUMENT_ID_PATTERN = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)


def validate_document_id(document_id: str) -> str:
    if not DOCUMENT_ID_PATTERN.fullmatch(document_id or ""):
        raise AppError(
            message="Invalid document id.",
            status_code=400,
            error_code="INVALID_DOCUMENT_ID",
        )
    return document_id
