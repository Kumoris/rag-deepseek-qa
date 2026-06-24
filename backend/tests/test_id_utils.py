import pytest

from app.core.exceptions import AppError
from app.utils.id_utils import validate_document_id


VALID_ID = "550e8400-e29b-41d4-a716-446655440000"


def test_validate_document_id_accepts_uuid_like_id():
    assert validate_document_id(VALID_ID) == VALID_ID


@pytest.mark.parametrize(
    "document_id",
    ["../evil", "../../etc/passwd", "/etc/passwd", "abc/def", "abc.def", "", "abc def", "not-a-uuid"],
)
def test_validate_document_id_rejects_bad_ids(document_id):
    with pytest.raises(AppError) as exc_info:
        validate_document_id(document_id)

    assert exc_info.value.error_code == "INVALID_DOCUMENT_ID"
