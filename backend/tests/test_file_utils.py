from pathlib import Path

import pytest

from app.core.exceptions import AppError
from app.utils.file_utils import (
    build_stored_filename,
    ensure_safe_path,
    sanitize_filename,
    validate_file_extension,
)


@pytest.mark.parametrize("filename", ["a.txt", "a.md", "a.markdown"])
def test_validate_file_extension_allows_supported_types(filename):
    assert validate_file_extension(filename) == Path(filename).suffix


@pytest.mark.parametrize("filename", ["a.exe", "no_extension"])
def test_validate_file_extension_rejects_unsupported_types(filename):
    with pytest.raises(AppError) as exc_info:
        validate_file_extension(filename)

    assert exc_info.value.error_code == "UNSUPPORTED_FILE_TYPE"


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("../../secret.txt", "secret.txt"),
        ("a/b/c.txt", "c.txt"),
        ("evil<script>.md", "evilscript.md"),
        ("", "document"),
    ],
)
def test_sanitize_filename(filename, expected):
    assert sanitize_filename(filename) == expected


def test_ensure_safe_path_blocks_path_traversal(tmp_path):
    with pytest.raises(AppError) as exc_info:
        ensure_safe_path(tmp_path, tmp_path / ".." / "escape.txt")

    assert exc_info.value.error_code == "INVALID_FILE_PATH"


def test_ensure_safe_path_allows_child_path(tmp_path):
    target = tmp_path / "file.txt"
    assert ensure_safe_path(tmp_path, target) == target.resolve()


def test_build_stored_filename_has_no_path_separators():
    stored = build_stored_filename("doc/1", "a/b/c.txt")

    assert "/" not in stored
    assert "\\" not in stored
