from datetime import datetime, timezone

import pytest

from app.core.exceptions import AppError
from app.schemas.parsed_document import ParsedDocument, ParsedPage
from app.services.chunking_service import chunk_parsed_document, split_text_into_chunks


DOC_ID = "550e8400-e29b-41d4-a716-446655440000"


def make_parsed_document(pages, status="parsed"):
    now = datetime.now(timezone.utc).isoformat()
    return ParsedDocument(
        document_id=DOC_ID,
        original_filename="notes.pdf",
        stored_filename="doc_notes.pdf",
        file_ext=".pdf",
        status=status,
        parser="pypdf",
        page_count=len(pages),
        total_chars=sum(len(text) for _, text in pages),
        pages=[
            ParsedPage(page_number=page_number, text=text, char_count=len(text))
            for page_number, text in pages
        ],
        created_at=now,
        updated_at=now,
    )


def test_split_short_and_exact_text():
    assert len(split_text_into_chunks("abc", chunk_size=5, chunk_overlap=1)) == 1
    assert len(split_text_into_chunks("abcde", chunk_size=5, chunk_overlap=1)) == 1


def test_split_long_text_with_overlap():
    text = "abcdefghij"
    chunks = split_text_into_chunks(text, chunk_size=4, chunk_overlap=1)

    assert [(c.start_char, c.end_char, c.text) for c in chunks] == [
        (0, 4, "abcd"),
        (3, 7, "defg"),
        (6, 10, "ghij"),
    ]
    for chunk in chunks:
        assert chunk.text == text[chunk.start_char : chunk.end_char]


def test_split_overlap_zero():
    chunks = split_text_into_chunks("abcdef", chunk_size=3, chunk_overlap=0)

    assert [(c.start_char, c.end_char, c.text) for c in chunks] == [(0, 3, "abc"), (3, 6, "def")]


def test_split_invalid_config():
    with pytest.raises(AppError) as exc_info:
        split_text_into_chunks("abc", chunk_size=2, chunk_overlap=2)

    assert exc_info.value.error_code == "INVALID_CHUNK_CONFIG"


def test_split_blank_text_returns_no_chunks():
    assert split_text_into_chunks("   \n", chunk_size=2, chunk_overlap=0) == []


@pytest.mark.parametrize("parser", ["visual_pdf_extract_kit", "pypdf_visual_pdf_extract_kit"])
def test_markdown_chunks_prefer_blocks(parser):
    parsed = make_parsed_document([(1, "# 标题\n\n短段落\n\nabcdefghijklmnopqrstuvwxyz")])
    parsed.parser = parser

    chunked = chunk_parsed_document(parsed_document=parsed, chunk_size=12, chunk_overlap=2)

    assert chunked.chunks[0].text == "# 标题\n\n短段落"
    assert chunked.chunks[1].text == "abcdefghijkl"


def test_chunk_parsed_document_per_page_and_stable_ids():
    parsed = make_parsed_document([(1, "abcdefghij"), (2, "   "), (3, "klmnop")])
    chunked = chunk_parsed_document(parsed_document=parsed, chunk_size=4, chunk_overlap=1)

    assert chunked.chunk_count == 5
    assert [chunk.page_number for chunk in chunked.chunks] == [1, 1, 1, 3, 3]
    assert [chunk.chunk_index for chunk in chunked.chunks] == list(range(5))
    assert [chunk.chunk_id for chunk in chunked.chunks] == [f"{DOC_ID}_{i:06d}" for i in range(5)]
    assert chunked.chunks[0].text == parsed.pages[0].text[0:4]
    assert chunked.chunks[3].text == parsed.pages[2].text[0:4]


def test_chunk_parsed_document_all_blank_raises():
    parsed = make_parsed_document([(1, "  "), (2, "\n")])

    with pytest.raises(AppError) as exc_info:
        chunk_parsed_document(parsed_document=parsed, chunk_size=4, chunk_overlap=1)

    assert exc_info.value.error_code == "CHUNKS_EMPTY"
