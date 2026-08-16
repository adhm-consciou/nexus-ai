"""Tests for src.ingestion.chunking."""

import pytest

from src.ingestion.chunking import ChunkingConfig, chunk_document
from src.ingestion.loaders.pdf_loader import PageContent, PDFDocument


SMALL_CONFIG = ChunkingConfig(
    min_tokens=20,
    max_tokens=40,
    overlap_ratio=0.125,
)


def _make_document(
    pages: dict[int, str],
    document_source: str = "/tmp/fake.pdf",
) -> PDFDocument:
    """Build a PDFDocument directly, without touching disk or PyMuPDF."""

    page_objs = [
        PageContent(page_number=n, text=t)
        for n, t in pages.items()
    ]

    return PDFDocument(
        source_path=document_source,
        page_count=len(page_objs),
        pages=page_objs,
    )


def _repeat_sentence(sentence: str, times: int) -> str:
    return " ".join(sentence for _ in range(times))


# ---------------------------------------------------------------------------
# Basic behavior
# ---------------------------------------------------------------------------


def test_short_page_produces_single_chunk_with_correct_metadata():
    document = _make_document({
        1: "This is a short page of text."
    })

    chunks = chunk_document(
        document,
        document_id="doc-1",
        config=SMALL_CONFIG,
    )

    assert len(chunks) == 1

    chunk = chunks[0]

    assert chunk.document_id == "doc-1"
    assert chunk.source_path == "/tmp/fake.pdf"
    assert chunk.page_number == 1
    assert chunk.chunk_index == 0
    assert chunk.text == "This is a short page of text."
    assert chunk.token_count > 0


def test_empty_document_produces_no_chunks():
    document = _make_document({})

    chunks = chunk_document(
        document,
        document_id="doc-1",
        config=SMALL_CONFIG,
    )

    assert chunks == []


def test_blank_page_is_skipped():
    document = _make_document({
        1: "Real content here.",
        2: "   \n  \n  ",
    })

    chunks = chunk_document(
        document,
        document_id="doc-1",
        config=SMALL_CONFIG,
    )

    assert len(chunks) == 1
    assert chunks[0].page_number == 1


# ---------------------------------------------------------------------------
# Chunk size bounds
# ---------------------------------------------------------------------------


def test_long_page_is_split_into_multiple_chunks():
    long_text = _repeat_sentence(
        "The quarterly report shows steady revenue growth.",
        40,
    )

    document = _make_document({1: long_text})

    chunks = chunk_document(
        document,
        document_id="doc-1",
        config=SMALL_CONFIG,
    )

    assert len(chunks) > 1


def test_no_chunk_exceeds_max_tokens():
    long_text = _repeat_sentence(
        "The quarterly report shows steady revenue growth.",
        60,
    )

    document = _make_document({1: long_text})

    chunks = chunk_document(
        document,
        document_id="doc-1",
        config=SMALL_CONFIG,
    )

    assert all(
        chunk.token_count <= SMALL_CONFIG.max_tokens
        for chunk in chunks
    )


def test_token_count_matches_actual_text():
    from src.ingestion.chunking import _TokenCounter

    long_text = _repeat_sentence(
        "Revenue increased significantly this quarter.",
        30,
    )

    document = _make_document({1: long_text})

    counter = _TokenCounter(
        SMALL_CONFIG.encoding_name
    )

    chunks = chunk_document(
        document,
        document_id="doc-1",
        config=SMALL_CONFIG,
    )

    for chunk in chunks:
        assert chunk.token_count == counter.count(chunk.text)


def test_hard_split_handles_text_with_no_natural_separators():
    unbroken = "x" * 5000

    document = _make_document({1: unbroken})

    chunks = chunk_document(
        document,
        document_id="doc-1",
        config=SMALL_CONFIG,
    )

    assert len(chunks) > 1

    assert all(
        chunk.token_count <= SMALL_CONFIG.max_tokens
        for chunk in chunks
    )

    assert sum(
        len(c.text)
        for c in chunks
    ) >= len(unbroken)


# ---------------------------------------------------------------------------
# Overlap behavior
# ---------------------------------------------------------------------------


def test_consecutive_chunks_share_overlapping_content():
    long_text = _repeat_sentence(
        "Customer satisfaction improved across all regions.",
        40,
    )

    document = _make_document({1: long_text})

    chunks = chunk_document(
        document,
        document_id="doc-1",
        config=SMALL_CONFIG,
    )

    assert len(chunks) >= 2

    for prev_chunk, next_chunk in zip(
        chunks,
        chunks[1:],
    ):
        if prev_chunk.page_number != next_chunk.page_number:
            continue

        prev_tail_words = prev_chunk.text.split()[-3:]
        next_head_words = next_chunk.text.split()[:10]

        assert any(
            word in next_head_words
            for word in prev_tail_words
        )


def test_zero_overlap_config_produces_no_shared_content():
    config = ChunkingConfig(
        min_tokens=20,
        max_tokens=40,
        overlap_ratio=0.0,
    )

    long_text = _repeat_sentence(
        "Customer satisfaction improved across all regions.",
        40,
    )

    document = _make_document({1: long_text})

    chunks = chunk_document(
        document,
        document_id="doc-1",
        config=config,
    )

    assert len(chunks) >= 2

    reconstructed_word_count = sum(
        len(c.text.split())
        for c in chunks
    )

    original_word_count = len(
        long_text.split()
    )

    assert reconstructed_word_count == original_word_count


# ---------------------------------------------------------------------------
# Page and index metadata
# ---------------------------------------------------------------------------


def test_page_number_is_preserved_per_chunk():
    document = _make_document({
        1: "Page one content.",
        5: "Page five content, much later.",
    })

    chunks = chunk_document(
        document,
        document_id="doc-1",
        config=SMALL_CONFIG,
    )

    page_numbers = {
        chunk.page_number
        for chunk in chunks
    }

    assert page_numbers == {1, 5}


def test_chunk_index_is_contiguous_across_pages():
    long_page_1 = _repeat_sentence(
        "First page content sentence.",
        30,
    )

    long_page_2 = _repeat_sentence(
        "Second page content sentence.",
        30,
    )

    document = _make_document({
        1: long_page_1,
        2: long_page_2,
    })

    chunks = chunk_document(
        document,
        document_id="doc-1",
        config=SMALL_CONFIG,
    )

    indices = [
        chunk.chunk_index
        for chunk in chunks
    ]

    assert indices == list(range(len(chunks)))

    page_1_last_index = max(
        c.chunk_index
        for c in chunks
        if c.page_number == 1
    )

    page_2_first_index = min(
        c.chunk_index
        for c in chunks
        if c.page_number == 2
    )

    assert page_2_first_index == page_1_last_index + 1


def test_source_path_is_copied_from_document():
    document = _make_document(
        {1: "Some content."},
        document_source="/data/reports/q3.pdf",
    )

    chunks = chunk_document(
        document,
        document_id="doc-1",
        config=SMALL_CONFIG,
    )

    assert all(
        chunk.source_path == "/data/reports/q3.pdf"
        for chunk in chunks
    )


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def test_empty_document_id_raises_value_error():
    document = _make_document({
        1: "Some content."
    })

    with pytest.raises(ValueError):
        chunk_document(
            document,
            document_id="",
            config=SMALL_CONFIG,
        )


def test_blank_document_id_raises_value_error():
    document = _make_document({
        1: "Some content."
    })

    with pytest.raises(ValueError):
        chunk_document(
            document,
            document_id="   ",
            config=SMALL_CONFIG,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_tokens": 0},
        {"min_tokens": -10},
        {"max_tokens": 10, "min_tokens": 20},
        {"overlap_ratio": 1.0},
        {"overlap_ratio": -0.1},
    ],
)
def test_invalid_chunking_config_raises_value_error(kwargs):
    with pytest.raises(ValueError):
        ChunkingConfig(**kwargs)


def test_default_config_matches_production_target_range():
    config = ChunkingConfig()

    assert config.min_tokens == 500
    assert config.max_tokens == 800
    assert 0.10 <= config.overlap_ratio <= 0.15
    assert config.overlap_tokens == int(800 * 0.125)