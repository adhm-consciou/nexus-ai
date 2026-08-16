"""
Tests for src.ingestion.embeddings.
"""

import pytest

from src.ingestion.embeddings import (
    EmbeddedChunk,
    EmbeddingConfig,
    EmbeddingConfigError,
    EmbeddingGenerationError,
    EmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
    embed_chunks,
)

from src.ingestion.chunking import DocumentChunk


# ---------------------------------------------------------------------------
# Fake providers
# ---------------------------------------------------------------------------


class FakeEmbeddingProvider(EmbeddingProvider):
    """Fake provider used so tests never load a real model."""

    def __init__(
        self,
        dim: int = 4,
        model_name: str = "fake-model-v1",
    ):
        self._dim = dim
        self._model_name = model_name
        self.calls = []

    def embed(self, texts):
        self.calls.append(list(texts))

        return [
            [float(len(text) + i) for i in range(self._dim)]
            for text in texts
        ]

    @property
    def dimension(self):
        return self._dim

    @property
    def model_name(self):
        return self._model_name


class MismatchedCountProvider(EmbeddingProvider):
    """Provider that intentionally returns the wrong number of vectors."""

    def embed(self, texts):
        return [[0.1, 0.2]] if texts else []

    @property
    def dimension(self):
        return 2

    @property
    def model_name(self):
        return "broken-model"


class EmptyVectorProvider(EmbeddingProvider):
    """Provider that intentionally returns an empty vector."""

    def embed(self, texts):
        return [
            [] if i == 0 else [0.1, 0.2]
            for i in range(len(texts))
        ]

    @property
    def dimension(self):
        return 2

    @property
    def model_name(self):
        return "broken-model"


# ---------------------------------------------------------------------------
# Test helper
# ---------------------------------------------------------------------------


def make_chunk(
    text="Revenue increased this quarter.",
    document_id="doc-1",
    source_path="/tmp/fake.pdf",
    page_number=1,
    chunk_index=0,
):
    return DocumentChunk(
        document_id=document_id,
        source_path=source_path,
        page_number=page_number,
        chunk_index=chunk_index,
        text=text,
        token_count=len(text.split()),
    )


# ---------------------------------------------------------------------------
# Successful embedding behavior
# ---------------------------------------------------------------------------


def test_returns_one_embedded_chunk_per_input_chunk():
    chunks = [
        make_chunk(chunk_index=0),
        make_chunk(chunk_index=1),
    ]

    provider = FakeEmbeddingProvider(dim=4)

    result = embed_chunks(
        chunks,
        provider=provider,
    )

    assert len(result) == 2

    assert all(
        isinstance(item, EmbeddedChunk)
        for item in result
    )


def test_embedding_order_is_preserved():
    chunks = [
        make_chunk(text="first", chunk_index=0),
        make_chunk(text="second", chunk_index=1),
        make_chunk(text="third", chunk_index=2),
    ]

    result = embed_chunks(
        chunks,
        provider=FakeEmbeddingProvider(dim=3),
    )

    assert [
        chunk.text
        for chunk in result
    ] == [
        "first",
        "second",
        "third",
    ]


def test_provider_called_once_with_all_texts():
    provider = FakeEmbeddingProvider()

    chunks = [
        make_chunk(text="a"),
        make_chunk(text="b"),
        make_chunk(text="c"),
    ]

    embed_chunks(
        chunks,
        provider=provider,
    )

    assert provider.calls == [
        ["a", "b", "c"]
    ]


def test_embedding_dimension_matches_provider():
    result = embed_chunks(
        [make_chunk()],
        provider=FakeEmbeddingProvider(dim=8),
    )

    assert result[0].embedding_dim == 8
    assert len(result[0].embedding) == 8


def test_all_chunks_share_same_embedding_dimension():
    chunks = [
        make_chunk(text="short"),
        make_chunk(
            text="a much longer piece of text"
        ),
    ]

    result = embed_chunks(
        chunks,
        provider=FakeEmbeddingProvider(dim=6),
    )

    assert {
        chunk.embedding_dim
        for chunk in result
    } == {6}


def test_metadata_is_fully_preserved():
    chunk = make_chunk(
        text="Some content.",
        document_id="doc-42",
        source_path="/data/reports/q3.pdf",
        page_number=7,
        chunk_index=3,
    )

    result = embed_chunks(
        [chunk],
        provider=FakeEmbeddingProvider(),
    )[0]

    assert (
        result.document_id,
        result.source_path,
        result.page_number,
        result.chunk_index,
        result.text,
    ) == (
        "doc-42",
        "/data/reports/q3.pdf",
        7,
        3,
        "Some content.",
    )


def test_model_name_is_stamped_from_provider():
    result = embed_chunks(
        [make_chunk()],
        provider=FakeEmbeddingProvider(
            model_name="all-MiniLM-L6-v2"
        ),
    )[0]

    assert result.model_name == "all-MiniLM-L6-v2"


def test_page_and_chunk_index_preserved_across_multiple_chunks():
    chunks = [
        make_chunk(page_number=1, chunk_index=0),
        make_chunk(page_number=2, chunk_index=1),
        make_chunk(page_number=2, chunk_index=2),
    ]

    result = embed_chunks(
        chunks,
        provider=FakeEmbeddingProvider(),
    )

    assert [
        chunk.page_number
        for chunk in result
    ] == [1, 2, 2]

    assert [
        chunk.chunk_index
        for chunk in result
    ] == [0, 1, 2]


def test_empty_chunk_list_returns_empty_list():
    provider = FakeEmbeddingProvider()

    result = embed_chunks(
        [],
        provider=provider,
    )

    assert result == []
    assert provider.calls == []


# ---------------------------------------------------------------------------
# Configuration validation
# ---------------------------------------------------------------------------


def test_empty_model_name_raises_embedding_config_error():
    with pytest.raises(EmbeddingConfigError):
        EmbeddingConfig(
            model_name=""
        )


def test_blank_model_name_raises_embedding_config_error():
    with pytest.raises(EmbeddingConfigError):
        EmbeddingConfig(
            model_name="   "
        )


def test_zero_batch_size_raises_embedding_config_error():
    with pytest.raises(EmbeddingConfigError):
        EmbeddingConfig(
            batch_size=0
        )


def test_negative_batch_size_raises_embedding_config_error():
    with pytest.raises(EmbeddingConfigError):
        EmbeddingConfig(
            batch_size=-5
        )


def test_default_embedding_config_is_valid():
    config = EmbeddingConfig()

    assert bool(config.model_name)
    assert config.batch_size > 0


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


def test_mismatched_vector_count_raises_embedding_generation_error():
    chunks = [
        make_chunk(chunk_index=0),
        make_chunk(chunk_index=1),
    ]

    with pytest.raises(EmbeddingGenerationError):
        embed_chunks(
            chunks,
            provider=MismatchedCountProvider(),
        )


def test_empty_vector_raises_embedding_generation_error():
    chunks = [
        make_chunk(chunk_index=0),
        make_chunk(chunk_index=1),
    ]

    with pytest.raises(EmbeddingGenerationError):
        embed_chunks(
            chunks,
            provider=EmptyVectorProvider(),
        )


def test_sentence_transformer_provider_has_expected_model_name():
    config = EmbeddingConfig(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    provider = SentenceTransformerEmbeddingProvider(config)

    assert (
        provider.model_name
        == "sentence-transformers/all-MiniLM-L6-v2"
    )