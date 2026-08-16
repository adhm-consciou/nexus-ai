from pathlib import Path

import pytest

from src.ingestion.embeddings import EmbeddedChunk
from src.ingestion.vector_store import (
    FAISSVectorStore,
    SearchResult,
    VectorStoreError,
)


def make_chunk(
    embedding=None,
    text="Test document chunk.",
    chunk_index=0,
):
    if embedding is None:
        embedding = [1.0, 0.0, 0.0, 0.0]

    return EmbeddedChunk(
        document_id="doc-1",
        source_path="/tmp/test.pdf",
        page_number=1,
        chunk_index=chunk_index,
        text=text,
        embedding=embedding,
        embedding_dim=len(embedding),
        model_name="test-model",
    )


def test_store_initializes_with_correct_dimension():
    store = FAISSVectorStore(dimension=4)

    assert store.dimension == 4
    assert store.count == 0


def test_invalid_dimension_raises_error():
    with pytest.raises(ValueError):
        FAISSVectorStore(dimension=0)

    with pytest.raises(ValueError):
        FAISSVectorStore(dimension=-1)


def test_add_chunks():
    store = FAISSVectorStore(dimension=4)

    chunks = [
        make_chunk(
            embedding=[1.0, 0.0, 0.0, 0.0],
            chunk_index=0,
        ),
        make_chunk(
            embedding=[0.0, 1.0, 0.0, 0.0],
            chunk_index=1,
        ),
    ]

    store.add(chunks)

    assert store.count == 2


def test_add_empty_chunks_does_nothing():
    store = FAISSVectorStore(dimension=4)

    store.add([])

    assert store.count == 0


def test_add_preserves_chunk_metadata():
    store = FAISSVectorStore(dimension=4)

    chunk = make_chunk(
        text="Microsoft revenue increased.",
        chunk_index=7,
    )

    store.add([chunk])

    assert store.chunks[0] == chunk
    assert store.chunks[0].document_id == "doc-1"
    assert store.chunks[0].source_path == "/tmp/test.pdf"
    assert store.chunks[0].page_number == 1
    assert store.chunks[0].chunk_index == 7
    assert store.chunks[0].text == "Microsoft revenue increased."


def test_wrong_embedding_dimension_raises_error():
    store = FAISSVectorStore(dimension=4)

    chunk = make_chunk(
        embedding=[1.0, 0.0, 0.0],
    )

    with pytest.raises(VectorStoreError):
        store.add([chunk])


def test_non_finite_embedding_raises_error():
    store = FAISSVectorStore(dimension=4)

    chunk = make_chunk(
        embedding=[1.0, float("nan"), 0.0, 0.0],
    )

    with pytest.raises(VectorStoreError):
        store.add([chunk])


def test_search_empty_store_returns_empty_list():
    store = FAISSVectorStore(dimension=4)

    results = store.search(
        [1.0, 0.0, 0.0, 0.0],
    )

    assert results == []


def test_search_returns_results():
    store = FAISSVectorStore(dimension=4)

    chunks = [
        make_chunk(
            embedding=[1.0, 0.0, 0.0, 0.0],
            text="Finance report.",
            chunk_index=0,
        ),
        make_chunk(
            embedding=[0.0, 1.0, 0.0, 0.0],
            text="Weather report.",
            chunk_index=1,
        ),
    ]

    store.add(chunks)

    results = store.search(
        [1.0, 0.0, 0.0, 0.0],
        top_k=2,
    )

    assert len(results) == 2
    assert all(isinstance(result, SearchResult) for result in results)


def test_search_returns_most_similar_first():
    store = FAISSVectorStore(dimension=4)

    chunks = [
        make_chunk(
            embedding=[0.0, 1.0, 0.0, 0.0],
            text="Less similar.",
            chunk_index=0,
        ),
        make_chunk(
            embedding=[1.0, 0.0, 0.0, 0.0],
            text="Most similar.",
            chunk_index=1,
        ),
    ]

    store.add(chunks)

    results = store.search(
        [1.0, 0.0, 0.0, 0.0],
        top_k=2,
    )

    assert results[0].chunk.text == "Most similar."
    assert results[0].score > results[1].score


def test_search_score_is_cosine_similarity():
    store = FAISSVectorStore(dimension=4)

    chunk = make_chunk(
        embedding=[1.0, 0.0, 0.0, 0.0],
    )

    store.add([chunk])

    results = store.search(
        [1.0, 0.0, 0.0, 0.0],
        top_k=1,
    )

    assert len(results) == 1
    assert results[0].score == pytest.approx(1.0)


def test_top_k_limits_results():
    store = FAISSVectorStore(dimension=4)

    chunks = [
        make_chunk(
            embedding=[1.0, 0.0, 0.0, 0.0],
            chunk_index=i,
        )
        for i in range(5)
    ]

    store.add(chunks)

    results = store.search(
        [1.0, 0.0, 0.0, 0.0],
        top_k=2,
    )

    assert len(results) == 2


def test_top_k_larger_than_count_returns_all():
    store = FAISSVectorStore(dimension=4)

    store.add(
        [
            make_chunk(
                embedding=[1.0, 0.0, 0.0, 0.0],
                chunk_index=0,
            ),
            make_chunk(
                embedding=[0.0, 1.0, 0.0, 0.0],
                chunk_index=1,
            ),
        ]
    )

    results = store.search(
        [1.0, 0.0, 0.0, 0.0],
        top_k=10,
    )

    assert len(results) == 2


def test_invalid_top_k_raises_error():
    store = FAISSVectorStore(dimension=4)

    with pytest.raises(ValueError):
        store.search(
            [1.0, 0.0, 0.0, 0.0],
            top_k=0,
        )

    with pytest.raises(ValueError):
        store.search(
            [1.0, 0.0, 0.0, 0.0],
            top_k=-1,
        )


def test_wrong_query_dimension_raises_error():
    store = FAISSVectorStore(dimension=4)

    store.add([make_chunk()])

    with pytest.raises(VectorStoreError):
        store.search(
            [1.0, 0.0, 0.0],
            top_k=1,
        )


def test_save_and_load(tmp_path: Path):
    store = FAISSVectorStore(dimension=4)

    chunks = [
        make_chunk(
            text="First chunk.",
            chunk_index=0,
        ),
        make_chunk(
            embedding=[0.0, 1.0, 0.0, 0.0],
            text="Second chunk.",
            chunk_index=1,
        ),
    ]

    store.add(chunks)

    store.save(tmp_path)

    assert (tmp_path / "index.faiss").exists()
    assert (tmp_path / "chunks.pkl").exists()
    assert (tmp_path / "metadata.pkl").exists()

    loaded = FAISSVectorStore.load(tmp_path)

    assert loaded.dimension == 4
    assert loaded.count == 2
    assert loaded.chunks == chunks

    results = loaded.search(
        [1.0, 0.0, 0.0, 0.0],
        top_k=1,
    )

    assert len(results) == 1
    assert results[0].chunk.text == "First chunk."


def test_load_missing_index_raises_error(tmp_path: Path):
    with pytest.raises(VectorStoreError):
        FAISSVectorStore.load(tmp_path)


def test_load_missing_chunks_raises_error(tmp_path: Path):
    store = FAISSVectorStore(dimension=4)
    store.save(tmp_path)

    (tmp_path / "chunks.pkl").unlink()

    with pytest.raises(VectorStoreError):
        FAISSVectorStore.load(tmp_path)


def test_load_missing_metadata_raises_error(tmp_path: Path):
    store = FAISSVectorStore(dimension=4)
    store.save(tmp_path)

    (tmp_path / "metadata.pkl").unlink()

    with pytest.raises(VectorStoreError):
        FAISSVectorStore.load(tmp_path)