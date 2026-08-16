from src.ingestion.embeddings import EmbeddedChunk
from src.ingestion.vector_store import FAISSVectorStore
from src.retrieval import RetrievalConfig, RetrievedChunk, Retriever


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


def make_store():
    store = FAISSVectorStore(dimension=4)

    store.add(
        [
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
            make_chunk(
                embedding=[0.7, 0.7, 0.0, 0.0],
                text="Financial analysis.",
                chunk_index=2,
            ),
        ]
    )

    return store


def test_default_config():
    config = RetrievalConfig()

    assert config.top_k == 5


def test_invalid_config():
    try:
        RetrievalConfig(top_k=0)
        assert False
    except ValueError:
        assert True


def test_retriever_returns_results():
    retriever = Retriever(make_store())

    results = retriever.retrieve(
        [1.0, 0.0, 0.0, 0.0]
    )

    assert results
    assert all(
        isinstance(result, RetrievedChunk)
        for result in results
    )


def test_retriever_returns_most_similar_first():
    retriever = Retriever(make_store())

    results = retriever.retrieve(
        [1.0, 0.0, 0.0, 0.0]
    )

    assert results[0].chunk.text == "Finance report."


def test_top_k_is_respected():
    retriever = Retriever(make_store())

    results = retriever.retrieve(
        [1.0, 0.0, 0.0, 0.0],
        top_k=2,
    )

    assert len(results) == 2


def test_config_top_k_is_used():
    retriever = Retriever(
        make_store(),
        RetrievalConfig(top_k=1),
    )

    results = retriever.retrieve(
        [1.0, 0.0, 0.0, 0.0]
    )

    assert len(results) == 1


def test_empty_store_returns_empty_results():
    store = FAISSVectorStore(dimension=4)
    retriever = Retriever(store)

    results = retriever.retrieve(
        [1.0, 0.0, 0.0, 0.0]
    )

    assert results == []


def test_invalid_top_k_raises_error():
    retriever = Retriever(make_store())

    try:
        retriever.retrieve(
            [1.0, 0.0, 0.0, 0.0],
            top_k=0,
        )
        assert False
    except ValueError:
        assert True


def test_threshold_filters_results():
    retriever = Retriever(make_store())

    results = retriever.retrieve_with_threshold(
        [1.0, 0.0, 0.0, 0.0],
        score_threshold=0.99,
    )

    assert len(results) == 1
    assert results[0].chunk.text == "Finance report."


def test_threshold_keeps_matching_results():
    retriever = Retriever(make_store())

    results = retriever.retrieve_with_threshold(
        [1.0, 0.0, 0.0, 0.0],
        score_threshold=0.5,
    )

    assert len(results) >= 2


def test_scores_are_preserved():
    retriever = Retriever(make_store())

    results = retriever.retrieve(
        [1.0, 0.0, 0.0, 0.0],
        top_k=1,
    )

    assert results[0].score > 0.99


def test_metadata_is_preserved():
    retriever = Retriever(make_store())

    results = retriever.retrieve(
        [1.0, 0.0, 0.0, 0.0],
        top_k=1,
    )

    chunk = results[0].chunk

    assert chunk.document_id == "doc-1"
    assert chunk.source_path == "/tmp/test.pdf"
    assert chunk.page_number == 1
    assert chunk.chunk_index == 0
    assert chunk.text == "Finance report."