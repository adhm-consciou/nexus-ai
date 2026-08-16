from pathlib import Path

import pytest

from src.pipeline import RAGPipeline


def test_pipeline_starts_empty():
    pipeline = RAGPipeline()

    assert pipeline.vector_store is None
    assert pipeline.document_count == 0


def test_retrieve_before_ingestion_raises_error():
    pipeline = RAGPipeline()

    with pytest.raises(RuntimeError):
        pipeline.retrieve("What is Microsoft revenue?")


def test_empty_query_raises_error():
    pipeline = RAGPipeline()

    with pytest.raises(ValueError):
        pipeline.retrieve("")


def test_whitespace_query_raises_error():
    pipeline = RAGPipeline()

    with pytest.raises(ValueError):
        pipeline.retrieve("   ")


def test_save_before_ingestion_raises_error(tmp_path: Path):
    pipeline = RAGPipeline()

    with pytest.raises(RuntimeError):
        pipeline.save(tmp_path)


def test_ingest_pdf_creates_vector_store():
    pipeline = RAGPipeline()

    count = pipeline.ingest_pdf(
        "data/raw/Microsoft_2025_AnnualReport.pdf",
        "microsoft-2025-annual-report",
    )

    assert count == 96
    assert pipeline.vector_store is not None
    assert pipeline.document_count == 96


def test_retrieve_from_ingested_pdf():
    pipeline = RAGPipeline()

    pipeline.ingest_pdf(
        "data/raw/Microsoft_2025_AnnualReport.pdf",
        "microsoft-2025-annual-report",
    )

    results = pipeline.retrieve(
        "What was Microsoft's revenue?",
        top_k=5,
    )

    assert results
    assert len(results) <= 5

    for result in results:
        assert result.chunk.text
        assert result.score >= -1.0
        assert result.score <= 1.0


def test_retrieval_preserves_metadata():
    pipeline = RAGPipeline()

    pipeline.ingest_pdf(
        "data/raw/Microsoft_2025_AnnualReport.pdf",
        "microsoft-2025-annual-report",
    )

    results = pipeline.retrieve(
        "Microsoft financial performance",
        top_k=3,
    )

    assert results

    for result in results:
        assert result.chunk.document_id == "microsoft-2025-annual-report"
        assert result.chunk.source_path
        assert result.chunk.page_number > 0
        assert result.chunk.chunk_index >= 0


def test_save_and_load_pipeline(tmp_path: Path):
    pipeline = RAGPipeline()

    pipeline.ingest_pdf(
        "data/raw/Microsoft_2025_AnnualReport.pdf",
        "microsoft-2025-annual-report",
    )

    save_directory = tmp_path / "vector_store"

    pipeline.save(save_directory)

    assert (save_directory / "index.faiss").exists()
    assert (save_directory / "chunks.pkl").exists()
    assert (save_directory / "metadata.pkl").exists()

    loaded_pipeline = RAGPipeline()

    loaded_pipeline.load(save_directory)

    assert loaded_pipeline.document_count == 96

    results = loaded_pipeline.retrieve(
        "Microsoft revenue",
        top_k=3,
    )

    assert results
    assert len(results) <= 3