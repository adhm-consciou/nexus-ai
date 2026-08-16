from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from src.ingestion.embeddings import EmbeddedChunk
from src.ingestion.vector_store import FAISSVectorStore


class RetrievalError(Exception):
    """Base exception for retrieval failures."""


@dataclass(frozen=True)
class RetrievalConfig:
    """Configuration for document retrieval."""

    top_k: int = 5

    def __post_init__(self) -> None:
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved document chunk with its similarity score."""

    chunk: EmbeddedChunk
    score: float


class Retriever:
    """Semantic retriever backed by the FAISS vector store."""

    def __init__(
        self,
        vector_store: FAISSVectorStore,
        config: RetrievalConfig | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.config = config or RetrievalConfig()

    def retrieve(
        self,
        query_embedding: Sequence[float],
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve the most similar document chunks."""

        requested_k = top_k if top_k is not None else self.config.top_k

        if requested_k <= 0:
            raise ValueError("top_k must be positive")

        try:
            results = self.vector_store.search(
                list(query_embedding),
                top_k=requested_k,
            )
        except Exception as exc:
            if isinstance(exc, ValueError):
                raise

            raise RetrievalError(
                f"Retrieval failed: {exc}"
            ) from exc

        return [
            RetrievedChunk(
                chunk=result.chunk,
                score=result.score,
            )
            for result in results
        ]

    def retrieve_with_threshold(
        self,
        query_embedding: Sequence[float],
        score_threshold: float,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve chunks and keep only results above a score threshold."""

        results = self.retrieve(
            query_embedding=query_embedding,
            top_k=top_k,
        )

        return [
            result
            for result in results
            if result.score >= score_threshold
        ]