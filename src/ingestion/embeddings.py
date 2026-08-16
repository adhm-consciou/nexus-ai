"""
Embedding generation for document chunks.

This module converts DocumentChunk objects into vector embeddings
while preserving all document and chunk metadata.

The embedding provider is separated behind an interface so the
embedding model can be replaced or mocked during testing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

from src.ingestion.chunking import DocumentChunk


class EmbeddingError(Exception):
    """Base exception for embedding-related failures."""


class EmbeddingConfigError(EmbeddingError):
    """Raised when embedding configuration is invalid."""


class EmbeddingGenerationError(EmbeddingError):
    """Raised when embeddings cannot be generated correctly."""


@dataclass(frozen=True)
class EmbeddingConfig:
    """Configuration for the embedding model."""

    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    batch_size: int = 32

    def __post_init__(self) -> None:
        if not self.model_name or not self.model_name.strip():
            raise EmbeddingConfigError(
                "model_name must be a non-empty string"
            )

        if self.batch_size <= 0:
            raise EmbeddingConfigError(
                "batch_size must be positive"
            )


@dataclass(frozen=True)
class EmbeddedChunk:
    """A document chunk together with its vector embedding."""

    document_id: str
    source_path: str
    page_number: int
    chunk_index: int
    text: str
    embedding: list[float]
    embedding_dim: int
    model_name: str


class EmbeddingProvider(Protocol):
    """Interface implemented by concrete embedding providers."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate one embedding vector for every input text."""
        ...

    @property
    def dimension(self) -> int:
        """Return the dimensionality of generated vectors."""
        ...

    @property
    def model_name(self) -> str:
        """Return the provider/model identifier."""
        ...


class SentenceTransformerEmbeddingProvider:
    """Embedding provider backed by sentence-transformers."""

    def __init__(self, config: EmbeddingConfig | None = None) -> None:
        self.config = config or EmbeddingConfig()
        self._model = None

    def _load_model(self):
        """Load the model lazily so importing this module stays lightweight."""

        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingGenerationError(
                "sentence-transformers is required for embedding generation. "
                "Install it with: pip install sentence-transformers"
            ) from exc

        try:
            self._model = SentenceTransformer(
                self.config.model_name
            )
        except Exception as exc:
            raise EmbeddingGenerationError(
                f"Failed to load embedding model "
                f"'{self.config.model_name}': {exc}"
            ) from exc

        return self._model

    def embed(
        self,
        texts: Sequence[str],
    ) -> list[list[float]]:
        """Generate embeddings for a sequence of texts."""

        if not texts:
            return []

        model = self._load_model()

        try:
            vectors = model.encode(
                list(texts),
                batch_size=self.config.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingGenerationError(
                f"Failed to generate embeddings: {exc}"
            ) from exc

        return [
            vector.tolist()
            for vector in vectors
        ]

    @property
    def dimension(self) -> int:
        """Return the embedding vector dimension."""

        model = self._load_model()

        try:
            return int(
                model.get_embedding_dimension()
            )
        except Exception as exc:
            raise EmbeddingGenerationError(
                f"Unable to determine embedding dimension: {exc}"
            ) from exc

    @property
    def model_name(self) -> str:
        """Return the provider/model identifier."""

        return self.config.model_name


def embed_chunks(
    chunks: Sequence[DocumentChunk],
    provider: EmbeddingProvider | None = None,
    config: EmbeddingConfig | None = None,
) -> list[EmbeddedChunk]:
    """Generate embeddings for document chunks."""

    if not chunks:
        return []

    if provider is None:
        provider = SentenceTransformerEmbeddingProvider(
            config or EmbeddingConfig()
        )

    texts = [
        chunk.text
        for chunk in chunks
    ]

    try:
        vectors = provider.embed(texts)
    except EmbeddingError:
        raise
    except Exception as exc:
        raise EmbeddingGenerationError(
            f"Embedding provider failed: {exc}"
        ) from exc

    if len(vectors) != len(chunks):
        raise EmbeddingGenerationError(
            f"Provider returned {len(vectors)} embeddings for "
            f"{len(chunks)} chunks"
        )

    expected_dimension = provider.dimension

    if expected_dimension <= 0:
        raise EmbeddingGenerationError(
            "Embedding dimension must be positive"
        )

    embedded_chunks: list[EmbeddedChunk] = []

    for chunk, vector in zip(chunks, vectors):
        if not vector:
            raise EmbeddingGenerationError(
                f"Provider returned an empty embedding for "
                f"chunk {chunk.chunk_index}"
            )

        if len(vector) != expected_dimension:
            raise EmbeddingGenerationError(
                f"Embedding dimension mismatch for chunk "
                f"{chunk.chunk_index}: expected "
                f"{expected_dimension}, got {len(vector)}"
            )

        embedded_chunks.append(
            EmbeddedChunk(
                document_id=chunk.document_id,
                source_path=chunk.source_path,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                embedding=[
                    float(value)
                    for value in vector
                ],
                embedding_dim=len(vector),
                model_name=provider.model_name,
            )
        )

    return embedded_chunks