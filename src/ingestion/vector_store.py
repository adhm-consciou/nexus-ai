"""
FAISS vector store for embedded document chunks.

This module:
1. Accepts EmbeddedChunk objects.
2. Builds a FAISS similarity index.
3. Keeps chunk metadata alongside the vectors.
4. Supports saving/loading the index.
5. Supports semantic similarity search.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle

import faiss
import numpy as np

from src.ingestion.embeddings import EmbeddedChunk


class VectorStoreError(Exception):
    """Base exception for vector-store failures."""


@dataclass(frozen=True)
class SearchResult:
    """A retrieved chunk and its similarity score."""

    chunk: EmbeddedChunk
    score: float


class FAISSVectorStore:
    """FAISS-backed vector store for EmbeddedChunk objects."""

    def __init__(self, dimension: int):
        if dimension <= 0:
            raise ValueError("dimension must be positive")

        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks: list[EmbeddedChunk] = []

    def add(self, chunks: list[EmbeddedChunk]) -> None:
        """Add embedded chunks to the FAISS index."""

        if not chunks:
            return

        vectors = np.asarray(
            [chunk.embedding for chunk in chunks],
            dtype=np.float32,
        )

        if vectors.ndim != 2:
            raise VectorStoreError(
                "Embeddings must form a 2D matrix."
            )

        if vectors.shape[1] != self.dimension:
            raise VectorStoreError(
                f"Expected embedding dimension {self.dimension}, "
                f"got {vectors.shape[1]}."
            )

        if not np.isfinite(vectors).all():
            raise VectorStoreError(
                "Embeddings contain NaN or infinite values."
            )

        # Normalize vectors so inner product becomes cosine similarity.
        faiss.normalize_L2(vectors)

        self.index.add(vectors)
        self.chunks.extend(chunks)

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[SearchResult]:
        """Search for the most similar stored chunks."""

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if self.index.ntotal == 0:
            return []

        query = np.asarray(
            [query_embedding],
            dtype=np.float32,
        )

        if query.shape != (1, self.dimension):
            raise VectorStoreError(
                f"Expected query dimension {self.dimension}, "
                f"got {query.shape[-1] if query.ndim == 2 else 'invalid'}."
            )

        faiss.normalize_L2(query)

        actual_k = min(top_k, self.index.ntotal)

        scores, indices = self.index.search(
            query,
            actual_k,
        )

        results: list[SearchResult] = []

        for score, index in zip(scores[0], indices[0]):
            if index < 0:
                continue

            results.append(
                SearchResult(
                    chunk=self.chunks[int(index)],
                    score=float(score),
                )
            )

        return results

    def save(self, directory: str | Path) -> None:
        """Save the FAISS index and chunk metadata to disk."""

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        faiss.write_index(
            self.index,
            str(directory / "index.faiss"),
        )

        with open(
            directory / "chunks.pkl",
            "wb",
        ) as file:
            pickle.dump(
                self.chunks,
                file,
            )

        metadata = {
            "dimension": self.dimension,
            "count": len(self.chunks),
        }

        with open(
            directory / "metadata.pkl",
            "wb",
        ) as file:
            pickle.dump(
                metadata,
                file,
            )

    @classmethod
    def load(cls, directory: str | Path) -> "FAISSVectorStore":
        """Load a previously saved vector store."""

        directory = Path(directory)

        index_path = directory / "index.faiss"
        chunks_path = directory / "chunks.pkl"
        metadata_path = directory / "metadata.pkl"

        if not index_path.exists():
            raise VectorStoreError(
                f"Missing FAISS index: {index_path}"
            )

        if not chunks_path.exists():
            raise VectorStoreError(
                f"Missing chunk metadata: {chunks_path}"
            )

        if not metadata_path.exists():
            raise VectorStoreError(
                f"Missing vector-store metadata: {metadata_path}"
            )

        index = faiss.read_index(
            str(index_path)
        )

        with open(
            chunks_path,
            "rb",
        ) as file:
            chunks = pickle.load(file)

        with open(
            metadata_path,
            "rb",
        ) as file:
            metadata = pickle.load(file)

        dimension = int(
            metadata["dimension"]
        )

        store = cls(dimension)
        store.index = index
        store.chunks = chunks

        return store

    @property
    def count(self) -> int:
        """Number of vectors currently stored."""

        return self.index.ntotal