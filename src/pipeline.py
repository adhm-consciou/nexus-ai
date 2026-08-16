from __future__ import annotations

from pathlib import Path

from src.ingestion.embeddings import (
    EmbeddingConfig,
    EmbeddedChunk,
    SentenceTransformerEmbeddingProvider,
    embed_chunks,
)
from src.ingestion.loaders.pdf_loader import load_pdf
from src.ingestion.chunking import chunk_document
from src.ingestion.vector_store import FAISSVectorStore
from src.retrieval import RetrievedChunk, Retriever


class RAGPipeline:
    """End-to-end document ingestion and semantic retrieval pipeline."""

    def __init__(
        self,
        embedding_config: EmbeddingConfig | None = None,
    ) -> None:
        self.embedding_config = embedding_config or EmbeddingConfig()
        self.provider = SentenceTransformerEmbeddingProvider(
            self.embedding_config
        )
        self.vector_store: FAISSVectorStore | None = None

    def ingest_pdf(
        self,
        pdf_path: str | Path,
        document_id: str,
    ) -> int:
        """Load, chunk, embed, and index a PDF document."""

        document = load_pdf(pdf_path)

        chunks = chunk_document(
            document,
            document_id,
        )

        embedded_chunks = embed_chunks(
            chunks,
            provider=self.provider,
        )

        if not embedded_chunks:
            raise ValueError("No chunks were produced from the PDF.")

        self.vector_store = FAISSVectorStore(
            dimension=embedded_chunks[0].embedding_dim
        )

        self.vector_store.add(embedded_chunks)

        return len(embedded_chunks)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Retrieve document chunks relevant to a text query."""

        if not query or not query.strip():
            raise ValueError("query must not be empty")

        if self.vector_store is None:
            raise RuntimeError(
                "No document has been ingested yet."
            )

        query_vectors = self.provider.embed([query])

        if not query_vectors:
            return []

        retriever = Retriever(self.vector_store)

        return retriever.retrieve(
            query_vectors[0],
            top_k=top_k,
        )

    def save(self, directory: str | Path) -> None:
        """Save the current vector store."""

        if self.vector_store is None:
            raise RuntimeError(
                "Cannot save an empty pipeline."
            )

        self.vector_store.save(directory)

    def load(self, directory: str | Path) -> None:
        """Load a previously saved vector store."""

        self.vector_store = FAISSVectorStore.load(directory)

    @property
    def document_count(self) -> int:
        """Return the number of indexed chunks."""

        if self.vector_store is None:
            return 0

        return self.vector_store.count