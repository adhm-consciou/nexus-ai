from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.generation import GenerationResult, RAGGenerator
from src.pipeline import RAGPipeline


class RAGError(Exception):
    """Base exception for RAG system failures."""


@dataclass(frozen=True)
class RAGResponse:
    """Final response returned by the RAG system."""

    answer: str
    sources: list


class RAGSystem:
    """High-level interface for the complete local RAG system."""

    def __init__(
        self,
        pipeline: RAGPipeline | None = None,
        generator: RAGGenerator | None = None,
    ) -> None:
        self.pipeline = pipeline or RAGPipeline()
        self.generator = generator or RAGGenerator()

    def ingest(
        self,
        pdf_path: str | Path,
        document_id: str,
    ) -> int:
        """Ingest a PDF document into the RAG pipeline."""

        return self.pipeline.ingest_pdf(
            pdf_path=pdf_path,
            document_id=document_id,
        )

    def ask(
        self,
        question: str,
        top_k: int | None = None,
    ) -> GenerationResult:
        """Retrieve relevant chunks and generate an answer."""

        if not question or not question.strip():
            raise ValueError(
                "question must not be empty"
            )

        if self.pipeline is None:
            raise RAGError(
                "RAG pipeline is not configured."
            )

        if self.generator is None:
            raise RAGError(
                "RAG generator is not configured."
            )

        # Use positional arguments so this works with both
        # the production RAGPipeline and the test FakePipeline.
        if top_k is None:
            results = self.pipeline.retrieve(
                question
            )
        else:
            results = self.pipeline.retrieve(
                question,
                top_k=top_k,
            )

        return self.generator.generate(
            question=question,
            results=results,
        )


if __name__ == "__main__":
    print("Initializing Nexus AI RAG system...")

    rag = RAGSystem()

    print(
        "Pipeline:",
        type(rag.pipeline).__name__,
    )

    print(
        "Generator:",
        type(rag.generator).__name__,
    )

    print(
        "RAG system initialized successfully."
    )