from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.retrieval import RetrievedChunk


class GenerationError(Exception):
    """Base exception for answer generation failures."""


@dataclass(frozen=True)
class GenerationConfig:
    """Configuration for local LLM answer generation."""

    max_context_chunks: int = 5
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    max_new_tokens: int = 256
    temperature: float = 0.2

    def __post_init__(self) -> None:
        if self.max_context_chunks <= 0:
            raise ValueError("max_context_chunks must be positive")

        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")

        if self.temperature < 0:
            raise ValueError("temperature must be non-negative")

        if not self.model_name.strip():
            raise ValueError("model_name must not be empty")


@dataclass(frozen=True)
class GenerationResult:
    """Generated answer together with its source chunks."""

    answer: str
    sources: list[RetrievedChunk]


class LLMProvider(Protocol):
    """Interface for an LLM provider."""

    def generate(
        self,
        question: str,
        context: str,
    ) -> str:
        """Generate an answer from a question and retrieved context."""
        ...


class HuggingFaceLLMProvider:
    """Local Hugging Face LLM provider using Qwen."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        max_new_tokens: int = 256,
        temperature: float = 0.2,
    ) -> None:
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

        print(f"Loading LLM: {model_name}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name
        )

        self.device = torch.device("cpu")
        self.model.to(self.device)
        self.model.eval()

        print("LLM loaded successfully.")

    def generate(
        self,
        question: str,
        context: str,
    ) -> str:
        """Generate a grounded answer using retrieved context."""

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a document question-answering assistant. "
                    "Answer the user's question using ONLY the supplied "
                    "document context. Do not invent information. "
                    "If the answer cannot be found in the context, "
                    "say that the information was not found in the "
                    "provided document. Keep the answer concise."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Document context:\n\n"
                    f"{context}\n\n"
                    f"Question: {question}"
                ),
            },
        ]

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=4096,
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.temperature > 0,
                temperature=self.temperature,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        input_length = inputs["input_ids"].shape[1]

        generated_tokens = output[
            0,
            input_length:
        ]

        answer = self.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True,
        )

        return answer.strip()


class ContextBuilder:
    """Build an LLM context from retrieved chunks."""

    def __init__(
        self,
        config: GenerationConfig | None = None,
    ) -> None:
        self.config = config or GenerationConfig()

    def build(
        self,
        results: Sequence[RetrievedChunk],
    ) -> str:
        """Convert retrieved chunks into structured context."""

        selected = results[
            : self.config.max_context_chunks
        ]

        if not selected:
            return ""

        sections: list[str] = []

        for index, result in enumerate(
            selected,
            start=1,
        ):
            chunk = result.chunk

            sections.append(
                f"[Source {index}]\n"
                f"Document: {chunk.document_id}\n"
                f"Page: {chunk.page_number}\n"
                f"Content:\n{chunk.text}"
            )

        return "\n\n".join(sections)


class RAGGenerator:
    """Generate answers using retrieved document context."""

    def __init__(
        self,
        provider: LLMProvider | None = None,
        config: GenerationConfig | None = None,
    ) -> None:
        self.config = config or GenerationConfig()

        self.provider = provider or HuggingFaceLLMProvider(
            model_name=self.config.model_name,
            max_new_tokens=self.config.max_new_tokens,
            temperature=self.config.temperature,
        )

        self.context_builder = ContextBuilder(
            self.config
        )

    def generate(
        self,
        question: str,
        results: Sequence[RetrievedChunk],
    ) -> GenerationResult:
        """Generate an answer from retrieved document chunks."""

        if not question or not question.strip():
            raise ValueError(
                "question must not be empty"
            )

        selected = list(
            results[
                : self.config.max_context_chunks
            ]
        )

        context = self.context_builder.build(
            selected
        )

        if not context:
            raise GenerationError(
                "Cannot generate an answer without "
                "retrieved context."
            )

        try:
            answer = self.provider.generate(
                question=question,
                context=context,
            )
        except Exception as exc:
            raise GenerationError(
                f"Answer generation failed: {exc}"
            ) from exc

        if not answer or not answer.strip():
            raise GenerationError(
                "LLM provider returned an empty answer."
            )

        return GenerationResult(
            answer=answer.strip(),
            sources=selected,
        )