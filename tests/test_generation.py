from dataclasses import dataclass

import pytest

from src.generation import (
    ContextBuilder,
    GenerationConfig,
    GenerationError,
    RAGGenerator,
)


@dataclass
class FakeChunk:
    document_id: str = "doc-1"
    page_number: int = 1
    text: str = "Microsoft revenue increased."


@dataclass
class FakeRetrievedChunk:
    chunk: FakeChunk
    score: float = 0.95


class FakeLLM:
    def __init__(self):
        self.question = None
        self.context = None

    def generate(self, question: str, context: str) -> str:
        self.question = question
        self.context = context
        return "Microsoft reported strong revenue growth."


def make_result(
    text="Microsoft revenue increased.",
    page=1,
    score=0.95,
):
    return FakeRetrievedChunk(
        chunk=FakeChunk(
            page_number=page,
            text=text,
        ),
        score=score,
    )


def test_default_config_is_valid():
    config = GenerationConfig()

    assert config.max_context_chunks == 5


def test_invalid_config_raises_error():
    with pytest.raises(ValueError):
        GenerationConfig(max_context_chunks=0)


def test_context_builder_creates_context():
    builder = ContextBuilder()

    context = builder.build([
        make_result(
            text="Microsoft revenue was $281 billion.",
            page=10,
        )
    ])

    assert "Microsoft revenue was $281 billion." in context
    assert "Page: 10" in context
    assert "Source 1" in context


def test_context_builder_limits_chunks():
    builder = ContextBuilder(
        GenerationConfig(max_context_chunks=2)
    )

    results = [
        make_result(text="Chunk one"),
        make_result(text="Chunk two"),
        make_result(text="Chunk three"),
    ]

    context = builder.build(results)

    assert "Chunk one" in context
    assert "Chunk two" in context
    assert "Chunk three" not in context


def test_empty_results_create_empty_context():
    builder = ContextBuilder()

    assert builder.build([]) == ""


def test_generator_rejects_empty_question():
    generator = RAGGenerator(FakeLLM())

    with pytest.raises(ValueError):
        generator.generate("", [make_result()])


def test_generator_rejects_empty_results():
    generator = RAGGenerator(FakeLLM())

    with pytest.raises(GenerationError):
        generator.generate(
            "What was Microsoft's revenue?",
            [],
        )


def test_generator_returns_answer():
    llm = FakeLLM()
    generator = RAGGenerator(llm)

    result = generator.generate(
        "What was Microsoft's revenue?",
        [
            make_result(
                text="Microsoft revenue was $281 billion."
            )
        ],
    )

    assert result.answer == (
        "Microsoft reported strong revenue growth."
    )

    assert len(result.sources) == 1


def test_generator_passes_question_and_context_to_llm():
    llm = FakeLLM()
    generator = RAGGenerator(llm)

    generator.generate(
        "What was Microsoft's revenue?",
        [
            make_result(
                text="Microsoft revenue was $281 billion.",
                page=20,
            )
        ],
    )

    assert llm.question == "What was Microsoft's revenue?"
    assert "Microsoft revenue was $281 billion." in llm.context
    assert "Page: 20" in llm.context


def test_empty_llm_answer_raises_error():
    class EmptyLLM:
        def generate(self, question, context):
            return ""

    generator = RAGGenerator(EmptyLLM())

    with pytest.raises(GenerationError):
        generator.generate(
            "What was Microsoft's revenue?",
            [make_result()],
        )


def test_llm_failure_is_wrapped():
    class FailingLLM:
        def generate(self, question, context):
            raise RuntimeError("API failed")

    generator = RAGGenerator(FailingLLM())

    with pytest.raises(GenerationError):
        generator.generate(
            "What was Microsoft's revenue?",
            [make_result()],
        )