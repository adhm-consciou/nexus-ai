from dataclasses import dataclass

import pytest

from src.rag import RAGSystem


@dataclass
class FakeResult:
    chunk: object
    score: float


class FakePipeline:
    def __init__(self):
        self.question = None
        self.top_k = None

    def retrieve(self, question, top_k=5):
        self.question = question
        self.top_k = top_k

        return [
            FakeResult(
                chunk=object(),
                score=0.95,
            )
        ]


class FakeGenerator:
    def __init__(self):
        self.question = None
        self.results = None

    def generate(self, question, results):
        self.question = question
        self.results = results

        return "Generated answer"


def test_ask_returns_generated_answer():
    pipeline = FakePipeline()
    generator = FakeGenerator()

    system = RAGSystem(
        pipeline=pipeline,
        generator=generator,
    )

    result = system.ask(
        "What was Microsoft's revenue?"
    )

    assert result == "Generated answer"


def test_ask_retrieves_with_requested_top_k():
    pipeline = FakePipeline()
    generator = FakeGenerator()

    system = RAGSystem(
        pipeline=pipeline,
        generator=generator,
    )

    system.ask(
        "What was Microsoft's revenue?",
        top_k=3,
    )

    assert pipeline.question == "What was Microsoft's revenue?"
    assert pipeline.top_k == 3


def test_ask_passes_retrieval_results_to_generator():
    pipeline = FakePipeline()
    generator = FakeGenerator()

    system = RAGSystem(
        pipeline=pipeline,
        generator=generator,
    )

    system.ask("What was Microsoft's revenue?")

    assert generator.question == "What was Microsoft's revenue?"
    assert generator.results is not None
    assert len(generator.results) == 1


def test_empty_question_raises_error():
    system = RAGSystem(
        pipeline=FakePipeline(),
        generator=FakeGenerator(),
    )

    with pytest.raises(ValueError):
        system.ask("")


def test_whitespace_question_raises_error():
    system = RAGSystem(
        pipeline=FakePipeline(),
        generator=FakeGenerator(),
    )

    with pytest.raises(ValueError):
        system.ask("   ")