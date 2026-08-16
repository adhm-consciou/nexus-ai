"""
Document chunking.

Splits the page-level text produced by `pdf_loader.load_pdf` into
overlapping, token-bounded chunks suitable for downstream embedding.

Strategy: recursive character splitting.
  1. Each page's text is recursively split on a hierarchy of separators
     (paragraph breaks, then line breaks, then sentence breaks, then
     spaces, then a hard token-window split as a last resort) so that no
     individual piece exceeds `max_tokens`.
  2. Adjacent pieces are then greedily merged back together up to
     `max_tokens` per chunk, so chunks are as close to the target range
     as the source text allows.
  3. A token-based overlap (10-15% of `max_tokens`) is carried from the
     end of one chunk into the start of the next, so context isn't lost
     at chunk boundaries.

Chunks never span multiple pages, so `page_number` metadata stays exact
per chunk. `chunk_index` is a single, contiguous counter across the whole
document (not reset per page), so chunks can be trivially ordered later.

This module does ONE thing: turn a `PDFDocument` into a list of
`DocumentChunk`s. It does not embed, store, or retrieve anything.
"""

from __future__ import annotations

from dataclasses import dataclass

import tiktoken

from src.ingestion.loaders.pdf_loader import PDFDocument

_DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")


class ChunkingError(Exception):
    """Base exception for chunking failures."""


@dataclass(frozen=True)
class ChunkingConfig:
    """Configuration for the chunking strategy."""

    min_tokens: int = 500
    max_tokens: int = 800
    overlap_ratio: float = 0.125
    encoding_name: str = "cl100k_base"

    def __post_init__(self) -> None:
        if self.min_tokens <= 0:
            raise ValueError("min_tokens must be positive")
        if self.max_tokens < self.min_tokens:
            raise ValueError("max_tokens must be >= min_tokens")
        if not (0.0 <= self.overlap_ratio < 1.0):
            raise ValueError("overlap_ratio must be in [0.0, 1.0)")

    @property
    def overlap_tokens(self) -> int:
        """Absolute overlap size in tokens."""
        return int(self.max_tokens * self.overlap_ratio)


@dataclass(frozen=True)
class DocumentChunk:
    """A single chunk of text ready for embedding."""

    document_id: str
    source_path: str
    page_number: int
    chunk_index: int
    text: str
    token_count: int


class _TokenCounter:
    """Thin wrapper around a tiktoken encoding."""

    def __init__(self, encoding_name: str) -> None:
        self._encoding = tiktoken.get_encoding(encoding_name)

    def count(self, text: str) -> int:
        if not text:
            return 0
        return len(self._encoding.encode(text))

    def encode(self, text: str) -> list[int]:
        return self._encoding.encode(text)

    def decode(self, tokens: list[int]) -> str:
        return self._encoding.decode(tokens)


def chunk_document(
    document: PDFDocument,
    document_id: str,
    config: ChunkingConfig | None = None,
) -> list[DocumentChunk]:
    """Chunk a loaded PDF document into overlapping, token-bounded chunks."""

    if not document_id or not document_id.strip():
        raise ValueError("document_id must be a non-empty string")

    cfg = config or ChunkingConfig()
    counter = _TokenCounter(cfg.encoding_name)

    chunks: list[DocumentChunk] = []
    chunk_index = 0

    for page in document.pages:
        if not page.text.strip():
            continue

        pieces = _split_text_recursive(
            page.text,
            _DEFAULT_SEPARATORS,
            cfg.max_tokens,
            counter,
        )

        chunk_texts = _merge_pieces_into_chunks(
            pieces,
            cfg.max_tokens,
            cfg.overlap_tokens,
            counter,
        )

        for text in chunk_texts:
            text = text.strip()

            if not text:
                continue

            chunks.append(
                DocumentChunk(
                    document_id=document_id,
                    source_path=document.source_path,
                    page_number=page.page_number,
                    chunk_index=chunk_index,
                    text=text,
                    token_count=counter.count(text),
                )
            )

            chunk_index += 1

    return chunks


def _split_text_recursive(
    text: str,
    separators: tuple[str, ...],
    max_tokens: int,
    counter: _TokenCounter,
) -> list[str]:
    """Recursively split text so no piece exceeds max_tokens."""

    text = text.strip()

    if not text:
        return []

    if counter.count(text) <= max_tokens:
        return [text]

    if not separators:
        return _hard_split_by_tokens(text, max_tokens, counter)

    sep, *rest = separators

    if sep == "":
        return _hard_split_by_tokens(text, max_tokens, counter)

    parts = [p for p in text.split(sep) if p]

    if len(parts) <= 1:
        return _split_text_recursive(
            text,
            tuple(rest),
            max_tokens,
            counter,
        )

    pieces: list[str] = []

    for i, part in enumerate(parts):
        piece = part if i == len(parts) - 1 else part + sep

        if counter.count(piece) <= max_tokens:
            pieces.append(piece)
        else:
            pieces.extend(
                _split_text_recursive(
                    piece,
                    tuple(rest),
                    max_tokens,
                    counter,
                )
            )

    return pieces


def _hard_split_by_tokens(
    text: str,
    max_tokens: int,
    counter: _TokenCounter,
) -> list[str]:
    """Last-resort split using raw token windows."""

    tokens = counter.encode(text)

    return [
        counter.decode(tokens[i : i + max_tokens]).strip()
        for i in range(0, len(tokens), max_tokens)
    ]


def _merge_pieces_into_chunks(
    pieces: list[str],
    max_tokens: int,
    overlap_tokens: int,
    counter: _TokenCounter,
) -> list[str]:
    """Greedily merge pieces into chunks up to max_tokens."""

    chunks: list[str] = []
    current = ""

    for piece in pieces:
        piece_tokens = counter.count(piece)
        candidate = current + piece

        if current and counter.count(candidate) > max_tokens:
            chunks.append(current.strip())

            available_for_overlap = max(
                0,
                max_tokens - piece_tokens,
            )

            overlap_to_use = min(
                overlap_tokens,
                available_for_overlap,
            )

            current = (
                _tail_overlap(
                    current,
                    overlap_to_use,
                    counter,
                )
                + piece
            )

        else:
            current = candidate

    if current.strip():
        chunks.append(current.strip())

    return chunks


def _tail_overlap(
    text: str,
    overlap_tokens: int,
    counter: _TokenCounter,
) -> str:
    """Return the last overlap_tokens tokens of text."""

    if overlap_tokens <= 0 or not text:
        return ""

    tokens = counter.encode(text)

    if len(tokens) <= overlap_tokens:
        return text

    return counter.decode(tokens[-overlap_tokens:])