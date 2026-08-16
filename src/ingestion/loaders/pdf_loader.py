"""
PDF document loader.

Extracts text from a PDF file, page by page, and returns a structured,
in-memory representation that later pipeline stages (chunking, embedding)
can consume without needing to know anything about PyMuPDF or file I/O.

This module intentionally does ONE thing: turn a PDF file on disk into
structured page text. It does not chunk, embed, or persist anything.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pymupdf


class PDFLoadError(Exception):
    """Base exception for all PDF loading failures."""


class PDFNotFoundError(PDFLoadError):
    """Raised when the given path does not point to an existing file."""


class InvalidPDFError(PDFLoadError):
    """Raised when the file exists but cannot be opened/parsed as a PDF."""


@dataclass(frozen=True)
class PageContent:
    """Text extracted from a single PDF page.

    Attributes:
        page_number: 1-indexed page number (human-friendly, matches what a
            user would see if they opened the PDF in a viewer).
        text: Cleaned, extracted text content of the page.
        char_count: Number of characters in `text`, precomputed for
            convenience (e.g. skipping empty pages during chunking).
    """

    page_number: int
    text: str
    char_count: int = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "char_count", len(self.text))


@dataclass(frozen=True)
class PDFDocument:
    """Structured representation of a fully-loaded PDF document.

    Attributes:
        source_path: Path to the original PDF file, as a string.
        page_count: Total number of pages in the document.
        pages: Extracted content for each page, in page order.
    """

    source_path: str
    page_count: int
    pages: list[PageContent]

    @property
    def full_text(self) -> str:
        """Concatenation of all page texts, in order.

        Convenience accessor for callers that don't care about page
        boundaries. The chunking pipeline will typically use `pages`
        directly instead, to preserve per-chunk page metadata.
        """
        return "\n\n".join(page.text for page in self.pages)


def _clean_page_text(raw_text: str) -> str:
    """Normalize whitespace in raw extracted page text.

    Keeps this stage lightweight — deeper cleaning (de-hyphenation,
    boilerplate removal, etc.) belongs in the chunking pipeline, not here.
    """
    lines = (line.strip() for line in raw_text.splitlines())
    non_empty_lines = [line for line in lines if line]
    return "\n".join(non_empty_lines).strip()


def load_pdf(file_path: str | Path) -> PDFDocument:
    """Load a PDF file and extract its text content page by page.

    Args:
        file_path: Path to the PDF file on disk.

    Returns:
        A `PDFDocument` containing the extracted text for every page,
        with 1-indexed page numbers preserved as metadata.

    Raises:
        PDFNotFoundError: If `file_path` does not exist or is not a file.
        InvalidPDFError: If the file exists but cannot be opened or parsed
            as a valid PDF.
    """
    path = Path(file_path)

    if not path.exists() or not path.is_file():
        raise PDFNotFoundError(f"PDF file not found: {path}")

    try:
        doc = pymupdf.open(path)
    except Exception as exc:
        raise InvalidPDFError(
            f"Could not open '{path}' as a valid PDF: {exc}"
        ) from exc

    try:
        if doc.is_encrypted:
            raise InvalidPDFError(
                f"PDF '{path}' is encrypted and cannot be read without a password."
            )

        pages: list[PageContent] = []

        for page_index in range(doc.page_count):
            page = doc.load_page(page_index)
            raw_text = page.get_text()
            cleaned_text = _clean_page_text(raw_text)

            pages.append(
                PageContent(
                    page_number=page_index + 1,
                    text=cleaned_text,
                )
            )

    except InvalidPDFError:
        raise

    except Exception as exc:
        raise InvalidPDFError(
            f"Failed to extract text from '{path}': {exc}"
        ) from exc

    finally:
        doc.close()

    return PDFDocument(
        source_path=str(path),
        page_count=len(pages),
        pages=pages,
    )