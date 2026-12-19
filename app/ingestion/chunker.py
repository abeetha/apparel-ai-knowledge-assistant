"""Split extracted text without crossing a page or document boundary."""

from collections.abc import Iterable
from hashlib import sha256
from typing import TypedDict

from app.ingestion.pdf_processor import PDFPage


class Chunk(TypedDict):
    chunk_id: str
    source_filename: str
    page_number: int
    total_pages: int
    chunk_index: int
    text: str
    character_count: int


def chunk_pages(
    pages: Iterable[PDFPage], chunk_size: int = 1000, overlap: int = 150
) -> list[Chunk]:
    """Use zero-based chunk positions within each original, one-based page."""
    if not 0 <= overlap < chunk_size:
        raise ValueError("Overlap must be nonnegative and smaller than chunk size.")

    chunks: list[Chunk] = []
    for page in pages:
        source = page["source_filename"]
        number = page["page_number"]
        text = page["text"]
        for index, start in enumerate(range(0, len(text), chunk_size - overlap)):
            part = text[start : start + chunk_size]
            if part.strip():
                key = f"{source}:{number}:{index}"
                chunks.append(
                    Chunk(
                        chunk_id=sha256(key.encode("utf-8")).hexdigest(),
                        source_filename=source,
                        page_number=number,
                        total_pages=page["total_pages"],
                        chunk_index=index,
                        text=part,
                        character_count=len(part),
                    )
                )
            if start + chunk_size >= len(text):
                break
    return chunks
