"""Index a single local PDF and report how many pages contributed text."""

import argparse
from pathlib import Path

from app.ingestion.chunker import chunk_pages
from app.ingestion.pdf_processor import PDFProcessingError, extract_pdf
from app.retrieval.vector_store import DEFAULT_STORE, VectorStore


def index_pdf(path: str | Path, store: VectorStore) -> dict:
    pages = extract_pdf(path)
    source = pages[0]["source_filename"]
    chunks = chunk_pages(pages)
    indexed = store.replace_document(source, chunks)
    return {
        "filename": source,
        "total_pages": len(pages),
        "extracted_pages": sum(page["has_text"] for page in pages),
        "generated_chunks": len(chunks),
        "indexed_chunks": indexed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index or update a local PDF.")
    parser.add_argument("path", type=Path)
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE)
    args = parser.parse_args()
    try:
        stats = index_pdf(args.path, VectorStore(args.store))
    except (OSError, PDFProcessingError) as exc:
        parser.error(str(exc))
    print(f"Document filename: {stats['filename']}")
    print(f"Total pages: {stats['total_pages']}")
    print(f"Extracted pages: {stats['extracted_pages']}")
    print(f"Generated chunks: {stats['generated_chunks']}")
    print(f"Successfully indexed chunks: {stats['indexed_chunks']}")
