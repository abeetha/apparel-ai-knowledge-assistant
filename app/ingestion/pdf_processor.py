"""Extract untrusted PDF text and retain the source of each page."""

import argparse
import json
from pathlib import Path
from typing import TypedDict

import pymupdf


class PDFPage(TypedDict):
    source_filename: str
    page_number: int
    total_pages: int
    text: str
    character_count: int
    has_text: bool


class PDFProcessingError(ValueError):
    """The PDF could not be read completely."""


def extract_pdf(path: str | Path) -> list[PDFPage]:
    """Return all pages in file order, including pages without extractable text."""
    path = Path(path)
    if path.stat().st_size == 0:
        raise PDFProcessingError(f"{path.name} is empty.")

    try:
        document = pymupdf.open(path)
    except (pymupdf.FileDataError, pymupdf.mupdf.FzErrorBase) as exc:
        raise PDFProcessingError(f"{path.name} is an invalid or corrupt PDF.") from exc

    with document:
        if not document.is_pdf or document.is_repaired:
            raise PDFProcessingError(f"{path.name} is an invalid or corrupt PDF.")
        if document.needs_pass:
            raise PDFProcessingError(f"{path.name} is password-protected.")
        total = document.page_count
        if total == 0:
            raise PDFProcessingError(f"{path.name} has no pages.")

        pages: list[PDFPage] = []
        for index in range(total):
            # MuPDF can return partial or empty text after a decoding error.
            pymupdf.TOOLS.reset_mupdf_warnings()
            try:
                text = document[index].get_text("text")
            except Exception as exc:
                raise PDFProcessingError(
                    f"{path.name} could not be read on page {index + 1}."
                ) from exc
            warnings = pymupdf.TOOLS.mupdf_warnings()
            if warnings:
                raise PDFProcessingError(
                    f"{path.name} may have incomplete text on page {index + 1}. {warnings}"
                )
            pages.append(
                PDFPage(
                    source_filename=path.name,
                    page_number=index + 1,
                    total_pages=total,
                    text=text,
                    character_count=len(text),
                    has_text=bool(text.strip()),
                )
            )
        return pages


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Print PDF pages as JSON.")
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(extract_pdf(args.path), indent=2))
    except (OSError, PDFProcessingError) as exc:
        parser.error(str(exc))
