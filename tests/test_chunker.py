from app.ingestion.chunker import chunk_pages
from app.ingestion.pdf_processor import PDFPage


def page(text, number=1, filename="QC.pdf"):
    return PDFPage(
        source_filename=filename,
        page_number=number,
        total_pages=3,
        text=text,
        character_count=len(text),
        has_text=bool(text.strip()),
    )


def test_chunk_size_overlap_and_deterministic_ids():
    text = "0123456789abcdef" * 125
    pages = [page(text)]
    chunks = chunk_pages(pages)
    assert [c["text"] for c in chunks] == [text[:1000], text[850:1850], text[1700:]]
    assert [c["character_count"] for c in chunks] == [1000, 1000, 300]
    assert [c["chunk_index"] for c in chunks] == [0, 1, 2]
    assert len({c["chunk_id"] for c in chunks}) == 3
    assert chunks == chunk_pages(pages)
    assert len(chunk_pages([page(text[:1000])])) == 1


def test_blank_pages_and_source_boundaries():
    chunks = chunk_pages([
        page("Inspect seams"),
        page(" \n", 2),
        page("Inspect seams", 3),
        page("Inspect seams", filename="SOP.pdf"),
    ])
    assert [(c["source_filename"], c["page_number"]) for c in chunks] == [
        ("QC.pdf", 1), ("QC.pdf", 3), ("SOP.pdf", 1)
    ]
    assert all(c["total_pages"] == 3 and c["text"] == "Inspect seams" for c in chunks)
    assert len({c["chunk_id"] for c in chunks}) == 3
