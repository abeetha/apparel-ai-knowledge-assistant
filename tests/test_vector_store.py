import subprocess
import sys

import pymupdf

from app.ingestion.index_pdf import index_pdf
from app.retrieval.vector_store import VectorStore


def write_pdf(path, *texts):
    with pymupdf.open() as doc:
        for text in texts:
            page = doc.new_page()
            if text:
                page.insert_text((72, 72), text)
        doc.save(path)


def test_persistent_semantic_search_and_document_updates(tmp_path):
    pdf = tmp_path / "Quality SOP.pdf"
    database = tmp_path / "chroma"
    inspection = "Examine incoming cloth rolls for tears, holes and colour defects."
    write_pdf(pdf, "Pack finished shirts into cartons.", "", inspection)

    # A separate process ensures the next client reads a persisted index.
    run = subprocess.run(
        [sys.executable, "-m", "app.ingestion.index_pdf", str(pdf), "--store", str(database)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Total pages: 3" in run.stdout
    assert "Extracted pages: 2" in run.stdout
    assert "Successfully indexed chunks: 2" in run.stdout

    store = VectorStore(database)
    try:
        other = tmp_path / "Office.pdf"
        write_pdf(other, "Payroll is processed monthly.", "Book annual leave in advance.")
        index_pdf(other, store)
        matches = store.search("How should we inspect fabric for damage?")
        assert len(matches) == 3
        best = matches[0]
        assert best["source_filename"] == pdf.name
        assert best["page_number"] == best["total_pages"] == 3
        assert best["text"] == inspection + "\n"
        assert best["similarity"] > matches[1]["similarity"]
        assert store.collection.configuration["hnsw"]["space"] == "cosine"
        assert len(store.collection.get(ids=[best["chunk_id"]], include=["embeddings"])["embeddings"][0]) == 384

        index_pdf(pdf, store)
        assert store.collection.count() == 4
        write_pdf(pdf, "Measure sleeve length before sewing.")
        index_pdf(pdf, store)
        assert store.collection.count() == 3
        updated = store.collection.get(where={"source_filename": pdf.name})
        assert updated["documents"] == ["Measure sleeve length before sewing.\n"]
        assert updated["metadatas"][0]["total_pages"] == 1
    finally:
        store.client.close()
