import pymupdf
import pytest

from app.ingestion.pdf_processor import PDFProcessingError, extract_pdf


def test_single_page_metadata_and_unmodified_text(tmp_path):
    path = tmp_path / "Sewing SOP.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 72), "Inspect  seams.")
        doc.save(path)

    text = "Inspect  seams.\n"
    assert extract_pdf(path) == [
        {
            "source_filename": path.name,
            "page_number": 1,
            "total_pages": 1,
            "text": text,
            "character_count": len(text),
            "has_text": True,
        }
    ]


def test_page_order_and_blank_middle_page(tmp_path):
    path = tmp_path / "QC.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 72), "Cutting")
        doc.new_page()
        doc.new_page().insert_text((72, 72), "Finishing")
        doc.save(path)

    pages = extract_pdf(path)
    assert [p["page_number"] for p in pages] == [1, 2, 3]
    assert [p["text"] for p in pages] == ["Cutting\n", "", "Finishing\n"]
    assert [p["has_text"] for p in pages] == [True, False, True]
    for page in pages:
        assert page["source_filename"] == path.name
        assert page["total_pages"] == 3
        assert page["character_count"] == len(page["text"])


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"", "empty"),
        (b"plain text", "invalid or corrupt"),
        (b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog", "invalid or corrupt"),
    ],
)
def test_unreadable_pdf(tmp_path, content, message):
    path = tmp_path / "bad.pdf"
    path.write_bytes(content)
    with pytest.raises(PDFProcessingError, match=message):
        extract_pdf(path)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing.pdf"):
        extract_pdf(tmp_path / "missing.pdf")


def test_password_protected_pdf(tmp_path):
    path = tmp_path / "locked.pdf"
    with pymupdf.open() as doc:
        doc.new_page()
        doc.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="test-only")

    with pytest.raises(PDFProcessingError, match="password-protected"):
        extract_pdf(path)


def test_damaged_stream_is_not_reported_as_blank(tmp_path):
    path = tmp_path / "damaged.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 72), "Check stitching")
        # Label uncompressed text as compressed to trigger a decoder warning.
        doc.xref_set_key(page.get_contents()[0], "Filter", "/FlateDecode")
        doc.save(path)

    with pytest.raises(PDFProcessingError, match=r"damaged\.pdf.*page 1"):
        extract_pdf(path)


def test_extraction_error_reports_failing_page(tmp_path, monkeypatch):
    path = tmp_path / "fault.pdf"
    with pymupdf.open() as doc:
        doc.new_page()
        doc.new_page()
        doc.save(path)

    def fail_on_second_page(page, *args, **kwargs):
        if page.number == 1:
            raise RuntimeError("Cannot decode text")
        return "First page"

    monkeypatch.setattr(pymupdf.Page, "get_text", fail_on_second_page)
    with pytest.raises(PDFProcessingError, match=r"fault\.pdf.*page 2"):
        extract_pdf(path)
