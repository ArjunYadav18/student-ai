"""Phase 2 tests: multi-format parsing (PDF, scanned PDF OCR, DOCX, MD, TXT, PNG), chunking, and strict Annex B metadata."""

from __future__ import annotations

from pathlib import Path

import fitz
import pytest
from docx import Document
from PIL import Image, ImageDraw
from pydantic import ValidationError

from app.ingestion.chunker import chunk_pages, extract_cross_references
from app.ingestion.models import SourceMetadata
from app.ingestion.ocr import get_tesseract_version, is_tesseract_available
from app.ingestion.parser import parse_document

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "data" / "documents"


def _sample_meta(**overrides: object) -> SourceMetadata:
    base: dict[str, object] = {
        "doc_id": "TEST-DOC-01",
        "title": "Test University Regulation",
        "issuer": "Office of the Registrar",
        "authority_level": 1,
        "doc_type": "regulation",
        "version": "1.0",
        "effective_from": "2025-07-01",
        "effective_to": "",
        "supersedes": "",
        "scope_programmes": "B.Tech",
        "scope_batches": "2023+",
        "provenance": "https://dtu.ac.in/test",
        "retrieved_on": "2026-12-21",
        "synthetic": "Y",
    }
    base.update(overrides)
    return SourceMetadata.model_validate(base)


def test_tesseract_ocr_available_locally() -> None:
    assert is_tesseract_available(), "Tesseract OCR must be available locally"
    ver = get_tesseract_version()
    assert ver is not None and len(ver) > 0


def test_strict_annex_b_metadata_rejects_missing_or_invalid_fields() -> None:
    # Missing required field -> must raise, never silently invent
    with pytest.raises(ValidationError):
        SourceMetadata.model_validate(
            {
                "doc_id": "BAD-01",
                "title": "Missing Issuer",
                "authority_level": 1,
                "doc_type": "regulation",
                "version": "1.0",
                "effective_from": "2025-07-01",
                "scope_programmes": "ALL",
                "scope_batches": "ALL",
                "provenance": "https://example.edu",
                "retrieved_on": "2026-12-21",
                "synthetic": "Y",
            }
        )

    # effective_to before effective_from -> rejected
    with pytest.raises(ValidationError):
        _sample_meta(effective_from="2026-08-01", effective_to="2026-07-01")

    # Invalid authority level -> rejected
    with pytest.raises(ValidationError):
        _sample_meta(authority_level=6)

    # Malformed date -> rejected
    with pytest.raises(ValidationError):
        _sample_meta(effective_from="20-11-2026")


def test_real_dtu_scanned_pdfs_ocr_and_page_provenance(tmp_path: Path) -> None:
    # 1. Real scanned 1-page DTU circular: file0935.pdf
    pages_circ = parse_document(DOCS_DIR / "file0935.pdf", ocr_cache_dir=tmp_path / "cache")
    assert len(pages_circ) == 1
    assert pages_circ[0].page == 1
    assert pages_circ[0].extraction_method == "ocr"
    assert "75%" in pages_circ[0].text
    assert "R.1(B).22" in pages_circ[0].text or "R.1(B)" in pages_circ[0].text

    # 2. Real scanned 2-page DTU advisory: Examination_Advisory_ETE_Nov2026.pdf
    pages_adv = parse_document(
        DOCS_DIR / "Examination_Advisory_ETE_Nov2026.pdf", ocr_cache_dir=tmp_path / "cache"
    )
    assert len(pages_adv) == 2
    assert [p.page for p in pages_adv] == [1, 2]
    assert all(p.extraction_method == "ocr" for p in pages_adv)
    assert "15 minutes" in pages_adv[0].text
    assert "ExamSetu" in pages_adv[0].text
    assert "UFM" in pages_adv[1].text


def test_scanned_image_pdf_and_png_ocr_roundtrip(tmp_path: Path) -> None:
    # Create a clean high-contrast synthetic notice image
    img = Image.new("RGB", (1200, 400), color="white")
    draw = ImageDraw.Draw(img)
    lines = [
        "Clause 7.2 Attendance Policy",
        "Minimum attendance required shall be 80% for all B.Tech students.",
        "Subject to Annexure-I and Table 4 regulations.",
    ]
    y = 40
    for ln in lines:
        draw.text((40, y), ln, fill="black")
        y += 60
    png_path = tmp_path / "notice.png"
    img.save(str(png_path))

    # 1. Direct PNG OCR
    png_pages = parse_document(png_path)
    assert len(png_pages) == 1
    assert png_pages[0].page == 1
    assert png_pages[0].extraction_method == "ocr"
    assert "80%" in png_pages[0].text

    # 2. Image-only scanned PDF (zero embedded text)
    pdf_path = tmp_path / "scanned_notice.pdf"
    doc = fitz.open()
    page = doc.new_page(width=600, height=250)
    page.insert_image(fitz.Rect(0, 0, 600, 250), filename=str(png_path))
    doc.save(str(pdf_path))
    doc.close()

    pdf_pages = parse_document(pdf_path)
    assert len(pdf_pages) == 1
    assert pdf_pages[0].extraction_method == "ocr"
    assert "80%" in pdf_pages[0].text


def test_docx_markdown_txt_and_chunk_provenance(tmp_path: Path) -> None:
    # DOCX with headings, table, and explicit page break
    docx_path = tmp_path / "policy.docx"
    d = Document()
    d.add_heading("Clause 4.1 Attendance Requirement", level=1)
    d.add_paragraph("Minimum attendance of 75% is required. See Annexure-III for Summer Semester.")
    tbl = d.add_table(rows=2, cols=2)
    tbl.rows[0].cells[0].text = "Program"
    tbl.rows[0].cells[1].text = "Min Attendance"
    tbl.rows[1].cells[0].text = "B.Tech"
    tbl.rows[1].cells[1].text = "75%"
    d.add_page_break()
    d.add_heading("Clause 4.2 Condonation", level=1)
    d.add_paragraph("Dean may relax attendance up to 10% under Clause R.1(B).22.")
    d.save(str(docx_path))

    docx_pages = parse_document(docx_path)
    assert len(docx_pages) == 2
    assert [p.page for p in docx_pages] == [1, 2]
    assert "| Program | Min Attendance |" in docx_pages[0].text

    meta = _sample_meta(doc_id="DOCX-TEST-01")
    chunks = chunk_pages(docx_pages, meta, chunk_size=500, chunk_overlap=50)
    assert len(chunks) >= 2
    pages_seen = {c.page for c in chunks}
    assert pages_seen == {1, 2}
    for ch in chunks:
        cm = ch.to_chroma_metadata()
        assert cm["doc_id"] == "DOCX-TEST-01"
        assert cm["version"] == "1.0"
        assert cm["effective_from"] == "2025-07-01"
        assert cm["synthetic"] == "Y"
        assert cm["page"] in (1, 2)
        assert cm["section"] != ""

    refs = extract_cross_references(docx_pages[0].text + "\n" + docx_pages[1].text)
    assert any("Annexure-III" in r for r in refs)
    assert any("R.1(B).22" in r for r in refs)

    # Markdown and TXT
    md_path = tmp_path / "rules.md"
    md_path.write_text("# Section 1\nMinimum passing marks is 35%.\n--- page 2 ---\n# Section 2\nSee Table 4.", encoding="utf-8")
    md_pages = parse_document(md_path)
    assert [p.page for p in md_pages] == [1, 2]

    txt_path = tmp_path / "notes.txt"
    txt_path.write_text("Page one content.\fPage two content.", encoding="utf-8")
    txt_pages = parse_document(txt_path)
    assert [p.page for p in txt_pages] == [1, 2]
