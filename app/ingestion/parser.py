"""Multi-format document parser with Tesseract OCR fallback and page-level provenance.

Supported formats:
- PDF (`.pdf`): embedded text + pdfplumber Markdown tables + automatic Tesseract OCR fallback for scanned pages
- DOCX (`.docx`): paragraphs, headings, and Markdown tables with page break tracking
- Markdown (`.md`) and Plain Text (`.txt`): optional form-feed / page markers preserved
- Images (`.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.bmp`, `.webp`): Tesseract OCR (including multi-frame TIFF)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageSequence

from app.ingestion.models import ParsedPage
from app.ingestion.ocr import ocr_image, ocr_pdf_page

SUPPORTED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
SUPPORTED_TEXT_SUFFIXES = {".txt", ".md", ".markdown"}
SUPPORTED_SUFFIXES = {".pdf", ".docx"} | SUPPORTED_IMAGE_SUFFIXES | SUPPORTED_TEXT_SUFFIXES

MIN_EMBEDDED_TEXT_CHARS = 30
PAGE_MARKER_RE = re.compile(r"^\s*(?:---+\s*page\s+(\d+)\s*---+|\f)\s*$", re.IGNORECASE)


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest for idempotent persistence and OCR caching."""
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _format_table_markdown(rows: list[list[str | None]]) -> str:
    cleaned_rows: list[list[str]] = []
    for row in rows:
        cells = [re.sub(r"\s+", " ", (c or "")).strip().replace("|", "\\|") for c in row]
        if any(cells):
            cleaned_rows.append(cells)
    if not cleaned_rows:
        return ""
    max_cols = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (max_cols - len(r)) for r in cleaned_rows]
    header = "| " + " | ".join(padded[0]) + " |"
    sep = "| " + " | ".join(["---"] * max_cols) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, sep, *body])


def _load_ocr_cache(cache_file: Path | None) -> dict[str, dict[str, object]]:
    if cache_file is None or not cache_file.exists():
        return {}
    try:
        return json.loads(cache_file.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_ocr_cache(cache_file: Path | None, cache_data: dict[str, dict[str, object]]) -> None:
    if cache_file is None:
        return
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(cache_data, indent=2), encoding="utf-8")


def parse_pdf(
    file_path: Path,
    *,
    ocr_dpi: int = 220,
    tesseract_cmd: str | None = None,
    ocr_cache_dir: Path | None = None,
    page_subset: Iterable[int] | None = None,
) -> list[ParsedPage]:
    """Parse PDF preserving 1-indexed page numbers, tables, and automatic OCR fallback."""
    import fitz
    import pdfplumber

    file_hash = compute_file_sha256(file_path)
    cache_file = (ocr_cache_dir / f"{file_hash}.json") if ocr_cache_dir is not None else None
    ocr_cache = _load_ocr_cache(cache_file)
    cache_dirty = False

    selected_pages = set(page_subset) if page_subset is not None else None
    pages_by_num: dict[int, ParsedPage] = {}
    ocr_needed_pages: list[int] = []

    with fitz.open(str(file_path)) as fdoc, pdfplumber.open(str(file_path)) as pdoc:
        total_pages = len(fdoc)
        for idx in range(total_pages):
            page_num = idx + 1
            if selected_pages is not None and page_num not in selected_pages:
                continue

            raw_text = fdoc[idx].get_text("text").strip()
            tables_md: list[str] = []
            try:
                extracted_tables = pdoc.pages[idx].extract_tables() or []
                for tbl in extracted_tables:
                    md = _format_table_markdown(tbl)
                    if md:
                        tables_md.append(md)
            except Exception:
                tables_md = []

            if len(raw_text) >= MIN_EMBEDDED_TEXT_CHARS or tables_md:
                combined_parts = [p for p in [raw_text, *tables_md] if p]
                method = "table" if tables_md else "text"
                pages_by_num[page_num] = ParsedPage(
                    page=page_num,
                    text="\n\n".join(combined_parts),
                    extraction_method=method,
                    tables_count=len(tables_md),
                    ocr_confidence=None,
                )
            else:
                cache_key = str(page_num)
                if cache_key in ocr_cache:
                    cached = ocr_cache[cache_key]
                    pages_by_num[page_num] = ParsedPage(
                        page=page_num,
                        text=str(cached.get("text", "")),
                        extraction_method="ocr",
                        tables_count=0,
                        ocr_confidence=float(cached.get("confidence", 0.0)),
                    )
                else:
                    ocr_needed_pages.append(page_num)

    # Run Tesseract OCR for uncached scanned pages (parallelized across external tesseract processes)
    if ocr_needed_pages:
        zoom = ocr_dpi / 72.0
        rendered_images: list[tuple[int, Image.Image]] = []
        with fitz.open(str(file_path)) as fdoc:
            for pno in ocr_needed_pages:
                pix = fdoc[pno - 1].get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
                rendered_images.append((pno, Image.frombytes("RGB", [pix.width, pix.height], pix.samples)))

        def _run_one(item: tuple[int, Image.Image]) -> tuple[int, str, float]:
            pno, img = item
            txt, conf = ocr_image(img, tesseract_cmd=tesseract_cmd)
            return pno, txt, conf

        workers = min(max(1, (os.cpu_count() or 2) // 2), 4, len(rendered_images))
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                ocr_results = list(pool.map(_run_one, rendered_images))
        else:
            ocr_results = [_run_one(item) for item in rendered_images]

        for pno, ocr_text, ocr_conf in ocr_results:
            ocr_cache[str(pno)] = {"text": ocr_text, "confidence": ocr_conf}
            cache_dirty = True
            pages_by_num[pno] = ParsedPage(
                page=pno,
                text=ocr_text,
                extraction_method="ocr",
                tables_count=0,
                ocr_confidence=ocr_conf,
            )

    if cache_dirty:
        _save_ocr_cache(cache_file, ocr_cache)

    return [pages_by_num[p] for p in sorted(pages_by_num)]


def parse_docx(file_path: Path) -> list[ParsedPage]:
    """Parse DOCX paragraphs and tables in document order, tracking explicit page breaks."""
    from docx import Document
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(str(file_path))
    pages_buckets: dict[int, list[str]] = {1: []}
    tables_per_page: dict[int, int] = {1: 0}
    current_page = 1

    for child in doc.element.body.iterchildren():
        tag = child.tag
        if tag == qn("w:p"):
            para = Paragraph(child, doc)
            # Check for explicit page break before or inside paragraph
            has_page_break = any(
                br.get(qn("w:type")) == "page" for br in child.findall(f".//{qn('w:br')}")
            ) or bool(child.findall(f".//{qn('w:lastRenderedPageBreak')}"))
            text = para.text.strip()
            if has_page_break and pages_buckets[current_page]:
                current_page += 1
                pages_buckets.setdefault(current_page, [])
                tables_per_page.setdefault(current_page, 0)
            if text:
                style_name = (para.style.name or "") if para.style else ""
                if style_name.lower().startswith("heading"):
                    pages_buckets[current_page].append(f"## {text}")
                else:
                    pages_buckets[current_page].append(text)
        elif tag == qn("w:tbl"):
            tbl = Table(child, doc)
            rows = [[cell.text.strip() for cell in row.cells] for row in tbl.rows]
            md = _format_table_markdown(rows)
            if md:
                pages_buckets[current_page].append(md)
                tables_per_page[current_page] = tables_per_page.get(current_page, 0) + 1

    parsed: list[ParsedPage] = []
    for pno in sorted(pages_buckets):
        joined = "\n\n".join(pages_buckets[pno]).strip()
        if joined:
            tcount = tables_per_page.get(pno, 0)
            parsed.append(
                ParsedPage(
                    page=pno,
                    text=joined,
                    extraction_method="table" if tcount > 0 else "text",
                    tables_count=tcount,
                    ocr_confidence=None,
                )
            )
    return parsed


def parse_text_or_markdown(file_path: Path) -> list[ParsedPage]:
    """Parse Markdown or plain-text files, splitting on form-feed or `--- page N ---` markers."""
    raw = file_path.read_text(encoding="utf-8-sig")
    if "\f" in raw:
        segments = raw.split("\f")
        return [
            ParsedPage(page=i + 1, text=seg.strip(), extraction_method="text")
            for i, seg in enumerate(segments)
            if seg.strip()
        ]

    pages_buckets: dict[int, list[str]] = {1: []}
    current_page = 1
    for line in raw.splitlines():
        m = PAGE_MARKER_RE.match(line)
        if m and m.group(1):
            current_page = int(m.group(1))
            pages_buckets.setdefault(current_page, [])
            continue
        pages_buckets.setdefault(current_page, []).append(line)

    parsed: list[ParsedPage] = []
    for pno in sorted(pages_buckets):
        content = "\n".join(pages_buckets[pno]).strip()
        if content:
            parsed.append(ParsedPage(page=pno, text=content, extraction_method="text"))
    return parsed


def parse_image(
    file_path: Path,
    *,
    tesseract_cmd: str | None = None,
) -> list[ParsedPage]:
    """Parse image files (including multi-page TIFFs) using Tesseract OCR."""
    pages: list[ParsedPage] = []
    with Image.open(file_path) as img:
        for idx, frame in enumerate(ImageSequence.Iterator(img), start=1):
            text, conf = ocr_image(frame.copy(), tesseract_cmd=tesseract_cmd)
            pages.append(
                ParsedPage(
                    page=idx,
                    text=text,
                    extraction_method="ocr",
                    tables_count=0,
                    ocr_confidence=conf,
                )
            )
    return pages


def parse_document(
    file_path: Path,
    *,
    ocr_dpi: int = 220,
    tesseract_cmd: str | None = None,
    ocr_cache_dir: Path | None = None,
    page_subset: Iterable[int] | None = None,
) -> list[ParsedPage]:
    """Dispatch document parsing by file extension with page-level provenance."""
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(
            f"Unsupported file format '{suffix}'. Supported: {sorted(SUPPORTED_SUFFIXES)}"
        )
    if suffix == ".pdf":
        return parse_pdf(
            file_path,
            ocr_dpi=ocr_dpi,
            tesseract_cmd=tesseract_cmd,
            ocr_cache_dir=ocr_cache_dir,
            page_subset=page_subset,
        )
    if suffix == ".docx":
        return parse_docx(file_path)
    if suffix in SUPPORTED_TEXT_SUFFIXES:
        return parse_text_or_markdown(file_path)
    return parse_image(file_path, tesseract_cmd=tesseract_cmd)
