"""Tesseract OCR wrapper with automatic Windows/Linux/Docker binary discovery."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from app.config import get_settings

WINDOWS_TESSERACT_CANDIDATES = (
    Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
    Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
    Path(os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe")),
)


def resolve_tesseract_cmd(explicit_cmd: str | None = None) -> str | None:
    """Locate the Tesseract executable across Docker/Linux PATH and standard Windows installs."""
    candidates: list[str | None] = [
        explicit_cmd,
        get_settings().tesseract_cmd,
        shutil.which("tesseract"),
    ]
    for cand in candidates:
        if cand and Path(cand).exists():
            return str(Path(cand))
    for win_path in WINDOWS_TESSERACT_CANDIDATES:
        if win_path.exists():
            return str(win_path)
    return None


def _configure_pytesseract(explicit_cmd: str | None = None) -> Any:
    try:
        import pytesseract
    except ImportError as exc:
        raise RuntimeError(
            "pytesseract is not installed. Run `pip install pytesseract` to enable OCR."
        ) from exc

    cmd = resolve_tesseract_cmd(explicit_cmd)
    if not cmd:
        raise RuntimeError(
            "Tesseract OCR executable not found. Install `tesseract-ocr` (Linux/Docker) "
            "or UB-Mannheim Tesseract (Windows) and set TESSERACT_CMD if not on PATH."
        )
    pytesseract.pytesseract.tesseract_cmd = cmd
    return pytesseract


def is_tesseract_available(explicit_cmd: str | None = None) -> bool:
    """Return True when both pytesseract and the tesseract binary are usable."""
    try:
        pytesseract = _configure_pytesseract(explicit_cmd)
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def get_tesseract_version(explicit_cmd: str | None = None) -> str | None:
    """Return installed Tesseract version string or None if unavailable."""
    try:
        pytesseract = _configure_pytesseract(explicit_cmd)
        return str(pytesseract.get_tesseract_version())
    except Exception:
        return None


def preprocess_for_ocr(image: Image.Image) -> Image.Image:
    """Normalize image mode and contrast to improve OCR accuracy on scanned documents."""
    gray = ImageOps.grayscale(image)
    enhanced = ImageOps.autocontrast(gray)
    return enhanced


def ocr_image(
    image: Image.Image,
    *,
    lang: str = "eng",
    tesseract_cmd: str | None = None,
) -> tuple[str, float]:
    """Run Tesseract OCR on a PIL image and return (cleaned_text, mean_confidence_0_to_100)."""
    pytesseract = _configure_pytesseract(tesseract_cmd)
    processed = preprocess_for_ocr(image)
    config = "--oem 3 --psm 6"
    text = pytesseract.image_to_string(processed, lang=lang, config=config)

    conf_values: list[float] = []
    try:
        data = pytesseract.image_to_data(
            processed, lang=lang, config=config, output_type=pytesseract.Output.DICT
        )
        for raw_conf, word in zip(data.get("conf", []), data.get("text", [])):
            if not str(word).strip():
                continue
            try:
                c = float(raw_conf)
            except (TypeError, ValueError):
                continue
            if c >= 0:
                conf_values.append(c)
    except Exception:
        conf_values = []

    mean_conf = round(sum(conf_values) / len(conf_values), 2) if conf_values else 0.0
    return text.strip(), mean_conf


def ocr_pdf_page(
    fitz_page: Any,
    *,
    dpi: int = 220,
    lang: str = "eng",
    tesseract_cmd: str | None = None,
) -> tuple[str, float]:
    """Render a PyMuPDF page at `dpi` and run Tesseract OCR."""
    zoom = dpi / 72.0
    import fitz

    pix = fitz_page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    return ocr_image(img, lang=lang, tesseract_cmd=tesseract_cmd)
