"""
A1 — PDF loader.

Validates the input file, computes a stable content hash, assigns a
paper_id, detects page count, and makes a best-effort determination of
whether the PDF is a scanned/image-only document versus a digital
text-native document.
"""

from __future__ import annotations

import hashlib
import os
import uuid

import fitz  # pymupdf

from ..config import PipelineConfig, DEFAULT_CONFIG
from ..models import PDFLoadResult


class PDFValidationError(ValueError):
    """Raised when the input path is not a readable, valid PDF."""


def _compute_file_hash(path: str, algo: str = "sha256") -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_paper_id(file_hash: str) -> str:
    # Short, stable, human-scannable id derived from the hash.
    return f"paper_{file_hash[:10]}"


def validate_pdf(path: str) -> None:
    if not os.path.exists(path):
        raise PDFValidationError(f"File does not exist: {path}")
    if not os.path.isfile(path):
        raise PDFValidationError(f"Path is not a file: {path}")
    if os.path.getsize(path) == 0:
        raise PDFValidationError(f"File is empty: {path}")
    with open(path, "rb") as f:
        header = f.read(5)
    if header != b"%PDF-":
        raise PDFValidationError(f"File does not have a valid PDF header: {path}")
    try:
        doc = fitz.open(path)
        if doc.page_count < 1:
            raise PDFValidationError(f"PDF has no pages: {path}")
        doc.close()
    except PDFValidationError:
        raise
    except Exception as e:
        raise PDFValidationError(f"PDF failed to open with pymupdf: {e}") from e


def _detect_scanned(doc: "fitz.Document", config: PipelineConfig, sample_pages: int = 5) -> bool:
    """
    Heuristic: sample the first N pages; if the average extractable text
    per page is below a threshold AND the page contains at least one large
    image, treat the document as scanned (image-only).
    """
    n = min(sample_pages, doc.page_count)
    if n == 0:
        return False

    total_chars = 0
    pages_with_large_image = 0

    for i in range(n):
        page = doc[i]
        text = page.get_text("text") or ""
        total_chars += len(text.strip())

        images = page.get_images(full=True)
        page_rect_area = page.rect.width * page.rect.height
        for img in images:
            try:
                bbox_list = page.get_image_bbox(img)
                area = bbox_list.width * bbox_list.height
                if page_rect_area > 0 and (area / page_rect_area) > 0.5:
                    pages_with_large_image += 1
                    break
            except Exception:
                continue

    avg_chars_per_page = total_chars / n
    mostly_image_pages = pages_with_large_image >= max(1, n // 2)

    return avg_chars_per_page < config.SCANNED_TEXT_CHAR_THRESHOLD and mostly_image_pages


def load_pdf(path: str, config: PipelineConfig = DEFAULT_CONFIG) -> PDFLoadResult:
    """
    Validate and load top-level metadata for a PDF file.

    Raises:
        PDFValidationError: if the file is missing, empty, or not a valid PDF.
    """
    validate_pdf(path)

    file_hash = _compute_file_hash(path)
    paper_id = _make_paper_id(file_hash)
    file_name = os.path.basename(path)
    file_size = os.path.getsize(path)

    doc = fitz.open(path)
    try:
        page_count = doc.page_count
        is_scanned = _detect_scanned(doc, config)
        pdf_metadata = dict(doc.metadata) if doc.metadata else {}
    finally:
        doc.close()

    return PDFLoadResult(
        paper_id=paper_id,
        file_name=file_name,
        file_path=os.path.abspath(path),
        file_hash=file_hash,
        page_count=page_count,
        is_scanned=is_scanned,
        file_size_bytes=file_size,
        pdf_metadata=pdf_metadata,
    )
