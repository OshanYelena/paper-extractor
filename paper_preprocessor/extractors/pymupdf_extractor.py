"""
A2 — Primary text and layout extractor, built on PyMuPDF (fitz).

This is the deterministic backbone of the pipeline. It walks the PDF's
native structured text dictionary (blocks -> lines -> spans) and produces
TextBlock objects that preserve bounding boxes, font size, bold flags,
and a best-effort reading order that accounts for simple multi-column
layouts (common in research papers).

PyMuPDF is used rather than relying on any LLM to "read" the PDF: the
LLM never sees raw PDF bytes in this pipeline, only text this extractor
already pulled out.
"""

from __future__ import annotations

from typing import List

import fitz  # pymupdf

from ..models import PageExtraction, TextBlock


def _is_bold(span_font: str, span_flags: int) -> bool:
    font_lower = (span_font or "").lower()
    if "bold" in font_lower:
        return True
    # PyMuPDF flag bit 4 (value 16) historically indicates "bold" in some builds;
    # fall back to font-name heuristic since flag semantics vary by version.
    try:
        return bool(span_flags & 2 ** 4)
    except Exception:
        return False


def _detect_columns(blocks: List[TextBlock], page_width: float, n_bins: int = 20) -> int:
    """
    Cheap column-count heuristic: histogram block x-centers into bins across
    the page width and look for a clear valley near the horizontal middle,
    which indicates a two-column layout gap.
    """
    if not blocks or page_width <= 0:
        return 1

    bin_width = page_width / n_bins
    hist = [0] * n_bins
    for b in blocks:
        x_center = (b.bbox[0] + b.bbox[2]) / 2
        idx = min(n_bins - 1, max(0, int(x_center / bin_width)))
        hist[idx] += 1

    mid_lo, mid_hi = int(n_bins * 0.42), int(n_bins * 0.58)
    mid_slice = hist[mid_lo:mid_hi]
    if not mid_slice:
        return 1

    max_count = max(hist) if hist else 0
    if max_count == 0:
        return 1

    mid_activity = sum(mid_slice) / len(mid_slice)
    if mid_activity < 0.15 * max_count and sum(hist) > 6:
        return 2
    return 1


def _assign_reading_order(blocks: List[TextBlock], n_columns: int, page_width: float) -> None:
    """
    Mutates `blocks` in place, setting `column` and `reading_order`.
    For single-column pages: simple top-to-bottom order.
    For two-column pages: left column top-to-bottom, then right column.
    """
    if n_columns <= 1:
        ordered = sorted(blocks, key=lambda b: (b.bbox[1], b.bbox[0]))
        for i, b in enumerate(ordered):
            b.column = 0
            b.reading_order = i
        return

    mid_x = page_width / 2
    left = [b for b in blocks if (b.bbox[0] + b.bbox[2]) / 2 < mid_x]
    right = [b for b in blocks if (b.bbox[0] + b.bbox[2]) / 2 >= mid_x]
    left.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
    right.sort(key=lambda b: (b.bbox[1], b.bbox[0]))

    order = 0
    for b in left:
        b.column = 0
        b.reading_order = order
        order += 1
    for b in right:
        b.column = 1
        b.reading_order = order
        order += 1


def extract_page(doc: "fitz.Document", page_index: int, paper_id: str) -> PageExtraction:
    page = doc[page_index]
    page_num = page_index + 1  # 1-indexed for human-facing output
    text_dict = page.get_text("dict")

    blocks: List[TextBlock] = []
    block_counter = 0

    for raw_block in text_dict.get("blocks", []):
        if raw_block.get("type", 0) != 0:
            # 1 = image block; skip here, handled by figure_extractor
            continue

        lines = raw_block.get("lines", [])
        if not lines:
            continue

        block_text_parts: List[str] = []
        font_sizes: List[float] = []
        bold_flags: List[bool] = []
        font_names: List[str] = []

        for line in lines:
            line_text_parts = []
            for span in line.get("spans", []):
                span_text = span.get("text", "")
                if span_text.strip() == "":
                    continue
                line_text_parts.append(span_text)
                font_sizes.append(span.get("size", 0.0))
                font_names.append(span.get("font", ""))
                bold_flags.append(_is_bold(span.get("font", ""), span.get("flags", 0)))
            if line_text_parts:
                block_text_parts.append("".join(line_text_parts))

        block_text = "\n".join(block_text_parts).strip()
        if not block_text:
            continue

        bbox = list(raw_block.get("bbox", [0, 0, 0, 0]))
        avg_font_size = sum(font_sizes) / len(font_sizes) if font_sizes else None
        majority_font = max(set(font_names), key=font_names.count) if font_names else None
        is_bold = (sum(bold_flags) / len(bold_flags) > 0.5) if bold_flags else False

        block_counter += 1
        block_id = f"p{page_num}_b{block_counter}"

        blocks.append(TextBlock(
            block_id=block_id,
            page=page_num,
            text=block_text,
            bbox=bbox,
            font_size=round(avg_font_size, 2) if avg_font_size is not None else None,
            font_name=majority_font,
            is_bold=is_bold,
            block_type="paragraph",  # refined later by heading_detector
            reading_order=0,  # filled below
            column=0,
        ))

    n_columns = _detect_columns(blocks, page.rect.width)
    _assign_reading_order(blocks, n_columns, page.rect.width)
    blocks.sort(key=lambda b: b.reading_order)

    raw_text = "\n\n".join(b.text for b in blocks)

    return PageExtraction(
        page=page_num,
        width=page.rect.width,
        height=page.rect.height,
        blocks=blocks,
        raw_text=raw_text,
        extraction_tool="pymupdf",
        num_columns_detected=n_columns,
    )


def extract_document(pdf_path: str, paper_id: str) -> List[PageExtraction]:
    doc = fitz.open(pdf_path)
    try:
        return [extract_page(doc, i, paper_id) for i in range(doc.page_count)]
    finally:
        doc.close()
