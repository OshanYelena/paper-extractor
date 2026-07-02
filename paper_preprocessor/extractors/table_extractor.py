"""
A7 — Table extraction via pdfplumber's table-detection algorithm.

Tables are matched to their captions using proximity (a caption line
starting with "Table N" found immediately above or below the detected
table bbox).
"""

from __future__ import annotations

import re
from typing import List, Optional

import pdfplumber

from ..models import Table, PageExtraction

_TABLE_CAPTION_RE = re.compile(r"^\s*Table\s+([0-9IVXivx]+)\s*[:.\-]?\s*(.*)", re.IGNORECASE)


def _find_caption_for_table(page_extraction: Optional[PageExtraction], table_bbox) -> tuple[str, Optional[str]]:
    """Look for a 'Table N: ...' text block near the table's vertical position."""
    if page_extraction is None:
        return "", None

    t_top, t_bottom = table_bbox[1], table_bbox[3]
    best_caption = ""
    best_number = None
    best_dist = float("inf")

    for block in page_extraction.blocks:
        m = _TABLE_CAPTION_RE.match(block.text.strip())
        if not m:
            continue
        b_center = (block.bbox[1] + block.bbox[3]) / 2
        dist = min(abs(b_center - t_top), abs(b_center - t_bottom))
        if dist < best_dist:
            best_dist = dist
            best_number = m.group(1)
            caption_text = m.group(2).strip()
            best_caption = f"Table {best_number}: {caption_text}" if caption_text else f"Table {best_number}"

    return best_caption, best_number


def _cells_to_markdown(cells: List[List[Optional[str]]]) -> str:
    if not cells:
        return ""
    rows = [[(c or "").replace("\n", " ").strip() for c in row] for row in cells]
    header, *body = rows
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    for row in body:
        # pad/truncate rows to header length for a valid markdown table
        row = (row + [""] * len(header))[:len(header)]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _parse_confidence(cells: List[List[Optional[str]]]) -> float:
    if not cells:
        return 0.0
    total = sum(len(row) for row in cells)
    non_empty = sum(1 for row in cells for c in row if c and c.strip())
    if total == 0:
        return 0.0
    fill_ratio = non_empty / total
    row_len_consistent = len({len(r) for r in cells}) == 1
    score = 0.5 * fill_ratio + 0.5 * (1.0 if row_len_consistent else 0.5)
    return round(min(1.0, score), 3)


def extract_tables(pdf_path: str, pages_by_number: dict[int, PageExtraction]) -> List[Table]:
    tables: List[Table] = []
    table_counter = 0

    with pdfplumber.open(pdf_path) as pdf:
        for page_index, page in enumerate(pdf.pages, start=1):
            try:
                found = page.find_tables()
            except Exception:
                found = []

            for t in found:
                try:
                    cells = t.extract()
                except Exception:
                    cells = None
                if not cells or all(all((c is None or c == "") for c in row) for row in cells):
                    continue

                table_counter += 1
                bbox = list(t.bbox)  # (x0, top, x1, bottom)
                page_extraction = pages_by_number.get(page_index)
                caption, number = _find_caption_for_table(page_extraction, bbox)

                tables.append(Table(
                    table_id=f"table_{table_counter:03d}",
                    table_number=number,
                    caption=caption,
                    page=page_index,
                    raw_cells=cells,
                    markdown=_cells_to_markdown(cells),
                    referenced_chunks=[],
                    parse_confidence=_parse_confidence(cells),
                ))

    return tables
