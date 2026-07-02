"""
A7 — Figure extraction via PyMuPDF image detection, with caption matching
against text blocks starting with "Figure N".
"""

from __future__ import annotations

import os
import re
from typing import List, Optional

import fitz  # pymupdf

from ..models import Figure, PageExtraction

_FIGURE_CAPTION_RE = re.compile(r"^\s*Fig(?:ure)?\.?\s+([0-9IVXivx]+)\s*[:.\-]?\s*(.*)", re.IGNORECASE)


def _find_caption_for_figure(page_extraction: Optional[PageExtraction], img_bbox) -> tuple[str, Optional[str]]:
    if page_extraction is None:
        return "", None

    img_bottom = img_bbox[3]
    img_top = img_bbox[1]
    best_caption = ""
    best_number = None
    best_dist = float("inf")

    for block in page_extraction.blocks:
        m = _FIGURE_CAPTION_RE.match(block.text.strip())
        if not m:
            continue
        b_top = block.bbox[1]
        dist = min(abs(b_top - img_bottom), abs(b_top - img_top))
        if dist < best_dist:
            best_dist = dist
            best_number = m.group(1)
            caption_text = m.group(2).strip()
            best_caption = f"Figure {best_number}: {caption_text}" if caption_text else f"Figure {best_number}"

    return best_caption, best_number


def extract_figures(
    pdf_path: str,
    pages_by_number: dict[int, PageExtraction],
    crop_output_dir: Optional[str] = None,
) -> List[Figure]:
    doc = fitz.open(pdf_path)
    figures: List[Figure] = []
    fig_counter = 0

    try:
        for page_index in range(doc.page_count):
            page = doc[page_index]
            page_num = page_index + 1
            page_extraction = pages_by_number.get(page_num)
            images = page.get_images(full=True)

            for img in images:
                try:
                    bbox_rect = page.get_image_bbox(img)
                except Exception:
                    continue

                # Skip tiny images (icons, logos, decorative artifacts)
                if bbox_rect.width < 40 or bbox_rect.height < 40:
                    continue

                bbox = [bbox_rect.x0, bbox_rect.y0, bbox_rect.x1, bbox_rect.y1]
                caption, number = _find_caption_for_figure(page_extraction, bbox)

                fig_counter += 1
                fig_id = f"fig_{fig_counter:03d}"

                cropped_path = None
                if crop_output_dir:
                    try:
                        os.makedirs(crop_output_dir, exist_ok=True)
                        pix = page.get_pixmap(clip=bbox_rect, dpi=150)
                        cropped_path = os.path.join(crop_output_dir, f"{fig_id}.png")
                        pix.save(cropped_path)
                    except Exception:
                        cropped_path = None

                figures.append(Figure(
                    figure_id=fig_id,
                    figure_number=number,
                    caption=caption,
                    page=page_num,
                    bbox=bbox,
                    referenced_chunks=[],
                    cropped_image_path=cropped_path,
                ))
    finally:
        doc.close()

    return figures
