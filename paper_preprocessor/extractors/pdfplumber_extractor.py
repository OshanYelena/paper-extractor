"""
A2 (secondary) — pdfplumber-based extractor.

PyMuPDF is the primary layout extractor (extract_document). pdfplumber is
used here as an independent secondary source for:
  * cross-validating per-page word counts (feeds text_extraction_score)
  * providing the word/char/line objects that table_extractor and
    equation_extractor rely on for coordinate-based reasoning

Keeping this separate lets the quality module compare two independent
tools' output rather than trusting a single extractor blindly.
"""

from __future__ import annotations

from typing import Dict, List

import pdfplumber


def extract_page_words(pdf_path: str) -> Dict[int, List[dict]]:
    """
    Returns {page_number (1-indexed): [word_dict, ...]} using pdfplumber's
    word-level extraction, useful for table/column heuristics and for
    cross-checking pymupdf's block text.
    """
    result: Dict[int, List[dict]] = {}
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            try:
                words = page.extract_words(use_text_flow=False, keep_blank_chars=False)
            except Exception:
                words = []
            result[i] = words
    return result


def extract_page_text_secondary(pdf_path: str) -> Dict[int, str]:
    """Independent raw text per page for cross-validation word counts."""
    result: Dict[int, str] = {}
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            try:
                result[i] = page.extract_text() or ""
            except Exception:
                result[i] = ""
    return result
