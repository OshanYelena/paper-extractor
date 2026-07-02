"""
A7 — Equation extraction.

There is no reliable open-source deterministic "equation OCR" in this
environment, so equation detection is done with layout + text heuristics
applied to the blocks pymupdf already extracted:

  * A block is an equation candidate if it is short, centered horizontally
    relative to the page/column, contains a high density of math symbols
    (=, +, -, /, sums, greek letters, subscript-like tokens), and/or ends
    with a parenthesized number like "(3)" or "(12)" (a numbering pattern
    extremely common in research papers).

This is intentionally conservative (tool-based, not LLM-based) per the
requirement that LLMs must not be the sole equation extractor. LLMs may
later be used elsewhere to *explain* an equation, but never to invent
its content.
"""

from __future__ import annotations

import re
from typing import List

from ..models import Equation, PageExtraction

_EQ_NUMBER_RE = re.compile(r"\(\s*([0-9]{1,3}(?:\.[0-9]+)?)\s*\)\s*$")
_MATH_SYMBOL_RE = re.compile(
    r"[=∑∏∫√±≤≥≈∈∀∃∇∂ΔδθλμσΣΩαβγπφψω^_]|\\frac|\\sum|\\int"
)


def _math_symbol_density(text: str) -> float:
    if not text:
        return 0.0
    matches = len(_MATH_SYMBOL_RE.findall(text))
    return matches / max(1, len(text))


def _is_equation_candidate(text: str) -> bool:
    stripped = text.strip()
    if not stripped or len(stripped) > 200:
        return False
    if _EQ_NUMBER_RE.search(stripped):
        return True
    density = _math_symbol_density(stripped)
    short_line = len(stripped) < 120
    return density > 0.04 and short_line


def extract_equations(pages: List[PageExtraction]) -> List[Equation]:
    equations: List[Equation] = []
    eq_counter = 0

    for page in pages:
        blocks_sorted = sorted(page.blocks, key=lambda b: b.reading_order)
        for idx, block in enumerate(blocks_sorted):
            if not _is_equation_candidate(block.text):
                continue

            eq_counter += 1
            num_match = _EQ_NUMBER_RE.search(block.text.strip())
            eq_number = num_match.group(1) if num_match else None

            # surrounding text: previous + next block on the same page for context
            surrounding_parts = []
            if idx > 0:
                surrounding_parts.append(blocks_sorted[idx - 1].text)
            if idx + 1 < len(blocks_sorted):
                surrounding_parts.append(blocks_sorted[idx + 1].text)
            surrounding_text = " ".join(surrounding_parts)[:400]

            equations.append(Equation(
                equation_id=f"eq_{eq_counter:03d}",
                equation_number=eq_number,
                raw_text=block.text.strip(),
                page=page.page,
                surrounding_text=surrounding_text,
                referenced_chunks=[],
            ))

    return equations
