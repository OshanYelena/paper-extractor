"""
A3 — Deterministic cleaning and normalization.

This module never uses an LLM. It only performs safe, reversible-in-spirit
text repairs:
  * strip repeated running headers/footers (detected across pages)
  * strip standalone page-number lines
  * normalize whitespace
  * merge broken line breaks within a paragraph
  * fix hyphenated words split across a line break ("infor-\nmation" -> "information")
  * remove exact duplicated lines within a block
  * preserve citations e.g. [12], (Smith et al., 2020)
  * preserve equation/table/figure references e.g. Eq. (3), Table 2, Fig. 4
  * preserve numeric values exactly (never rounds/rewrites numbers)

Nothing here paraphrases or removes technical content — only formatting
artifacts introduced by PDF extraction.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List

from ..models import PageExtraction, TextBlock

_PAGE_NUMBER_RE = re.compile(r"^\s*(?:page\s*)?\d{1,4}\s*$", re.IGNORECASE)
_HYPHEN_BREAK_RE = re.compile(r"(\w+)-\n(\w+)")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_SOFT_BREAK_RE = re.compile(r"(?<![.\n:;!?])\n(?!\n)")  # newline not ending a sentence/paragraph

# Common hyphen-compound prefixes: when a line-break hyphen follows one of
# these, the hyphen is very likely a genuine part of the word (e.g.
# "self-supervised", "state-of-the-art") rather than a PDF line-wrap
# artifact, so it is preserved instead of being merged away.
_COMPOUND_PREFIXES = {
    "self", "well", "co", "non", "multi", "pre", "post", "sub", "re",
    "cross", "long", "short", "high", "low", "state", "world", "cost",
    "time", "real", "open", "half", "semi", "anti", "counter", "under",
    "over", "inter", "intra", "trans", "ultra", "micro", "macro", "mid",
    "pro", "de", "bi", "tri", "quasi", "end", "off", "on", "in", "out",
}


def fix_hyphenation(text: str) -> str:
    """
    Rejoin words split by a hyphen at a line break. Genuine PDF line-wrap
    hyphenation ("infor-\\nmation" -> "information") drops the hyphen;
    real compound words ("self-\\nsupervised" -> "self-supervised") keep it.
    """
    def _replace(m: "re.Match") -> str:
        prefix, suffix = m.group(1), m.group(2)
        if prefix.lower() in _COMPOUND_PREFIXES:
            return f"{prefix}-{suffix}"
        return f"{prefix}{suffix}"

    return _HYPHEN_BREAK_RE.sub(_replace, text)


def merge_broken_lines(text: str) -> str:
    """
    Merge line breaks that occur mid-sentence (common when PDF extraction
    wraps at the physical line rather than the paragraph). Blank lines
    (paragraph breaks) and lines ending in sentence punctuation are kept.
    """
    return _SOFT_BREAK_RE.sub(" ", text)


def normalize_whitespace(text: str) -> str:
    text = _MULTI_SPACE_RE.sub(" ", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def remove_duplicated_lines(text: str) -> str:
    """Remove exact-duplicate consecutive lines (common extraction artifact)."""
    lines = text.split("\n")
    deduped: List[str] = []
    for line in lines:
        if deduped and deduped[-1].strip() == line.strip() and line.strip() != "":
            continue
        deduped.append(line)
    return "\n".join(deduped)


def strip_page_number_lines(text: str) -> str:
    lines = text.split("\n")
    kept = [line for line in lines if not _PAGE_NUMBER_RE.match(line.strip())]
    return "\n".join(kept)


def clean_block_text(text: str) -> str:
    """Full deterministic cleaning pipeline for a single block's text."""
    text = fix_hyphenation(text)
    text = strip_page_number_lines(text)
    text = merge_broken_lines(text)
    text = normalize_whitespace(text)
    text = remove_duplicated_lines(text)
    return text.strip()


def detect_repeated_headers_footers(
    pages: List[PageExtraction],
    min_page_fraction: float = 0.4,
    edge_fraction: float = 0.12,
) -> set:
    """
    Detects blocks whose text repeats near-verbatim across many pages at a
    similar vertical position near the top or bottom margin — the classic
    signature of a running header/footer (journal name, paper title, page
    numbers embedded in a footer string, etc).

    Returns a set of normalized text strings that should be stripped from
    per-block cleaned text wherever they occur.
    """
    if not pages:
        return set()

    candidates: Counter = Counter()

    for page in pages:
        if page.height <= 0:
            continue
        top_cut = page.height * edge_fraction
        bottom_cut = page.height * (1 - edge_fraction)
        for block in page.blocks:
            y_center = (block.bbox[1] + block.bbox[3]) / 2
            if y_center <= top_cut or y_center >= bottom_cut:
                norm = re.sub(r"\d+", "#", block.text.strip().lower())
                norm = normalize_whitespace(norm)
                if norm:
                    candidates[norm] += 1

    n_pages = len(pages)
    threshold = max(2, int(n_pages * min_page_fraction))
    repeated = {text for text, count in candidates.items() if count >= threshold}
    return repeated


def _normalize_for_match(text: str) -> str:
    norm = re.sub(r"\d+", "#", text.strip().lower())
    return normalize_whitespace(norm)


def clean_document(pages: List[PageExtraction]) -> Dict[str, str]:
    """
    Runs the full deterministic cleaning pipeline over every block in the
    document. Returns {block_id: cleaned_text}. Blocks matching a detected
    repeated header/footer pattern are cleaned to an empty string (dropped)
    rather than physically deleted from raw_extraction, preserving
    traceability back to the original.
    """
    repeated = detect_repeated_headers_footers(pages)
    cleaned_by_block: Dict[str, str] = {}

    for page in pages:
        for block in page.blocks:
            if _normalize_for_match(block.text) in repeated:
                cleaned_by_block[block.block_id] = ""
                continue
            cleaned_by_block[block.block_id] = clean_block_text(block.text)

    return cleaned_by_block
