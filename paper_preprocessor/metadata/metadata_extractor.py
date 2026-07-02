"""
A8 — Metadata extraction.

Sources, in priority order:
  1. Embedded PDF document metadata (Title/Author, when present and non-junk)
  2. First-page layout heuristics (largest-font block = title; lines
     immediately below it = authors; block matching "abstract" heading)
  3. Regex over the first two pages for DOI / arXiv ID / keywords / year
  4. Optional LLM normalization pass (config.USE_LLM_REPAIR) — only allowed
     to clean up formatting (e.g. split an author string into a list,
     trim whitespace), never to invent facts not present in the source text.

GROBID integration point: if a `grobid_client` is available and configured,
its structured TEI output should take priority over heuristics 2-3; that
adapter is left as an extension point (see README) since GROBID requires
a running Java service not available in this environment.
"""

from __future__ import annotations

import re
from typing import List, Optional

from ..config import PipelineConfig, DEFAULT_CONFIG
from ..models import PageExtraction, PaperMetadata

_DOI_RE = re.compile(r"\b10\.\d{4,9}/[^\s,;)\]]+", re.IGNORECASE)
_ARXIV_RE = re.compile(r"arXiv:\s*([0-9]{4}\.[0-9]{4,5})(v\d+)?", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
_KEYWORDS_LINE_RE = re.compile(r"^\s*(?:Keywords|Index Terms)\s*[:\-]\s*(.+)$", re.IGNORECASE)
_ABSTRACT_HEADING_RE = re.compile(r"^\s*abstract\s*[:.\-]?\s*$", re.IGNORECASE)

NORMALIZE_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "authors": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["title", "authors"],
}


def _junk_pdf_title(title: Optional[str]) -> bool:
    if not title:
        return True
    stripped = title.strip()
    if len(stripped) < 4:
        return True
    junk_markers = ("microsoft word", "untitled", ".doc", ".tex", ".indd")
    return any(m in stripped.lower() for m in junk_markers)


def _extract_title_from_layout(page1: PageExtraction) -> Optional[str]:
    candidates = [b for b in page1.blocks if b.font_size]
    if not candidates:
        return None
    top_third = page1.height / 3
    upper_candidates = [b for b in candidates if b.bbox[1] <= top_third] or candidates
    best = max(upper_candidates, key=lambda b: (b.font_size or 0, -b.bbox[1]))
    text = best.text.strip()
    if len(text) < 6 or len(text) > 300:
        return None
    return text.replace("\n", " ")


def _extract_authors_from_layout(page1: PageExtraction, title_block_text: Optional[str]) -> List[str]:
    if not title_block_text:
        return []
    ordered = sorted(page1.blocks, key=lambda b: b.reading_order)
    title_idx = next((i for i, b in enumerate(ordered) if b.text.strip().replace("\n", " ") == title_block_text), None)
    if title_idx is None or title_idx + 1 >= len(ordered):
        return []

    candidate = ordered[title_idx + 1].text.strip()
    if len(candidate) > 400 or "\n\n" in candidate:
        return []
    # Split on common author-list separators.
    parts = re.split(r",|\band\b|;", candidate)
    authors = [p.strip(" \n\t*†0123456789") for p in parts if p.strip()]
    authors = [a for a in authors if 2 <= len(a.split()) <= 5 and len(a) < 60]
    return authors[:20]


def _extract_abstract(pages: List[PageExtraction]) -> Optional[str]:
    for page in pages[:2]:
        ordered = sorted(page.blocks, key=lambda b: b.reading_order)
        for i, block in enumerate(ordered):
            if _ABSTRACT_HEADING_RE.match(block.text.strip()):
                if i + 1 < len(ordered):
                    return ordered[i + 1].text.strip().replace("\n", " ")
            elif block.text.strip().lower().startswith("abstract"):
                rest = block.text.strip()[len("abstract"):].lstrip(" :.-\n")
                if len(rest) > 40:
                    return rest.replace("\n", " ")
    return None


def _extract_keywords(pages: List[PageExtraction]) -> List[str]:
    for page in pages[:2]:
        for block in page.blocks:
            for line in block.text.split("\n"):
                m = _KEYWORDS_LINE_RE.match(line)
                if m:
                    raw = m.group(1)
                    return [k.strip() for k in re.split(r",|;", raw) if k.strip()]
    return []


def _extract_doi(pages: List[PageExtraction]) -> Optional[str]:
    for page in pages[:2]:
        m = _DOI_RE.search(page.raw_text)
        if m:
            return m.group(0).rstrip(".")
    return None


def _extract_arxiv_id(pages: List[PageExtraction]) -> Optional[str]:
    for page in pages[:2]:
        m = _ARXIV_RE.search(page.raw_text)
        if m:
            return m.group(1) + (m.group(2) or "")
    return None


def _extract_year(pdf_metadata: dict, pages: List[PageExtraction]) -> Optional[str]:
    creation_date = pdf_metadata.get("creationDate", "") if pdf_metadata else ""
    m = re.search(r"(19|20)\d{2}", creation_date or "")
    if m:
        return m.group(0)
    if pages:
        m = _YEAR_RE.search(pages[0].raw_text)
        if m:
            return m.group(0)
    return None


def extract_metadata(
    pages: List[PageExtraction],
    pdf_metadata: dict,
    config: PipelineConfig = DEFAULT_CONFIG,
    llm_client=None,
) -> PaperMetadata:
    field_confidences = {}

    pdf_title = pdf_metadata.get("title") if pdf_metadata else None
    pdf_author = pdf_metadata.get("author") if pdf_metadata else None

    page1 = pages[0] if pages else None
    layout_title = _extract_title_from_layout(page1) if page1 else None

    if not _junk_pdf_title(pdf_title):
        title = pdf_title
        field_confidences["title"] = 0.9
    elif layout_title:
        title = layout_title
        field_confidences["title"] = 0.7
    else:
        title = None
        field_confidences["title"] = 0.0

    authors: List[str] = []
    if pdf_author and not _junk_pdf_title(pdf_author) and len(pdf_author) < 300:
        authors = [a.strip() for a in re.split(r",|;|\band\b", pdf_author) if a.strip()]
        field_confidences["authors"] = 0.8
    elif page1 and layout_title:
        authors = _extract_authors_from_layout(page1, layout_title)
        field_confidences["authors"] = 0.55 if authors else 0.0

    abstract = _extract_abstract(pages)
    field_confidences["abstract"] = 0.75 if abstract else 0.0

    keywords = _extract_keywords(pages)
    field_confidences["keywords"] = 0.8 if keywords else 0.0

    doi = _extract_doi(pages)
    field_confidences["doi"] = 0.95 if doi else 0.0

    arxiv_id = _extract_arxiv_id(pages)
    field_confidences["arxiv_id"] = 0.95 if arxiv_id else 0.0

    year = _extract_year(pdf_metadata, pages)
    field_confidences["year"] = 0.5 if year else 0.0

    venue = None
    field_confidences["venue"] = 0.0

    metadata = PaperMetadata(
        title=title,
        authors=authors,
        abstract=abstract,
        keywords=keywords,
        venue=venue,
        year=year,
        doi=doi,
        arxiv_id=arxiv_id,
        extraction_method="deterministic",
        field_confidences=field_confidences,
    )

    if config.USE_LLM_REPAIR and llm_client is not None and page1 is not None:
        metadata = _normalize_with_llm(metadata, page1.raw_text, llm_client, config)

    return metadata


def _normalize_with_llm(
    metadata: PaperMetadata,
    page1_text: str,
    llm_client,
    config: PipelineConfig,
) -> PaperMetadata:
    prompt = (
        "Clean up ONLY the formatting of this extracted paper title and author list "
        "using the first-page text as ground truth. Do not invent a title or authors "
        "that are not supported by the first-page text; if unsure, keep the given values.\n\n"
        f"Current title: {metadata.title!r}\n"
        f"Current authors: {metadata.authors!r}\n"
        f"First page text (truncated):\n{page1_text[:2000]}\n\n"
        "Return JSON: {\"title\": <string>, \"authors\": [<string>, ...]}."
    )
    try:
        result = llm_client.complete_json(prompt, NORMALIZE_SCHEMA)
        new_title = result.get("title")
        new_authors = result.get("authors")
        if new_title and new_title in page1_text:
            metadata.title = new_title
            metadata.extraction_method = "llm_normalized"
        if new_authors and all(isinstance(a, str) for a in new_authors):
            metadata.authors = new_authors
            metadata.extraction_method = "llm_normalized"
    except Exception:
        pass
    return metadata
