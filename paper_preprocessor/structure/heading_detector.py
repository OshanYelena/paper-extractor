"""
A4 — Hybrid heading detection.

Deterministic signals (always computed):
  * font size relative to the document's modal body font size
  * bold
  * numbering patterns: "1", "1.1", "I.", "II.", "A."
  * short line length (headings are rarely full paragraphs)
  * known research-paper heading vocabulary (config.KNOWN_HEADINGS)
  * ALL CAPS / Title Case pattern

Optional LLM classifier:
  Only invoked (when USE_LLM_HEADING_CLASSIFIER=True) for blocks that pass
  the *candidate* threshold but are ambiguous — i.e. not matched against
  the known-heading vocabulary — to assign a normalized_label from the
  fixed semantic label set. The LLM is never used to decide whether
  something IS a heading, only to help classify borderline ones.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import List, Optional

from ..config import PipelineConfig, DEFAULT_CONFIG
from ..models import Heading, PageExtraction, TextBlock

_NUMBERING_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)*|[IVXLC]+\.|[A-Z]\.)\s*[\.\)]?\s+\S"
)
_NUMBERING_PREFIX_RE = re.compile(
    r"^\s*(?:(?P<num>\d+(?:\.\d+)*)[\.\)]?|(?P<roman>[IVXLC]{1,4})[\.\)]|(?P<alpha>[A-Z])[\.\)])\s+"
)
_ALLCAPS_RE = re.compile(r"^[A-Z0-9\s\-:,.]{4,}$")
_TITLECASE_WORD_RE = re.compile(r"^[A-Z][a-z]")

CLASSIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "normalized_label": {"type": "string"},
        "confidence": {"type": "number"},
    },
    "required": ["normalized_label", "confidence"],
}


def _modal_font_size(pages: List[PageExtraction]) -> float:
    sizes = Counter()
    for page in pages:
        for block in page.blocks:
            if block.font_size:
                sizes[round(block.font_size)] += len(block.text)
    if not sizes:
        return 10.0
    return float(sizes.most_common(1)[0][0])


def _numbering_level(text: str) -> Optional[int]:
    m = _NUMBERING_PREFIX_RE.match(text.strip())
    if not m:
        return None
    num_token = m.group("num")
    if num_token:
        return num_token.count(".") + 1
    return 1  # roman numerals / letter numbering -> top level


def _match_known_heading(text: str, config: PipelineConfig) -> Optional[str]:
    stripped = text.strip()
    m = _NUMBERING_PREFIX_RE.match(stripped)
    cleaned = stripped[m.end():] if m else stripped
    cleaned = cleaned.strip(" :.-").lower()

    if cleaned in config.KNOWN_HEADINGS:
        return config.KNOWN_HEADINGS[cleaned]

    # Safer fuzzy match: only exact match or "known heading + trailing words"
    # (e.g. "related work: a survey" -> "related work"). Avoid matching on
    # single common words in isolation to prevent false positives.
    if len(cleaned) <= 60:
        for known, label in config.KNOWN_HEADINGS.items():
            if cleaned == known or cleaned.startswith(known + " ") or cleaned.startswith(known + ":"):
                return label
    return None


def _looks_like_title_or_caps(text: str) -> bool:
    stripped = text.strip()
    if _ALLCAPS_RE.match(stripped) and any(c.isalpha() for c in stripped):
        return True
    words = stripped.split()
    if 1 <= len(words) <= 8:
        title_words = sum(1 for w in words if _TITLECASE_WORD_RE.match(w))
        return title_words >= max(1, int(len(words) * 0.6))
    return False


def _heading_score(block: TextBlock, body_font_size: float, config: PipelineConfig) -> float:
    score = 0.0
    text = block.text.strip()

    if not text or len(text) > 150:
        return 0.0
    if "\n" in text:  # headings are single-line
        return 0.0

    if block.font_size and block.font_size >= body_font_size + config.MIN_HEADING_FONT_DELTA:
        score += 0.30
    if block.is_bold:
        score += 0.25
    if _numbering_level(text) is not None:
        score += 0.25
    if len(text) < 80:
        score += 0.10
    if _looks_like_title_or_caps(text):
        score += 0.10

    return min(1.0, score)


def detect_headings(
    pages: List[PageExtraction],
    config: PipelineConfig = DEFAULT_CONFIG,
    llm_client=None,
    candidate_threshold: float = 0.45,
) -> List[Heading]:
    body_font_size = _modal_font_size(pages)
    headings: List[Heading] = []
    counter = 0

    for page in pages:
        for block in sorted(page.blocks, key=lambda b: b.reading_order):
            score = _heading_score(block, body_font_size, config)
            if score < candidate_threshold:
                continue

            level = _numbering_level(block.text) or 1
            label = _match_known_heading(block.text, config)
            method = "deterministic"

            if label is None:
                if config.USE_LLM_HEADING_CLASSIFIER and llm_client is not None:
                    label, llm_conf = _classify_with_llm(block.text, llm_client, config)
                    if label:
                        method = "hybrid"
                        score = max(score, llm_conf)
                    else:
                        label = "other"
                else:
                    label = "other"

            counter += 1
            headings.append(Heading(
                heading_id=f"h_{counter:03d}",
                text=block.text.strip(),
                page=block.page,
                level=min(level, 3),
                confidence=round(score, 3),
                normalized_label=label,
                block_id=block.block_id,
                detection_method=method,
            ))
            block.block_type = "heading_candidate"

    kept = _filter_leading_non_headings(headings)
    kept_block_ids = {h.block_id for h in kept}
    for page in pages:
        for block in page.blocks:
            if block.block_type == "heading_candidate" and block.block_id not in kept_block_ids:
                block.block_type = "paragraph"
    return kept


def _filter_leading_non_headings(headings: List[Heading]) -> List[Heading]:
    """
    Drop leading heading candidates on page 1 that are neither numbered nor
    matched against the known heading vocabulary — these are almost always
    the paper title / author line picked up by font-size+bold signals
    rather than an actual section heading. Metadata extraction (A8) is
    responsible for the title/authors themselves.
    """
    filtered: List[Heading] = []
    seen_real_heading = False
    for h in headings:
        is_real = h.page > 1 or seen_real_heading or _numbering_level(h.text) is not None or h.normalized_label != "other"
        if is_real:
            seen_real_heading = True
            filtered.append(h)
        # else: drop silently (title/author-line false positive)
    return filtered


def _classify_with_llm(text: str, llm_client, config: PipelineConfig) -> tuple[Optional[str], float]:
    prompt = (
        "Classify this research-paper section heading into exactly one of these "
        f"labels: {', '.join(config.SEMANTIC_LABELS)}.\n"
        f'Heading text: "{text}"\n'
        "Return JSON: {\"normalized_label\": <label>, \"confidence\": <0-1 float>}. "
        "Do not invent a label outside the given list."
    )
    try:
        result = llm_client.complete_json(prompt, CLASSIFY_SCHEMA)
        label = result.get("normalized_label")
        conf = float(result.get("confidence", 0.0))
        if label not in config.SEMANTIC_LABELS:
            return None, 0.0
        return label, conf
    except Exception:
        return None, 0.0
