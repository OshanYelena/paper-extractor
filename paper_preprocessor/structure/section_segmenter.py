"""
A5 — Section segmentation.

Deterministic rule: heading start -> next heading start = section span.
Headings are ordered by true document reading order (page, then in-page
reading_order), not just page number, so two-column layouts segment
correctly.

Sections are nested one level deep: level-1 headings become top-level
Sections; any heading with level > 1 whose span falls inside a level-1
section's span becomes a child_section of it.

LLM use (optional, config.USE_LLM_SEMANTIC_MAPPING) is restricted to
*validating/re-mapping* a section's normalized_label when the
deterministic heading detector could not confidently match it against the
known vocabulary (i.e., label == "other" with low heading confidence).
The LLM never invents section boundaries — only relabels using the fixed
semantic label set, and only when it can raise confidence.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from ..config import PipelineConfig, DEFAULT_CONFIG
from ..models import Heading, PageExtraction, Section, TextBlock
from .semantic_mapper import map_section_label


def _flatten_blocks(pages: List[PageExtraction]) -> List[TextBlock]:
    flat: List[TextBlock] = []
    for page in sorted(pages, key=lambda p: p.page):
        for block in sorted(page.blocks, key=lambda b: b.reading_order):
            flat.append(block)
    return flat


def _global_index_by_block_id(flat_blocks: List[TextBlock]) -> Dict[str, int]:
    return {b.block_id: i for i, b in enumerate(flat_blocks)}


def _span_text(
    blocks: List[TextBlock],
    cleaned_by_block: Dict[str, str],
) -> Tuple[str, str, List[str]]:
    raw_parts, cleaned_parts, ids = [], [], []
    for b in blocks:
        raw_parts.append(b.text)
        cleaned = cleaned_by_block.get(b.block_id, b.text)
        if cleaned:
            cleaned_parts.append(cleaned)
        ids.append(b.block_id)
    return "\n\n".join(raw_parts), "\n\n".join(cleaned_parts), ids


def segment_sections(
    pages: List[PageExtraction],
    headings: List[Heading],
    cleaned_by_block: Dict[str, str],
    config: PipelineConfig = DEFAULT_CONFIG,
    llm_client=None,
) -> List[Section]:
    flat_blocks = _flatten_blocks(pages)
    if not flat_blocks:
        return []

    idx_by_block_id = _global_index_by_block_id(flat_blocks)

    # Order headings by true document reading order.
    ordered_headings = sorted(
        [h for h in headings if h.block_id in idx_by_block_id],
        key=lambda h: idx_by_block_id[h.block_id],
    )

    flat_sections: List[Section] = []
    sec_counter = 0

    # Optional preamble (title/authors/abstract-before-first-heading) as its own section.
    if ordered_headings:
        first_idx = idx_by_block_id[ordered_headings[0].block_id]
        if first_idx > 0:
            preamble_blocks = flat_blocks[:first_idx]
            raw, cleaned, ids = _span_text(preamble_blocks, cleaned_by_block)
            if raw.strip():
                sec_counter += 1
                flat_sections.append(Section(
                    section_id=f"sec_{sec_counter:03d}",
                    heading_text="(preamble)",
                    normalized_label="other",
                    level=1,
                    start_page=preamble_blocks[0].page,
                    end_page=preamble_blocks[-1].page,
                    raw_text=raw,
                    cleaned_text=cleaned,
                    source_block_ids=ids,
                    semantic_mapping_confidence=1.0,
                    semantic_mapping_method="deterministic",
                ))

    for i, heading in enumerate(ordered_headings):
        start_idx = idx_by_block_id[heading.block_id]
        end_idx = (
            idx_by_block_id[ordered_headings[i + 1].block_id]
            if i + 1 < len(ordered_headings)
            else len(flat_blocks)
        )
        span_blocks = flat_blocks[start_idx:end_idx]
        raw, cleaned, ids = _span_text(span_blocks, cleaned_by_block)

        label, confidence, method = map_section_label(heading, cleaned, config, llm_client)

        sec_counter += 1
        flat_sections.append(Section(
            section_id=f"sec_{sec_counter:03d}",
            heading_text=heading.text,
            normalized_label=label,
            level=heading.level,
            start_page=span_blocks[0].page if span_blocks else heading.page,
            end_page=span_blocks[-1].page if span_blocks else heading.page,
            raw_text=raw,
            cleaned_text=cleaned,
            source_block_ids=ids,
            semantic_mapping_confidence=confidence,
            semantic_mapping_method=method,
        ))

    return _nest_sections(flat_sections)


def _nest_sections(flat_sections: List[Section]) -> List[Section]:
    """Nest level>1 sections under the most recent preceding level-1 section."""
    top_level: List[Section] = []
    current_parent: Optional[Section] = None

    for sec in flat_sections:
        if sec.level <= 1 or current_parent is None:
            top_level.append(sec)
            if sec.level <= 1:
                current_parent = sec
        else:
            current_parent.child_sections.append(sec)

    return top_level
