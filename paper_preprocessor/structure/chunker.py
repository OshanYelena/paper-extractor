"""
A6 — Structure-aware chunk generation.

Chunks are built from a section's own blocks (paragraph = block boundary,
since pymupdf already segments the page into coherent text blocks). Blocks
are accumulated into a chunk until config.MAX_CHUNK_CHARS would be
exceeded, at which point a new chunk starts. A single oversized block is
hard-split with a small character overlap (config.CHUNK_OVERLAP_CHARS) as
a last resort — paragraph boundaries are preserved wherever possible.

Equations/figures/tables are linked to a chunk by page-range overlap.
LLM use (optional) is restricted to classifying `semantic_type` and
`is_self_contained` for an already-built chunk; it never changes the
chunk's text or boundaries.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from ..config import PipelineConfig, DEFAULT_CONFIG
from ..models import Chunk, Equation, Figure, Section, Table, TextBlock

CLASSIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "semantic_type": {"type": "string"},
        "is_self_contained": {"type": "boolean"},
    },
    "required": ["semantic_type", "is_self_contained"],
}

SEMANTIC_TYPES = (
    "problem_definition",
    "method_description",
    "mathematical_foundation",
    "experimental_setup",
    "results_analysis",
    "related_work",
    "general",
)


def _flatten_sections(sections: List[Section]) -> List[Section]:
    flat: List[Section] = []
    for s in sections:
        flat.append(s)
        flat.extend(_flatten_sections(s.child_sections))
    return flat


def _chunk_quality_score(raw_chars: int, cleaned_chars: int, n_blocks: int, char_count: int, config: PipelineConfig) -> float:
    if raw_chars == 0:
        return 0.0
    retention = min(1.0, cleaned_chars / raw_chars) if raw_chars else 0.0
    size_fit = 1.0 - abs(char_count - config.MAX_CHUNK_CHARS / 2) / config.MAX_CHUNK_CHARS
    size_fit = max(0.0, min(1.0, size_fit))
    coverage = min(1.0, n_blocks / 3)  # more source blocks -> more coherent grouping, capped
    score = 0.5 * retention + 0.3 * size_fit + 0.2 * coverage
    return round(max(0.0, min(1.0, score)), 3)


def _link_by_page(chunk_page_start: int, chunk_page_end: int, items, id_attr: str) -> List[str]:
    linked = []
    for item in items:
        if chunk_page_start <= item.page <= chunk_page_end:
            linked.append(getattr(item, id_attr))
    return linked


def _chunks_from_section(
    section: Section,
    blocks_by_id: Dict[str, TextBlock],
    cleaned_by_block: Dict[str, str],
    config: PipelineConfig,
    chunk_counter_start: int,
) -> List[Chunk]:
    chunks: List[Chunk] = []
    counter = chunk_counter_start

    buffer_blocks: List[TextBlock] = []
    buffer_text_parts: List[str] = []
    buffer_raw_len = 0
    buffer_cleaned_len = 0

    def flush():
        nonlocal counter, buffer_blocks, buffer_text_parts, buffer_raw_len, buffer_cleaned_len
        if not buffer_blocks:
            return
        counter += 1
        text = "\n\n".join(buffer_text_parts).strip()
        chunks.append(Chunk(
            chunk_id=f"chunk_{counter:04d}",
            section_id=section.section_id,
            section_heading=section.heading_text,
            text=text,
            page_start=buffer_blocks[0].page,
            page_end=buffer_blocks[-1].page,
            source_block_ids=[b.block_id for b in buffer_blocks],
            char_count=len(text),
            quality_score=_chunk_quality_score(buffer_raw_len, buffer_cleaned_len, len(buffer_blocks), len(text), config),
        ))
        buffer_blocks, buffer_text_parts = [], []
        buffer_raw_len, buffer_cleaned_len = 0, 0

    for block_id in section.source_block_ids:
        block = blocks_by_id.get(block_id)
        if block is None:
            continue
        cleaned = cleaned_by_block.get(block_id, "") or ""
        if not cleaned.strip():
            continue

        if len(cleaned) > config.MAX_CHUNK_CHARS:
            # Oversized single block: flush current buffer, then hard-split
            # this block with small overlap, preserving traceability.
            flush()
            start = 0
            step = config.MAX_CHUNK_CHARS - config.CHUNK_OVERLAP_CHARS
            while start < len(cleaned):
                piece = cleaned[start:start + config.MAX_CHUNK_CHARS]
                counter += 1
                chunks.append(Chunk(
                    chunk_id=f"chunk_{counter:04d}",
                    section_id=section.section_id,
                    section_heading=section.heading_text,
                    text=piece,
                    page_start=block.page,
                    page_end=block.page,
                    source_block_ids=[block.block_id],
                    char_count=len(piece),
                    quality_score=_chunk_quality_score(len(block.text), len(piece), 1, len(piece), config),
                ))
                start += step
            continue

        prospective_len = sum(len(t) for t in buffer_text_parts) + len(cleaned)
        if buffer_blocks and prospective_len > config.MAX_CHUNK_CHARS:
            flush()

        buffer_blocks.append(block)
        buffer_text_parts.append(cleaned)
        buffer_raw_len += len(block.text)
        buffer_cleaned_len += len(cleaned)

    flush()
    return chunks


def generate_chunks(
    sections: List[Section],
    all_blocks: List[TextBlock],
    cleaned_by_block: Dict[str, str],
    equations: List[Equation],
    figures: List[Figure],
    tables: List[Table],
    config: PipelineConfig = DEFAULT_CONFIG,
    llm_client=None,
) -> List[Chunk]:
    blocks_by_id = {b.block_id: b for b in all_blocks}
    flat_sections = _flatten_sections(sections)

    all_chunks: List[Chunk] = []
    counter = 0
    for section in flat_sections:
        section_chunks = _chunks_from_section(section, blocks_by_id, cleaned_by_block, config, counter)
        counter += len(section_chunks)
        all_chunks.extend(section_chunks)

    # Link figures/tables/equations by page overlap.
    for chunk in all_chunks:
        chunk.linked_equations = _link_by_page(chunk.page_start, chunk.page_end, equations, "equation_id")
        chunk.linked_figures = _link_by_page(chunk.page_start, chunk.page_end, figures, "figure_id")
        chunk.linked_tables = _link_by_page(chunk.page_start, chunk.page_end, tables, "table_id")

    for eq in equations:
        eq.referenced_chunks = [c.chunk_id for c in all_chunks if eq.equation_id in c.linked_equations]
    for fig in figures:
        fig.referenced_chunks = [c.chunk_id for c in all_chunks if fig.figure_id in c.linked_figures]
    for tbl in tables:
        tbl.referenced_chunks = [c.chunk_id for c in all_chunks if tbl.table_id in c.linked_tables]

    if config.USE_LLM_CHUNK_CLASSIFIER and llm_client is not None:
        for chunk in all_chunks:
            _classify_chunk_with_llm(chunk, llm_client)

    return all_chunks


def _classify_chunk_with_llm(chunk: Chunk, llm_client) -> None:
    prompt = (
        f"Classify this research-paper text chunk's purpose into one of: "
        f"{', '.join(SEMANTIC_TYPES)}. Also decide if it is self-contained "
        "(understandable without reading neighboring chunks).\n\n"
        f"Chunk text:\n{chunk.text[:1500]}\n\n"
        "Return JSON: {\"semantic_type\": <type>, \"is_self_contained\": <bool>}."
    )
    try:
        result = llm_client.complete_json(prompt, CLASSIFY_SCHEMA)
        semantic_type = result.get("semantic_type")
        if semantic_type in SEMANTIC_TYPES:
            chunk.semantic_type = semantic_type
        chunk.is_self_contained = bool(result.get("is_self_contained"))
    except Exception:
        pass
