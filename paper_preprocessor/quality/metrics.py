"""
A9 — Quality metric computation.

Each function returns a 0.0-1.0 score plus (where useful) supporting raw
numbers that get folded into quality_report.raw_metrics for transparency.
quality_report.py combines these into the weighted overall_quality_score.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from ..models import (
    Chunk,
    Equation,
    Figure,
    Heading,
    PageExtraction,
    PaperMetadata,
    Section,
    Table,
)


def text_extraction_score(
    pymupdf_pages: List[PageExtraction],
    pdfplumber_text_by_page: Dict[int, str],
) -> Tuple[float, dict]:
    """
    Cross-validates pymupdf's per-page word count against pdfplumber's
    independent extraction. High agreement -> high confidence that text
    extraction is complete and accurate.
    """
    if not pymupdf_pages:
        return 0.0, {"reason": "no pages"}

    ratios = []
    total_words_pymupdf = 0
    for page in pymupdf_pages:
        pymupdf_words = len(page.raw_text.split())
        plumber_words = len((pdfplumber_text_by_page.get(page.page, "") or "").split())
        total_words_pymupdf += pymupdf_words
        if max(pymupdf_words, plumber_words) == 0:
            ratios.append(1.0)  # both empty, e.g. a blank page — not a disagreement
            continue
        ratio = min(pymupdf_words, plumber_words) / max(pymupdf_words, plumber_words)
        ratios.append(ratio)

    avg_agreement = sum(ratios) / len(ratios) if ratios else 0.0
    coverage_bonus = 1.0 if total_words_pymupdf > 0 else 0.0
    score = 0.85 * avg_agreement + 0.15 * coverage_bonus
    return round(min(1.0, score), 4), {
        "avg_cross_tool_agreement": round(avg_agreement, 4),
        "total_words_extracted": total_words_pymupdf,
    }


def layout_score(pymupdf_pages: List[PageExtraction]) -> Tuple[float, dict]:
    """Reading-order confidence proxy: fraction of pages where column detection succeeded cleanly."""
    if not pymupdf_pages:
        return 0.0, {}
    pages_with_blocks = sum(1 for p in pymupdf_pages if p.blocks)
    block_coverage = pages_with_blocks / len(pymupdf_pages)
    # Penalize pages with an implausible number of columns detected (>2 is a red flag here).
    plausible_columns = sum(1 for p in pymupdf_pages if p.num_columns_detected in (1, 2))
    column_plausibility = plausible_columns / len(pymupdf_pages)
    score = 0.6 * block_coverage + 0.4 * column_plausibility
    return round(score, 4), {
        "page_block_coverage": round(block_coverage, 4),
        "column_plausibility": round(column_plausibility, 4),
    }


def section_detection_score(headings: List[Heading], sections: List[Section], page_count: int) -> Tuple[float, dict]:
    if page_count == 0:
        return 0.0, {}
    if not headings:
        return 0.0, {"reason": "no headings detected"}

    avg_confidence = sum(h.confidence for h in headings) / len(headings)
    # Expect roughly 1 heading per 1-2 pages for a typical paper; too few or
    # too many both indicate detection problems.
    expected = max(3, page_count / 1.5)
    density_ratio = min(len(headings) / expected, expected / max(len(headings), 1))
    score = 0.6 * avg_confidence + 0.4 * density_ratio
    return round(min(1.0, score), 4), {
        "num_headings": len(headings),
        "num_top_level_sections": len(sections),
        "avg_heading_confidence": round(avg_confidence, 4),
    }


def _flatten_sections(sections: List[Section]) -> List[Section]:
    flat = []
    for s in sections:
        flat.append(s)
        flat.extend(_flatten_sections(s.child_sections))
    return flat


def semantic_mapping_score(sections: List[Section]) -> Tuple[float, dict]:
    flat = _flatten_sections(sections)
    if not flat:
        return 0.0, {}
    avg_conf = sum(s.semantic_mapping_confidence for s in flat) / len(flat)
    labeled_other = sum(1 for s in flat if s.normalized_label == "other")
    other_ratio = labeled_other / len(flat)
    score = 0.7 * avg_conf + 0.3 * (1 - other_ratio)
    return round(min(1.0, score), 4), {
        "avg_semantic_confidence": round(avg_conf, 4),
        "fraction_labeled_other": round(other_ratio, 4),
    }


def table_score(tables: List[Table]) -> Tuple[float, dict]:
    if not tables:
        return 0.6, {"num_tables": 0}  # neutral: paper may legitimately have no tables
    avg_conf = sum(t.parse_confidence for t in tables) / len(tables)
    captioned = sum(1 for t in tables if t.caption)
    score = 0.6 * avg_conf + 0.4 * (captioned / len(tables))
    return round(score, 4), {
        "num_tables": len(tables),
        "avg_table_parse_confidence": round(avg_conf, 4),
        "tables_with_captions": captioned,
    }


def figure_caption_score(figures: List[Figure]) -> Tuple[float, dict]:
    if not figures:
        return 0.6, {"num_figures": 0}  # neutral: paper may legitimately have no figures
    captioned = sum(1 for f in figures if f.caption)
    score = captioned / len(figures)
    return round(score, 4), {"num_figures": len(figures), "figures_with_captions": captioned}


def equation_extraction_score(equations: List[Equation]) -> Tuple[float, dict]:
    if not equations:
        return 0.6, {"num_equations": 0}  # neutral: paper may legitimately have no equations
    numbered = sum(1 for e in equations if e.equation_number)
    score = 0.5 + 0.5 * (numbered / len(equations))
    return round(score, 4), {"num_equations": len(equations), "equations_numbered": numbered}


def table_figure_equation_score(
    tables: List[Table], figures: List[Figure], equations: List[Equation]
) -> Tuple[float, float, float, dict]:
    """Returns (table_score, figure_score, equation_score, combined_detail)."""
    t_score, t_detail = table_score(tables)
    f_score, f_detail = figure_caption_score(figures)
    e_score, e_detail = equation_extraction_score(equations)
    detail = {**t_detail, **f_detail, **e_detail}
    return t_score, f_score, e_score, detail


def metadata_score(metadata: PaperMetadata) -> Tuple[float, dict]:
    fields = ["title", "authors", "abstract", "year", "doi", "arxiv_id", "keywords"]
    weights = {"title": 0.30, "authors": 0.20, "abstract": 0.25, "year": 0.08,
               "doi": 0.07, "arxiv_id": 0.05, "keywords": 0.05}
    total = 0.0
    present = {}
    for field in fields:
        value = getattr(metadata, field)
        has_value = bool(value)
        conf = metadata.field_confidences.get(field, 1.0 if has_value else 0.0)
        total += weights[field] * (conf if has_value else 0.0)
        present[field] = has_value
    return round(min(1.0, total), 4), {"fields_present": present}


def source_traceability_score(chunks: List[Chunk], total_blocks: int) -> Tuple[float, dict]:
    if not chunks:
        return 0.0, {"reason": "no chunks"}
    chunks_with_sources = sum(1 for c in chunks if c.source_block_ids)
    traced_ratio = chunks_with_sources / len(chunks)

    covered_block_ids = set()
    for c in chunks:
        covered_block_ids.update(c.source_block_ids)
    block_coverage = len(covered_block_ids) / total_blocks if total_blocks else 0.0

    score = 0.5 * traced_ratio + 0.5 * min(1.0, block_coverage)
    return round(score, 4), {
        "chunks_with_source_ids": chunks_with_sources,
        "unique_blocks_covered": len(covered_block_ids),
        "total_blocks": total_blocks,
        "block_coverage_ratio": round(block_coverage, 4),
    }


def llm_faithfulness_score(faithfulness_scores: List[float]) -> Tuple[float, dict]:
    if not faithfulness_scores:
        # No LLM repair was performed -> nothing to be unfaithful to.
        return 1.0, {"num_llm_repairs": 0}
    avg = sum(faithfulness_scores) / len(faithfulness_scores)
    return round(avg, 4), {
        "num_llm_repairs": len(faithfulness_scores),
        "min_faithfulness": round(min(faithfulness_scores), 4),
    }
