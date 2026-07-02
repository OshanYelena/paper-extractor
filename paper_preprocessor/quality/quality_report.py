"""
A9 — Quality report generator.

Combines every metric from quality.metrics into a single weighted
overall_quality_score (0-100) using exactly the weighting specified in
the project spec:

  25% text extraction
  15% layout/reading order
  15% section detection
  10% semantic section mapping
  10% table/figure/equation extraction
  10% metadata completeness
  10% source traceability
   5% LLM faithfulness
"""

from __future__ import annotations

from typing import Dict, List

from ..models import (
    Chunk,
    Equation,
    Figure,
    Heading,
    PageExtraction,
    PaperMetadata,
    QualityReport,
    Section,
    Table,
)
from . import metrics

WEIGHTS = {
    "text_extraction": 0.25,
    "layout": 0.15,
    "section_detection": 0.15,
    "semantic_mapping": 0.10,
    "table_figure_equation": 0.10,
    "metadata": 0.10,
    "source_traceability": 0.10,
    "llm_faithfulness": 0.05,
}


def _generate_warnings(
    text_detail: dict,
    layout_detail: dict,
    section_detail: dict,
    tfe_detail: dict,
    metadata_detail: dict,
    trace_detail: dict,
    faithfulness_detail: dict,
    tables: List[Table],
    is_scanned: bool,
) -> List[str]:
    warnings: List[str] = []

    if is_scanned:
        warnings.append("Document appears to be scanned/image-based; text extraction quality may be low.")

    if text_detail.get("avg_cross_tool_agreement", 1.0) < 0.85:
        warnings.append("pymupdf and pdfplumber text extraction disagree on a significant number of pages.")

    if layout_detail.get("column_plausibility", 1.0) < 0.8:
        warnings.append("Possible multi-column reading order issue detected on one or more pages.")

    if section_detail.get("num_headings", 0) == 0:
        warnings.append("No section headings were detected; document may use non-standard formatting.")
    elif section_detail.get("avg_heading_confidence", 1.0) < 0.6:
        warnings.append("Heading detection confidence is low; section boundaries may be imprecise.")

    for t in tables:
        if t.parse_confidence < 0.6:
            warnings.append(f"{t.table_id} ({t.caption or 'uncaptioned'}) has low parse confidence; possible merged cells.")

    if tfe_detail.get("num_equations", 0) == 0:
        warnings.append("No equations were detected; if this paper is mathematical, equation extraction may be incomplete.")
    elif tfe_detail.get("equations_numbered", 0) < tfe_detail.get("num_equations", 1) * 0.5:
        warnings.append("Equation extraction quality is moderate: many equations lack a detected numbering.")

    missing_fields = [f for f, present in metadata_detail.get("fields_present", {}).items() if not present]
    if missing_fields:
        warnings.append(f"Metadata fields could not be extracted: {', '.join(missing_fields)}.")

    if trace_detail.get("block_coverage_ratio", 1.0) < 0.6:
        warnings.append("A significant fraction of extracted text blocks are not covered by any chunk.")

    if faithfulness_detail.get("num_llm_repairs", 0) > 0 and faithfulness_detail.get("min_faithfulness", 1.0) < 0.75:
        warnings.append("At least one LLM repair fell below the faithfulness threshold and was reverted to deterministic text.")

    return warnings


def generate_quality_report(
    paper_id: str,
    pages: List[PageExtraction],
    pdfplumber_text_by_page: Dict[int, str],
    headings: List[Heading],
    sections: List[Section],
    chunks: List[Chunk],
    figures: List[Figure],
    tables: List[Table],
    equations: List[Equation],
    metadata: PaperMetadata,
    is_scanned: bool,
    total_blocks: int,
    llm_faithfulness_scores: List[float],
) -> QualityReport:
    text_s, text_d = metrics.text_extraction_score(pages, pdfplumber_text_by_page)
    layout_s, layout_d = metrics.layout_score(pages)
    section_s, section_d = metrics.section_detection_score(headings, sections, len(pages))
    semantic_s, semantic_d = metrics.semantic_mapping_score(sections)
    table_s, figure_s, equation_s, tfe_d = metrics.table_figure_equation_score(tables, figures, equations)
    tfe_s = round((table_s + figure_s + equation_s) / 3, 4)
    meta_s, meta_d = metrics.metadata_score(metadata)
    trace_s, trace_d = metrics.source_traceability_score(chunks, total_blocks)
    faith_s, faith_d = metrics.llm_faithfulness_score(llm_faithfulness_scores)

    overall = (
        WEIGHTS["text_extraction"] * text_s
        + WEIGHTS["layout"] * layout_s
        + WEIGHTS["section_detection"] * section_s
        + WEIGHTS["semantic_mapping"] * semantic_s
        + WEIGHTS["table_figure_equation"] * tfe_s
        + WEIGHTS["metadata"] * meta_s
        + WEIGHTS["source_traceability"] * trace_s
        + WEIGHTS["llm_faithfulness"] * faith_s
    ) * 100

    warnings = _generate_warnings(
        text_d, layout_d, section_d, tfe_d, meta_d, trace_d, faith_d, tables, is_scanned
    )

    return QualityReport(
        paper_id=paper_id,
        overall_quality_score=round(overall, 2),
        text_extraction_score=text_s,
        layout_score=layout_s,
        section_detection_score=section_s,
        semantic_mapping_score=semantic_s,
        table_extraction_score=table_s,
        figure_caption_score=figure_s,
        equation_extraction_score=equation_s,
        metadata_score=meta_s,
        source_traceability_score=trace_s,
        llm_faithfulness_score=faith_s,
        warnings=warnings,
        raw_metrics={
            "text_extraction": text_d,
            "layout": layout_d,
            "section_detection": section_d,
            "semantic_mapping": semantic_d,
            "table_figure_equation": tfe_d,
            "metadata": meta_d,
            "source_traceability": trace_d,
            "llm_faithfulness": faith_d,
            "weights": WEIGHTS,
        },
    )
