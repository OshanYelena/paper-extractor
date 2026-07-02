"""
Top-level pipeline orchestration.

Wires together every stage (A1-A10) in the priority order specified by
the project: PDF load -> extraction -> cleaning -> heading detection ->
section segmentation -> chunking -> figures/tables/equations -> metadata
-> quality report -> JSON + Markdown output.

LLM stages are only invoked when explicitly enabled in PipelineConfig,
and always fail safe (fall back to deterministic output) on any error.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Optional

from .cleaners.llm_repair import LLMClient, NoOpLLMClient, llm_repair_block
from .cleaners.text_cleaner import clean_document
from .config import DEFAULT_CONFIG, PipelineConfig
from .extractors.equation_extractor import extract_equations
from .extractors.figure_extractor import extract_figures
from .extractors.pdfplumber_extractor import extract_page_text_secondary
from .extractors.pymupdf_extractor import extract_document
from .extractors.table_extractor import extract_tables
from .io.json_writer import paper_output_dir, write_json
from .io.markdown_preview import write_markdown_preview
from .loaders.pdf_loader import load_pdf
from .metadata.metadata_extractor import extract_metadata
from .models import QualityReport, RawExtraction, StructuredPaper
from .quality.quality_report import generate_quality_report
from .structure.chunker import generate_chunks
from .structure.heading_detector import detect_headings
from .structure.section_segmenter import segment_sections

logger = logging.getLogger("paper_preprocessor")


@dataclass
class PipelineResult:
    paper_id: str
    output_dir: str
    raw_extraction_path: str
    structured_paper_path: str
    quality_report_path: str
    preview_path: str
    raw_extraction: RawExtraction
    structured_paper: StructuredPaper
    quality_report: QualityReport


def run_pipeline(
    pdf_path: str,
    output_root: Optional[str] = None,
    config: PipelineConfig = DEFAULT_CONFIG,
    llm_client: Optional[LLMClient] = None,
) -> PipelineResult:
    output_root = output_root or config.OUTPUT_ROOT
    effective_llm_client = llm_client or NoOpLLMClient()
    any_llm_enabled = any([
        config.USE_LLM_REPAIR,
        config.USE_LLM_HEADING_CLASSIFIER,
        config.USE_LLM_SEMANTIC_MAPPING,
        config.USE_LLM_CHUNK_CLASSIFIER,
    ])
    active_llm_client = effective_llm_client if any_llm_enabled else None

    # --- A1: load ---
    logger.info("Loading PDF: %s", pdf_path)
    load_result = load_pdf(pdf_path, config)
    paper_id = load_result.paper_id
    out_dir = paper_output_dir(output_root, paper_id)

    # --- A2: extraction (pymupdf primary, pdfplumber secondary) ---
    logger.info("Extracting text/layout (paper_id=%s)", paper_id)
    pages = extract_document(pdf_path, paper_id)
    pdfplumber_text_by_page = extract_page_text_secondary(pdf_path)

    total_blocks = sum(len(p.blocks) for p in pages)
    total_chars = sum(len(p.raw_text) for p in pages)

    raw_extraction = RawExtraction(
        paper_id=paper_id,
        load_result=load_result,
        pages=pages,
        total_blocks=total_blocks,
        total_chars=total_chars,
    )

    # --- A3: deterministic cleaning (+ optional LLM repair for hard blocks) ---
    logger.info("Cleaning text (deterministic)")
    cleaned_by_block = clean_document(pages)

    llm_faithfulness_scores = []
    if config.USE_LLM_REPAIR and active_llm_client is not None:
        logger.info("Running optional LLM repair pass")
        all_blocks = [b for p in pages for b in p.blocks]
        for block in all_blocks:
            deterministic_cleaned = cleaned_by_block.get(block.block_id, "")
            if not deterministic_cleaned:
                continue
            # Only escalate to LLM repair for blocks that still look rough:
            # unresolved hyphenation or a very long single "line" (broken wrap).
            needs_repair = "-\n" in block.text or (len(block.text) > 400 and "\n\n" not in block.text)
            if not needs_repair:
                continue
            repair_result = llm_repair_block(block.text, deterministic_cleaned, active_llm_client, config)
            cleaned_by_block[block.block_id] = repair_result.cleaned_text
            if repair_result.used_llm and repair_result.faithfulness_score is not None:
                llm_faithfulness_scores.append(repair_result.faithfulness_score)

    # --- A4: heading detection ---
    logger.info("Detecting headings")
    heading_llm = active_llm_client if config.USE_LLM_HEADING_CLASSIFIER else None
    headings = detect_headings(pages, config, llm_client=heading_llm)

    # --- A5: section segmentation ---
    logger.info("Segmenting sections")
    mapping_llm = active_llm_client if config.USE_LLM_SEMANTIC_MAPPING else None
    sections = segment_sections(pages, headings, cleaned_by_block, config, llm_client=mapping_llm)

    # --- A7: figures / tables / equations ---
    logger.info("Extracting figures, tables, equations")
    pages_by_number = {p.page: p for p in pages}
    figures = extract_figures(pdf_path, pages_by_number, crop_output_dir=os.path.join(out_dir, "figures"))
    tables = extract_tables(pdf_path, pages_by_number)
    equations = extract_equations(pages)

    # --- A6: chunking ---
    logger.info("Generating chunks")
    all_blocks = [b for p in pages for b in p.blocks]
    chunk_llm = active_llm_client if config.USE_LLM_CHUNK_CLASSIFIER else None
    chunks = generate_chunks(
        sections, all_blocks, cleaned_by_block, equations, figures, tables, config, llm_client=chunk_llm
    )

    # --- A8: metadata ---
    logger.info("Extracting metadata")
    metadata_llm = active_llm_client if config.USE_LLM_REPAIR else None
    metadata = extract_metadata(pages, load_result.pdf_metadata, config, llm_client=metadata_llm)

    structured_paper = StructuredPaper(
        paper_id=paper_id,
        metadata=metadata,
        headings=headings,
        sections=sections,
        chunks=chunks,
        figures=figures,
        tables=tables,
        equations=equations,
        pipeline_config_snapshot={
            "USE_LLM_REPAIR": config.USE_LLM_REPAIR,
            "USE_LLM_HEADING_CLASSIFIER": config.USE_LLM_HEADING_CLASSIFIER,
            "USE_LLM_SEMANTIC_MAPPING": config.USE_LLM_SEMANTIC_MAPPING,
            "USE_LLM_CHUNK_CLASSIFIER": config.USE_LLM_CHUNK_CLASSIFIER,
            "MAX_CHUNK_CHARS": config.MAX_CHUNK_CHARS,
        },
    )

    # --- A9: quality report ---
    logger.info("Generating quality report")
    quality_report = generate_quality_report(
        paper_id=paper_id,
        pages=pages,
        pdfplumber_text_by_page=pdfplumber_text_by_page,
        headings=headings,
        sections=sections,
        chunks=chunks,
        figures=figures,
        tables=tables,
        equations=equations,
        metadata=metadata,
        is_scanned=load_result.is_scanned,
        total_blocks=total_blocks,
        llm_faithfulness_scores=llm_faithfulness_scores,
    )

    # --- A10: write outputs ---
    logger.info("Writing outputs to %s", out_dir)
    raw_path = write_json(raw_extraction, os.path.join(out_dir, "raw_extraction.json"), config.INDENT)
    structured_path = write_json(structured_paper, os.path.join(out_dir, "structured_paper.json"), config.INDENT)
    quality_path = write_json(quality_report, os.path.join(out_dir, "quality_report.json"), config.INDENT)
    preview_path = write_markdown_preview(structured_paper, quality_report, os.path.join(out_dir, "preview.md"))

    return PipelineResult(
        paper_id=paper_id,
        output_dir=out_dir,
        raw_extraction_path=raw_path,
        structured_paper_path=structured_path,
        quality_report_path=quality_path,
        preview_path=preview_path,
        raw_extraction=raw_extraction,
        structured_paper=structured_paper,
        quality_report=quality_report,
    )
