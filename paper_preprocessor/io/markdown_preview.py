"""
A10 — Human-readable Markdown preview of the structured paper + quality report.
"""

from __future__ import annotations

from typing import List

from ..models import QualityReport, Section, StructuredPaper


def _render_section(section: Section, depth: int = 2) -> List[str]:
    lines = []
    prefix = "#" * min(depth, 6)
    lines.append(f"{prefix} {section.heading_text}  `{section.normalized_label}`")
    lines.append(f"*pages {section.start_page}-{section.end_page} · section_id={section.section_id} · "
                 f"mapping={section.semantic_mapping_method} ({section.semantic_mapping_confidence:.2f})*")
    lines.append("")
    preview = section.cleaned_text[:500].strip()
    if preview:
        lines.append(preview + ("..." if len(section.cleaned_text) > 500 else ""))
        lines.append("")
    for child in section.child_sections:
        lines.extend(_render_section(child, depth + 1))
    return lines


def render_markdown_preview(paper: StructuredPaper, quality: QualityReport) -> str:
    lines: List[str] = []
    meta = paper.metadata

    lines.append(f"# {meta.title or '(title not detected)'}")
    lines.append("")
    if meta.authors:
        lines.append(f"**Authors:** {', '.join(meta.authors)}")
    if meta.year:
        lines.append(f"**Year:** {meta.year}")
    if meta.doi:
        lines.append(f"**DOI:** {meta.doi}")
    if meta.arxiv_id:
        lines.append(f"**arXiv:** {meta.arxiv_id}")
    if meta.keywords:
        lines.append(f"**Keywords:** {', '.join(meta.keywords)}")
    lines.append("")

    if meta.abstract:
        lines.append("## Abstract")
        lines.append("")
        lines.append(meta.abstract)
        lines.append("")

    lines.append("## Quality Summary")
    lines.append("")
    lines.append(f"- **Overall quality score:** {quality.overall_quality_score}/100")
    lines.append(f"- Text extraction: {quality.text_extraction_score}")
    lines.append(f"- Layout / reading order: {quality.layout_score}")
    lines.append(f"- Section detection: {quality.section_detection_score}")
    lines.append(f"- Semantic mapping: {quality.semantic_mapping_score}")
    lines.append(f"- Table extraction: {quality.table_extraction_score}")
    lines.append(f"- Figure captions: {quality.figure_caption_score}")
    lines.append(f"- Equation extraction: {quality.equation_extraction_score}")
    lines.append(f"- Metadata completeness: {quality.metadata_score}")
    lines.append(f"- Source traceability: {quality.source_traceability_score}")
    lines.append(f"- LLM faithfulness: {quality.llm_faithfulness_score}")
    if quality.warnings:
        lines.append("")
        lines.append("**Warnings:**")
        for w in quality.warnings:
            lines.append(f"- {w}")
    lines.append("")

    lines.append("## Document Structure")
    lines.append("")
    lines.append(
        f"{len(paper.sections)} top-level sections · {len(paper.chunks)} chunks · "
        f"{len(paper.figures)} figures · {len(paper.tables)} tables · {len(paper.equations)} equations"
    )
    lines.append("")

    for section in paper.sections:
        lines.extend(_render_section(section))

    return "\n".join(lines)


def write_markdown_preview(paper: StructuredPaper, quality: QualityReport, path: str) -> str:
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    content = render_markdown_preview(paper, quality)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path
