"""
Pydantic models for every artifact produced by the pipeline.

These models are the single source of truth for the shape of
raw_extraction.json, structured_paper.json, and quality_report.json.
Keeping them centralized guarantees schema consistency across stages.
"""

from __future__ import annotations

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# A1 — PDF loading
# ---------------------------------------------------------------------------

class PDFLoadResult(BaseModel):
    paper_id: str
    file_name: str
    file_path: str
    file_hash: str
    page_count: int
    is_scanned: bool
    file_size_bytes: int
    pdf_metadata: Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# A2 — Text and layout extraction
# ---------------------------------------------------------------------------

class TextBlock(BaseModel):
    block_id: str
    page: int
    text: str
    bbox: List[float]  # [x1, y1, x2, y2]
    font_size: Optional[float] = None
    font_name: Optional[str] = None
    is_bold: bool = False
    block_type: str = "paragraph"  # paragraph | heading_candidate | caption | list_item | other
    reading_order: int = 0
    column: int = 0


class PageExtraction(BaseModel):
    page: int
    width: float
    height: float
    blocks: List[TextBlock] = Field(default_factory=list)
    raw_text: str = ""
    extraction_tool: str = "pymupdf"
    num_columns_detected: int = 1


class RawExtraction(BaseModel):
    paper_id: str
    load_result: PDFLoadResult
    pages: List[PageExtraction] = Field(default_factory=list)
    total_blocks: int = 0
    total_chars: int = 0


# ---------------------------------------------------------------------------
# A3 — Cleaning / LLM repair
# ---------------------------------------------------------------------------

class LLMRepairResult(BaseModel):
    original_text: str
    cleaned_text: str
    changes_made: List[str] = Field(default_factory=list)
    meaning_changed: bool = False
    confidence: float = 0.0
    unsupported_additions: List[str] = Field(default_factory=list)
    used_llm: bool = False
    faithfulness_score: Optional[float] = None
    fell_back_to_deterministic: bool = False


# ---------------------------------------------------------------------------
# A4 — Heading detection
# ---------------------------------------------------------------------------

class Heading(BaseModel):
    heading_id: str
    text: str
    page: int
    level: int
    confidence: float
    normalized_label: str
    block_id: Optional[str] = None
    detection_method: str = "deterministic"  # deterministic | llm | hybrid


# ---------------------------------------------------------------------------
# A5 — Section segmentation
# ---------------------------------------------------------------------------

class Section(BaseModel):
    section_id: str
    heading_text: str
    normalized_label: str
    level: int = 1
    start_page: int
    end_page: int
    raw_text: str = ""
    cleaned_text: str = ""
    child_sections: List["Section"] = Field(default_factory=list)
    source_block_ids: List[str] = Field(default_factory=list)
    semantic_mapping_confidence: float = 1.0
    semantic_mapping_method: str = "deterministic"


Section.model_rebuild()


# ---------------------------------------------------------------------------
# A6 — Chunking
# ---------------------------------------------------------------------------

class Chunk(BaseModel):
    chunk_id: str
    section_id: str
    section_heading: str
    semantic_type: str = "general"
    text: str
    page_start: int
    page_end: int
    linked_equations: List[str] = Field(default_factory=list)
    linked_figures: List[str] = Field(default_factory=list)
    linked_tables: List[str] = Field(default_factory=list)
    source_block_ids: List[str] = Field(default_factory=list)
    quality_score: float = 1.0
    char_count: int = 0
    is_self_contained: Optional[bool] = None


# ---------------------------------------------------------------------------
# A7 — Figures / Tables / Equations
# ---------------------------------------------------------------------------

class Figure(BaseModel):
    figure_id: str
    figure_number: Optional[str] = None
    caption: str = ""
    page: int
    bbox: Optional[List[float]] = None
    referenced_chunks: List[str] = Field(default_factory=list)
    cropped_image_path: Optional[str] = None


class Table(BaseModel):
    table_id: str
    table_number: Optional[str] = None
    caption: str = ""
    page: int
    raw_cells: Optional[List[List[Optional[str]]]] = None
    markdown: str = ""
    referenced_chunks: List[str] = Field(default_factory=list)
    parse_confidence: float = 0.0


class Equation(BaseModel):
    equation_id: str
    equation_number: Optional[str] = None
    raw_text: str = ""
    page: int
    surrounding_text: str = ""
    referenced_chunks: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# A8 — Metadata
# ---------------------------------------------------------------------------

class PaperMetadata(BaseModel):
    title: Optional[str] = None
    authors: List[str] = Field(default_factory=list)
    abstract: Optional[str] = None
    keywords: List[str] = Field(default_factory=list)
    venue: Optional[str] = None
    year: Optional[str] = None
    doi: Optional[str] = None
    arxiv_id: Optional[str] = None
    extraction_method: str = "deterministic"
    field_confidences: Dict[str, float] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# A9 — Quality report
# ---------------------------------------------------------------------------

class QualityReport(BaseModel):
    paper_id: str
    overall_quality_score: float
    text_extraction_score: float
    layout_score: float
    section_detection_score: float
    semantic_mapping_score: float
    table_extraction_score: float
    figure_caption_score: float
    equation_extraction_score: float
    metadata_score: float
    source_traceability_score: float
    llm_faithfulness_score: float
    warnings: List[str] = Field(default_factory=list)
    raw_metrics: Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Top-level structured paper output
# ---------------------------------------------------------------------------

class StructuredPaper(BaseModel):
    paper_id: str
    metadata: PaperMetadata
    headings: List[Heading] = Field(default_factory=list)
    sections: List[Section] = Field(default_factory=list)
    chunks: List[Chunk] = Field(default_factory=list)
    figures: List[Figure] = Field(default_factory=list)
    tables: List[Table] = Field(default_factory=list)
    equations: List[Equation] = Field(default_factory=list)
    pipeline_config_snapshot: Dict[str, Any] = Field(default_factory=dict)
