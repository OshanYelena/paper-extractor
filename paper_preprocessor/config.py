"""
Global pipeline configuration.

All LLM usage is OFF by default. The pipeline must produce a complete,
schema-valid output using deterministic tools alone. LLM stages are
strictly additive/optional repair-and-classify layers.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PipelineConfig:
    # --- LLM toggles (all default False: deterministic-only pipeline) ---
    USE_LLM_REPAIR: bool = False
    USE_LLM_HEADING_CLASSIFIER: bool = False
    USE_LLM_SEMANTIC_MAPPING: bool = False
    USE_LLM_CHUNK_CLASSIFIER: bool = False

    # --- LLM provider settings (adapter-agnostic) ---
    LLM_PROVIDER: str = "none"          # "none" | "openai_compatible"
    LLM_MODEL: str = "gpt-4o-mini"
    LLM_API_BASE: str | None = None
    LLM_API_KEY_ENV: str = "LLM_API_KEY"
    LLM_TEMPERATURE: float = 0.0
    LLM_MAX_RETRIES: int = 2
    LLM_FAITHFULNESS_MIN_SCORE: float = 0.75  # below this -> fallback to deterministic text

    # --- Chunking ---
    MAX_CHUNK_CHARS: int = 4000
    CHUNK_OVERLAP_CHARS: int = 200

    # --- Extraction ---
    SCANNED_TEXT_CHAR_THRESHOLD: int = 20   # avg chars/page below this => likely scanned
    MIN_HEADING_FONT_DELTA: float = 0.5     # pts above body font to be heading-worthy

    # --- Output ---
    OUTPUT_ROOT: str = "outputs"
    INDENT: int = 2

    # --- Known section heading vocabulary used by deterministic heading detector ---
    KNOWN_HEADINGS: dict = field(default_factory=lambda: {
        "abstract": "background",
        "introduction": "motivation",
        "motivation": "motivation",
        "background": "background",
        "related work": "background",
        "related works": "background",
        "problem statement": "problem_statement",
        "problem formulation": "problem_statement",
        "proposed method": "proposed_method",
        "proposed approach": "proposed_method",
        "methodology": "proposed_method",
        "method": "proposed_method",
        "methods": "proposed_method",
        "approach": "proposed_method",
        "architecture": "technical_details",
        "implementation": "technical_details",
        "implementation details": "technical_details",
        "experimental setup": "experimental_setup",
        "experiments": "experimental_setup",
        "experiment setup": "experimental_setup",
        "evaluation": "experimental_setup",
        "results": "results",
        "results and discussion": "results",
        "discussion": "results",
        "analysis": "results",
        "limitations": "limitations",
        "limitation": "limitations",
        "future work": "future_works",
        "future works": "future_works",
        "conclusion": "future_works",
        "conclusions": "future_works",
        "conclusion and future work": "future_works",
        "acknowledgements": "other",
        "acknowledgments": "other",
        "references": "other",
        "appendix": "other",
    })

    SEMANTIC_LABELS: tuple = (
        "problem_statement",
        "motivation",
        "background",
        "proposed_method",
        "technical_details",
        "experimental_setup",
        "results",
        "limitations",
        "future_works",
        "other",
    )


DEFAULT_CONFIG = PipelineConfig()
