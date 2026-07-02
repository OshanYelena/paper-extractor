"""
A5 (helper) — Semantic label mapping.

Isolated from section_segmenter so the "map original heading -> target
semantic schema" concern has its own testable unit. Deterministic
vocabulary matching happens in heading_detector; this module is the
LLM-optional *validation/re-mapping* step used only when the deterministic
label is uncertain (normalized_label == "other" with low confidence).
"""

from __future__ import annotations

from typing import Optional, Tuple

from ..config import PipelineConfig, DEFAULT_CONFIG
from ..models import Heading

MAP_SCHEMA = {
    "type": "object",
    "properties": {
        "normalized_label": {"type": "string"},
        "confidence": {"type": "number"},
    },
    "required": ["normalized_label", "confidence"],
}

LOW_CONFIDENCE_LABEL = "other"
LOW_CONFIDENCE_THRESHOLD = 0.75


def needs_semantic_mapping(heading: Heading) -> bool:
    return heading.normalized_label == LOW_CONFIDENCE_LABEL or heading.confidence < LOW_CONFIDENCE_THRESHOLD


def map_section_label(
    heading: Heading,
    section_text_preview: str,
    config: PipelineConfig = DEFAULT_CONFIG,
    llm_client=None,
) -> Tuple[str, float, str]:
    """
    Returns (normalized_label, confidence, method).
    Falls through to the deterministic label unchanged unless the LLM
    (a) is enabled, (b) is confident, and (c) proposes a valid label from
    the fixed semantic schema with higher confidence than the current one.
    """
    if not needs_semantic_mapping(heading):
        return heading.normalized_label, heading.confidence, "deterministic"

    if not (config.USE_LLM_SEMANTIC_MAPPING and llm_client is not None):
        return heading.normalized_label, heading.confidence, "deterministic"

    prompt = (
        "A research-paper section could not be confidently classified by "
        f"deterministic rules. Choose exactly one label from: {', '.join(config.SEMANTIC_LABELS)}.\n"
        f'Original heading text: "{heading.text}"\n'
        f"Section text preview: \"{section_text_preview[:600]}\"\n"
        "Return JSON only: {\"normalized_label\": <label>, \"confidence\": <0-1 float>}."
    )
    try:
        result = llm_client.complete_json(prompt, MAP_SCHEMA)
        label = result.get("normalized_label")
        conf = float(result.get("confidence", 0.0))
        if label in config.SEMANTIC_LABELS and conf > heading.confidence:
            return label, conf, "llm"
    except Exception:
        pass

    return heading.normalized_label, heading.confidence, "deterministic"
