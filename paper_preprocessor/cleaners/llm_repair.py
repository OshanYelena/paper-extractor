"""
A3 (optional stage) — LLM-assisted repair for text blocks that
deterministic cleaning could not fully fix.

Provider-agnostic LLMClient abstraction: callers pass any object
implementing `complete_json(prompt, schema) -> dict`. A NoOpLLMClient is
provided for testing / offline runs, and an OpenAICompatibleLLMClient
adapter is provided for real usage against any OpenAI-compatible
/chat/completions endpoint. Nothing in this module hardcodes a specific
provider.

Faithfulness is enforced: every LLM repair is checked against the
deterministic-cleaned baseline text, and low-faithfulness repairs are
discarded in favor of the deterministic result (with a warning recorded).
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from ..config import PipelineConfig, DEFAULT_CONFIG
from ..models import LLMRepairResult

REPAIR_SCHEMA = {
    "type": "object",
    "properties": {
        "cleaned_text": {"type": "string"},
        "changes_made": {"type": "array", "items": {"type": "string"}},
        "meaning_changed": {"type": "boolean"},
        "confidence": {"type": "number"},
        "unsupported_additions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["cleaned_text", "changes_made", "meaning_changed", "confidence"],
}

REPAIR_SYSTEM_PROMPT = """You are a precise text-repair assistant for research-paper PDF extraction artifacts.

Rules (must follow exactly):
- Preserve the original wording and meaning exactly.
- You may ONLY repair formatting artifacts: broken line breaks, hyphenation
  split across lines, stray whitespace, or obvious OCR/extraction glitches.
- You must NOT summarize, paraphrase, rewrite, shorten, or add information.
- You must NOT remove technical details, numbers, citations, or symbols.
- Preserve every number exactly as written.
- Preserve every citation marker exactly as written (e.g. [12], (Smith et al., 2020)).
- Return JSON only, matching the provided schema. No prose, no markdown fences.
- Include "unsupported_additions": list any content in your cleaned_text that
  was not present in the original (there should normally be none).
"""


class LLMClient(ABC):
    """Abstraction over any JSON-completion-capable LLM provider."""

    @abstractmethod
    def complete_json(self, prompt: str, schema: Dict[str, Any]) -> Dict[str, Any]:
        """Return a dict parsed from the model's JSON-only response."""
        raise NotImplementedError


class NoOpLLMClient(LLMClient):
    """Used when LLM stages are disabled or for offline testing."""

    def complete_json(self, prompt: str, schema: Dict[str, Any]) -> Dict[str, Any]:
        raise RuntimeError("NoOpLLMClient cannot complete requests; LLM stage is disabled.")


class OpenAICompatibleLLMClient(LLMClient):
    """
    Adapter for any OpenAI-compatible /chat/completions endpoint
    (OpenAI itself, Azure OpenAI, vLLM, together.ai, groq, etc).
    Only imports `requests` lazily so the base package has no hard
    dependency on any specific LLM SDK.
    """

    def __init__(self, config: PipelineConfig = DEFAULT_CONFIG):
        self.config = config
        self.api_key = os.environ.get(config.LLM_API_KEY_ENV, "")
        self.api_base = config.LLM_API_BASE or "https://api.openai.com/v1"
        self.model = config.LLM_MODEL

    def complete_json(self, prompt: str, schema: Dict[str, Any]) -> Dict[str, Any]:
        import requests  # local import: optional dependency

        url = f"{self.api_base.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "temperature": self.config.LLM_TEMPERATURE,
            "messages": [
                {"role": "system", "content": REPAIR_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=60)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        return json.loads(content)


def build_repair_prompt(original_text: str) -> str:
    return (
        "Repair ONLY formatting artifacts in the following text extracted "
        "from a research paper PDF. Follow the system rules exactly.\n\n"
        f"ORIGINAL TEXT:\n{original_text}\n\n"
        "Return JSON with fields: cleaned_text, changes_made, meaning_changed, "
        "confidence, unsupported_additions."
    )


def llm_repair_block(
    original_text: str,
    deterministic_cleaned_text: str,
    client: LLMClient,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> LLMRepairResult:
    """
    Attempts an LLM-assisted repair of `original_text`. Falls back to the
    deterministic-cleaned text (with `used_llm=False` / `fell_back_to_deterministic=True`)
    on any error or low-faithfulness output.

    Faithfulness scoring is delegated to quality.faithfulness so that both
    this module and the quality report use one shared implementation.
    """
    from ..quality.faithfulness import score_faithfulness  # local import avoids cycle

    try:
        raw = client.complete_json(build_repair_prompt(original_text), REPAIR_SCHEMA)
        cleaned_text = raw.get("cleaned_text", "").strip()
        if not cleaned_text:
            raise ValueError("LLM returned empty cleaned_text")

        faithfulness = score_faithfulness(original_text, cleaned_text)

        result = LLMRepairResult(
            original_text=original_text,
            cleaned_text=cleaned_text,
            changes_made=raw.get("changes_made", []),
            meaning_changed=bool(raw.get("meaning_changed", False)),
            confidence=float(raw.get("confidence", 0.0)),
            unsupported_additions=raw.get("unsupported_additions", []),
            used_llm=True,
            faithfulness_score=faithfulness.overall_score,
            fell_back_to_deterministic=False,
        )

        if (
            faithfulness.overall_score < config.LLM_FAITHFULNESS_MIN_SCORE
            or result.meaning_changed
            or result.unsupported_additions
        ):
            return LLMRepairResult(
                original_text=original_text,
                cleaned_text=deterministic_cleaned_text,
                changes_made=["fell back to deterministic cleaning: low faithfulness"],
                meaning_changed=False,
                confidence=1.0,
                unsupported_additions=[],
                used_llm=True,
                faithfulness_score=faithfulness.overall_score,
                fell_back_to_deterministic=True,
            )

        return result

    except Exception:
        return LLMRepairResult(
            original_text=original_text,
            cleaned_text=deterministic_cleaned_text,
            changes_made=["fell back to deterministic cleaning: LLM error"],
            meaning_changed=False,
            confidence=1.0,
            unsupported_additions=[],
            used_llm=False,
            faithfulness_score=None,
            fell_back_to_deterministic=True,
        )
