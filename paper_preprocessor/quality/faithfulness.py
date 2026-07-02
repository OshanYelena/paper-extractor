"""
Faithfulness checks run whenever an LLM modifies text (A3 repair, and any
future LLM-touched content). These are deterministic checks ON TOP of the
LLM output — they do not themselves use an LLM — so that hallucination
cannot slip through unverified.

Checks:
  1. text similarity        — sequence-level similarity ratio
  2. numeric consistency    — every number in the original must survive
  3. entity preservation    — capitalized-token / acronym overlap
  4. unsupported additions  — new numbers or capitalized entities not in original
  5. missing content        — significant token loss (possible truncation)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import List

_NUMBER_RE = re.compile(r"-?\d[\d,]*\.?\d*")
_ENTITY_RE = re.compile(r"\b[A-Z][a-zA-Z0-9\-]{2,}\b")
_WORD_RE = re.compile(r"\b\w+\b")


@dataclass
class FaithfulnessResult:
    similarity_score: float
    numeric_consistency_score: float
    entity_preservation_score: float
    unsupported_additions: List[str] = field(default_factory=list)
    missing_numbers: List[str] = field(default_factory=list)
    missing_content_ratio: float = 0.0
    overall_score: float = 0.0


def _extract_numbers(text: str) -> List[str]:
    return _NUMBER_RE.findall(text or "")


def _extract_entities(text: str) -> List[str]:
    return _ENTITY_RE.findall(text or "")


def text_similarity(original: str, revised: str) -> float:
    if not original and not revised:
        return 1.0
    return round(SequenceMatcher(None, original, revised).ratio(), 4)


def numeric_consistency(original: str, revised: str) -> tuple[float, List[str]]:
    orig_numbers = _extract_numbers(original)
    rev_numbers = _extract_numbers(revised)
    if not orig_numbers:
        return 1.0, []

    orig_counts: dict = {}
    for n in orig_numbers:
        orig_counts[n] = orig_counts.get(n, 0) + 1
    rev_counts: dict = {}
    for n in rev_numbers:
        rev_counts[n] = rev_counts.get(n, 0) + 1

    missing = []
    preserved = 0
    total = 0
    for n, count in orig_counts.items():
        total += count
        available = rev_counts.get(n, 0)
        preserved += min(count, available)
        if available < count:
            missing.append(n)

    score = preserved / total if total else 1.0
    return round(score, 4), missing


def entity_preservation(original: str, revised: str) -> float:
    orig_entities = set(_extract_entities(original))
    if not orig_entities:
        return 1.0
    rev_entities = set(_extract_entities(revised))
    preserved = len(orig_entities & rev_entities)
    return round(preserved / len(orig_entities), 4)


def unsupported_additions(original: str, revised: str) -> List[str]:
    """New numbers or capitalized entities present in revised but not original."""
    orig_numbers = set(_extract_numbers(original))
    rev_numbers = set(_extract_numbers(revised))
    new_numbers = rev_numbers - orig_numbers

    orig_entities = set(_extract_entities(original))
    rev_entities = set(_extract_entities(revised))
    new_entities = rev_entities - orig_entities

    return sorted(new_numbers | new_entities)


def missing_content_ratio(original: str, revised: str) -> float:
    orig_words = _WORD_RE.findall(original or "")
    if not orig_words:
        return 0.0
    rev_words = set(_WORD_RE.findall(revised or ""))
    missing = sum(1 for w in orig_words if w not in rev_words)
    return round(missing / len(orig_words), 4)


def score_faithfulness(original: str, revised: str) -> FaithfulnessResult:
    sim = text_similarity(original, revised)
    num_score, missing_nums = numeric_consistency(original, revised)
    ent_score = entity_preservation(original, revised)
    additions = unsupported_additions(original, revised)
    missing_ratio = missing_content_ratio(original, revised)

    # Weighted composite: numeric fidelity and unsupported additions matter most
    # for preventing hallucination in a scientific-document pipeline.
    addition_penalty = 1.0 if not additions else max(0.0, 1.0 - 0.15 * len(additions))
    missing_penalty = max(0.0, 1.0 - missing_ratio)

    overall = (
        0.25 * sim
        + 0.30 * num_score
        + 0.15 * ent_score
        + 0.15 * addition_penalty
        + 0.15 * missing_penalty
    )

    return FaithfulnessResult(
        similarity_score=sim,
        numeric_consistency_score=num_score,
        entity_preservation_score=ent_score,
        unsupported_additions=additions,
        missing_numbers=missing_nums,
        missing_content_ratio=missing_ratio,
        overall_score=round(overall, 4),
    )
