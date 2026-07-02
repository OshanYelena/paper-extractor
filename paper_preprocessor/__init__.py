"""
paper_preprocessor
===================

A hybrid deterministic + LLM-assisted preprocessing pipeline for research
paper PDFs. Produces structured, traceable, high-quality JSON output
suitable as input to a LangGraph multi-agent research-paper analysis
system.

Design principle:
    Tools extract evidence.
    LLMs repair, classify, and structure.
    Validators measure quality and prevent hallucination.
"""

__version__ = "0.1.0"
