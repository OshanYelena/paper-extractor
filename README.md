# paper_preprocessor

A hybrid **deterministic + LLM-assisted** preprocessing pipeline for research
paper PDFs. It turns a PDF into structured, traceable, high-quality JSON
suitable as input to a LangGraph multi-agent research-paper analysis system.

Guiding principle:

> Tools extract evidence. LLMs repair, classify, and structure. Validators
> measure quality and prevent hallucination.

The pipeline runs completely deterministically by default (no LLM calls,
no API key required) and produces a full, schema-valid output. LLM stages
are strictly optional, additive repair/classification layers that are
individually toggleable and always fail safe back to the deterministic
result.

## Installation

```bash
pip install -r requirements.txt
```

Requires Python 3.10+. Core dependencies: `pymupdf`, `pdfplumber`,
`pydantic>=2`. `requests` is only needed if you enable an LLM stage with
the `openai_compatible` provider.

## Usage

```bash
python main.py --pdf path/to/paper.pdf --output outputs/
```

This creates:

```
outputs/{paper_id}/raw_extraction.json
outputs/{paper_id}/structured_paper.json
outputs/{paper_id}/quality_report.json
outputs/{paper_id}/preview.md
outputs/{paper_id}/figures/*.png   (cropped figure images, if any found)
```

### CLI flags

| Flag | Description |
|---|---|
| `--pdf` | Path to the input PDF (required). |
| `--output` | Output root directory (default `outputs/`). |
| `--use-llm-repair` | Enable optional LLM text repair for hard-to-clean blocks. |
| `--use-llm-heading` | Enable optional LLM heading classifier for ambiguous headings. |
| `--use-llm-semantic-mapping` | Enable optional LLM section-label re-mapping. |
| `--use-llm-chunk-classifier` | Enable optional LLM chunk purpose classifier. |
| `--max-chunk-chars` | Max characters per chunk (default 4000). |
| `--llm-provider` | `none` (default) or `openai_compatible`. |
| `--llm-model` | Model name, e.g. `gpt-4o-mini`. |
| `--llm-api-base` | Base URL for an OpenAI-compatible `/chat/completions` endpoint. |
| `-v`, `--verbose` | Verbose logging. |

If any `--use-llm-*` flag is set and `--llm-provider openai_compatible` is
given, the API key is read from the `LLM_API_KEY` environment variable.

Example with LLM repair enabled:

```bash
export LLM_API_KEY=sk-...
python main.py --pdf paper.pdf --output outputs/ \
    --use-llm-repair --use-llm-semantic-mapping \
    --llm-provider openai_compatible --llm-model gpt-4o-mini -v
```

## Pipeline stages

| Stage | Module | What it does |
|---|---|---|
| A1 | `loaders/pdf_loader.py` | Validates the PDF, computes a content hash, assigns `paper_id`, detects scanned vs. digital. |
| A2 | `extractors/pymupdf_extractor.py`, `pdfplumber_extractor.py` | Deterministic text + layout extraction: blocks, bboxes, font size, reading order, column detection. |
| A3 | `cleaners/text_cleaner.py`, `llm_repair.py` | Deterministic cleaning (headers/footers, page numbers, hyphenation, whitespace, dedup) + optional LLM repair for stubborn blocks, with faithfulness-gated fallback. |
| A4 | `structure/heading_detector.py` | Hybrid heading detection: font size, bold, numbering, known vocabulary, optional LLM classifier for ambiguous cases. |
| A5 | `structure/section_segmenter.py`, `semantic_mapper.py` | Heading-to-heading section spans, nested one level deep, optional LLM re-mapping of uncertain semantic labels. |
| A6 | `structure/chunker.py` | Structure-aware, paragraph-preserving chunking under a configurable character limit; links equations/figures/tables by page. |
| A7 | `extractors/figure_extractor.py`, `table_extractor.py`, `equation_extractor.py` | Tool-based figure (image + caption), table (pdfplumber ruled-table detection), and equation (layout/regex heuristics) extraction. |
| A8 | `metadata/metadata_extractor.py` | Title/authors/abstract/keywords/DOI/arXiv-ID/year from PDF metadata + layout heuristics + regex, with optional LLM normalization. |
| A9 | `quality/metrics.py`, `faithfulness.py`, `quality_report.py` | Per-dimension quality scores, faithfulness checks, weighted overall score, human-readable warnings. |
| A10 | `io/json_writer.py`, `markdown_preview.py` | Writes the three JSON artifacts and a Markdown preview. |

## Output files

- **`raw_extraction.json`** — the untouched, tool-extracted evidence: every
  page, block, bbox, font size, and raw text, plus PDF load metadata. This
  is the ground truth everything downstream is checked against.
- **`structured_paper.json`** — metadata, headings, nested sections,
  chunks (with `source_block_ids` linking back to `raw_extraction.json`),
  figures, tables, and equations. This is the file to feed into a
  LangGraph agent graph.
- **`quality_report.json`** — a weighted `overall_quality_score` (0-100)
  plus nine per-dimension sub-scores, raw supporting metrics, and a list
  of human-readable warnings about anything that looks off.
- **`preview.md`** — a readable Markdown walkthrough of the paper's
  metadata, quality summary, and section tree, for quick manual review.

## Configuration

All settings live in `paper_preprocessor/config.py` (`PipelineConfig`).
Key options:

```python
USE_LLM_REPAIR = False
USE_LLM_HEADING_CLASSIFIER = False
USE_LLM_SEMANTIC_MAPPING = False
USE_LLM_CHUNK_CLASSIFIER = False

MAX_CHUNK_CHARS = 4000
CHUNK_OVERLAP_CHARS = 200
LLM_FAITHFULNESS_MIN_SCORE = 0.75
```

## How LLMs are used

LLMs are **never** the primary source of truth for what's on the page.
Every LLM-touched output is either (a) checked against deterministic
evidence with the faithfulness module before being accepted, or (b)
restricted to choosing from a fixed label set:

- **Repair** (`USE_LLM_REPAIR`): may only fix formatting artifacts
  (broken line breaks, hyphenation, stray whitespace) in a block that
  deterministic cleaning left rough. The LLM is instructed never to
  summarize, paraphrase, or add information. Its output is scored by
  `quality/faithfulness.py` (text similarity, numeric consistency, entity
  preservation, unsupported-addition detection, missing-content ratio);
  if the score falls below `LLM_FAITHFULNESS_MIN_SCORE`, or the model
  itself reports `meaning_changed=true` or lists `unsupported_additions`,
  the deterministic-cleaned text is used instead and a warning is logged.
- **Heading classification** (`USE_LLM_HEADING_CLASSIFIER`): only called
  for a block that deterministic signals already flagged as a heading
  *candidate* but couldn't match to the known vocabulary. The LLM never
  decides whether something is a heading — only helps label it.
- **Semantic mapping** (`USE_LLM_SEMANTIC_MAPPING`): only called for a
  section whose deterministic label is `"other"` with confidence below
  0.75. Must return one label from the fixed 10-label schema; a returned
  label is only accepted if its confidence exceeds the deterministic one.
- **Chunk classification** (`USE_LLM_CHUNK_CLASSIFIER`): labels an
  already-built chunk's `semantic_type` and `is_self_contained`. Never
  changes chunk text or boundaries.

The `LLMClient` abstraction (`cleaners/llm_repair.py`) is provider-agnostic:
implement `complete_json(prompt, schema) -> dict` against any backend.
An `OpenAICompatibleLLMClient` adapter is included for any OpenAI-style
`/chat/completions` endpoint (OpenAI, Azure OpenAI, vLLM, Together, Groq,
etc.); a `NoOpLLMClient` is used automatically when no LLM stage is
enabled.

## Quality metrics

`overall_quality_score` (0-100) is a weighted sum:

| Dimension | Weight |
|---|---|
| Text extraction (pymupdf/pdfplumber cross-validation) | 25% |
| Layout / reading order | 15% |
| Section detection | 15% |
| Semantic section mapping | 10% |
| Table / figure / equation extraction | 10% |
| Metadata completeness | 10% |
| Source traceability (chunk → block coverage) | 10% |
| LLM faithfulness | 5% |

Every score also has supporting `raw_metrics` in `quality_report.json` for
transparency, and `warnings` flags specific issues (low-confidence
headings, unmatched table cells, missing metadata fields, faithfulness
fallbacks, etc.).

## Limitations

- **Equation extraction** is heuristic (layout + symbol-density + numbering
  regex over already-extracted text), not a math-OCR model. It's
  deliberately conservative and tool-based per the "LLMs are not the sole
  equation extractor" requirement, but will miss inline/unusual notation
  and dense math blocks that don't isolate cleanly.
- **Table extraction** relies on pdfplumber's ruled-line detection; borderless
  tables (whitespace-aligned columns with no ruling lines) will often be
  missed or the parse confidence will be low.
- **GROBID integration** is left as an extension point in
  `metadata/metadata_extractor.py` — no bundled GROBID client, since it
  requires a running Java service not available in every environment.
- **Two-column reading order** uses a simple x-histogram heuristic; complex
  layouts (three+ columns, sidebars, wrapped figures mid-column) can
  confuse the ordering.
- **Scanned/image-only PDFs** are flagged (`is_scanned`) but not OCR'd —
  there is no OCR stage in this pipeline.
- Heading detection assumes a broadly standard academic layout (numbered
  or vocabulary-matched section titles); heavily non-standard formatting
  will fall back to a flatter, lower-confidence structure.

## Testing

```bash
python -m pytest paper_preprocessor/tests/ -v
```

Covers: text cleaning (hyphenation, header/footer stripping, whitespace,
dedup), heading detection (numbering levels, known-vocabulary matching,
false-positive filtering), chunk generation (size limits, traceability,
nested sections), and quality metrics (faithfulness scoring, metadata
scoring, weight validation, JSON round-tripping).

## Next step: feeding into LangGraph

`structured_paper.json` is designed to be the entry artifact for a
LangGraph multi-agent research-paper analysis graph:

- `chunks[]` is the natural unit for retrieval/embedding nodes — each
  chunk carries `section_id`, `semantic_type`, and page range for
  citation-grounded answers, plus `linked_equations` / `linked_figures` /
  `linked_tables` for multimodal agents that need to pull in a specific
  figure or table.
- `sections[]` (nested) is the natural unit for a "summarize by section"
  or "compare methodology across papers" agent, using `normalized_label`
  to route work (e.g. a critique agent reads `limitations`, a
  reproducibility agent reads `proposed_method` + `technical_details`).
- `quality_report.json` can gate agent behavior — e.g. an agent can lower
  its confidence or ask a clarifying question when
  `source_traceability_score` or `text_extraction_score` is low for the
  paper it's working with.
- Every chunk and section carries `source_block_ids` back to
  `raw_extraction.json`, so any agent claim can be traced to the exact
  extracted text it came from — useful for citation/grounding checks in
  a LangGraph verifier node.
