#!/usr/bin/env python3
"""
CLI entrypoint for the paper_preprocessor pipeline.

Usage:
    python main.py --pdf path/to/paper.pdf --output outputs/

Optional flags:
    --use-llm-repair
    --use-llm-heading
    --use-llm-semantic-mapping
    --use-llm-chunk-classifier
    --max-chunk-chars 4000
    --llm-provider openai_compatible
    --llm-model gpt-4o-mini
    --llm-api-base https://api.openai.com/v1
    -v / --verbose
"""

from __future__ import annotations

import argparse
import logging
import sys

from paper_preprocessor.config import PipelineConfig
from paper_preprocessor.pipeline import run_pipeline


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Hybrid deterministic + LLM-assisted preprocessing pipeline for research paper PDFs."
    )
    parser.add_argument("--pdf", required=True, help="Path to the input PDF file.")
    parser.add_argument("--output", default="outputs/", help="Output root directory (default: outputs/).")

    parser.add_argument("--use-llm-repair", action="store_true", help="Enable optional LLM text repair.")
    parser.add_argument("--use-llm-heading", action="store_true", help="Enable optional LLM heading classifier.")
    parser.add_argument("--use-llm-semantic-mapping", action="store_true",
                         help="Enable optional LLM semantic section mapping.")
    parser.add_argument("--use-llm-chunk-classifier", action="store_true",
                         help="Enable optional LLM chunk purpose classifier.")

    parser.add_argument("--max-chunk-chars", type=int, default=4000, help="Max characters per chunk.")
    parser.add_argument("--llm-provider", default="none", choices=["none", "openai_compatible"],
                         help="LLM provider adapter to use for any enabled LLM stage.")
    parser.add_argument("--llm-model", default="gpt-4o-mini", help="Model name for the LLM provider.")
    parser.add_argument("--llm-api-base", default=None, help="Base URL for an OpenAI-compatible endpoint.")

    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose logging.")
    return parser


def main(argv=None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = PipelineConfig(
        USE_LLM_REPAIR=args.use_llm_repair,
        USE_LLM_HEADING_CLASSIFIER=args.use_llm_heading,
        USE_LLM_SEMANTIC_MAPPING=args.use_llm_semantic_mapping,
        USE_LLM_CHUNK_CLASSIFIER=args.use_llm_chunk_classifier,
        MAX_CHUNK_CHARS=args.max_chunk_chars,
        LLM_PROVIDER=args.llm_provider,
        LLM_MODEL=args.llm_model,
        LLM_API_BASE=args.llm_api_base,
    )

    llm_client = None
    any_llm_enabled = any([
        config.USE_LLM_REPAIR,
        config.USE_LLM_HEADING_CLASSIFIER,
        config.USE_LLM_SEMANTIC_MAPPING,
        config.USE_LLM_CHUNK_CLASSIFIER,
    ])
    if any_llm_enabled and config.LLM_PROVIDER == "openai_compatible":
        from paper_preprocessor.cleaners.llm_repair import OpenAICompatibleLLMClient
        llm_client = OpenAICompatibleLLMClient(config)

    try:
        result = run_pipeline(args.pdf, output_root=args.output, config=config, llm_client=llm_client)
    except Exception as e:
        print(f"Pipeline failed: {e}", file=sys.stderr)
        if args.verbose:
            raise
        return 1

    print(f"paper_id: {result.paper_id}")
    print(f"raw_extraction:    {result.raw_extraction_path}")
    print(f"structured_paper:  {result.structured_paper_path}")
    print(f"quality_report:    {result.quality_report_path}")
    print(f"preview:           {result.preview_path}")
    print(f"overall_quality_score: {result.quality_report.overall_quality_score}/100")
    return 0


if __name__ == "__main__":
    sys.exit(main())
