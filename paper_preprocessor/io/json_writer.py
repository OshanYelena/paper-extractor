"""
A10 — JSON output writer.

Writes raw_extraction.json, structured_paper.json, and quality_report.json
to outputs/{paper_id}/, using each Pydantic model's own JSON-schema-
consistent serialization.
"""

from __future__ import annotations

import json
import os
from typing import Any

from pydantic import BaseModel


def write_json(model: BaseModel, path: str, indent: int = 2) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data: Any = model.model_dump(mode="json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)
    return path


def paper_output_dir(output_root: str, paper_id: str) -> str:
    d = os.path.join(output_root, paper_id)
    os.makedirs(d, exist_ok=True)
    return d
