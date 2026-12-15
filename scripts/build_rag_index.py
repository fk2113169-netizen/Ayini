#!/usr/bin/env python3
"""CLI wrapper preserving `python scripts/build_rag_index.py` using `ayini.parser`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

# Allow running directly from a clone before `pip install -e .`.
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from ayini.parser import DEFAULT_EMBED_MODEL, ConstitutionParser  # noqa: E402


def extract_pdf_text(pdf_path: Path) -> str:
    return ConstitutionParser.extract_pdf_text(pdf_path)


def parse_articles(full_text: str) -> list[dict[str, str]]:
    return ConstitutionParser().parse_text(full_text)


def build_index(
    pdf_path: Path,
    output_dir: Path,
    model_name: str = DEFAULT_EMBED_MODEL,
) -> tuple[Any, list[dict[str, str]], Any]:
    return ConstitutionParser(embed_model=model_name).build_index(pdf_path, output_dir)


def verify_index(
    index: Any,
    chunks: list[dict[str, str]],
    model: Any,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    return ConstitutionParser().verify_index(index, chunks, model=model, top_k=top_k)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Ayini's Article-level FAISS index from the Constitution of Pakistan PDF."
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=Path("1333523681_951.pdf"),
        help="Path to the Constitution of Pakistan PDF (default: 1333523681_951.pdf)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("rag_store"),
        help="Directory to write ayini_constitution.index and ayini_chunks.json (default: rag_store)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_EMBED_MODEL,
        help=f"SentenceTransformer embedding model (default: {DEFAULT_EMBED_MODEL})",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run post-build verification queries on Articles 15, 23, and 25",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    parser = ConstitutionParser(embed_model=args.model)
    parser.build_index(args.pdf, args.output_dir, verify=args.verify)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
