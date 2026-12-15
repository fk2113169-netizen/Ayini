#!/usr/bin/env python3
"""CLI wrapper preserving `python server/ayini_rag_server.py` using `ayini.server`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running directly from a clone before `pip install -e .`.
_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from ayini.retriever import DEFAULT_EMBED_MODEL, DEFAULT_TOP_K, StatutoryRetriever  # noqa: E402
from ayini.server import (  # noqa: E402
    DEFAULT_HOST,
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_PORT,
    DEFAULT_RAG_DIR,
    AyiniProxyServer,
    AyiniRequestHandler,
    run_server,
)

# Backwards-compatible alias for earlier imports.
HybridRAGStore = StatutoryRetriever

__all__ = [
    "AyiniProxyServer",
    "AyiniRequestHandler",
    "HybridRAGStore",
    "StatutoryRetriever",
    "main",
    "parse_args",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Ayini hybrid RAG proxy server.")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Bind host (default: {DEFAULT_HOST})")
    parser.add_argument(
        "--port", type=int, default=DEFAULT_PORT, help=f"Bind port (default: {DEFAULT_PORT})"
    )
    parser.add_argument(
        "--ollama-url",
        default=DEFAULT_OLLAMA_URL,
        help=f"Ollama OpenAI-compatible endpoint (default: {DEFAULT_OLLAMA_URL})",
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL, help=f"Ollama model name (default: {DEFAULT_MODEL})"
    )
    parser.add_argument(
        "--rag-dir",
        type=Path,
        default=DEFAULT_RAG_DIR,
        help=f"Directory with ayini_constitution.index & ayini_chunks.json (default: {DEFAULT_RAG_DIR})",
    )
    parser.add_argument(
        "--embed-model",
        default=DEFAULT_EMBED_MODEL,
        help=f"SentenceTransformer model (default: {DEFAULT_EMBED_MODEL})",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Maximum retrieved chunks per query (default: {DEFAULT_TOP_K})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return run_server(
        host=args.host,
        port=args.port,
        ollama_url=args.ollama_url,
        model=args.model,
        rag_dir=args.rag_dir,
        embed_model=args.embed_model,
        top_k=args.top_k,
    )


if __name__ == "__main__":
    raise SystemExit(main())
