"""Command-line interface for Ayini (`ayini index`, `ayini serve`, `ayini query`)."""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

from ayini.parser import DEFAULT_EMBED_MODEL, ConstitutionParser
from ayini.retriever import DEFAULT_TOP_K, StatutoryRetriever
from ayini.server import (
    DEFAULT_HOST,
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_PORT,
    DEFAULT_RAG_DIR,
    run_server,
)


def _cmd_index(args: argparse.Namespace) -> int:
    parser = ConstitutionParser(embed_model=args.embed_model)
    parser.build_index(args.pdf, args.output_dir, verify=args.verify)
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    return run_server(
        host=args.host,
        port=args.port,
        ollama_url=args.ollama_url,
        model=args.model,
        rag_dir=args.rag_dir,
        embed_model=args.embed_model,
        top_k=args.top_k,
    )


def _cmd_query(args: argparse.Namespace) -> int:
    retriever = StatutoryRetriever(args.rag_dir, embed_model=args.embed_model)
    hits = retriever.retrieve(args.question, top_k=args.top_k)

    if args.json:
        print(json.dumps(hits, ensure_ascii=False, indent=2))
    else:
        if not hits:
            print("No matching statutory articles found.")
        for rank, hit in enumerate(hits, start=1):
            match_type = str(hit.get("match_type", "rag")).upper()
            score = float(hit.get("score", 0.0))
            article = hit.get("article", "?")
            title = hit.get("title", "")
            print(f"[{rank}] Article {article} — {title} ({match_type}, score={score:.3f})")
            print(hit.get("text", "").strip())
            print("-" * 60)

    if args.llm:
        system_prompt = retriever.build_grounded_system_prompt(
            args.question, top_k=args.top_k
        )
        payload = {
            "model": args.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": args.question},
            ],
            "stream": False,
            "temperature": 0.2,
        }
        req = urllib.request.Request(
            args.ollama_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = (
            data.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
            .strip()
        )
        print("\n=== Ayini Response ===")
        print(content)

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ayini",
        description="Ayini CLI — Pakistani Constitutional & Penal Law RAG toolkit.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ayini index
    index_p = subparsers.add_parser(
        "index", help="Parse Constitution PDF and build FAISS index + chunk store."
    )
    index_p.add_argument(
        "--pdf",
        type=Path,
        default=Path("1333523681_951.pdf"),
        help="Path to the Constitution of Pakistan PDF (default: 1333523681_951.pdf)",
    )
    index_p.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_RAG_DIR,
        help=f"Output directory for FAISS index & chunks JSON (default: {DEFAULT_RAG_DIR})",
    )
    index_p.add_argument(
        "--embed-model",
        "--model",
        dest="embed_model",
        default=DEFAULT_EMBED_MODEL,
        help=f"SentenceTransformer embedding model (default: {DEFAULT_EMBED_MODEL})",
    )
    index_p.add_argument(
        "--verify",
        action="store_true",
        help="Run post-build verification checks on Articles 15, 23, and 25.",
    )
    index_p.set_defaults(func=_cmd_index)

    # ayini serve
    serve_p = subparsers.add_parser(
        "serve", help="Run the hybrid regex + FAISS OpenAI-compatible SSE proxy server."
    )
    serve_p.add_argument("--host", default=DEFAULT_HOST, help=f"Bind host (default: {DEFAULT_HOST})")
    serve_p.add_argument(
        "--port", type=int, default=DEFAULT_PORT, help=f"Bind port (default: {DEFAULT_PORT})"
    )
    serve_p.add_argument(
        "--ollama-url",
        default=DEFAULT_OLLAMA_URL,
        help=f"Ollama chat completions URL (default: {DEFAULT_OLLAMA_URL})",
    )
    serve_p.add_argument(
        "--model", default=DEFAULT_MODEL, help=f"Ollama model name (default: {DEFAULT_MODEL})"
    )
    serve_p.add_argument(
        "--rag-dir",
        type=Path,
        default=DEFAULT_RAG_DIR,
        help=f"Directory containing FAISS index & chunks JSON (default: {DEFAULT_RAG_DIR})",
    )
    serve_p.add_argument(
        "--embed-model",
        default=DEFAULT_EMBED_MODEL,
        help=f"SentenceTransformer embedding model (default: {DEFAULT_EMBED_MODEL})",
    )
    serve_p.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Maximum retrieved chunks per query (default: {DEFAULT_TOP_K})",
    )
    serve_p.set_defaults(func=_cmd_serve)

    # ayini query
    query_p = subparsers.add_parser(
        "query", help="Run hybrid statutory retrieval (and optional Ollama generation) from CLI."
    )
    query_p.add_argument("question", help="Constitutional or Penal Law query string.")
    query_p.add_argument(
        "--rag-dir",
        type=Path,
        default=DEFAULT_RAG_DIR,
        help=f"Directory containing FAISS index & chunks JSON (default: {DEFAULT_RAG_DIR})",
    )
    query_p.add_argument(
        "--embed-model",
        default=DEFAULT_EMBED_MODEL,
        help=f"SentenceTransformer embedding model (default: {DEFAULT_EMBED_MODEL})",
    )
    query_p.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of chunks to retrieve (default: {DEFAULT_TOP_K})",
    )
    query_p.add_argument("--json", action="store_true", help="Output retrieved chunks as JSON.")
    query_p.add_argument(
        "--llm",
        action="store_true",
        help="Also query Ollama with grounded RAG context and print the answer.",
    )
    query_p.add_argument(
        "--model", default=DEFAULT_MODEL, help=f"Ollama model name (default: {DEFAULT_MODEL})"
    )
    query_p.add_argument(
        "--ollama-url",
        default=DEFAULT_OLLAMA_URL,
        help=f"Ollama chat completions URL (default: {DEFAULT_OLLAMA_URL})",
    )
    query_p.set_defaults(func=_cmd_query)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
