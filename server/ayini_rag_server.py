#!/usr/bin/env python3
"""Zero-dependency Python ThreadingHTTPServer hybrid RAG proxy for Ayini.

Combines regex Article/Section matching with cosine-normalized FAISS semantic search
(all-MiniLM-L6-v2) and streams grounded SSE completions from Ollama's
/v1/chat/completions endpoint on port 8000.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_HOST = os.environ.get("AYINI_HOST", "0.0.0.0")
DEFAULT_PORT = int(os.environ.get("AYINI_PORT", "8000"))
DEFAULT_OLLAMA_URL = os.environ.get(
    "AYINI_OLLAMA_URL", "http://127.0.0.1:11434/v1/chat/completions"
)
DEFAULT_MODEL = os.environ.get("AYINI_MODEL", "ayini")
DEFAULT_RAG_DIR = Path(os.environ.get("AYINI_RAG_DIR", "rag_store"))
DEFAULT_EMBED_MODEL = os.environ.get("AYINI_EMBED_MODEL", "all-MiniLM-L6-v2")
DEFAULT_TOP_K = int(os.environ.get("AYINI_TOP_K", "4"))
MAX_CONTEXT_CHARS = int(os.environ.get("AYINI_MAX_CONTEXT_CHARS", "3200"))

ARTICLE_MENTION_RE = re.compile(
    r"\b(?:articles?|arts?\.?)\s*(\d{1,3}[A-Za-z]{0,2})\b",
    re.IGNORECASE,
)
CLAUSE_MENTION_RE = re.compile(
    r"\b(\d{1,3}[A-Za-z]{0,2})\(\d+[A-Za-z]?\)",
    re.IGNORECASE,
)
SECTION_MENTION_RE = re.compile(
    r"\b(?:sections?|sec\.?|s\.)\s*(\d{1,3}[A-Za-z]{0,2})\b",
    re.IGNORECASE,
)

BASE_SYSTEM_PROMPT = (
    "You are Ayini, an AI assistant specializing in the Constitution of the Islamic Republic "
    "of Pakistan (1973) and Pakistani Penal Law (including the Pakistan Penal Code, 1860).\n"
    "Answer clearly using Markdown (`###` subheadings, `**bold**` legal citations and terms, "
    "and bullet points). Ground your Constitutional citations strictly in the retrieved context "
    "when provided, cite exact Article/Section numbers, and never fabricate provisions. "
    "Include a brief reminder when appropriate that responses are informational, not legal advice."
)


class HybridRAGStore:
    """Loads Article chunks + FAISS index and runs hybrid regex + semantic retrieval."""

    def __init__(self, rag_dir: Path, embed_model: str = DEFAULT_EMBED_MODEL) -> None:
        self.rag_dir = rag_dir
        self.chunks: list[dict[str, Any]] = []
        self.article_lookup: dict[str, dict[str, Any]] = {}
        self.index: faiss.Index | None = None
        self.embedder: SentenceTransformer | None = None

        chunks_path = rag_dir / "ayini_chunks.json"
        index_path = rag_dir / "ayini_constitution.index"

        if chunks_path.exists() and index_path.exists():
            with chunks_path.open("r", encoding="utf-8") as f:
                self.chunks = json.load(f)
            for chunk in self.chunks:
                art_key = str(chunk.get("article", "")).strip().upper()
                if art_key:
                    self.article_lookup[art_key] = chunk
            self.index = faiss.read_index(str(index_path))
            self.embedder = SentenceTransformer(embed_model)
            print(
                f"[RAG] Loaded {len(self.chunks)} chunks and FAISS index "
                f"({self.index.ntotal} vectors) from {rag_dir}"
            )
        else:
            print(
                f"[RAG] Warning: RAG files not found in '{rag_dir}'. "
                "Running in ungrounded pass-through mode."
            )

    @property
    def is_ready(self) -> bool:
        return bool(self.chunks and self.index is not None and self.embedder is not None)

    @staticmethod
    def extract_article_numbers(query: str) -> list[str]:
        """Extract unique Article/clause numbers mentioned in the user query."""
        found: list[str] = []
        for pattern in (ARTICLE_MENTION_RE, CLAUSE_MENTION_RE):
            for match in pattern.findall(query):
                normalized = match.strip().upper()
                if normalized and normalized not in found:
                    found.append(normalized)
        return found

    @staticmethod
    def extract_section_numbers(query: str) -> list[str]:
        """Extract unique PPC/statutory Section numbers mentioned in the user query."""
        found: list[str] = []
        for match in SECTION_MENTION_RE.findall(query):
            normalized = match.strip().upper()
            if normalized and normalized not in found:
                found.append(normalized)
        return found

    def retrieve(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[dict[str, Any]]:
        """Retrieve relevant chunks via exact regex Article match + semantic FAISS search."""
        if not query.strip():
            return []

        results: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        # 1. Exact regex Article lookup (highest priority).
        for art_num in self.extract_article_numbers(query):
            chunk = self.article_lookup.get(art_num)
            if chunk:
                cid = str(chunk.get("id") or f"article_{art_num}")
                if cid not in seen_ids:
                    seen_ids.add(cid)
                    results.append({**chunk, "match_type": "regex", "score": 1.0})

        # 2. Semantic FAISS vector search to fill remaining slots.
        if self.index is not None and self.embedder is not None and self.chunks:
            q_vec = self.embedder.encode(
                [query], convert_to_numpy=True, normalize_embeddings=True
            )
            q_vec = np.asarray(q_vec, dtype=np.float32)
            search_k = min(max(top_k * 2, top_k), len(self.chunks))
            scores, indices = self.index.search(q_vec, search_k)
            for rank, idx in enumerate(indices[0]):
                if idx < 0 or idx >= len(self.chunks):
                    continue
                chunk = self.chunks[idx]
                cid = str(chunk.get("id") or f"chunk_{idx}")
                if cid in seen_ids:
                    continue
                seen_ids.add(cid)
                results.append(
                    {
                        **chunk,
                        "match_type": "faiss",
                        "score": float(scores[0][rank]),
                    }
                )
                if len(results) >= top_k:
                    break

        return results[: max(top_k, len(results))]

    def build_grounded_system_prompt(self, query: str, top_k: int = DEFAULT_TOP_K) -> str:
        """Assemble the grounded system prompt with retrieved Constitutional Articles."""
        hits = self.retrieve(query, top_k=top_k)
        sections = self.extract_section_numbers(query)

        parts = [BASE_SYSTEM_PROMPT]
        if sections:
            parts.append(
                "Statutory sections referenced by user: "
                + ", ".join(f"Section {s}" for s in sections)
                + "."
            )

        if hits:
            context_blocks: list[str] = []
            used_chars = 0
            for hit in hits:
                snippet = str(hit.get("text", "")).strip()
                if not snippet:
                    continue
                # Trim individual large Articles so multiple hits fit comfortably in num_ctx=2048.
                remaining = MAX_CONTEXT_CHARS - used_chars
                if remaining <= 200:
                    break
                if len(snippet) > remaining:
                    snippet = snippet[: remaining - 3].rstrip() + "..."
                tag = f"[{hit.get('match_type', 'rag').upper()} | score={hit.get('score', 0.0):.3f}]"
                context_blocks.append(f"{tag}\n{snippet}")
                used_chars += len(snippet)

            if context_blocks:
                parts.append(
                    "### Retrieved Constitutional Reference Context\n"
                    + "\n\n---\n\n".join(context_blocks)
                )

        return "\n\n".join(parts)


class AyiniProxyServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying shared RAG store and Ollama proxy configuration."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
        rag_store: HybridRAGStore,
        ollama_url: str,
        model_name: str,
        top_k: int,
    ) -> None:
        self.rag_store = rag_store
        self.ollama_url = ollama_url
        self.model_name = model_name
        self.top_k = top_k
        super().__init__(server_address, handler_class)


class AyiniRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler exposing /health, /v1/models, and streaming /v1/chat/completions."""

    protocol_version = "HTTP/1.1"
    server: AyiniProxyServer

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[HTTP] {self.address_string()} - {format % args}")

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/", "/health"):
            self._send_json(
                200,
                {
                    "status": "ok",
                    "service": "ayini-rag-proxy",
                    "model": self.server.model_name,
                    "rag_ready": self.server.rag_store.is_ready,
                    "chunks": len(self.server.rag_store.chunks),
                },
            )
            return
        if path == "/v1/models":
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [{"id": self.server.model_name, "object": "model"}],
                },
            )
            return
        self._send_json(404, {"error": f"Unknown endpoint: {path}"})

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path != "/v1/chat/completions":
            self._send_json(404, {"error": f"Unknown endpoint: {path}"})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_length) if content_length > 0 else b"{}"
            payload = json.loads(raw_body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            self._send_json(400, {"error": f"Invalid JSON request body: {exc}"})
            return

        incoming_messages = payload.get("messages")
        if not isinstance(incoming_messages, list) or not incoming_messages:
            self._send_json(400, {"error": "'messages' must be a non-empty list."})
            return

        # Extract latest user message for hybrid RAG lookup.
        user_query = ""
        for msg in reversed(incoming_messages):
            if isinstance(msg, dict) and msg.get("role") == "user":
                user_query = str(msg.get("content", ""))
                break

        grounded_system = self.server.rag_store.build_grounded_system_prompt(
            user_query, top_k=self.server.top_k
        )

        # Preserve multi-turn history while injecting the grounded system prompt once at index 0.
        cleaned_history = [
            {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
            for m in incoming_messages
            if isinstance(m, dict) and m.get("role") in ("user", "assistant")
        ]
        upstream_messages = [{"role": "system", "content": grounded_system}, *cleaned_history]

        stream = bool(payload.get("stream", True))
        upstream_payload = {
            "model": payload.get("model") or self.server.model_name,
            "messages": upstream_messages,
            "stream": stream,
            "temperature": payload.get("temperature", 0.2),
        }
        if "max_tokens" in payload:
            upstream_payload["max_tokens"] = payload["max_tokens"]

        req = urllib.request.Request(
            self.server.ollama_url,
            data=json.dumps(upstream_payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                if not stream:
                    data = resp.read()
                    self.send_response(resp.status)
                    self._send_cors_headers()
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

                self.send_response(200)
                self._send_cors_headers()
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                while True:
                    line = resp.readline()
                    if not line:
                        break
                    self.wfile.write(line)
                    self.wfile.flush()
        except BrokenPipeError:
            pass
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            self._send_json(exc.code, {"error": f"Ollama error: {err_body}"})
        except urllib.error.URLError as exc:
            self._send_json(
                502,
                {
                    "error": f"Failed to reach Ollama at {self.server.ollama_url}: {exc.reason}"
                },
            )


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
    rag_store = HybridRAGStore(args.rag_dir, embed_model=args.embed_model)
    server = AyiniProxyServer(
        (args.host, args.port),
        AyiniRequestHandler,
        rag_store=rag_store,
        ollama_url=args.ollama_url,
        model_name=args.model,
        top_k=args.top_k,
    )
    print(f"[Ayini] Hybrid RAG proxy listening on http://{args.host}:{args.port}")
    print(f"[Ayini] Forwarding to Ollama: {args.ollama_url} (model={args.model})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Ayini] Shutting down server...")
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
