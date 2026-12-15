"""OpenAI-compatible SSE streaming RAG proxy server for Ayini."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ayini.retriever import DEFAULT_EMBED_MODEL, DEFAULT_TOP_K, StatutoryRetriever

DEFAULT_HOST = os.environ.get("AYINI_HOST", "0.0.0.0")
DEFAULT_PORT = int(os.environ.get("AYINI_PORT", "8000"))
DEFAULT_OLLAMA_URL = os.environ.get(
    "AYINI_OLLAMA_URL", "http://127.0.0.1:11434/v1/chat/completions"
)
DEFAULT_MODEL = os.environ.get("AYINI_MODEL", "ayini")
DEFAULT_RAG_DIR = Path(os.environ.get("AYINI_RAG_DIR", "rag_store"))


class AyiniProxyServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying shared StatutoryRetriever and Ollama proxy settings."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
        retriever: StatutoryRetriever,
        ollama_url: str,
        model_name: str,
        top_k: int,
    ) -> None:
        self.retriever = retriever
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
                    "rag_ready": self.server.retriever.is_ready,
                    "chunks": len(self.server.retriever.chunks),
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

        user_query = ""
        for msg in reversed(incoming_messages):
            if isinstance(msg, dict) and msg.get("role") == "user":
                user_query = str(msg.get("content", ""))
                break

        grounded_system = self.server.retriever.build_grounded_system_prompt(
            user_query, top_k=self.server.top_k
        )

        cleaned_history = [
            {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
            for m in incoming_messages
            if isinstance(m, dict) and m.get("role") in ("user", "assistant")
        ]
        upstream_messages = [{"role": "system", "content": grounded_system}, *cleaned_history]

        stream = bool(payload.get("stream", True))
        upstream_payload: dict[str, Any] = {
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


def run_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_MODEL,
    rag_dir: str | Path = DEFAULT_RAG_DIR,
    embed_model: str = DEFAULT_EMBED_MODEL,
    top_k: int = DEFAULT_TOP_K,
) -> int:
    """Start the Ayini hybrid RAG proxy server until interrupted."""
    retriever = StatutoryRetriever(rag_dir, embed_model=embed_model, lazy_embedder=False)
    server = AyiniProxyServer(
        (host, port),
        AyiniRequestHandler,
        retriever=retriever,
        ollama_url=ollama_url,
        model_name=model,
        top_k=top_k,
    )
    print(f"[Ayini] Hybrid RAG proxy listening on http://{host}:{port}")
    print(f"[Ayini] Forwarding to Ollama: {ollama_url} (model={model})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Ayini] Shutting down server...")
        server.server_close()
    return 0
