"""Hybrid regex + cosine-normalized FAISS statutory retriever for Ayini."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_EMBED_MODEL = "all-MiniLM-L6-v2"
DEFAULT_TOP_K = 4
MAX_CONTEXT_CHARS = 3200

# Matches "Article 25", "Articles 15 and 23", "Arts. 15, 23, and 25", "Art. 10A"
ARTICLE_SPAN_RE = re.compile(
    r"\b(?:articles?|arts?\.?)\s+((?:\d{1,3}[A-Za-z]{0,2}(?:\s*(?:,|and|&)\s*)*)+)",
    re.IGNORECASE,
)

# Matches ordinal/post-positioned forms like "25th article", "1st article", "10A article"
ORDINAL_ARTICLE_RE = re.compile(
    r"\b(\d{1,3})(?:st|nd|rd|th)\s+(?:articles?|arts?\.?)\b"
    r"|\b(\d{1,3}[A-Za-z]{0,2})\s+(?:articles?|arts?\.?)\b",
    re.IGNORECASE,
)

# Matches constitutional clause shorthand such as "184(3)" or "199(1)(a)"
CLAUSE_MENTION_RE = re.compile(
    r"\b(\d{1,3}[A-Za-z]{0,2})\(\d+[A-Za-z]?\)",
    re.IGNORECASE,
)

# Matches "Section 302", "Sections 302 and 322", "Sec. 420", "s. 302"
SECTION_SPAN_RE = re.compile(
    r"\b(?:sections?|sec\.?|s\.)\s*((?:\d{1,3}[A-Za-z]{0,2}(?:\s*(?:,|and|&)\s*)*)+)",
    re.IGNORECASE,
)

TOKEN_NUM_RE = re.compile(r"\b(\d{1,3}[A-Za-z]{0,2})\b")

BASE_SYSTEM_PROMPT = (
    "You are Ayini, an AI assistant specializing in the Constitution of the Islamic Republic "
    "of Pakistan (1973) and Pakistani Penal Law (including the Pakistan Penal Code, 1860).\n"
    "Answer clearly using Markdown (`###` subheadings, `**bold**` legal citations and terms, "
    "and bullet points). Ground your Constitutional citations strictly in the retrieved context "
    "when provided, cite exact Article/Section numbers, and never fabricate provisions. "
    "Include a brief reminder when appropriate that responses are informational, not legal advice."
)


class StatutoryRetriever:
    """Hybrid retriever combining regex Article/Section lookup with cosine-normalized FAISS search."""

    def __init__(
        self,
        rag_dir: str | Path | None = "rag_store",
        embed_model: str = DEFAULT_EMBED_MODEL,
        *,
        chunks: list[dict[str, Any]] | None = None,
        index: Any | None = None,
        embedder: Any | None = None,
        embeddings: np.ndarray | None = None,
        lazy_embedder: bool = True,
    ) -> None:
        self.rag_dir = Path(rag_dir) if rag_dir is not None else None
        self.embed_model = embed_model
        self.chunks: list[dict[str, Any]] = []
        self.article_lookup: dict[str, dict[str, Any]] = {}
        self.index: Any | None = index
        self.embedder: Any | None = embedder
        self.embeddings: np.ndarray | None = None

        if chunks is not None:
            self._set_chunks(chunks)
            if embeddings is not None:
                self.embeddings = self._normalize_matrix(embeddings)
        elif self.rag_dir is not None:
            self._load_from_dir(self.rag_dir, lazy_embedder=lazy_embedder)

    def _set_chunks(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks = list(chunks)
        self.article_lookup = {}
        for chunk in self.chunks:
            art_key = str(chunk.get("article", "")).strip().upper()
            if art_key:
                self.article_lookup[art_key] = chunk

    def _load_from_dir(self, rag_dir: Path, *, lazy_embedder: bool) -> None:
        chunks_path = rag_dir / "ayini_chunks.json"
        index_path = rag_dir / "ayini_constitution.index"

        if not (chunks_path.exists() and index_path.exists()):
            print(
                f"[RAG] Warning: RAG files not found in '{rag_dir}'. "
                "Running in ungrounded pass-through mode."
            )
            return

        import faiss

        with chunks_path.open("r", encoding="utf-8") as f:
            self._set_chunks(json.load(f))
        self.index = faiss.read_index(str(index_path))
        if not lazy_embedder and self.embedder is None:
            self._ensure_embedder()
        print(
            f"[RAG] Loaded {len(self.chunks)} chunks and FAISS index "
            f"({self.index.ntotal} vectors) from {rag_dir}"
        )

    def _ensure_embedder(self) -> Any:
        if self.embedder is None:
            from sentence_transformers import SentenceTransformer

            self.embedder = SentenceTransformer(self.embed_model)
        return self.embedder

    def warm_up(self) -> None:
        """Eagerly load the SentenceTransformer model into memory."""
        if self.is_ready and self.embedder is None:
            self._ensure_embedder()

    @property
    def is_ready(self) -> bool:
        return bool(self.chunks and (self.index is not None or self.embeddings is not None))

    @staticmethod
    def _normalize_matrix(matrix: np.ndarray) -> np.ndarray:
        arr = np.asarray(matrix, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return arr / norms

    @staticmethod
    def extract_article_numbers(query: str) -> list[str]:
        """Extract unique Article numbers from forward, ordinal, and clause patterns."""
        found: list[str] = []

        def _add(token: str) -> None:
            normalized = token.strip().upper()
            if normalized and normalized not in found:
                found.append(normalized)

        for span in ARTICLE_SPAN_RE.findall(query):
            for token in TOKEN_NUM_RE.findall(span):
                _add(token)

        for groups in ORDINAL_ARTICLE_RE.findall(query):
            for token in groups:
                if token:
                    _add(token)

        for token in CLAUSE_MENTION_RE.findall(query):
            _add(token)

        return found

    @staticmethod
    def extract_section_numbers(query: str) -> list[str]:
        """Extract unique PPC/statutory Section numbers mentioned in the query."""
        found: list[str] = []
        for span in SECTION_SPAN_RE.findall(query):
            for token in TOKEN_NUM_RE.findall(span):
                normalized = token.strip().upper()
                if normalized and normalized not in found:
                    found.append(normalized)
        return found

    def _semantic_search(self, query: str, search_k: int) -> list[tuple[int, float]]:
        """Run cosine-normalized vector search using FAISS or injected embeddings."""
        if not self.chunks or (self.index is None and self.embeddings is None):
            return []

        embedder = self._ensure_embedder()
        q_vec = embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        q_vec = self._normalize_matrix(q_vec)

        if self.index is not None:
            scores, indices = self.index.search(q_vec, search_k)
            return [
                (int(idx), float(scores[0][rank]))
                for rank, idx in enumerate(indices[0])
                if 0 <= int(idx) < len(self.chunks)
            ]

        assert self.embeddings is not None
        sims = (self.embeddings @ q_vec[0]).astype(np.float32)
        ranked_indices = np.argsort(-sims)[:search_k]
        return [(int(idx), float(sims[idx])) for idx in ranked_indices]

    def retrieve(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[dict[str, Any]]:
        """Retrieve relevant chunks via exact regex Article lookup + semantic vector search."""
        if not query.strip() or top_k <= 0:
            return []

        results: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        # 1. Exact regex Article lookup (highest priority).
        for art_num in self.extract_article_numbers(query):
            chunk = self.article_lookup.get(art_num)
            if chunk:
                cid = str(chunk.get("id") or f"article_{art_num.lower()}")
                if cid not in seen_ids:
                    seen_ids.add(cid)
                    results.append({**chunk, "match_type": "regex", "score": 1.0})

        regex_count = len(results)

        # 2. Semantic search to fill remaining slots up to top_k.
        if len(results) < top_k and (self.index is not None or self.embeddings is not None):
            search_k = min(max(top_k * 2, top_k), len(self.chunks))
            for idx, score in self._semantic_search(query, search_k):
                chunk = self.chunks[idx]
                cid = str(chunk.get("id") or f"chunk_{idx}")
                if cid in seen_ids:
                    continue
                seen_ids.add(cid)
                results.append(
                    {
                        **chunk,
                        "match_type": "faiss",
                        "score": score,
                    }
                )
                if len(results) >= top_k:
                    break

        return results[: max(top_k, regex_count)]

    def build_grounded_system_prompt(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        max_context_chars: int = MAX_CONTEXT_CHARS,
    ) -> str:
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
                remaining = max_context_chars - used_chars
                if remaining <= 200:
                    break
                if len(snippet) > remaining:
                    snippet = snippet[: remaining - 3].rstrip() + "..."
                tag = f"[{str(hit.get('match_type', 'rag')).upper()} | score={float(hit.get('score', 0.0)):.3f}]"
                context_blocks.append(f"{tag}\n{snippet}")
                used_chars += len(snippet)

            if context_blocks:
                parts.append(
                    "### Retrieved Constitutional Reference Context\n"
                    + "\n\n---\n\n".join(context_blocks)
                )

        return "\n\n".join(parts)
