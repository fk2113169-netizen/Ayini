"""Article-level statutory PDF parser and FAISS index builder for Ayini."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from pypdf import PdfReader

DEFAULT_EMBED_MODEL = "all-MiniLM-L6-v2"

# Matches Article headings such as "15. Freedom of movement, etc.", "1[10A. Right to fair trial.]",
# or "Article 25. Equality of citizens."
ARTICLE_HEADER_RE = re.compile(
    r"(?:^|\n)\s*(?:\d+\[)?(?:Article\s+)?(\d{1,3}[A-Z]{0,2})\.\s+([A-Z][^\n]{2,140})",
    re.MULTILINE,
)

# Detects Table of Contents dot-leader lines like "15. Freedom of movement ...... 9"
TOC_LINE_RE = re.compile(r"(?:\.{4,}|…{2,})\s*\d+\s*$")


class ConstitutionParser:
    """Parse the Constitution of Pakistan PDF into Article-level chunks and FAISS indices."""

    def __init__(
        self,
        embed_model: str = DEFAULT_EMBED_MODEL,
        min_chunk_chars: int = 60,
    ) -> None:
        self.embed_model = embed_model
        self.min_chunk_chars = min_chunk_chars

    @staticmethod
    def extract_pdf_text(pdf_path: str | Path) -> str:
        """Extract and lightly normalize text from all pages of a statutory PDF."""
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"Constitution PDF not found at: {path}")

        reader = PdfReader(str(path))
        pages: list[str] = []
        for page in reader.pages:
            raw = page.extract_text() or ""
            cleaned_lines: list[str] = []
            for line in raw.splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                # Drop isolated page numbers and Table of Contents dot-leader entries.
                if re.fullmatch(r"\d{1,3}", stripped):
                    continue
                if TOC_LINE_RE.search(stripped):
                    continue
                cleaned_lines.append(stripped)
            if cleaned_lines:
                pages.append("\n".join(cleaned_lines))
        return "\n".join(pages)

    def parse_text(self, full_text: str) -> list[dict[str, str]]:
        """Split extracted Constitution text into deduplicated Article-level chunks."""
        matches = list(ARTICLE_HEADER_RE.finditer(full_text))
        if not matches:
            raise ValueError(
                "No Article boundaries matched in text. Verify the source contains extractable text."
            )

        articles_by_num: dict[str, dict[str, str]] = {}
        ordered_keys: list[str] = []

        for idx, match in enumerate(matches):
            article_num = match.group(1).strip()
            raw_title = match.group(2).strip().rstrip(".")
            start = match.start()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(full_text)
            body = full_text[start:end].strip()

            if len(body) < self.min_chunk_chars:
                continue

            body = re.sub(r"[ \t]+", " ", body)
            body = re.sub(r"\n{3,}", "\n\n", body)

            formatted_text = f"Article {article_num} — {raw_title}\n{body}"
            key = article_num.upper()

            existing = articles_by_num.get(key)
            if existing is None:
                articles_by_num[key] = {
                    "id": f"article_{key.lower()}",
                    "article": key,
                    "title": raw_title,
                    "text": formatted_text,
                }
                ordered_keys.append(key)
            elif len(formatted_text) > len(existing["text"]):
                existing["title"] = raw_title
                existing["text"] = formatted_text

        return [articles_by_num[k] for k in ordered_keys]

    def parse_pdf(self, pdf_path: str | Path) -> list[dict[str, str]]:
        """Extract text from a Constitution PDF and parse Article-level chunks."""
        full_text = self.extract_pdf_text(pdf_path)
        chunks = self.parse_text(full_text)
        if not chunks:
            raise RuntimeError("Parsed 0 Article chunks from the PDF.")
        return chunks

    def build_index(
        self,
        pdf_path: str | Path,
        output_dir: str | Path = "rag_store",
        verify: bool = False,
    ) -> tuple[Any, list[dict[str, str]], Any]:
        """Parse PDF, build cosine-normalized 384-dim FAISS index, and persist artifacts."""
        import faiss
        from sentence_transformers import SentenceTransformer

        pdf = Path(pdf_path)
        out = Path(output_dir)

        print(f"[1/4] Reading PDF: {pdf}")
        chunks = self.parse_pdf(pdf)
        print(f"[2/4] Extracted {len(chunks)} Article chunks.")

        print(f"[3/4] Encoding chunks with {self.embed_model}...")
        model = SentenceTransformer(self.embed_model)
        texts = [chunk["text"] for chunk in chunks]
        embeddings = model.encode(
            texts,
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        embeddings = np.asarray(embeddings, dtype=np.float32)

        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        out.mkdir(parents=True, exist_ok=True)
        index_path = out / "ayini_constitution.index"
        chunks_path = out / "ayini_chunks.json"

        print(f"[4/4] Writing FAISS index ({dim}-dim, {index.ntotal} vectors) -> {index_path}")
        faiss.write_index(index, str(index_path))

        with chunks_path.open("w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)
        print(f"      Saved chunk metadata -> {chunks_path}")

        if verify:
            self.verify_index(index, chunks, model=model)

        return index, chunks, model

    def verify_index(
        self,
        index: Any,
        chunks: list[dict[str, str]],
        model: Any | None = None,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Run retrieval sanity checks on Articles 15, 23, and 25."""
        if model is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self.embed_model)

        test_queries = [
            ("15", "Freedom of movement throughout Pakistan"),
            ("23", "Right to acquire, hold and dispose of property"),
            ("25", "Equality of citizens before law and no discrimination on basis of sex"),
        ]
        results: list[dict[str, Any]] = []
        print("\n[Verification] Running semantic checks on Articles 15, 23, and 25:")
        for expected_art, query in test_queries:
            q_vec = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
            q_vec = np.asarray(q_vec, dtype=np.float32)
            scores, indices = index.search(q_vec, top_k)
            hits = [
                f"Article {chunks[i]['article']} ({scores[0][rank]:.3f})"
                for rank, i in enumerate(indices[0])
                if 0 <= i < len(chunks)
            ]
            matched = any(
                0 <= i < len(chunks) and chunks[i]["article"].upper() == expected_art
                for i in indices[0]
            )
            status = "PASS" if matched else "WARN"
            print(
                f"  [{status}] Expected Art. {expected_art} | Query: '{query}' -> {', '.join(hits)}"
            )
            results.append(
                {
                    "expected_article": expected_art,
                    "query": query,
                    "matched": matched,
                    "hits": hits,
                }
            )
        return results
